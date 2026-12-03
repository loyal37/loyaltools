"""Calibrate the existing model-space dissolve for independent exported mods.

Feed final exported vertices and indexed draw ranges in the coordinate system
used by the shader. Group mutually exclusive choices under the same key so that
adjacent masks share one cutoff. This module does no file or Blender I/O.
"""

from collections.abc import Hashable, Iterable

import numpy as np
from numpy.typing import ArrayLike


def _hash4(values):
    values = np.array(values, dtype=np.uint32, copy=True)
    values ^= values >> 16
    values *= np.uint32(0x7FEB352D)
    values ^= values >> 15
    values *= np.uint32(0x846CA68B)
    values ^= values >> 16
    return (values >> 8).astype(np.float32) * np.float32(1.0 / 16777216.0)


def _value_noise(points):
    floor = np.floor(points)
    cell = floor.astype(np.int32).view(np.uint32)
    blend = points - floor
    blend = blend * blend * (3 - 2 * blend)
    steps = (1597334677, 381201581, 2798796415)
    seed = cell[:, 0] * np.uint32(steps[0]) + cell[:, 1] * np.uint32(steps[1]) + cell[:, 2] * np.uint32(steps[2])
    corners = seed[:, None] + np.array((0, steps[0], steps[1], steps[0] + steps[1]), dtype=np.uint32)
    low = _hash4(corners)
    high = _hash4(corners + np.uint32(steps[2]))
    left = np.stack((low[:, 0], low[:, 2], high[:, 0], high[:, 2]), axis=1)
    right = np.stack((low[:, 1], low[:, 3], high[:, 1], high[:, 3]), axis=1)
    rows = left * (1 - blend[:, :1]) + right * blend[:, :1]
    planes = rows[:, [0, 2]] * (1 - blend[:, 1:2]) + rows[:, [1, 3]] * blend[:, 1:2]
    return planes[:, 0] * (1 - blend[:, 2]) + planes[:, 1] * blend[:, 2]


def _shader_cutoffs(points):
    # Keep the geometry field and cutoff equation in sync with the shader.
    warp = np.sin(
        points[:, [1, 2, 0]] * np.array((11.2, 8.6, 13.1), dtype=np.float32)
        + points[:, [2, 0, 1]] * np.array((4.0, 5.9, 3.1), dtype=np.float32)
    )
    solid = 0.085 + 0.83 * _value_noise(points * 6.2 + 0.52 * warp)
    grain = _value_noise(points * 22.5 + 1.7 * warp + 13.27)
    score = np.clip(solid + 0.13 * (grain - 0.5), 0, 1)
    return (score + 0.02) / 1.04


def _sample_draw(vertices, triangles, sample_count, rng, model_scale):
    triangle_indices = np.asarray(triangles)
    if triangle_indices.size == 0:
        return np.empty(0, dtype=np.float32)
    if triangle_indices.size % 3 or not np.issubdtype(triangle_indices.dtype, np.integer):
        raise ValueError("Draw indices must be integer triples.")
    if triangle_indices.min() < 0 or triangle_indices.max() >= len(vertices):
        raise ValueError("Draw indices must refer to vertices in the supplied buffer.")
    corners = vertices[triangle_indices.reshape(-1, 3)]
    edge1 = corners[:, 1] - corners[:, 0]
    edge2 = corners[:, 2] - corners[:, 0]
    area = np.linalg.norm(np.cross(edge1, edge2), axis=1).astype(np.float64)
    total = area.sum()
    if not np.isfinite(total):
        raise ValueError("Triangle area must be finite.")
    if total == 0:
        return np.empty(0, dtype=np.float32)
    picked = rng.choice(len(corners), sample_count, p=area / total)
    uv = rng.random((len(picked), 2), dtype=np.float32)
    outside = uv.sum(axis=1) > 1
    uv[outside] = 1 - uv[outside]
    points = corners[picked, 0] + uv[:, :1] * edge1[picked] + uv[:, 1:] * edge2[picked]
    if model_scale != 1:
        points *= np.float32(model_scale)
    return _shader_cutoffs(points)


def calibrate_part_cutoffs(
    draws: Iterable[tuple[Hashable, ArrayLike, ArrayLike]],
    *,
    model_scale: float = 1,
    sample_count: int = 100_000,
    tail_fraction: float = 0.012,
    seed: int = 554_903,
) -> dict[Hashable, tuple[float, float]]:
    """Return the lower and upper first-visible cutoffs per switch group.

    Each draw is (group key, Nx3 exported positions, triangle indices).
    model_scale must equal the scope's shader scale. Degenerate groups fall
    back to the full interval. Each draw gets equal samples, area-weighted
    within that draw, so small attachments contribute to a shared transition.
    """
    if not np.isfinite(model_scale) or model_scale <= 0:
        raise ValueError("model_scale must be finite and positive.")
    if sample_count < 1 or not 0 < tail_fraction < 0.5:
        raise ValueError("Use a positive sample_count and a tail_fraction between zero and one half.")

    samples = {}
    rng = np.random.default_rng(seed)
    for group, positions, indices in draws:
        vertices = np.asarray(positions, dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError("Exported positions must be an Nx3 array of finite XYZ values.")
        cutoff = _sample_draw(vertices, indices, sample_count, rng, model_scale)
        samples.setdefault(group, []).append(cutoff)

    ranges = {}
    for group, group_samples in samples.items():
        cutoffs = np.concatenate(group_samples)
        if not cutoffs.size:
            ranges[group] = (0.0, 1.0)
            continue
        low, high = np.quantile(cutoffs, (tail_fraction, 1 - tail_fraction))
        ranges[group] = (float(low), float(high))
    return ranges
