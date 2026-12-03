"""Emit the optional EFMI switch dissolve around actual exported draws."""

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy

from .efmi_dissolve_calibration import calibrate_part_cutoffs
from .m_ini_builder import M_IniSection, M_SectionType
from .m_key import DEFAULT_DISSOLVE_DURATION, normalize_dissolve_duration


_ASSETS = Path(__file__).resolve().parents[1] / "Toolset" / "efmi_dissolve"
_ASSET_FOLDER = "res/efmi_dissolve"
_PARAMS = ("x256", "y256", "z256", "w256", "x257", "y257", "z257", "w257")


@dataclass(frozen=True)
class _Condition:
    variable: str
    option: str
    operator: str
    dissolve: bool
    duration: float


def _conditions(draw):
    conditions = []
    for i, key in enumerate(draw.work_key_list):
        dissolve = bool(getattr(key, "is_swapkey", False) and getattr(key, "enable_dissolve", False))
        duration = normalize_dissolve_duration(
            getattr(key, "dissolve_duration", DEFAULT_DISSOLVE_DURATION)
        ) if dissolve else DEFAULT_DISSOLVE_DURATION
        conditions.append(_Condition(
            key.key_name, str(key.tmp_value), key.condition_operator if i else "", dissolve, duration,
        ))
    return tuple(conditions)


def _group(conditions):
    return tuple(sorted({condition.variable for condition in conditions if condition.dissolve}))


def _expression(conditions, replace_enabled=None):
    pieces = []
    for condition in conditions:
        if condition.operator:
            pieces.append(condition.operator)
        if condition.dissolve and replace_enabled is not None:
            pieces.append(replace_enabled(condition))
        else:
            pieces.append(f"({condition.variable} == {condition.option})")
    return " ".join(pieces)


class EFMISwitchDissolve:
    def __init__(self):
        self.states = {}
        self.snapshots = {}
        self.ranges = {}
        self.model_scale = 1.0
        self.calls = []
        self.draw_count = 0

    @staticmethod
    def enabled_for(draw):
        return any(
            getattr(key, "is_swapkey", False) and getattr(key, "enable_dissolve", False)
            for key in draw.work_key_list
        )

    def reset_commands(self):
        self.states.clear()
        self.snapshots.clear()
        self.calls.clear()
        self.draw_count = 0

    def calibrate(self, submeshes, source_element_offset):
        samples = []
        seen = set()
        minimum = numpy.full(3, numpy.inf)
        maximum = numpy.full(3, -numpy.inf)
        for submesh in submeshes:
            eligible = [draw for draw in submesh.drawcall_model_list if self.enabled_for(draw)]
            if not eligible:
                continue
            game_type = submesh.d3d11_game_type
            element = game_type.ElementNameD3D11ElementDict.get("POSITION")
            if element is None or str(element.Format).upper() not in (
                "R32G32B32_FLOAT", "R32G32B32A32_FLOAT",
            ):
                # The shaders still use exported POSITION. Leave the generic
                # thresholds available for layouts that cannot be calibrated.
                continue
            stride = int(game_type.CategoryStrideDict[element.Category])
            offset = source_element_offset(game_type, element)
            flat = numpy.asarray(submesh.category_buffer_dict[element.Category], dtype=numpy.uint8)
            rows = flat.reshape(-1, stride)
            positions = numpy.ascontiguousarray(rows[:, offset:offset + 12]).view("<f4").reshape(-1, 3)
            if not len(positions) or not numpy.isfinite(positions).all():
                continue
            minimum = numpy.minimum(minimum, positions.min(axis=0))
            maximum = numpy.maximum(maximum, positions.max(axis=0))
            for draw in eligible:
                group = _group(_conditions(draw))
                identity = (id(submesh), draw.index_offset, draw.index_count, group)
                if identity in seen or draw.index_count == 0:
                    continue
                seen.add(identity)
                triangles = numpy.asarray(
                    submesh.ib[draw.index_offset:draw.index_offset + draw.index_count],
                )
                samples.append((group, positions, triangles))
        if samples:
            extent = float(numpy.max(maximum - minimum))
            if extent > 0:
                self.model_scale = round(min(4.0, max(0.25, 1.8 / extent)), 6)
            self.ranges = calibrate_part_cutoffs(samples, model_scale=self.model_scale, sample_count=16_384)

    def _register_draw(self, draw, lines, translucent):
        conditions = _conditions(draw)
        if conditions not in self.states:
            state = len(self.states)
            self.states[conditions] = state
            for variable in _group(conditions):
                self.snapshots[state, variable] = len(self.snapshots)
        state = self.states[conditions]
        name = f"LoyalToolsDissolveDraw{self.draw_count}"
        self.draw_count += 1
        bounds = self.ranges.get(_group(conditions), (0.13, 0.87))
        self.calls.extend(self._draw_command(name, state, lines, translucent, bounds))
        return state, name

    def draw_lines(self, draw, lines, *, translucent=False):
        """Keep the original geometry command and only add an opt-in scope."""
        state, name = self._register_draw(draw, lines, translucent)
        return [
            f"run = CommandListLoyalToolsDissolveState{state}",
            f"if $PoolLoyalToolsDissolveWeight[{state}] >= 1",
            *("    " + line for line in lines),
            f"elif $PoolLoyalToolsDissolveWeight[{state}] > 0",
            f"    run = CommandList{name}",
            "endif",
        ]

    def native_draw_lines(self, draws, command):
        # All routes share the same CPU-posed native geometry. Evaluate all
        # routes and submit it at most once, preferring a fully visible route.
        visible = []
        routes = {}
        for draw in draws:
            if self.enabled_for(draw):
                conditions = _conditions(draw)
                if conditions not in routes:
                    routes[conditions] = self._register_draw(draw, [command], False)
            else:
                visible.append(draw.get_condition_str() or "1")
        result = [f"run = CommandListLoyalToolsDissolveState{state}" for state, _ in routes.values()]
        visible += [f"$PoolLoyalToolsDissolveWeight[{state}] >= 1" for state, _ in routes.values()]
        result += ["if " + " || ".join(f"({condition})" for condition in visible), "    " + command]
        for state, name in routes.values():
            result += [f"elif $PoolLoyalToolsDissolveWeight[{state}] > 0", f"    run = CommandList{name}"]
        return result + ["endif"]

    def _draw_command(self, name, state, lines, translucent, bounds):
        weight = f"$PoolLoyalToolsDissolveWeight[{state}]"
        side = f"$PoolLoyalToolsDissolveSide[{state}]"
        target = f"$PoolLoyalToolsDissolveTarget[{state}]"
        low, high = bounds
        result = [f"[CommandList{name}]"]
        result += [f"local $saved_{param} = {param}" for param in _PARAMS]
        result += [
            "x256 = 0",
            "y256 = (time - (time // 8) * 8) * 11",
            "z256 = 0",
            "w256 = 1",
            "x257 = 45821",
            f"y257 = {self.model_scale:g}",
            "z257 = 0",
            "w257 = 0",
            f"$ltDissolveLow = {low:.6f}",
            f"$ltDissolveHigh = {high:.6f}",
            f"if {side}",
            f"    $ltDissolveCut = 1 - {weight}",
            "    run = CommandListLoyalToolsDissolveMapCutoff",
            "    z256 = $ltDissolveCut",
            f"    w257 = !{target}",
            "else",
            f"    $ltDissolveCut = {weight}",
            "    run = CommandListLoyalToolsDissolveMapCutoff",
            "    w256 = $ltDissolveCut",
            f"    w257 = 2 * (!{target})",
            "endif",
        ]
        if translucent:
            for line in lines:
                if line == r"run = CommandList\EFMITTL\Draw":
                    result += [
                        "if o0 === null",
                        r"    if $\EFMITTL\alpha < 0",
                        rf"        $\EFMITTL\alpha = {weight}",
                        "    else",
                        rf"        $\EFMITTL\alpha = $\EFMITTL\alpha * {weight}",
                        "    endif",
                        "endif",
                    ]
                result.append(line)
        else:
            draw = lines[0]
            kind, arguments = (value.strip() for value in draw.split("=", 1))
            operands = arguments.split(",")
            assert kind in {"drawindexed", "drawindexedinstanced"}
            instanced = kind == "drawindexedinstanced"
            result += [
                "if vs == 59163 && ps == 59163 && o0 === null",
                "    x257 = 45822",
                f"    $ltDissolveCount = {operands[0]}",
                f"    $ltDissolveFirst = {operands[2 if instanced else 1]}",
                f"    $ltDissolveInstanced = {int(instanced)}",
                "    run = CustomShaderLoyalToolsDissolveShadow",
                "else",
                "    " + draw,
                "endif",
            ]
        result += [f"{param} = $saved_{param}" for param in _PARAMS]
        return result + [""]

    def groups(self, draws):
        """Preserve EFMI's existing grouping and the order within each group."""
        grouped = {}
        for draw in draws:
            grouped.setdefault(draw.get_condition_str(), []).append(draw)
        for condition, draw_group in grouped.items():
            for animated, run in groupby(draw_group, key=self.enabled_for):
                yield condition, animated, list(run)

    def _state_lines(self, conditions, state):
        old = lambda key: f"($PoolLoyalToolsDissolvePrevious[{self.snapshots[state, key.variable]}] == {key.option})"
        result = [
            f"[CommandListLoyalToolsDissolveState{state}]",
            f"$ltDissolveState = {state}",
            f"if !$PoolLoyalToolsDissolveSeen[{state}] || $PoolLoyalToolsDissolveFrame[{state}] != FRAME_NUMBER",
            f"    $ltDissolveWanted = ({_expression(conditions)})",
            f"    if !$PoolLoyalToolsDissolveSeen[{state}] || FRAME_NUMBER - $PoolLoyalToolsDissolveFrame[{state}] > 1 || "
            f"$ltDissolveWanted != $PoolLoyalToolsDissolveTarget[{state}] || "
            f"$PoolLoyalToolsDissolveWeight[{state}] != $ltDissolveWanted",
            f"        $ltDissolvePrevious = ({_expression(conditions, old)})",
            "        $ltDissolveControlled = "
            f"({_expression(conditions, lambda _: '1')}) != ({_expression(conditions, lambda _: '0')})",
            f"        if $ltDissolveControlled && $ltDissolveWanted != $PoolLoyalToolsDissolveTarget[{state}] && $ltDissolveWanted != $ltDissolvePrevious",
            *("            " + line for line in self._duration_lines(conditions, old)),
            "        endif",
            "        run = CommandListLoyalToolsDissolveUpdate",
            "    else",
            f"        $PoolLoyalToolsDissolveFrame[{state}] = FRAME_NUMBER",
            "    endif",
        ]
        for variable in _group(conditions):
            previous = f"$PoolLoyalToolsDissolvePrevious[{self.snapshots[state, variable]}]"
            result += [f"    if {previous} != {variable}", f"        {previous} = {variable}", "    endif"]
        return [*result, "endif", ""]

    @staticmethod
    def _duration_lines(conditions, previous_condition):
        by_variable = {}
        for condition in conditions:
            if condition.dissolve:
                by_variable.setdefault(condition.variable, []).append(condition)
        duration_order = sorted(
            ((max(key.duration for key in group), group) for group in by_variable.values()),
            key=lambda entry: entry[0], reverse=True,
        )
        if len(duration_order) == 1:
            return [f"$ltDissolveDuration = {duration_order[0][0]:.6g}"]

        # Prefer a switch that changed the result on its own. If several keys
        # changed together with no single decisive key, use the longest
        # duration among the changed comparisons on this draw.
        result = []
        for duration, group in duration_order:
            variable = group[0].variable
            old = _expression(
                conditions, lambda key: previous_condition(key) if key.variable == variable
                else f"({key.variable} == {key.option})",
            )
            keyword = "elif" if result else "if"
            result += [
                f"{keyword} $ltDissolveWanted != ({old})",
                f"    $ltDissolveDuration = {duration:.6g}",
            ]
        for duration, group in duration_order:
            changed = " || ".join(
                f"(({key.variable} == {key.option}) != {previous_condition(key)})" for key in group
            )
            result += [f"elif {changed}", f"    $ltDissolveDuration = {duration:.6g}"]
        return [*result, "else", f"    $ltDissolveDuration = {DEFAULT_DISSOLVE_DURATION:g}", "endif"]

    def append_sections(self, ini_builder):
        if not self.states:
            return {}
        constants = M_IniSection(M_SectionType.Constants)
        constants.SectionName = "Constants"
        for name in ("State", "Wanted", "Previous", "Controlled", "Cut", "Low", "High", "Count", "First", "Instanced"):
            constants.append(f"global $ltDissolve{name} = 0")
        constants.append(f"global $ltDissolveDuration = {DEFAULT_DISSOLVE_DURATION:g}")
        ini_builder.append_section(constants)

        runtime = M_IniSection(M_SectionType.CommandList)
        for name in ("Seen", "Frame", "Target", "From", "Started", "Duration", "Lead", "Side", "Weight", "Previous"):
            count = len(self.snapshots) if name == "Previous" else len(self.states)
            runtime.append(f"[PoolLoyalToolsDissolve{name}]")
            runtime.append(f"pool_size = {count}")
            runtime.new_line()
        for line in _UPDATE.splitlines():
            runtime.append(line)
        for conditions, state in self.states.items():
            for line in self._state_lines(conditions, state):
                runtime.append(line)
        for line in self.calls:
            runtime.append(line)
        for line in (_ASSETS / "shader_regex.ini").read_text(encoding="ascii").splitlines():
            runtime.append(line)
        ini_builder.append_section(runtime)
        return {
            f"{_ASSET_FOLDER}/{path.name}": path.read_bytes()
            for path in sorted(_ASSETS.glob("*")) if path.suffix in {".hlsl", ".hlsli"}
        }


_UPDATE = r"""
[CommandListLoyalToolsDissolveUpdate]
local $i = $ltDissolveState
local $target = $PoolLoyalToolsDissolveTarget[$i]
local $duration = $PoolLoyalToolsDissolveDuration[$i]
local $elapsed = 1
if $duration > 0
    $elapsed = (time - $PoolLoyalToolsDissolveStarted[$i]) / $duration
endif
local $weight = $target
if !$PoolLoyalToolsDissolveSeen[$i] || FRAME_NUMBER - $PoolLoyalToolsDissolveFrame[$i] > 1 || !$ltDissolveControlled || ($ltDissolveWanted != $target && $ltDissolveWanted == $ltDissolvePrevious)
    $weight = $ltDissolveWanted
    $PoolLoyalToolsDissolveFrom[$i] = $weight
    $PoolLoyalToolsDissolveTarget[$i] = $weight
    $PoolLoyalToolsDissolveStarted[$i] = time
    $PoolLoyalToolsDissolveDuration[$i] = 0
    $PoolLoyalToolsDissolveLead[$i] = 0
else
    if $elapsed < 1
        local $remaining = 1 - $elapsed
        local $progress = $elapsed + $PoolLoyalToolsDissolveLead[$i] * $remaining * $remaining
        $weight = $PoolLoyalToolsDissolveFrom[$i] * (1 - $progress) + $target * $progress
    endif
    if $ltDissolveWanted != $target
        local $lead = 0
        if $weight <= 0 || $weight >= 1
            $PoolLoyalToolsDissolveSide[$i] = $ltDissolveWanted
            $lead = 0.03
        endif
        $PoolLoyalToolsDissolveFrom[$i] = $weight
        $PoolLoyalToolsDissolveTarget[$i] = $ltDissolveWanted
        $PoolLoyalToolsDissolveStarted[$i] = time
        $PoolLoyalToolsDissolveDuration[$i] = $ltDissolveDuration
        $PoolLoyalToolsDissolveLead[$i] = $lead
        $weight = $weight + ($ltDissolveWanted - $weight) * $lead
    endif
endif
$PoolLoyalToolsDissolveWeight[$i] = $weight
$PoolLoyalToolsDissolveFrame[$i] = FRAME_NUMBER
$PoolLoyalToolsDissolveSeen[$i] = 1

[CommandListLoyalToolsDissolveMapCutoff]
if $ltDissolveCut <= 0.03
    $ltDissolveCut = $ltDissolveLow * ($ltDissolveCut / 0.03)
elif $ltDissolveCut >= 0.97
    $ltDissolveCut = $ltDissolveHigh + (1 - $ltDissolveHigh) * (($ltDissolveCut - 0.97) / 0.03)
else
    $ltDissolveCut = $ltDissolveLow + ($ltDissolveHigh - $ltDissolveLow) * (($ltDissolveCut - 0.03) / 0.94)
endif

[CustomShaderLoyalToolsDissolveShadow]
ps = res/efmi_dissolve/clip_shadow.hlsl
if $ltDissolveInstanced
    drawindexedinstanced = $ltDissolveCount, INSTANCE_COUNT, $ltDissolveFirst, 0, FIRST_INSTANCE
else
    drawindexed = $ltDissolveCount, $ltDissolveFirst, 0
endif
"""
