#ifndef DISSOLVE_SURFACE_FIELD_HLSLI
#define DISSOLVE_SURFACE_FIELD_HLSLI

// Shared model-space noise for colour, depth and shadow. The fourth channel is
// the solid surface's cutoff before adding the fine relief left at the edge.
uint DissolveCellSeed(int3 cell)
{
    uint3 u = uint3(cell);
    return u.x * 1597334677u + u.y * 381201581u + u.z * 2798796415u;
}

float4 DissolveHash4(uint4 value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return float4(value >> 8) * (1.0 / 16777216.0);
}

float DissolveValueNoise3D(float3 p)
{
    int3 cell = int3(floor(p));
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    uint seed = DissolveCellSeed(cell);
    uint4 seeds = seed + uint4(0u, 1597334677u, 381201581u, 1978536258u);
    float4 lower = DissolveHash4(seeds);
    float4 upper = DissolveHash4(seeds + 2798796415u);
    float4 rows = lerp(float4(lower.xz, upper.xz),
                       float4(lower.yw, upper.yw), f.x);
    float2 planes = lerp(rows.xz, rows.yw, f.y);
    return lerp(planes.x, planes.y, f.z);
}

float4 DissolveSurfaceField(float3 position)
{
    float3 warp = sin(position.yzx * float3(11.2, 8.6, 13.1)
                    + position.zxy * float3(4.0, 5.9, 3.1));
    float solid = 0.085 + 0.83 * DissolveValueNoise3D(position * 6.2 + 0.52 * warp);
    float grain = DissolveValueNoise3D(position * 22.5 + warp * 1.7 + 13.27);
    float score = saturate(solid + 0.13 * (grain - 0.5));
    return float4(score, grain, frac(grain * 0.79 + solid * 0.93), solid);
}

#endif
