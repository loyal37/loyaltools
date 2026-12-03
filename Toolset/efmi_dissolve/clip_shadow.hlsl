// Local plain-shadow clip: no EFMITTL or other mod include is needed.
#include "surface_field.hlsli"

Texture1D<float4> IniParams : register(t120);

// Keep the native f11c7e1dbf876a69 output layout and register packing. Only
// TEXCOORD1 is replaced by model-space XYZ while the marker is exactly 45822.
struct SurfaceShadowPlain
{
    float2 uv : TEXCOORD0;
    float3 surface : TEXCOORD1;
    float3 t2 : TEXCOORD2;
    float3 t3 : TEXCOORD3;
    float3 t4 : TEXCOORD4;
    nointerpolation uint instance : TEXCOORD5;
    float4 position : SV_Position;
};

void main(SurfaceShadowPlain i)
{
    float4 scope = IniParams[257];
    if (scope.x == 45822.0)
    {
        float4 cut = IniParams[256];
        if (cut.z > 0.0 || cut.w < 1.0)
        {
            float score = DissolveSurfaceField(i.surface * scope.y).x;
            if (cut.z > 0.0)
                clip(score - (1.04 * cut.z - 0.02));
            if (cut.w < 1.0)
                clip((1.04 * cut.w - 0.02) - score);
        }
    }
}
