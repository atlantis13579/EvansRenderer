#ifndef EVANS_DX11_LUMEN_TRANSLUCENT_RECEIVER
#define EVANS_DX11_LUMEN_TRANSLUCENT_RECEIVER

// Lumen froxel irradiance for transparent receivers. Real SH through band two;
// XYZ interpolation is clamped within coefficient bands, never across them.
cbuffer LumenTranslucentReceiver : register(b8)
{
    row_major float4x4 LumenVolumeCamera, LumenVolumeInverse;
    uint4 LumenVolumeGrid;
    float4 LumenVolumeDistribution, LumenVolumeAtlasSize;
};
Texture2D<float4> LumenVolumeImage : register(t19);
SamplerState LumenVolumeSampler : register(s4);
static const float LumenDielectricReflectance = 0.04;
float3 LumenTranslucentIrradiance(float3 worldPosition, float3 normal)
{
    if (LumenVolumeGrid.w == 0)
    {
        return 0;
    }
    float4 clip = mul(LumenVolumeCamera, float4(worldPosition, 1));
    if (clip.w <= LumenVolumeAtlasSize.z)
    {
        return 0;
    }
    float3 ndc = clip.xyz / clip.w;
    if (any(abs(ndc.xy) > 1) || ndc.z < 0 || ndc.z > 1)
    {
        return 0;
    }
    float4 nearH = mul(LumenVolumeInverse, float4(ndc.xy, 0, 1)), farH = mul(LumenVolumeInverse, float4(ndc.xy, 1, 1));
    if (min(abs(nearH.w), abs(farH.w)) <= LumenVolumeAtlasSize.z)
    {
        return 0;
    }
    float3 nearPoint = nearH.xyz / nearH.w;
    float extent = min(length(farH.xyz / farH.w - nearPoint), LumenVolumeDistribution.x);
    float distance = length(worldPosition - nearPoint);
    if (extent <= LumenVolumeAtlasSize.z || distance > extent)
    {
        return 0;
    }
    float2 uv = float2(ndc.x + 1, 1 - ndc.y) * 0.5;
    float3 cell = float3(uv * float2(LumenVolumeGrid.xy),
                         pow(saturate(distance / extent), 1 / LumenVolumeDistribution.y) * LumenVolumeGrid.z) -
                  0.5;
    cell = clamp(cell, 0, float3(LumenVolumeGrid.xyz) - 1);
    float lower = floor(cell.z), upper = min(lower + 1, float(LumenVolumeGrid.z - 1));
    normal *= rsqrt(max(dot(normal, normal), LumenVolumeAtlasSize.w));
    static const float SpherePi = 3.14159265358979323846;
    static const uint CoefficientCount = 9;
    float basis[CoefficientCount] = {sqrt(1 / (4 * SpherePi)),
                                     sqrt(3 / (4 * SpherePi)) * normal.y,
                                     sqrt(3 / (4 * SpherePi)) * normal.z,
                                     sqrt(3 / (4 * SpherePi)) * normal.x,
                                     sqrt(15 / (4 * SpherePi)) * normal.x * normal.y,
                                     sqrt(15 / (4 * SpherePi)) * normal.y * normal.z,
                                     sqrt(5 / (16 * SpherePi)) * (3 * normal.z * normal.z - 1),
                                     sqrt(15 / (4 * SpherePi)) * normal.x * normal.z,
                                     sqrt(15 / (16 * SpherePi)) * (normal.x * normal.x - normal.y * normal.y)};
    float3 irradiance = 0;

    static const uint VolumeVisibilityBit = 2;
    if ((LumenVolumeGrid.w & VolumeVisibilityBit) != 0)
    {
        uint3 base = uint3(floor(cell));
        float3 fraction = frac(cell);
        // Keep the original trilinear mass. Rejected support spheres contribute
        // no light, rather than renormalizing bright probes across an occluder.
        [loop] for (uint corner = 0; corner < 8; ++corner)
        {
            uint3 bit = uint3(corner & 1, (corner >> 1) & 1, corner >> 2), p = min(base + bit, LumenVolumeGrid.xyz - 1);
            float3 weights = float3(bit.x ? fraction.x : 1 - fraction.x, bit.y ? fraction.y : 1 - fraction.y,
                                    bit.z ? fraction.z : 1 - fraction.z);
            float weight = weights.x * weights.y * weights.z;
            if (weight <= 0)
            {
                continue;
            }
            uint row = p.z * LumenVolumeGrid.y + p.y;
            float support = LumenVolumeImage.Load(int3(p.x, row, 0)).a;
            if (support <= 0)
            {
                continue;
            }
            float2 clipXY =
                float2(2 * (float(p.x) + 0.5) / LumenVolumeGrid.x - 1, 1 - 2 * (float(p.y) + 0.5) / LumenVolumeGrid.y);
            float4 a = mul(LumenVolumeInverse, float4(clipXY, 0, 1)), b = mul(LumenVolumeInverse, float4(clipXY, 1, 1));
            if (min(abs(a.w), abs(b.w)) <= LumenVolumeAtlasSize.z)
            {
                continue;
            }
            float3 start = a.xyz / a.w, axis = b.xyz / b.w - start;
            float span = length(axis);
            if (!isfinite(span) || span <= LumenVolumeAtlasSize.z)
            {
                continue;
            }
            float depth = pow((float(p.z) + 0.5) / LumenVolumeGrid.z, LumenVolumeDistribution.y);
            float3 probe = start + axis * (depth * min(span, LumenVolumeDistribution.x) / span);
            float separation = length(worldPosition - probe);
            if (!isfinite(separation) || separation > support)
            {
                continue;
            }
            [unroll] for (uint coefficient = 0; coefficient < CoefficientCount; ++coefficient) irradiance +=
                weight * basis[coefficient] *
                LumenVolumeImage.Load(int3(p.x + coefficient * LumenVolumeGrid.x, row, 0)).rgb;
        }
        return max(irradiance, 0) * (LumenVolumeDistribution.z / (SpherePi * LumenVolumeDistribution.w));
    }
    [unroll] for (uint coefficient = 0; coefficient < CoefficientCount; ++coefficient)
    {
        float x = coefficient * LumenVolumeGrid.x + cell.x + 0.5;
        float2 a = float2(x, lower * LumenVolumeGrid.y + cell.y + 0.5) / LumenVolumeAtlasSize.xy;
        float2 b = float2(x, upper * LumenVolumeGrid.y + cell.y + 0.5) / LumenVolumeAtlasSize.xy;
        irradiance += lerp(LumenVolumeImage.SampleLevel(LumenVolumeSampler, a, 0).rgb,
                           LumenVolumeImage.SampleLevel(LumenVolumeSampler, b, 0).rgb, frac(cell.z)) *
                      basis[coefficient];
    }
    return max(irradiance, 0) * (LumenVolumeDistribution.z / (SpherePi * LumenVolumeDistribution.w));
}

#endif // EVANS_DX11_LUMEN_TRANSLUCENT_RECEIVER
