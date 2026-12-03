#ifndef EVANS_METAL_LUMEN_TRANSLUCENT_RECEIVER
#define EVANS_METAL_LUMEN_TRANSLUCENT_RECEIVER

// Independent Metal receiver for the Lumen froxel SH atlas. Fixed angular
// samples make the low-frequency volume stable without borrowing opaque history.
struct LumenVolumeParameters
{
    float4 Camera[4], Inverse[4];
    uint4 Grid;
    float4 Distribution, Atlas;
};
float4 lumenVolumeProject(constant float4* rows, float4 value)
{
    return float4(dot(rows[0], value), dot(rows[1], value), dot(rows[2], value), dot(rows[3], value));
}
constant float LumenDielectricReflectance = 0.04;
float3 LumenTranslucentIrradiance(float3 point, float3 direction, constant LumenVolumeParameters& volume,
                                  texture2d<float> image)
{
    if (volume.Grid.w == 0)
    {
        return 0;
    }
    float4 projected = lumenVolumeProject(volume.Camera, float4(point, 1));
    if (projected.w <= volume.Atlas.z)
    {
        return 0;
    }
    float3 ndc = projected.xyz / projected.w;
    if (any(abs(ndc.xy) > 1) || ndc.z < 0 || ndc.z > 1)
    {
        return 0;
    }
    float4 nearH = lumenVolumeProject(volume.Inverse, float4(ndc.xy, 0, 1)),
           farH = lumenVolumeProject(volume.Inverse, float4(ndc.xy, 1, 1));
    if (min(abs(nearH.w), abs(farH.w)) <= volume.Atlas.z)
    {
        return 0;
    }
    float3 origin = nearH.xyz / nearH.w;
    float extent = min(length(farH.xyz / farH.w - origin), volume.Distribution.x), travel = length(point - origin);
    if (extent <= volume.Atlas.z || travel > extent)
    {
        return 0;
    }
    float2 uv = float2(ndc.x + 1, 1 - ndc.y) * 0.5;
    float3 cell =
        float3(uv * float2(volume.Grid.xy), pow(saturate(travel / extent), 1 / volume.Distribution.y) * volume.Grid.z) -
        0.5;
    cell = clamp(cell, float3(0), float3(volume.Grid.xyz) - 1);
    float lower = floor(cell.z), upper = min(lower + 1, float(volume.Grid.z - 1));
    float3 n = direction * rsqrt(max(dot(direction, direction), volume.Atlas.w));
    constexpr float SHPi = 3.14159265358979323846;
    constexpr uint SHCount = 9;
    float basis[SHCount] = {sqrt(1 / (4 * SHPi)),
                            sqrt(3 / (4 * SHPi)) * n.y,
                            sqrt(3 / (4 * SHPi)) * n.z,
                            sqrt(3 / (4 * SHPi)) * n.x,
                            sqrt(15 / (4 * SHPi)) * n.x * n.y,
                            sqrt(15 / (4 * SHPi)) * n.y * n.z,
                            sqrt(5 / (16 * SHPi)) * (3 * n.z * n.z - 1),
                            sqrt(15 / (4 * SHPi)) * n.x * n.z,
                            sqrt(15 / (16 * SHPi)) * (n.x * n.x - n.y * n.y)};
    constexpr sampler volumeFilter(coord::normalized, address::clamp_to_edge, filter::linear);
    float3 sum = 0;

    constexpr uint VolumeVisibilityBit = 2;
    if ((volume.Grid.w & VolumeVisibilityBit) != 0)
    {
        uint3 base = uint3(floor(cell));
        float3 fraction = fract(cell);
        // A corner may contribute only inside its surface-free support sphere.
        // Preserve the original weights so rejected corners cannot add energy.
        for (uint corner = 0; corner < 8; ++corner)
        {
            uint3 bit = uint3(corner & 1, (corner >> 1) & 1, corner >> 2), p = min(base + bit, volume.Grid.xyz - 1);
            float weight = (bit.x ? fraction.x : 1 - fraction.x) * (bit.y ? fraction.y : 1 - fraction.y) *
                           (bit.z ? fraction.z : 1 - fraction.z);
            if (weight <= 0)
            {
                continue;
            }
            uint row = p.z * volume.Grid.y + p.y;
            float support = image.read(uint2(p.x, row)).w;
            if (support <= 0)
            {
                continue;
            }
            float2 clipXY =
                float2(2 * (float(p.x) + 0.5f) / volume.Grid.x - 1, 1 - 2 * (float(p.y) + 0.5f) / volume.Grid.y);
            float4 a = lumenVolumeProject(volume.Inverse, float4(clipXY, 0, 1)),
                   b = lumenVolumeProject(volume.Inverse, float4(clipXY, 1, 1));
            if (min(abs(a.w), abs(b.w)) <= volume.Atlas.z)
            {
                continue;
            }
            float3 begin = a.xyz / a.w, axis = b.xyz / b.w - begin;
            float span = length(axis);
            if (!isfinite(span) || span <= volume.Atlas.z)
            {
                continue;
            }
            float depth = pow((float(p.z) + 0.5f) / volume.Grid.z, volume.Distribution.y);
            float3 probe = begin + axis * (depth * min(span, volume.Distribution.x) / span);
            float separation = length(point - probe);
            if (!isfinite(separation) || separation > support)
            {
                continue;
            }
            for (uint coefficient = 0; coefficient < SHCount; ++coefficient)
            {
                sum += weight * basis[coefficient] * image.read(uint2(p.x + coefficient * volume.Grid.x, row)).xyz;
            }
        }
        return max(sum, 0.0f) * volume.Distribution.z / (SHPi * volume.Distribution.w);
    }
    for (uint coefficient = 0; coefficient < SHCount; ++coefficient)
    {
        float x = coefficient * volume.Grid.x + cell.x + 0.5;
        float2 a = float2(x, lower * volume.Grid.y + cell.y + 0.5) / volume.Atlas.xy;
        float2 b = float2(x, upper * volume.Grid.y + cell.y + 0.5) / volume.Atlas.xy;
        sum += basis[coefficient] * mix(image.sample(volumeFilter, a, level(0)).xyz,
                                        image.sample(volumeFilter, b, level(0)).xyz, cell.z - lower);
    }
    return max(sum, 0.0f) * volume.Distribution.z / (SHPi * volume.Distribution.w);
}

#endif // EVANS_METAL_LUMEN_TRANSLUCENT_RECEIVER
