#ifndef EVANS_DX12_LUMEN_TRANSLUCENT_RECEIVER
#define EVANS_DX12_LUMEN_TRANSLUCENT_RECEIVER

// Native D3D12 translucent Lumen receiver. The atlas contains signed, cosine-
// convolved SH; division by pi below applies the diffuse BRDF exactly once.
cbuffer LumenTranslucencyParameters : register(b9)
{
    row_major float4x4 TranslucentCamera, TranslucentInverse;
    uint4 TranslucentCells;
    float4 TranslucentDepthScale, TranslucentImageSize;
};
Texture2D<float4> TranslucentSH : register(t19);
SamplerState TranslucentFilter : register(s2);
static const float LumenDielectricReflectance = 0.04;
float3 LumenTranslucentIrradiance(float3 position, float3 n)
{
    if (TranslucentCells.w == 0)
    {
        return 0;
    }
    float4 homogeneous = mul(TranslucentCamera, float4(position, 1));
    if (homogeneous.w <= TranslucentImageSize.z)
    {
        return 0;
    }
    float3 screen = homogeneous.xyz / homogeneous.w;
    if (screen.z < 0 || screen.z > 1 || any(abs(screen.xy) > 1))
    {
        return 0;
    }
    float4 originH = mul(TranslucentInverse, float4(screen.xy, 0, 1)),
           endH = mul(TranslucentInverse, float4(screen.xy, 1, 1));
    if (min(abs(originH.w), abs(endH.w)) <= TranslucentImageSize.z)
    {
        return 0;
    }
    float3 origin = originH.xyz / originH.w;
    float span = min(length(endH.xyz / endH.w - origin), TranslucentDepthScale.x), travel = length(position - origin);
    if (span <= TranslucentImageSize.z || travel > span)
    {
        return 0;
    }
    float2 screenUV = float2(screen.x * 0.5 + 0.5, 0.5 - screen.y * 0.5);
    float3 location = float3(screenUV * TranslucentCells.xy,
                             pow(saturate(travel / span), rcp(TranslucentDepthScale.y)) * TranslucentCells.z) -
                      0.5;
    location = clamp(location, 0, float3(TranslucentCells.xyz) - 1);
    float z0 = floor(location.z), z1 = min(z0 + 1, float(TranslucentCells.z - 1));
    n *= rsqrt(max(dot(n, n), TranslucentImageSize.w));
    static const float SHPi = 3.14159265358979323846;
    static const uint SHCount = 9;
    float sh[SHCount] = {sqrt(1 / (4 * SHPi)),
                         sqrt(3 / (4 * SHPi)) * n.y,
                         sqrt(3 / (4 * SHPi)) * n.z,
                         sqrt(3 / (4 * SHPi)) * n.x,
                         sqrt(15 / (4 * SHPi)) * n.x * n.y,
                         sqrt(15 / (4 * SHPi)) * n.y * n.z,
                         sqrt(5 / (16 * SHPi)) * (3 * n.z * n.z - 1),
                         sqrt(15 / (4 * SHPi)) * n.x * n.z,
                         sqrt(15 / (16 * SHPi)) * (n.x * n.x - n.y * n.y)};
    float3 result = 0;

    static const uint VolumeVisibilityBit = 2;
    if ((TranslucentCells.w & VolumeVisibilityBit) != 0)
    {
        uint3 base = uint3(floor(location));
        float3 fraction = frac(location);
        // Unsupported corners keep zero weight in the original kernel; a
        // surviving bright corner must not acquire the missing corner's mass.
        [loop] for (uint corner = 0; corner < 8; ++corner)
        {
            uint3 bit = uint3(corner & 1, (corner >> 1) & 1, corner >> 2),
                  p = min(base + bit, TranslucentCells.xyz - 1);
            float weight = (bit.x ? fraction.x : 1 - fraction.x) * (bit.y ? fraction.y : 1 - fraction.y) *
                           (bit.z ? fraction.z : 1 - fraction.z);
            if (weight <= 0)
            {
                continue;
            }
            uint row = p.z * TranslucentCells.y + p.y;
            float radius = TranslucentSH.Load(int3(p.x, row, 0)).w;
            if (radius <= 0)
            {
                continue;
            }
            float2 clipXY = float2(2 * (float(p.x) + 0.5) / TranslucentCells.x - 1,
                                   1 - 2 * (float(p.y) + 0.5) / TranslucentCells.y);
            float4 a = mul(TranslucentInverse, float4(clipXY, 0, 1)), b = mul(TranslucentInverse, float4(clipXY, 1, 1));
            if (min(abs(a.w), abs(b.w)) <= TranslucentImageSize.z)
            {
                continue;
            }
            float3 start = a.xyz / a.w, axis = b.xyz / b.w - start;
            float spanToFar = length(axis);
            if (!isfinite(spanToFar) || spanToFar <= TranslucentImageSize.z)
            {
                continue;
            }
            float depth = pow((float(p.z) + 0.5) / TranslucentCells.z, TranslucentDepthScale.y);
            float3 probe = start + axis * (depth * min(spanToFar, TranslucentDepthScale.x) / spanToFar);
            float separation = length(position - probe);
            if (!isfinite(separation) || separation > radius)
            {
                continue;
            }
            [unroll] for (uint band = 0; band < SHCount; ++band) result +=
                weight * sh[band] * TranslucentSH.Load(int3(p.x + band * TranslucentCells.x, row, 0)).xyz;
        }
        return max(result, 0) * TranslucentDepthScale.z / (SHPi * TranslucentDepthScale.w);
    }
    [unroll] for (uint band = 0; band < SHCount; ++band)
    {
        float column = band * TranslucentCells.x + location.x + 0.5;
        float2 low = float2(column, z0 * TranslucentCells.y + location.y + 0.5) / TranslucentImageSize.xy;
        float2 high = float2(column, z1 * TranslucentCells.y + location.y + 0.5) / TranslucentImageSize.xy;
        result += sh[band] * lerp(TranslucentSH.SampleLevel(TranslucentFilter, low, 0).xyz,
                                  TranslucentSH.SampleLevel(TranslucentFilter, high, 0).xyz, location.z - z0);
    }
    return max(result, 0) * TranslucentDepthScale.z / (SHPi * TranslucentDepthScale.w);
}

#endif // EVANS_DX12_LUMEN_TRANSLUCENT_RECEIVER
