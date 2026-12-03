#ifndef EVANS_METAL_CASCADED_SHADOW_RECEIVER
#define EVANS_METAL_CASCADED_SHADOW_RECEIVER

float CsmCompare(depth2d<float, access::read> map, int2 pixel, int2 maximumPixel, float receiver)
{
    return receiver > map.read(uint2(clamp(pixel, int2(0), maximumPixel))) ? 1.0 : 0.0;
}
float CsmFilter(depth2d<float, access::read> map, constant float4* rows, float3 position, float bias, float4 filtering)
{
    float4 world(position, 1.0);
    float4 light(dot(rows[0], world), dot(rows[1], world), dot(rows[2], world), dot(rows[3], world));
    if (abs(light.w) < CsmProjectionEpsilon)
    {
        return 1.0;
    }
    float3 ndc = light.xyz / light.w;
    float2 uv(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (!all(uv >= 0.0) || !all(uv <= 1.0) || ndc.z < 0.0 || ndc.z > 1.0)
    {
        return 1.0;
    }
    uint2 extent(map.get_width(), map.get_height());
    if (filtering.x == 0.0)
    {
        return 1.0 -
               CsmShadowStrength * CsmCompare(map, int2(floor(uv * float2(extent))), int2(extent) - 1, ndc.z - bias);
    }
    float2 texel = uv * float2(extent) - 0.5;
    int2 base = int2(floor(texel));
    int2 maximumPixel = int2(extent) - 1;
    float2 fraction = fract(texel);
    float receiver = ndc.z - bias;
    float blocked = 0.0;
    // Read and compare D32 texels before bilinear interpolation; a filtered
    // depth value would create false occluders across discontinuities.
    for (int row = -int(filtering.x); row <= int(filtering.x); ++row)
    {
        for (int column = -int(filtering.x); column <= int(filtering.x); ++column)
        {
            int2 pixel = base + int2(column, row);
            float upperLeft = CsmCompare(map, pixel, maximumPixel, receiver);
            float upperRight = CsmCompare(map, pixel + int2(1, 0), maximumPixel, receiver);
            float lowerLeft = CsmCompare(map, pixel + int2(0, 1), maximumPixel, receiver);
            float lowerRight = CsmCompare(map, pixel + int2(1, 1), maximumPixel, receiver);
            blocked += mix(mix(upperLeft, upperRight, fraction.x), mix(lowerLeft, lowerRight, fraction.x), fraction.y);
        }
    }
    return 1.0 - CsmShadowStrength * blocked * (1.0 / filtering.y);
}
float CsmSample(uint index, float3 position, float bias, constant CascadeConstants& cascades,
                depth2d<float, access::read> map0, depth2d<float, access::read> map1, depth2d<float, access::read> map2,
                depth2d<float, access::read> map3)
{
    // Ordinary resource arguments keep this independent of argument-buffer tiers.
    if (index == 0)
    {
        return CsmFilter(map0, cascades.LightRows[0], position, bias, cascades.Filtering);
    }
    if (index == 1)
    {
        return CsmFilter(map1, cascades.LightRows[1], position, bias, cascades.Filtering);
    }
    if (index == 2)
    {
        return CsmFilter(map2, cascades.LightRows[2], position, bias, cascades.Filtering);
    }
    return CsmFilter(map3, cascades.LightRows[3], position, bias, cascades.Filtering);
}
// The cascade argument block also describes the exclusive virtual hierarchy.
// FarDepths = logical extent; BlendDepths = atlas extent and directory scale.
// Both images are point-read D32 resources, including the normalized directory.
#include "VirtualShadowReceiver.metal"

float CsmVisibility(float3 position, float3 normal, float3 directionToLight, constant CascadeConstants& cascades,
                    depth2d<float, access::read> map0, depth2d<float, access::read> map1,
                    depth2d<float, access::read> map2, depth2d<float, access::read> map3)
{
    if (cascades.Filtering.z != 0)
    {
        float cosine = saturate(
            dot(normal, directionToLight * rsqrt(max(dot(directionToLight, directionToLight), CsmDirectionEpsilon))));
        float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, CsmMinimumCosine);
        float bias = min(CsmMaximumBias, CsmConstantBias + CsmSlopeBias * slope);
        return 1.0 - CsmShadowStrength * (1.0 - VirtualVisibility(position, bias, cascades, map0, map1));
    }
    float depth = dot(cascades.EyeDepthPlane, float4(position, 1.0));
    uint count = uint(cascades.Parameters.z);
    if (count == 0 || depth < cascades.Parameters.x || depth > cascades.Parameters.y)
    {
        return 1.0;
    }
    uint selected = 0;
    for (uint index = 0; index + 1 < CsmCascadeLimit; ++index)
    {
        if (index + 1 < count && depth > cascades.FarDepths[index])
        {
            selected = index + 1;
        }
    }
    float lengthSquared = dot(directionToLight, directionToLight);
    float3 direction = lengthSquared > CsmDirectionEpsilon ? directionToLight * rsqrt(lengthSquared) : normal;
    float cosine = saturate(dot(normal, direction));
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, CsmMinimumCosine);
    float bias = min(CsmConstantBias + CsmSlopeBias * slope, CsmMaximumBias);
    float visibility = CsmSample(selected, position, bias, cascades, map0, map1, map2, map3);
    float overlap = cascades.FarDepths[selected] - cascades.BlendDepths[selected];
    if (overlap > CsmOverlapEpsilon && depth > cascades.BlendDepths[selected])
    {
        float nextVisibility =
            selected + 1 < count ? CsmSample(selected + 1, position, bias, cascades, map0, map1, map2, map3) : 1.0;
        visibility = mix(visibility, nextVisibility, saturate((depth - cascades.BlendDepths[selected]) / overlap));
    }
    return visibility;
}

#endif // EVANS_METAL_CASCADED_SHADOW_RECEIVER
