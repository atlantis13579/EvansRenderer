#ifndef EVANS_DX12_VIRTUAL_SHADOW_VOLUME
#define EVANS_DX12_VIRTUAL_SHADOW_VOLUME

#define EV_VIRTUAL_HIERARCHY CascadeEnds
#define EV_VIRTUAL_LAYOUT CascadeBlendBegin
#define EV_VIRTUAL_ATLAS CascadeDepth0
#define EV_VIRTUAL_DIRECTORY CascadeDepth1
#include "VirtualShadowPages.hlsli"
#undef EV_VIRTUAL_HIERARCHY
#undef EV_VIRTUAL_LAYOUT
#undef EV_VIRTUAL_ATLAS
#undef EV_VIRTUAL_DIRECTORY

float VirtualComparison(int2 location, uint level, float reference)
{
    uint size = uint(CascadeEnds.x) >> level;
    float2 coordinate = (float2(clamp(location, 0, int(size) - 1)) + VirtualPixelCenter) / size;
    return reference <= VirtualStoredDepth(coordinate, level).x ? 1 : 0;
}
// The hard/PCF metric suffix stores camera rows for an explicit cell footprint.
// Neighbor reconstruction avoids gradients in a nonuniform medium integration.
uint VirtualVolumeMip(float3 position, float2 coordinate)
{
    float4 world = float4(position, 1);
    float4 camera = float4(dot(MediumShadowEncoding[0], world), dot(MediumShadowEncoding[1], world),
                           dot(MediumShadowEncoding[2], world), dot(MediumShadowEncoding[3], world));
    if (camera.w <= CameraDepthPlane.w)
    {
        return 0;
    }
    float3 center = camera.xyz / camera.w;
    float4 right = mul(InverseCamera, float4(center + float3(CameraDepthPlane.y * 2, 0, 0), 1));
    float4 lower = mul(InverseCamera, float4(center - float3(0, CameraDepthPlane.z * 2, 0), 1));
    float4 a = mul(CascadeCameras[0], float4(right.xyz / right.w, 1));
    float4 b = mul(CascadeCameras[0], float4(lower.xyz / lower.w, 1));
    if (min(a.w, b.w) <= CameraDepthPlane.w)
    {
        return uint(CascadeEnds.z - 1);
    }
    float2 uvA = float2(a.x / a.w + 1, 1 - a.y / a.w) * VirtualPixelCenter;
    float2 uvB = float2(b.x / b.w + 1, 1 - b.y / b.w) * VirtualPixelCenter;
    float size = max(length(uvA - coordinate), length(uvB - coordinate)) * CascadeEnds.x;
    return uint(clamp(floor(log2(max(1, size)) + CameraDepthPlane.x), 0, CascadeEnds.z - 1));
}

float VirtualVisibility(float3 position, float bias)
{
    float4 clip = mul(CascadeCameras[0], float4(position, 1));
    float3 projected = clip.xyz / max(clip.w, CameraDepthPlane.w);
    float2 coordinate = float2(projected.x + 1, 1 - projected.y) * VirtualPixelCenter;
    uint level = VirtualVolumeMip(position, coordinate);
    if (clip.w <= CameraDepthPlane.w || projected.z < 0 || projected.z > 1 || any(coordinate < 0) ||
        any(coordinate > 1))
    {
        return 1;
    }
    float2 depthAndLevel = VirtualStoredDepth(coordinate, level);
    float reference = projected.z - bias;
    if (Filter.x == 0)
    {
        return reference <= depthAndLevel.x ? 1 : 0;
    }
    level = uint(depthAndLevel.y);
    float2 samplePosition = coordinate * (uint(CascadeEnds.x) >> level) - VirtualPixelCenter;
    int2 first = int2(floor(samplePosition));
    float2 weights = frac(samplePosition);
    float sum = 0;
    [loop] for (int row = -int(Filter.x); row <= int(Filter.x); ++row)[loop] for (int column = -int(Filter.x);
                                                                                  column <= int(Filter.x); ++column)
    {
        int2 location = first + int2(column, row);
        float upper = lerp(VirtualComparison(location, level, reference),
                           VirtualComparison(location + int2(1, 0), level, reference), weights.x);
        float lower = lerp(VirtualComparison(location + int2(0, 1), level, reference),
                           VirtualComparison(location + 1, level, reference), weights.x);
        sum += lerp(upper, lower, weights.y);
    }
    return sum / Filter.y;
}

#endif // EVANS_DX12_VIRTUAL_SHADOW_VOLUME
