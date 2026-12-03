#ifndef EVANS_DX12_VIRTUAL_SHADOW_RECEIVER
#define EVANS_DX12_VIRTUAL_SHADOW_RECEIVER

#ifdef EVANS_VIRTUAL_PACKED_CASCADES
#define SplitEndDistances CascadeEnds
#define SplitFadeDistances CascadeOverlaps
#define SplitDepth0 CascadeDepth0
#define SplitDepth1 CascadeDepth1
#define SplitToLight CascadeProjection
#define CameraDistancePlane EyeDepthPlane
#define ShadowFiltering UnusedFixedFilter
#endif

#define EV_VIRTUAL_HIERARCHY SplitEndDistances
#define EV_VIRTUAL_LAYOUT SplitFadeDistances
#define EV_VIRTUAL_ATLAS SplitDepth0
#define EV_VIRTUAL_DIRECTORY SplitDepth1
#include "VirtualShadowPages.hlsli"
#undef EV_VIRTUAL_HIERARCHY
#undef EV_VIRTUAL_LAYOUT
#undef EV_VIRTUAL_ATLAS
#undef EV_VIRTUAL_DIRECTORY

// Compare receiver and caster at the same resolved virtual texel center.
// The actual ancestor mip is essential when detail pages are not resident.
float2 VirtualReceiverGradient(float2 uv, float depth)
{
    float2 x = ddx(uv), y = ddy(uv);
    float zx = ddx(depth), zy = ddy(depth);
    float determinant = x.x * y.y - x.y * y.x;
    float scale = max(dot(x, x) * dot(y, y), 1.0e-30);
    if (determinant * determinant <= scale * 1.0e-12)
    {
        return float2(0.0, 0.0);
    }
    return float2(y.y * zx - x.y * zy, x.x * zy - y.x * zx) / determinant;
}
float VirtualReceiverAt(float2 sampleUv, uint actualMip, float2 receiverUv, float receiver, float2 gradient)
{
    float resolution = float(uint(SplitEndDistances.x) >> actualMip);
    float2 pixel = clamp(floor(sampleUv * resolution), float2(0.0, 0.0), float2(resolution - 1.0, resolution - 1.0));
    float2 center = (pixel + float2(0.5, 0.5)) / resolution;
    // Depth one is also the empty atlas value; extrapolation beyond the far plane must remain lit.
    return min(1.0, receiver + dot(center - receiverUv, gradient));
}
float VirtualComparison(int2 pixel, uint mip, float2 receiverUv, float receiver, float2 gradient)
{
    uint resolution = uint(SplitEndDistances.x) >> mip;
    float2 uv = (float2(clamp(pixel, int2(0, 0), int2(int(resolution) - 1, int(resolution) - 1))) + float2(0.5, 0.5)) /
                float(resolution);
    float2 stored = VirtualStoredDepth(uv, mip);
    return VirtualReceiverAt(uv, uint(stored.y), receiverUv, receiver, gradient) <= stored.x ? 1.0 : 0.0;
}
#ifdef EVANS_VIRTUAL_DEFERRED_RECEIVER
// Reconstruct one-sided depth slopes on the same geometric surface.
// Fragment-quad derivatives can cross a G-buffer silhouette or intersection.
// Camera depth is affine within a rasterized triangle; lower second difference
// chooses the side that best preserves that plane without using shading normals.
float DeferredReceiverDepth(int2 pixel, uint sampleIndex, uint2 size)
{
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return 1.0;
    }
#if defined(EVANS_MULTISAMPLE)
    return OpaqueDepth.Load(pixel, sampleIndex);
#else
    return OpaqueDepth.Load(int3(pixel, 0));
#endif
}
float DeferredReceiverSlope(float center, float negative, float negativeTwo, float positive, float positiveTwo)
{
    bool leftValid = negative < EmptyDepth && negativeTwo < EmptyDepth;
    bool rightValid = positive < EmptyDepth && positiveTwo < EmptyDepth;
    if (!leftValid && !rightValid)
    {
        return 0.0;
    }
    float leftError = abs(center - 2.0 * negative + negativeTwo);
    float rightError = abs(center - 2.0 * positive + positiveTwo);
    return leftValid && (!rightValid || leftError <= rightError) ? center - negative : positive - center;
}
float3 DeferredReceiverLightPoint(float2 coordinate, float depth)
{
    float4 world = mul(ClipToWorld, float4(coordinate.x * 2.0 - 1.0, 1.0 - coordinate.y * 2.0, depth, 1.0));
    float4 light = mul(SplitToLight[0], float4(world.xyz / world.w, 1.0));
    float3 projected = light.xyz / max(light.w, CameraDistancePlane.w);
    return float3(projected.xy * float2(0.5, -0.5) + 0.5, projected.z);
}
float3 DeferredVirtualReceiverData(float2 coordinate, float depth, uint sampleIndex)
{
    if (ShadowFiltering.z == 0)
    {
        return 0.0;
    }
    uint width, height;
#if defined(EVANS_MULTISAMPLE)
    uint sampleCount;
    OpaqueDepth.GetDimensions(width, height, sampleCount);
#else
    OpaqueDepth.GetDimensions(width, height);
#endif
    uint2 size = uint2(width, height);
    int2 pixel = int2(coordinate * float2(size));
    float dx = DeferredReceiverSlope(depth, DeferredReceiverDepth(pixel + int2(-1, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(-2, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(1, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(2, 0), sampleIndex, size));
    float dy = DeferredReceiverSlope(depth, DeferredReceiverDepth(pixel + int2(0, -1), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(0, -2), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(0, 1), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(0, 2), sampleIndex, size));
    float3 center = DeferredReceiverLightPoint(coordinate, depth);
    float3 x = DeferredReceiverLightPoint(coordinate + float2(1.0 / width, 0), depth + dx) - center;
    float3 y = DeferredReceiverLightPoint(coordinate + float2(0, 1.0 / height), depth + dy) - center;
    float determinant = x.x * y.y - x.y * y.x;
    float scale = max(dot(x.xy, x.xy) * dot(y.xy, y.xy), 1.0e-30);
    float2 gradient = determinant * determinant > scale * 1.0e-12
                          ? float2(y.y * x.z - x.y * y.z, x.x * y.z - y.x * x.z) / determinant
                          : float2(0, 0);
    float footprint =
        max(length(x.xy * CameraDistancePlane.y), length(y.xy * CameraDistancePlane.z)) * SplitEndDistances.x;
    float mip = clamp(floor(log2(max(1.0, footprint)) + CameraDistancePlane.x), 0.0, SplitEndDistances.z - 1.0);
    return float3(gradient, mip);
}
#endif
float VirtualVisibility(float3 position, float bias
#ifdef EVANS_VIRTUAL_RECEIVER_DATA
                        ,
                        float3 receiverData
#endif
)
{
    float4 light = mul(SplitToLight[0], float4(position, 1.0));
    float3 projected = light.xyz / max(light.w, CameraDistancePlane.w);
    float2 uv = float2(projected.x, -projected.y) * 0.5 + float2(0.5, 0.5);
#ifdef EVANS_VIRTUAL_RECEIVER_DATA
    float2 gradient = receiverData.xy;
    uint mip = uint(receiverData.z);
#else
    float2 gradient = VirtualReceiverGradient(uv, projected.z);
    float footprint =
        max(length(ddx(uv) * CameraDistancePlane.y), length(ddy(uv) * CameraDistancePlane.z)) * SplitEndDistances.x;
    uint mip = uint(clamp(floor(log2(max(1.0, footprint)) + CameraDistancePlane.x), 0.0, SplitEndDistances.z - 1.0));
#endif
    if (light.w <= CameraDistancePlane.w || any(uv < 0.0) || any(uv > 1.0) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    float2 stored = VirtualStoredDepth(uv, mip);
    float receiver = projected.z - bias;
    if (ShadowFiltering.x == 0.0)
    {
        return VirtualReceiverAt(uv, uint(stored.y), uv, receiver, gradient) <= stored.x ? 1.0 : 0.0;
    }
    mip = uint(stored.y);
    float2 texel = uv * float(uint(SplitEndDistances.x) >> mip) - float2(0.5, 0.5);
    int2 first = int2(floor(texel));
    float2 weight = frac(texel);
    float visible = 0.0;
    for (int y = -int(ShadowFiltering.x); y <= int(ShadowFiltering.x); ++y)
    {
        for (int x = -int(ShadowFiltering.x); x <= int(ShadowFiltering.x); ++x)
        {
            int2 p = first + int2(x, y);
            float a = VirtualComparison(p, mip, uv, receiver, gradient);
            float b = VirtualComparison(p + int2(1, 0), mip, uv, receiver, gradient);
            float c = VirtualComparison(p + int2(0, 1), mip, uv, receiver, gradient);
            float d = VirtualComparison(p + int2(1, 1), mip, uv, receiver, gradient);
            visible += lerp(lerp(a, b, weight.x), lerp(c, d, weight.x), weight.y);
        }
    }
    return visible / ShadowFiltering.y;
}

#ifdef EVANS_VIRTUAL_PACKED_CASCADES
#undef SplitEndDistances
#undef SplitFadeDistances
#undef SplitDepth0
#undef SplitDepth1
#undef SplitToLight
#undef CameraDistancePlane
#undef ShadowFiltering
#endif

#endif // EVANS_DX12_VIRTUAL_SHADOW_RECEIVER
