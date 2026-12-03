#ifndef EVANS_VULKAN_VIRTUAL_SHADOW_RECEIVER
#define EVANS_VULKAN_VIRTUAL_SHADOW_RECEIVER

#define EV_VIRTUAL_HIERARCHY Csm.FarDepths
#define EV_VIRTUAL_LAYOUT Csm.BlendDepths
#define EV_VIRTUAL_ATLAS sampler2D(CsmDepth0, CsmNearest)
#define EV_VIRTUAL_DIRECTORY sampler2D(CsmDepth1, CsmNearest)
#include "VirtualShadowPages.glsl"
#undef EV_VIRTUAL_HIERARCHY
#undef EV_VIRTUAL_LAYOUT
#undef EV_VIRTUAL_ATLAS
#undef EV_VIRTUAL_DIRECTORY

// Compare receiver and caster at the same resolved virtual texel center.
// The actual ancestor mip is essential when detail pages are not resident.
vec2 VirtualReceiverGradient(vec2 uv, float depth)
{
    vec2 x = dFdx(uv), y = dFdy(uv);
    float zx = dFdx(depth), zy = dFdy(depth);
    float determinant = x.x * y.y - x.y * y.x;
    float scale = max(dot(x, x) * dot(y, y), 1.0e-30);
    if (determinant * determinant <= scale * 1.0e-12)
    {
        return vec2(0.0, 0.0);
    }
    return vec2(y.y * zx - x.y * zy, x.x * zy - y.x * zx) / determinant;
}
float VirtualReceiverAt(vec2 sampleUv, uint actualMip, vec2 receiverUv, float receiver, vec2 gradient)
{
    float resolution = float(uint(Csm.FarDepths.x) >> actualMip);
    vec2 pixel = clamp(floor(sampleUv * resolution), vec2(0.0, 0.0), vec2(resolution - 1.0, resolution - 1.0));
    vec2 center = (pixel + vec2(0.5, 0.5)) / resolution;
    // Depth one is also the empty atlas value; extrapolation beyond the far plane must remain lit.
    return min(1.0, receiver + dot(center - receiverUv, gradient));
}
float VirtualCompareAt(ivec2 pixel, uint mip, vec2 receiverUv, float receiver, vec2 gradient)
{
    uint resolution = uint(Csm.FarDepths.x) >> mip;
    vec2 uv = (vec2(clamp(pixel, ivec2(0, 0), ivec2(int(resolution) - 1, int(resolution) - 1))) + vec2(0.5, 0.5)) /
              float(resolution);
    vec2 stored = VirtualDepthAt(uv, mip);
    return VirtualReceiverAt(uv, uint(stored.y), receiverUv, receiver, gradient) <= stored.x ? 1.0 : 0.0;
}
#ifdef EVANS_VIRTUAL_DEFERRED_RECEIVER
// Reconstruct one-sided depth slopes on the same geometric surface.
// Fragment-quad derivatives can cross a G-buffer silhouette or intersection.
// Camera depth is affine within a rasterized triangle; lower second difference
// chooses the side that best preserves that plane without using shading normals.
float DeferredReceiverDepth(ivec2 pixel, uint sampleIndex, uvec2 size)
{
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, ivec2(size))))
    {
        return 1.0;
    }
#if defined(EVANS_MULTISAMPLE)
    return texelFetch(sampler2DMS(SceneDepth, NearestSampler), pixel, int(sampleIndex)).r;
#else
    return texelFetch(sampler2D(SceneDepth, NearestSampler), pixel, 0).r;
#endif
}
float DeferredReceiverSlope(float center, float negative, float negativeTwo, float positive, float positiveTwo)
{
    bool leftValid = negative < 1.0 && negativeTwo < 1.0;
    bool rightValid = positive < 1.0 && positiveTwo < 1.0;
    if (!leftValid && !rightValid)
    {
        return 0.0;
    }
    float leftError = abs(center - 2.0 * negative + negativeTwo);
    float rightError = abs(center - 2.0 * positive + positiveTwo);
    return leftValid && (!rightValid || leftError <= rightError) ? center - negative : positive - center;
}
vec3 DeferredReceiverLightPoint(vec2 coordinate, float depth)
{
    vec4 world =
        Lighting.InverseViewProjection * vec4(vec2(coordinate.x * 2.0 - 1.0, 1.0 - coordinate.y * 2.0), depth, 1.0);
    vec4 light = Csm.LightMatrices[0] * vec4(world.xyz / world.w, 1.0);
    vec3 projected = light.xyz / max(light.w, Csm.EyeDepthPlane.w);
    return vec3(projected.xy * vec2(0.5, -0.5) + 0.5, projected.z);
}
vec3 DeferredVirtualReceiverData(vec2 coordinate, float depth, uint sampleIndex)
{
    if (Csm.Filtering.z == 0.0)
    {
        return vec3(0.0);
    }
#if defined(EVANS_MULTISAMPLE)
    uvec2 size = uvec2(textureSize(sampler2DMS(SceneDepth, NearestSampler)));
#else
    uvec2 size = uvec2(textureSize(sampler2D(SceneDepth, NearestSampler), 0));
#endif
    ivec2 pixel = ivec2(coordinate * vec2(size));
    float dx = DeferredReceiverSlope(depth, DeferredReceiverDepth(pixel + ivec2(-1, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + ivec2(-2, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + ivec2(1, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + ivec2(2, 0), sampleIndex, size));
    float dy = DeferredReceiverSlope(depth, DeferredReceiverDepth(pixel + ivec2(0, -1), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + ivec2(0, -2), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + ivec2(0, 1), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + ivec2(0, 2), sampleIndex, size));
    vec3 center = DeferredReceiverLightPoint(coordinate, depth);
    vec3 x = DeferredReceiverLightPoint(coordinate + vec2(1.0 / float(size.x), 0), depth + dx) - center;
    vec3 y = DeferredReceiverLightPoint(coordinate + vec2(0, 1.0 / float(size.y)), depth + dy) - center;
    float determinant = x.x * y.y - x.y * y.x;
    float scale = max(dot(x.xy, x.xy) * dot(y.xy, y.xy), 1.0e-30);
    vec2 gradient = determinant * determinant > scale * 1.0e-12
                        ? vec2(y.y * x.z - x.y * y.z, x.x * y.z - y.x * x.z) / determinant
                        : vec2(0, 0);
    float footprint = max(length(x.xy * Csm.EyeDepthPlane.y), length(y.xy * Csm.EyeDepthPlane.z)) * Csm.FarDepths.x;
    float mip = clamp(floor(log2(max(1.0, footprint)) + Csm.EyeDepthPlane.x), 0.0, Csm.FarDepths.z - 1.0);
    return vec3(gradient, mip);
}
#endif
float VirtualVisibility(vec3 position, float bias
#ifdef EVANS_VIRTUAL_RECEIVER_DATA
                        ,
                        vec3 receiverData
#endif
)
{
    vec4 light = Csm.LightMatrices[0] * vec4(position, 1.0);
    vec3 projected = light.xyz / max(light.w, Csm.EyeDepthPlane.w);
    vec2 uv = vec2(projected.x, -projected.y) * 0.5 + vec2(0.5, 0.5);
#ifdef EVANS_VIRTUAL_RECEIVER_DATA
    vec2 gradient = receiverData.xy;
    uint mip = uint(receiverData.z);
#else
    vec2 gradient = VirtualReceiverGradient(uv, projected.z);
    float footprint =
        max(length(dFdx(uv) * Csm.EyeDepthPlane.y), length(dFdy(uv) * Csm.EyeDepthPlane.z)) * Csm.FarDepths.x;
    uint mip = uint(clamp(floor(log2(max(1.0, footprint)) + Csm.EyeDepthPlane.x), 0.0, Csm.FarDepths.z - 1.0));
#endif
    if (light.w <= Csm.EyeDepthPlane.w || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) ||
        projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    vec2 stored = VirtualDepthAt(uv, mip);
    float receiver = projected.z - bias;
    if (Csm.Filtering.x == 0.0)
    {
        return VirtualReceiverAt(uv, uint(stored.y), uv, receiver, gradient) <= stored.x ? 1.0 : 0.0;
    }
    mip = uint(stored.y);
    vec2 texel = uv * float(uint(Csm.FarDepths.x) >> mip) - vec2(0.5, 0.5);
    ivec2 first = ivec2(floor(texel));
    vec2 weight = fract(texel);
    float visible = 0.0;
    for (int y = -int(Csm.Filtering.x); y <= int(Csm.Filtering.x); ++y)
    {
        for (int x = -int(Csm.Filtering.x); x <= int(Csm.Filtering.x); ++x)
        {
            ivec2 p = first + ivec2(x, y);
            float a = VirtualCompareAt(p, mip, uv, receiver, gradient);
            float b = VirtualCompareAt(p + ivec2(1, 0), mip, uv, receiver, gradient);
            float c = VirtualCompareAt(p + ivec2(0, 1), mip, uv, receiver, gradient);
            float d = VirtualCompareAt(p + ivec2(1, 1), mip, uv, receiver, gradient);
            visible += mix(mix(a, b, weight.x), mix(c, d, weight.x), weight.y);
        }
    }
    return visible / Csm.Filtering.y;
}

#endif // EVANS_VULKAN_VIRTUAL_SHADOW_RECEIVER
