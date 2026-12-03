#ifndef EVANS_VULKAN_VIRTUAL_SHADOW_VOLUME
#define EVANS_VULKAN_VIRTUAL_SHADOW_VOLUME

#define EV_VIRTUAL_HIERARCHY Parameters.CascadeFarPlanes
#define EV_VIRTUAL_LAYOUT Parameters.CascadeBlendPlanes
#define EV_VIRTUAL_ATLAS FirstCascadeDepth
#define EV_VIRTUAL_DIRECTORY SecondCascadeDepth
#include "VirtualShadowPages.glsl"
#undef EV_VIRTUAL_HIERARCHY
#undef EV_VIRTUAL_LAYOUT
#undef EV_VIRTUAL_ATLAS
#undef EV_VIRTUAL_DIRECTORY

float VirtualCompareAt(ivec2 pixel, uint level, float reference)
{
    uint size = uint(Parameters.CascadeFarPlanes.x) >> level;
    vec2 coordinate = (vec2(clamp(pixel, ivec2(0), ivec2(int(size) - 1))) + VirtualTexelOrigin) / float(size);
    return reference <= VirtualDepthAt(coordinate, level).x ? 1.0 : 0.0;
}
// The explicit camera-depth-plane footprint remains valid in ray marching.
uint VirtualVolumeMip(vec3 worldPosition, vec2 coordinate)
{
    vec4 world = vec4(worldPosition, 1.0);
    vec4 camera = vec4(dot(Parameters.ShadowEncoding[0], world), dot(Parameters.ShadowEncoding[1], world),
                       dot(Parameters.ShadowEncoding[2], world), dot(Parameters.ShadowEncoding[3], world));
    if (camera.w <= Parameters.EyeDepthPlane.w)
    {
        return 0u;
    }
    vec3 depthPlane = camera.xyz / camera.w;
    vec4 neighborX =
        Parameters.InverseCamera * vec4(depthPlane + vec3(Parameters.EyeDepthPlane.y * 2.0, 0.0, 0.0), 1.0);
    vec4 neighborY =
        Parameters.InverseCamera * vec4(depthPlane - vec3(0.0, Parameters.EyeDepthPlane.z * 2.0, 0.0), 1.0);
    vec4 projectedX = Parameters.CascadeMatrices[0] * vec4(neighborX.xyz / neighborX.w, 1.0);
    vec4 projectedY = Parameters.CascadeMatrices[0] * vec4(neighborY.xyz / neighborY.w, 1.0);
    if (min(projectedX.w, projectedY.w) <= Parameters.EyeDepthPlane.w)
    {
        return uint(Parameters.CascadeFarPlanes.z - 1.0);
    }
    vec2 uvX = vec2(projectedX.x / projectedX.w + 1.0, 1.0 - projectedX.y / projectedX.w) * VirtualTexelOrigin;
    vec2 uvY = vec2(projectedY.x / projectedY.w + 1.0, 1.0 - projectedY.y / projectedY.w) * VirtualTexelOrigin;
    float texels = max(length(uvX - coordinate), length(uvY - coordinate)) * Parameters.CascadeFarPlanes.x;
    return uint(
        clamp(floor(log2(max(1.0, texels)) + Parameters.EyeDepthPlane.x), 0.0, Parameters.CascadeFarPlanes.z - 1.0));
}

float VirtualVisibility(vec3 worldPosition, float bias)
{
    vec4 clip = Parameters.CascadeMatrices[0] * vec4(worldPosition, 1.0);
    vec3 ndc = clip.xyz / max(clip.w, Parameters.EyeDepthPlane.w);
    vec2 coordinate = vec2(ndc.x + 1.0, 1.0 - ndc.y) * VirtualTexelOrigin;
    uint level = VirtualVolumeMip(worldPosition, coordinate);
    if (clip.w <= Parameters.EyeDepthPlane.w || ndc.z < 0.0 || ndc.z > 1.0 || any(lessThan(coordinate, vec2(0.0))) ||
        any(greaterThan(coordinate, vec2(1.0))))
    {
        return 1.0;
    }
    vec2 stored = VirtualDepthAt(coordinate, level);
    float reference = ndc.z - bias;
    if (Parameters.ShadowFilter.x == 0.0)
    {
        return reference <= stored.x ? 1.0 : 0.0;
    }
    level = uint(stored.y);
    vec2 pixel = coordinate * float(uint(Parameters.CascadeFarPlanes.x) >> level) - VirtualTexelOrigin;
    ivec2 first = ivec2(floor(pixel));
    vec2 weight = fract(pixel);
    float sum = 0.0;
    for (int row = -int(Parameters.ShadowFilter.x); row <= int(Parameters.ShadowFilter.x); ++row)
    {
        for (int column = -int(Parameters.ShadowFilter.x); column <= int(Parameters.ShadowFilter.x); ++column)
        {
            ivec2 at = first + ivec2(column, row);
            float top = mix(VirtualCompareAt(at, level, reference),
                            VirtualCompareAt(at + ivec2(1, 0), level, reference), weight.x);
            float bottom = mix(VirtualCompareAt(at + ivec2(0, 1), level, reference),
                               VirtualCompareAt(at + ivec2(1), level, reference), weight.x);
            sum += mix(top, bottom, weight.y);
        }
    }
    return sum / Parameters.ShadowFilter.y;
}

#endif // EVANS_VULKAN_VIRTUAL_SHADOW_VOLUME
