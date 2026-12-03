#ifndef EVANS_OPENGLES_VIRTUAL_SHADOW_VOLUME
#define EVANS_OPENGLES_VIRTUAL_SHADOW_VOLUME

#define EV_VIRTUAL_HIERARCHY VolumeCascadeEnds
#define EV_VIRTUAL_LAYOUT VolumeBlendBegin
#include "VirtualShadowPages.glsl"
#undef EV_VIRTUAL_HIERARCHY
#undef EV_VIRTUAL_LAYOUT

float VirtualCompare(ivec2 pixel, uint mip, float receiver)
{
    uint resolution = uint(VolumeCascadeEnds.x) >> mip;
    vec2 uv = (vec2(clamp(pixel, ivec2(0), ivec2(int(resolution) - 1))) + VirtualCenter) / float(resolution);
    return step(receiver, VirtualDepth(uv, mip).x);
}
uniform vec4 VirtualCameraRows[4];
// Reconstruct one horizontal and vertical cell neighbor at equal camera depth.
// The resulting footprint is independent of fragment-quad control flow.
uint VirtualVolumeMip(vec3 position, vec2 centerUV)
{
    vec4 world = vec4(position, 1.0);
    vec4 camera = vec4(dot(VirtualCameraRows[0], world), dot(VirtualCameraRows[1], world),
                       dot(VirtualCameraRows[2], world), dot(VirtualCameraRows[3], world));
    if (camera.w <= VolumeEyeDepth.w)
    {
        return 0u;
    }
    vec3 ndc = camera.xyz / camera.w;
    vec4 right = FogInverseCamera * vec4(ndc + vec3(2.0 * VolumeEyeDepth.y, 0.0, 0.0), 1.0);
    vec4 down = FogInverseCamera * vec4(ndc - vec3(0.0, 2.0 * VolumeEyeDepth.z, 0.0), 1.0);
    vec4 lightX = VolumeCascadeMatrix[0] * vec4(right.xyz / right.w, 1.0);
    vec4 lightY = VolumeCascadeMatrix[0] * vec4(down.xyz / down.w, 1.0);
    if (min(lightX.w, lightY.w) <= VolumeEyeDepth.w)
    {
        return uint(VolumeCascadeEnds.z - 1.0);
    }
    vec2 uvX = lightX.xy / lightX.w * vec2(VirtualCenter, -VirtualCenter) + VirtualCenter;
    vec2 uvY = lightY.xy / lightY.w * vec2(VirtualCenter, -VirtualCenter) + VirtualCenter;
    float width = max(length(uvX - centerUV), length(uvY - centerUV)) * VolumeCascadeEnds.x;
    return uint(clamp(floor(log2(max(1.0, width)) + VolumeEyeDepth.x), 0.0, VolumeCascadeEnds.z - 1.0));
}

float VirtualVisibility(vec3 position, float bias)
{
    vec4 light = VolumeCascadeMatrix[0] * vec4(position, 1.0);
    vec3 projected = light.xyz / max(light.w, VolumeEyeDepth.w);
    vec2 uv = vec2(projected.x, -projected.y) * VirtualCenter + VirtualCenter;
    uint mip = VirtualVolumeMip(position, uv);
    if (light.w <= VolumeEyeDepth.w || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) ||
        projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    vec2 depth = VirtualDepth(uv, mip);
    float receiver = projected.z - bias;
    if (VolumeFilter.x == 0.0)
    {
        return step(receiver, depth.x);
    }
    mip = uint(depth.y);
    vec2 texel = uv * float(uint(VolumeCascadeEnds.x) >> mip) - VirtualCenter;
    ivec2 base = ivec2(floor(texel));
    vec2 fraction = fract(texel);
    float visible = 0.0;
    for (int y = -int(VolumeFilter.x); y <= int(VolumeFilter.x); ++y)
    {
        for (int x = -int(VolumeFilter.x); x <= int(VolumeFilter.x); ++x)
        {
            ivec2 p = base + ivec2(x, y);
            float a = VirtualCompare(p, mip, receiver), b = VirtualCompare(p + ivec2(1, 0), mip, receiver);
            float c = VirtualCompare(p + ivec2(0, 1), mip, receiver), d = VirtualCompare(p + ivec2(1), mip, receiver);
            visible += mix(mix(a, b, fraction.x), mix(c, d, fraction.x), fraction.y);
        }
    }
    return visible / VolumeFilter.y;
}

#endif // EVANS_OPENGLES_VIRTUAL_SHADOW_VOLUME
