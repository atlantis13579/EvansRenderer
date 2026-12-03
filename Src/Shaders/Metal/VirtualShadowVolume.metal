#ifndef EVANS_METAL_VIRTUAL_SHADOW_VOLUME
#define EVANS_METAL_VIRTUAL_SHADOW_VOLUME

#define EV_VIRTUAL_FRAME VolumeLighting
#define EV_VIRTUAL_TEXTURE MediumShadowTexture
#define EV_VIRTUAL_HIERARCHY(frame) frame.CascadeEnds
#define EV_VIRTUAL_LAYOUT(frame) frame.CascadeBlendStarts
#define EV_VIRTUAL_DEPTH_READ(image, pixel) ReadMediumDepth(image, pixel)
#include "VirtualShadowPages.metal"
#undef EV_VIRTUAL_FRAME
#undef EV_VIRTUAL_TEXTURE
#undef EV_VIRTUAL_HIERARCHY
#undef EV_VIRTUAL_LAYOUT
#undef EV_VIRTUAL_DEPTH_READ

float VirtualCompare(int2 pixel, uint mip, float receiver, constant VolumeLighting& frame, MediumShadowTexture atlas,
                     MediumShadowTexture directory)
{
    uint resolution = uint(frame.CascadeEnds.x) >> mip;
    float2 uv = (float2(clamp(pixel, int2(0), int2(resolution - 1))) + VirtualSampleCenter) / resolution;
    return receiver <= VirtualDepth(uv, mip, frame, atlas, directory).x ? 1.0 : 0.0;
}
// Camera rows in the unused filter suffix define an explicit ray footprint.
uint VirtualVolumeMip(float3 position, float2 uv, constant VolumeLighting& frame, constant VolumeMedium& medium)
{
    float4 world(position, 1);
    float4 camera(dot(frame.ShadowEncoding[0], world), dot(frame.ShadowEncoding[1], world),
                  dot(frame.ShadowEncoding[2], world), dot(frame.ShadowEncoding[3], world));
    if (camera.w <= frame.EyeDepthPlane.w)
    {
        return 0;
    }
    float3 ndc = camera.xyz / camera.w;
    float4 x = VolumeTransform(medium.InverseCamera, float4(ndc + float3(frame.EyeDepthPlane.y * 2, 0, 0), 1));
    float4 y = VolumeTransform(medium.InverseCamera, float4(ndc - float3(0, frame.EyeDepthPlane.z * 2, 0), 1));
    float4 lightX = VolumeTransform(frame.CascadeCameras[0], float4(x.xyz / x.w, 1));
    float4 lightY = VolumeTransform(frame.CascadeCameras[0], float4(y.xyz / y.w, 1));
    if (min(lightX.w, lightY.w) <= frame.EyeDepthPlane.w)
    {
        return uint(frame.CascadeEnds.z - 1);
    }
    float2 uvX = float2(lightX.x / lightX.w + 1, 1 - lightX.y / lightX.w) * VirtualSampleCenter;
    float2 uvY = float2(lightY.x / lightY.w + 1, 1 - lightY.y / lightY.w) * VirtualSampleCenter;
    float footprint = max(length(uvX - uv), length(uvY - uv)) * frame.CascadeEnds.x;
    return uint(clamp(floor(log2(max(1.0, footprint)) + frame.EyeDepthPlane.x), 0.0, frame.CascadeEnds.z - 1.0));
}

float VirtualVisibility(float3 position, float bias, constant VolumeLighting& frame, constant VolumeMedium& medium,
                        MediumShadowTexture atlas, MediumShadowTexture directory)
{
    float4 world(position, 1);
    float4 clip = VolumeTransform(frame.CascadeCameras[0], world);
    float3 projected = clip.xyz / max(clip.w, frame.EyeDepthPlane.w);
    float2 uv(projected.x * VirtualSampleCenter + VirtualSampleCenter,
              VirtualSampleCenter - projected.y * VirtualSampleCenter);
    uint mip = VirtualVolumeMip(position, uv, frame, medium);
    if (clip.w <= frame.EyeDepthPlane.w || !all(uv >= 0.0) || !all(uv <= 1.0) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    float2 stored = VirtualDepth(uv, mip, frame, atlas, directory);
    float receiver = projected.z - bias;
    if (frame.ShadowFilter.x == 0)
    {
        return receiver <= stored.x ? 1.0 : 0.0;
    }
    mip = uint(stored.y);
    float2 texel = uv * float(uint(frame.CascadeEnds.x) >> mip) - VirtualSampleCenter;
    int2 base = int2(floor(texel));
    float2 fraction = fract(texel);
    float visible = 0;
    for (int y = -int(frame.ShadowFilter.x); y <= int(frame.ShadowFilter.x); ++y)
    {
        for (int x = -int(frame.ShadowFilter.x); x <= int(frame.ShadowFilter.x); ++x)
        {
            int2 p = base + int2(x, y);
            float a = VirtualCompare(p, mip, receiver, frame, atlas, directory);
            float b = VirtualCompare(p + int2(1, 0), mip, receiver, frame, atlas, directory);
            float c = VirtualCompare(p + int2(0, 1), mip, receiver, frame, atlas, directory);
            float d = VirtualCompare(p + 1, mip, receiver, frame, atlas, directory);
            visible += mix(mix(a, b, fraction.x), mix(c, d, fraction.x), fraction.y);
        }
    }
    return visible / frame.ShadowFilter.y;
}

#endif // EVANS_METAL_VIRTUAL_SHADOW_VOLUME
