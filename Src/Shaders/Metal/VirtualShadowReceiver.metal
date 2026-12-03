#ifndef EVANS_METAL_VIRTUAL_SHADOW_RECEIVER
#define EVANS_METAL_VIRTUAL_SHADOW_RECEIVER

#define EV_VIRTUAL_FRAME CascadeConstants
#define EV_VIRTUAL_TEXTURE depth2d<float, access::read>
#define EV_VIRTUAL_HIERARCHY(frame) frame.FarDepths
#define EV_VIRTUAL_LAYOUT(frame) frame.BlendDepths
#define EV_VIRTUAL_DEPTH_READ(image, pixel) image.read(pixel)
#include "VirtualShadowPages.metal"
#undef EV_VIRTUAL_FRAME
#undef EV_VIRTUAL_TEXTURE
#undef EV_VIRTUAL_HIERARCHY
#undef EV_VIRTUAL_LAYOUT
#undef EV_VIRTUAL_DEPTH_READ

float VirtualCompare(int2 pixel, uint mip, float receiver, constant CascadeConstants& frame,
                     depth2d<float, access::read> atlas, depth2d<float, access::read> directory)
{
    uint resolution = uint(frame.FarDepths.x) >> mip;
    float2 uv = (float2(clamp(pixel, int2(0), int2(resolution - 1))) + VirtualSampleCenter) / resolution;
    return receiver <= VirtualDepth(uv, mip, frame, atlas, directory).x ? 1.0 : 0.0;
}
float VirtualVisibility(float3 position, float bias, constant CascadeConstants& frame,
                        depth2d<float, access::read> atlas, depth2d<float, access::read> directory)
{
    float4 world(position, 1);
    constant float4* rows = frame.LightRows[0];
    float4 clip(dot(rows[0], world), dot(rows[1], world), dot(rows[2], world), dot(rows[3], world));
    float3 projected = clip.xyz / max(clip.w, frame.EyeDepthPlane.w);
    float2 uv(projected.x * VirtualSampleCenter + VirtualSampleCenter,
              VirtualSampleCenter - projected.y * VirtualSampleCenter);
    float footprint =
        max(length(dfdx(uv)) * frame.EyeDepthPlane.y, length(dfdy(uv)) * frame.EyeDepthPlane.z) * frame.FarDepths.x;
    uint mip = uint(clamp(floor(log2(max(1.0, footprint)) + frame.EyeDepthPlane.x), 0.0, frame.FarDepths.z - 1.0));
    if (clip.w <= frame.EyeDepthPlane.w || !all(uv >= 0.0) || !all(uv <= 1.0) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    float2 stored = VirtualDepth(uv, mip, frame, atlas, directory);
    float receiver = projected.z - bias;
    if (frame.Filtering.x == 0)
    {
        return receiver <= stored.x ? 1.0 : 0.0;
    }
    mip = uint(stored.y);
    float2 texel = uv * float(uint(frame.FarDepths.x) >> mip) - VirtualSampleCenter;
    int2 base = int2(int(floor(texel.x)), int(floor(texel.y)));
    float2 fraction = fract(texel);
    float visible = 0;
    for (int y = -int(frame.Filtering.x); y <= int(frame.Filtering.x); ++y)
    {
        for (int x = -int(frame.Filtering.x); x <= int(frame.Filtering.x); ++x)
        {
            int2 p = base + int2(x, y);
            float a = VirtualCompare(p, mip, receiver, frame, atlas, directory);
            float b = VirtualCompare(p + int2(1, 0), mip, receiver, frame, atlas, directory);
            float c = VirtualCompare(p + int2(0, 1), mip, receiver, frame, atlas, directory);
            float d = VirtualCompare(p + 1, mip, receiver, frame, atlas, directory);
            visible += mix(mix(a, b, fraction.x), mix(c, d, fraction.x), fraction.y);
        }
    }
    return visible / frame.Filtering.y;
}

#endif // EVANS_METAL_VIRTUAL_SHADOW_RECEIVER
