#ifndef EVANS_DX11_VIRTUAL_SHADOW_VOLUME
#define EVANS_DX11_VIRTUAL_SHADOW_VOLUME

#define EV_VIRTUAL_HIERARCHY CascadeFarDistances
#define EV_VIRTUAL_LAYOUT CascadeBlendStarts
#define EV_VIRTUAL_ATLAS Cascade0
#define EV_VIRTUAL_DIRECTORY Cascade1
#include "VirtualShadowPages.hlsli"
#undef EV_VIRTUAL_HIERARCHY
#undef EV_VIRTUAL_LAYOUT
#undef EV_VIRTUAL_ATLAS
#undef EV_VIRTUAL_DIRECTORY

float VirtualCompare(int2 pixel, uint mip, float receiver)
{
    uint resolution = uint(CascadeFarDistances.x) >> mip;
    float2 uv = (float2(clamp(pixel, 0, int(resolution) - 1)) + VirtualTexelCenter) / resolution;
    return receiver <= VirtualDepth(uv, mip).x ? 1 : 0;
}
// A volume cell uses neighboring camera rays at equal camera depth. Unlike
// screen derivatives, this construction is defined inside integration loops.
uint VirtualVolumeMip(float3 world, float2 centerUV)
{
    float4 p = float4(world, 1);
    float4 camera = float4(dot(ShadowEncoding[0], p), dot(ShadowEncoding[1], p), dot(ShadowEncoding[2], p),
                           dot(ShadowEncoding[3], p));
    if (camera.w <= EyeDepthPlane.w)
    {
        return 0;
    }
    float3 ndc = camera.xyz / camera.w;
    float4 x = mul(InverseViewProjection, float4(ndc + float3(2 * EyeDepthPlane.y, 0, 0), 1));
    float4 y = mul(InverseViewProjection, float4(ndc - float3(0, 2 * EyeDepthPlane.z, 0), 1));
    float4 lightX = mul(CascadeLightViewProjection[0], float4(x.xyz / x.w, 1));
    float4 lightY = mul(CascadeLightViewProjection[0], float4(y.xyz / y.w, 1));
    if (lightX.w <= EyeDepthPlane.w || lightY.w <= EyeDepthPlane.w)
    {
        return uint(CascadeFarDistances.z - 1);
    }
    float2 uvX = lightX.xy / lightX.w * float2(VirtualTexelCenter, -VirtualTexelCenter) + VirtualTexelCenter;
    float2 uvY = lightY.xy / lightY.w * float2(VirtualTexelCenter, -VirtualTexelCenter) + VirtualTexelCenter;
    float footprint = max(length(uvX - centerUV), length(uvY - centerUV)) * CascadeFarDistances.x;
    return uint(clamp(floor(log2(max(1, footprint)) + EyeDepthPlane.x), 0, CascadeFarDistances.z - 1));
}

float VirtualVisibility(float3 world, float bias)
{
    float4 light = mul(CascadeLightViewProjection[0], float4(world, 1));
    float3 ndc = light.xyz / max(light.w, EyeDepthPlane.w);
    float2 uv = float2(ndc.x, -ndc.y) * VirtualTexelCenter + VirtualTexelCenter;
    uint mip = VirtualVolumeMip(world, uv);
    if (light.w <= EyeDepthPlane.w || any(uv < 0) || any(uv > 1) || ndc.z < 0 || ndc.z > 1)
    {
        return 1;
    }
    float2 center = VirtualDepth(uv, mip);
    float receiver = ndc.z - bias;
    if (ShadowFiltering.x == 0)
    {
        return receiver <= center.x ? 1 : 0;
    }
    mip = uint(center.y);
    float2 texel = uv * (uint(CascadeFarDistances.x) >> mip) - VirtualTexelCenter;
    int2 origin = int2(floor(texel));
    float2 weight = frac(texel);
    float visible = 0;
    [loop] for (int y = -int(ShadowFiltering.x); y <= int(ShadowFiltering.x);
                ++y)[loop] for (int x = -int(ShadowFiltering.x); x <= int(ShadowFiltering.x); ++x)
    {
        int2 p = origin + int2(x, y);
        float a = VirtualCompare(p, mip, receiver), b = VirtualCompare(p + int2(1, 0), mip, receiver);
        float c = VirtualCompare(p + int2(0, 1), mip, receiver), d = VirtualCompare(p + 1, mip, receiver);
        visible += lerp(lerp(a, b, weight.x), lerp(c, d, weight.x), weight.y);
    }
    return visible / ShadowFiltering.y;
}

#endif // EVANS_DX11_VIRTUAL_SHADOW_VOLUME
