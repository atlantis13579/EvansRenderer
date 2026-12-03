#ifndef EVANS_DX11_CASCADED_SHADOW_RECEIVER
#define EVANS_DX11_CASCADED_SHADOW_RECEIVER

#ifdef EVANS_CSM_DEFERRED_RECEIVER
#define EV_CSM_RECEIVER_PARAMETER , float3 receiverData
#define EV_CSM_RECEIVER_VALUE , receiverData
#define EVANS_VIRTUAL_RECEIVER_DATA 1
#define EVANS_VIRTUAL_DEFERRED_RECEIVER 1
#else
#define EV_CSM_RECEIVER_PARAMETER
#define EV_CSM_RECEIVER_VALUE
#endif

float CascadeDepth(uint cascade, int2 pixel)
{
    // Shader Model 5 resource arrays require literal resource indices.
    if (cascade == 0u)
    {
        return CascadeMaps[0].Load(int3(pixel, 0));
    }
    if (cascade == 1u)
    {
        return CascadeMaps[1].Load(int3(pixel, 0));
    }
    if (cascade == 2u)
    {
        return CascadeMaps[2].Load(int3(pixel, 0));
    }
    return CascadeMaps[3].Load(int3(pixel, 0));
}
float CascadeVisibility(uint cascade, float3 world, float3 normal, float3 toLight)
{
    float3 projected = mul(CascadeLightViewProjection[cascade], float4(world, 1.0f)).xyz;
    float2 uv = float2(projected.x * 0.5f + 0.5f, 0.5f - projected.y * 0.5f);
    if (any(uv < 0.0f) || any(uv > 1.0f) || projected.z < 0.0f || projected.z > 1.0f)
    {
        return 1.0f;
    }
    float cosine = saturate(dot(normal, toLight * rsqrt(max(dot(toLight, toLight), CascadeNormalEpsilon))));
    float slope = sqrt(max(1.0f - cosine * cosine, 0.0f)) / max(cosine, CascadeMinimumCosine);
    float compareDepth = projected.z - min(CascadeMaximumBias, CascadeConstantBias + CascadeSlopeBias * slope);
    if (ShadowFiltering.x == 0.0f)
    {
        int2 pixel = clamp(int2(floor(uv * CascadeParameters.w)), 0, int2(CascadeParameters.ww) - 1);
        return 1.0f - CascadeShadowStrength * (compareDepth > CascadeDepth(cascade, pixel) ? 1.0f : 0.0f);
    }
    float2 texel = uv * CascadeParameters.w - 0.5f;
    int2 basePixel = int2(floor(texel));
    int2 lastPixel = int2(CascadeParameters.ww) - 1;
    float2 fraction = frac(texel);
    float occlusion = 0.0f;
    // Keep the filter loops compact; expanding resource-selection branches at
    // every tap inflates Shader Model 5 bytecode and stalls first-use compilation.
    [loop] for (int y = -int(ShadowFiltering.x); y <= int(ShadowFiltering.x);
                ++y)[loop] for (int x = -int(ShadowFiltering.x); x <= int(ShadowFiltering.x); ++x)
    {
        int2 p = basePixel + int2(x, y);
        float a = compareDepth > CascadeDepth(cascade, clamp(p, 0, lastPixel)) ? 1.0f : 0.0f;
        float b = compareDepth > CascadeDepth(cascade, clamp(p + int2(1, 0), 0, lastPixel)) ? 1.0f : 0.0f;
        float c = compareDepth > CascadeDepth(cascade, clamp(p + int2(0, 1), 0, lastPixel)) ? 1.0f : 0.0f;
        float d = compareDepth > CascadeDepth(cascade, clamp(p + 1, 0, lastPixel)) ? 1.0f : 0.0f;
        occlusion += lerp(lerp(a, b, fraction.x), lerp(c, d, fraction.x), fraction.y);
    }
    return 1.0f - CascadeShadowStrength * occlusion / ShadowFiltering.y;
}
// Virtual-map receiver ABI reuses the mutually exclusive cascade block:
// Far = logical resolution/page side/mips/directory width; Blend = atlas extent/
// columns/directory denominator. Every PCF corner resolves its own ancestor.
#include "VirtualShadowReceiver.hlsli"

float CascadedVisibility(float3 world, float3 normal, float3 toLight EV_CSM_RECEIVER_PARAMETER)
{
    if (ShadowFiltering.z != 0)
    {
        float cosine = saturate(dot(normal, toLight * rsqrt(max(dot(toLight, toLight), CascadeNormalEpsilon))));
        float slope = sqrt(max(1 - cosine * cosine, 0)) / max(cosine, CascadeMinimumCosine);
        float bias = min(CascadeMaximumBias, CascadeConstantBias + CascadeSlopeBias * slope);
        return 1 - CascadeShadowStrength * (1 - VirtualVisibility(world, bias EV_CSM_RECEIVER_VALUE));
    }
    float distance = dot(CascadeEyeDepthPlane, float4(world, 1.0f));
    if (distance < CascadeParameters.x || distance > CascadeParameters.y)
    {
        return 1.0f;
    }
    uint count = uint(CascadeParameters.z);
    [loop] for (uint cascade = 0u; cascade < count; ++cascade)
    {
        if (distance > CascadeFarDistances[cascade])
        {
            continue;
        }
        float visibility = CascadeVisibility(cascade, world, normal, toLight);
        float width = CascadeFarDistances[cascade] - CascadeBlendStarts[cascade];
        if (width > 0.0f && distance >= CascadeBlendStarts[cascade])
        {
            float next = cascade + 1u < count ? CascadeVisibility(cascade + 1u, world, normal, toLight) : 1.0f;
            visibility = lerp(visibility, next, saturate((distance - CascadeBlendStarts[cascade]) / width));
        }
        return visibility;
    }
    return 1.0f;
}

#undef EV_CSM_RECEIVER_PARAMETER
#undef EV_CSM_RECEIVER_VALUE
#ifdef EVANS_CSM_DEFERRED_RECEIVER
#undef EVANS_VIRTUAL_RECEIVER_DATA
#undef EVANS_VIRTUAL_DEFERRED_RECEIVER
#endif

#endif // EVANS_DX11_CASCADED_SHADOW_RECEIVER
