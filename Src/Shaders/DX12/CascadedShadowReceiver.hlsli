#ifndef EVANS_DX12_CASCADED_SHADOW_RECEIVER
#define EVANS_DX12_CASCADED_SHADOW_RECEIVER

#ifdef EVANS_CSM_DEFERRED_RECEIVER
#define EV_CSM_RECEIVER_PARAMETER , float3 receiverData
#define EV_CSM_RECEIVER_VALUE , receiverData
#define EVANS_VIRTUAL_RECEIVER_DATA 1
#define EVANS_VIRTUAL_DEFERRED_RECEIVER 1
#else
#define EV_CSM_RECEIVER_PARAMETER
#define EV_CSM_RECEIVER_VALUE
#endif

float SplitDepthAt(uint index, int2 coordinate)
{
    if (index == 0u)
    {
        return SplitDepth0.Load(int3(coordinate, 0));
    }
    if (index == 1u)
    {
        return SplitDepth1.Load(int3(coordinate, 0));
    }
    if (index == 2u)
    {
        return SplitDepth2.Load(int3(coordinate, 0));
    }
    return SplitDepth3.Load(int3(coordinate, 0));
}
float SplitComparison(uint index, int2 coordinate, float receiver)
{
    int2 limit = int2(SplitRange.ww) - 1;
    return receiver > SplitDepthAt(index, clamp(coordinate, 0, limit)) ? 1.0f : 0.0f;
}
float SplitVisibility(uint index, float3 position, float bias)
{
    // Fitting produces affine light matrices with homogeneous W equal to one.
    float3 light = mul(SplitToLight[index], float4(position, 1.0f)).xyz;
    float2 texcoord = float2(light.x + 1.0f, 1.0f - light.y) * 0.5f;
    if (light.z < 0.0f || light.z > 1.0f || any(texcoord < 0.0f) || any(texcoord > 1.0f))
    {
        return 1.0f;
    }
    if (ShadowFiltering.x == 0.0f)
    {
        return 1.0f - SplitDarkening * SplitComparison(index, int2(floor(texcoord * SplitRange.w)), light.z - bias);
    }
    float2 texel = texcoord * SplitRange.w - 0.5f;
    int2 origin = int2(floor(texel));
    float2 interpolation = frac(texel);
    float receiver = light.z - bias;
    float occluded = 0.0f;
    // Compact loops avoid expanding four resource-selection branches per tap.
    [loop] for (int row = -int(ShadowFiltering.x); row <= int(ShadowFiltering.x);
                ++row)[loop] for (int column = -int(ShadowFiltering.x); column <= int(ShadowFiltering.x); ++column)
    {
        int2 pixel = origin + int2(column, row);
        float top = lerp(SplitComparison(index, pixel, receiver), SplitComparison(index, pixel + int2(1, 0), receiver),
                         interpolation.x);
        float bottom = lerp(SplitComparison(index, pixel + int2(0, 1), receiver),
                            SplitComparison(index, pixel + 1, receiver), interpolation.x);
        occluded += lerp(top, bottom, interpolation.y);
    }
    return 1.0f - occluded * (1.0f / ShadowFiltering.y) * SplitDarkening;
}
// Virtual shadows share the cascade receiver slots. End distances describe the
// logical hierarchy; fade distances describe the physical atlas and directory.
// Point reads plus per-corner indirection keep unrelated physical tiles apart.
#include "VirtualShadowReceiver.hlsli"

float CascadedReceiverVisibility(float3 position, float3 normal, float3 towardLight EV_CSM_RECEIVER_PARAMETER)
{
    if (ShadowFiltering.z != 0)
    {
        float cosine =
            saturate(dot(normal, towardLight * rsqrt(max(dot(towardLight, towardLight), SplitVectorEpsilon))));
        float slope = sqrt(max(1 - cosine * cosine, 0)) / max(cosine, SplitCosineFloor);
        float bias = min(SplitBiasLimit, SplitBiasBase + SplitBiasSlope * slope);
        return 1 - SplitDarkening * (1 - VirtualVisibility(position, bias EV_CSM_RECEIVER_VALUE));
    }
    float eyeDistance = dot(CameraDistancePlane, float4(position, 1.0f));
    if (eyeDistance < SplitRange.x || eyeDistance > SplitRange.y)
    {
        return 1.0f;
    }
    float cosine = saturate(dot(normal, towardLight * rsqrt(max(dot(towardLight, towardLight), SplitVectorEpsilon))));
    float slope = sqrt(max(1.0f - cosine * cosine, 0.0f)) / max(cosine, SplitCosineFloor);
    float bias = min(SplitBiasLimit, SplitBiasBase + SplitBiasSlope * slope);
    uint count = uint(SplitRange.z);
    [loop] for (uint index = 0u; index < count; ++index)
    {
        if (eyeDistance > SplitEndDistances[index])
        {
            continue;
        }
        float visibility = SplitVisibility(index, position, bias);
        float overlap = SplitEndDistances[index] - SplitFadeDistances[index];
        if (overlap > 0.0f && eyeDistance >= SplitFadeDistances[index])
        {
            float nextVisibility = 1.0f;
            if (index + 1u < count)
            {
                nextVisibility = SplitVisibility(index + 1u, position, bias);
            }
            float weight = saturate((eyeDistance - SplitFadeDistances[index]) / overlap);
            visibility = lerp(visibility, nextVisibility, weight);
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

#endif // EVANS_DX12_CASCADED_SHADOW_RECEIVER
