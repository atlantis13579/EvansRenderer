#ifndef EVANS_VULKAN_CASCADED_SHADOW_RECEIVER
#define EVANS_VULKAN_CASCADED_SHADOW_RECEIVER

#ifdef EVANS_CSM_DEFERRED_RECEIVER
#define EV_CSM_RECEIVER_PARAMETER , vec3 receiverData
#define EV_CSM_RECEIVER_VALUE , receiverData
#define EVANS_VIRTUAL_RECEIVER_DATA 1
#define EVANS_VIRTUAL_DEFERRED_RECEIVER 1
#else
#define EV_CSM_RECEIVER_PARAMETER
#define EV_CSM_RECEIVER_VALUE
#endif

float CsmDepthAt(int split, ivec2 pixel)
{
    if (split == 0)
    {
        return texelFetch(sampler2D(CsmDepth0, CsmNearest), pixel, 0).r;
    }
    if (split == 1)
    {
        return texelFetch(sampler2D(CsmDepth1, CsmNearest), pixel, 0).r;
    }
    if (split == 2)
    {
        return texelFetch(sampler2D(CsmDepth2, CsmNearest), pixel, 0).r;
    }
    return texelFetch(sampler2D(CsmDepth3, CsmNearest), pixel, 0).r;
}
float CsmOcclusionAt(int split, ivec2 pixel, float receiver)
{
    ivec2 maximumPixel = ivec2(int(Csm.Parameters.w) - 1);
    return receiver > CsmDepthAt(split, clamp(pixel, ivec2(0), maximumPixel)) ? 1.0 : 0.0;
}
float CsmSampleInterval(int split, vec3 worldPosition, float bias)
{
    vec4 light = Csm.LightMatrices[split] * vec4(worldPosition, 1.0);
    if (abs(light.w) < CsmProjectionEpsilon)
    {
        return 1.0;
    }
    vec3 ndc = light.xyz / light.w;
    // Depth rendering flips clip Y for a positive-height viewport; reproduce
    // that convention when addressing the top-left Vulkan depth image.
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0)
    {
        return 1.0;
    }
    if (Csm.Filtering.x == 0.0)
    {
        return 1.0 - CsmOcclusionStrength * CsmOcclusionAt(split, ivec2(floor(uv * Csm.Parameters.w)), ndc.z - bias);
    }
    vec2 texel = uv * Csm.Parameters.w - 0.5;
    ivec2 origin = ivec2(floor(texel));
    vec2 weight = fract(texel);
    float receiver = ndc.z - bias;
    float occlusion = 0.0;
    for (int row = -int(Csm.Filtering.x); row <= int(Csm.Filtering.x); ++row)
    {
        for (int column = -int(Csm.Filtering.x); column <= int(Csm.Filtering.x); ++column)
        {
            ivec2 pixel = origin + ivec2(column, row);
            float upperLeft = CsmOcclusionAt(split, pixel, receiver);
            float upperRight = CsmOcclusionAt(split, pixel + ivec2(1, 0), receiver);
            float lowerLeft = CsmOcclusionAt(split, pixel + ivec2(0, 1), receiver);
            float lowerRight = CsmOcclusionAt(split, pixel + ivec2(1, 1), receiver);
            occlusion += mix(mix(upperLeft, upperRight, weight.x), mix(lowerLeft, lowerRight, weight.x), weight.y);
        }
    }
    return 1.0 - CsmOcclusionStrength * occlusion * (1.0 / Csm.Filtering.y);
}
// The virtual hierarchy shares set 1 with CSM. FarDepths packs logical extent;
// BlendDepths packs physical extent. Normalized directory entries decode exact
// integer slots, and every comparison corner performs its own coarse fallback.
#include "VirtualShadowReceiver.glsl"

float CsmVisibility(vec3 position, vec3 normal, vec3 lightVector EV_CSM_RECEIVER_PARAMETER)
{
    if (Csm.Filtering.z != 0.0)
    {
        float cosine = clamp(
            dot(normal, lightVector * inversesqrt(max(dot(lightVector, lightVector), CsmDirectionEpsilon))), 0.0, 1.0);
        float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, CsmCosineFloor);
        float bias = min(CsmBiasCeiling, CsmBaseBias + CsmSlopeBias * slope);
        return 1.0 - CsmOcclusionStrength * (1.0 - VirtualVisibility(position, bias EV_CSM_RECEIVER_VALUE));
    }
    float eyeDepth = dot(Csm.EyeDepthPlane, vec4(position, 1.0));
    int splitCount = int(Csm.Parameters.z);
    if (splitCount <= 0 || eyeDepth < Csm.Parameters.x || eyeDepth > Csm.Parameters.y)
    {
        return 1.0;
    }
    int selected = 0;
    for (int index = 0; index < CsmMaximumSplits - 1; ++index)
    {
        if (index + 1 < splitCount && eyeDepth > Csm.FarDepths[index])
        {
            selected = index + 1;
        }
    }
    float squaredLength = dot(lightVector, lightVector);
    vec3 direction = squaredLength > CsmDirectionEpsilon ? lightVector * inversesqrt(squaredLength) : normal;
    float cosine = clamp(dot(normal, direction), 0.0, 1.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, CsmCosineFloor);
    float bias = min(CsmBaseBias + slope * CsmSlopeBias, CsmBiasCeiling);
    float visibility = CsmSampleInterval(selected, position, bias);
    float overlap = Csm.FarDepths[selected] - Csm.BlendDepths[selected];
    if (overlap > CsmBlendEpsilon && eyeDepth > Csm.BlendDepths[selected])
    {
        // The final interval fades to the unshadowed region beyond its distance.
        float neighbor = selected + 1 < splitCount ? CsmSampleInterval(selected + 1, position, bias) : 1.0;
        float blend = clamp((eyeDepth - Csm.BlendDepths[selected]) / overlap, 0.0, 1.0);
        visibility = mix(visibility, neighbor, blend);
    }
    return visibility;
}

#undef EV_CSM_RECEIVER_PARAMETER
#undef EV_CSM_RECEIVER_VALUE
#ifdef EVANS_CSM_DEFERRED_RECEIVER
#undef EVANS_VIRTUAL_RECEIVER_DATA
#undef EVANS_VIRTUAL_DEFERRED_RECEIVER
#endif

#endif // EVANS_VULKAN_CASCADED_SHADOW_RECEIVER
