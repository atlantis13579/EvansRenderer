#ifndef EVANS_OPENGLES_CASCADED_SHADOW_RECEIVER
#define EVANS_OPENGLES_CASCADED_SHADOW_RECEIVER

#ifdef EVANS_CSM_DEFERRED_RECEIVER
#define EV_CSM_RECEIVER_PARAMETER , vec3 receiverData
#define EV_CSM_RECEIVER_VALUE , receiverData
#define EVANS_VIRTUAL_RECEIVER_DATA 1
#define EVANS_VIRTUAL_DEFERRED_RECEIVER 1
#else
#define EV_CSM_RECEIVER_PARAMETER
#define EV_CSM_RECEIVER_VALUE
#endif

float CascadeStoredDepth(int cascade, ivec2 pixel)
{
    if (cascade == 0)
    {
        return texelFetch(CascadeDepth0, pixel, 0).r;
    }
    if (cascade == 1)
    {
        return texelFetch(CascadeDepth1, pixel, 0).r;
    }
    if (cascade == 2)
    {
        return texelFetch(CascadeDepth2, pixel, 0).r;
    }
    return texelFetch(CascadeDepth3, pixel, 0).r;
}
float CascadeComparison(int cascade, ivec2 pixel, int resolution, float receiver)
{
    return receiver > CascadeStoredDepth(cascade, clamp(pixel, ivec2(0), ivec2(resolution - 1))) ? 1.0 : 0.0;
}
float CascadeFilteredVisibility(int cascade, vec3 position, float bias)
{
    vec4 projected = CascadeLightMatrices[cascade] * vec4(position, 1.0);
    if (abs(projected.w) < CascadeHomogeneousEpsilon)
    {
        return 1.0;
    }
    vec3 ndc = projected.xyz / projected.w;
    // ES textures start at the bottom left. Fitted light depth is already [0,1].
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0)
    {
        return 1.0;
    }
    int resolution = int(CascadeParameters.w);
    if (ShadowFiltering.x == 0.0)
    {
        return 1.0 - CascadeShadowStrength *
                         CascadeComparison(cascade, ivec2(floor(uv * float(resolution))), resolution, ndc.z - bias);
    }
    vec2 texel = uv * float(resolution) - 0.5;
    ivec2 base = ivec2(floor(texel));
    vec2 fraction = fract(texel);
    float receiver = ndc.z - bias;
    float occlusion = 0.0;
    // Bilinear interpolation of comparisons, never interpolation of depth.
    for (int y = -int(ShadowFiltering.x); y <= int(ShadowFiltering.x); ++y)
    {
        for (int x = -int(ShadowFiltering.x); x <= int(ShadowFiltering.x); ++x)
        {
            ivec2 p = base + ivec2(x, y);
            float lowerLeft = CascadeComparison(cascade, p, resolution, receiver);
            float lowerRight = CascadeComparison(cascade, p + ivec2(1, 0), resolution, receiver);
            float upperLeft = CascadeComparison(cascade, p + ivec2(0, 1), resolution, receiver);
            float upperRight = CascadeComparison(cascade, p + ivec2(1, 1), resolution, receiver);
            occlusion +=
                mix(mix(lowerLeft, lowerRight, fraction.x), mix(upperLeft, upperRight, fraction.x), fraction.y);
        }
    }
    return 1.0 - CascadeShadowStrength * occlusion / ShadowFiltering.y;
}
// Virtual receiver metadata occupies the exclusive cascade uniforms. Directory
// rows are uploaded verbatim; only rasterized atlas depth needs an ES Y flip.
// Filtering compares each logical corner after independent ancestor lookup.
#include "VirtualShadowReceiver.glsl"

float CascadedVisibility(vec3 position, vec3 normal, vec3 lightDirection EV_CSM_RECEIVER_PARAMETER)
{
    if (ShadowFiltering.z != 0.0)
    {
        float cosine =
            clamp(dot(normal,
                      lightDirection * inversesqrt(max(dot(lightDirection, lightDirection), CascadeNormalizeEpsilon))),
                  0.0, 1.0);
        float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, CascadeCosineFloor);
        float bias = min(CascadeMaximumBias, CascadeConstantBias + CascadeSlopeBias * slope);
        return 1.0 - CascadeShadowStrength * (1.0 - VirtualVisibility(position, bias EV_CSM_RECEIVER_VALUE));
    }
    int count = int(CascadeParameters.z);
    float depth = dot(vec4(position, 1.0), CascadeEyeDepthPlane);
    if (count <= 0 || depth < CascadeParameters.x || depth > CascadeParameters.y)
    {
        return 1.0;
    }
    int cascade = 0;
    for (int index = 0; index < CascadeLimit - 1; ++index)
    {
        if (index < count - 1 && depth > CascadeFarDistances[index])
        {
            cascade = index + 1;
        }
    }
    float lengthSquared = dot(lightDirection, lightDirection);
    vec3 direction = lengthSquared > CascadeNormalizeEpsilon ? lightDirection * inversesqrt(lengthSquared) : normal;
    float cosine = clamp(dot(normal, direction), 0.0, 1.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, CascadeCosineFloor);
    float bias = min(CascadeConstantBias + CascadeSlopeBias * slope, CascadeMaximumBias);
    float visibility = CascadeFilteredVisibility(cascade, position, bias);
    float overlap = CascadeFarDistances[cascade] - CascadeBlendStarts[cascade];
    if (overlap > CascadeIntervalEpsilon && depth > CascadeBlendStarts[cascade])
    {
        float nextVisibility = cascade + 1 < count ? CascadeFilteredVisibility(cascade + 1, position, bias) : 1.0;
        float blend = clamp((depth - CascadeBlendStarts[cascade]) / overlap, 0.0, 1.0);
        visibility = mix(visibility, nextVisibility, blend);
    }
    return visibility;
}

#undef EV_CSM_RECEIVER_PARAMETER
#undef EV_CSM_RECEIVER_VALUE
#ifdef EVANS_CSM_DEFERRED_RECEIVER
#undef EVANS_VIRTUAL_RECEIVER_DATA
#undef EVANS_VIRTUAL_DEFERRED_RECEIVER
#endif

#endif // EVANS_OPENGLES_CASCADED_SHADOW_RECEIVER
