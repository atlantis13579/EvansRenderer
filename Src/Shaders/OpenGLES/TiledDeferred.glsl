#version 310 es
precision highp float;
precision highp int;

#ifndef EVANS_VERTEX_STAGE
uniform highp sampler2D ShadingRateImage;
bool EVRateLeader(ivec2 pixel)
{
    ivec2 cell = min(pixel / 4, max(textureSize(ShadingRateImage, 0), ivec2(1)) - 1);
    int rate = int(clamp(round(texelFetch(ShadingRateImage, cell, 0).x), 1.0, 4.0));
    return all(equal(pixel % rate, ivec2(0)));
}
#endif
precision highp float;
precision highp int;

#include "TextureSampling.glsl"

precision highp float;
precision highp int;

precision highp float;
precision highp int;
#include "ShadowAtlasReceiver.glsl"
uniform highp vec4 CoatSheen, Anisotropy;
precision highp float;
precision highp int;

#include "MaterialTangent.glsl"

#include "MaterialRoughness.glsl"

layout(std140) uniform LTCLookup
{
    vec4 LTCValues[864];
};

#define EVANS_PIXEL_MATERIAL_LOBES 1
#include "LayeredMaterial.glsl"
#undef EVANS_PIXEL_MATERIAL_LOBES

// Filterable exponential variance and Hamburger four-moment shadows.
// Lauritzen (2008); Peters and Klein, Moment Shadow Mapping (2015).
// Affine-normalized exponential warps keep the clear value (1,1,1,1).
vec2 ShadowExponentialWarp(float depth)
{
    const float Exponent = 5.0;
    return vec2((exp(Exponent * depth) - 1.0) / (exp(Exponent) - 1.0),
                (1.0 - exp(-Exponent * depth)) / (1.0 - exp(-Exponent)));
}
vec2 ShadowExponentialSlope(float depth)
{
    const float Exponent = 5.0;
    return vec2(Exponent * exp(Exponent * depth) / (exp(Exponent) - 1.0),
                Exponent * exp(-Exponent * depth) / (1.0 - exp(-Exponent)));
}
vec4 EncodeShadowMoments(float depth, float variance, uint method)
{
    if (method == 1u)
    {
        vec2 warped = ShadowExponentialWarp(depth), slope = ShadowExponentialSlope(depth);
        vec2 second = warped * warped + variance * slope * slope;
        return vec4(warped.x, second.x, warped.y, second.y);
    }
    float squared = depth * depth;
    return vec4(depth, squared + variance, depth * (squared + 3.0 * variance),
                squared * squared + 6.0 * squared * variance + 3.0 * variance * variance);
}
float MomentChebyshev(vec2 moments, float receiver, float minimumVariance)
{
    float difference = receiver - moments.x;
    if (difference <= 0.0)
    {
        return 1.0;
    }
    float variance = max(moments.y - moments.x * moments.x, minimumVariance);
    return variance / max(variance + difference * difference, 1.0e-20);
}
float MomentShadowVisibility(vec4 moments, float receiver, float varianceFloor, float bleeding, float method)
{
    float visibility = MomentChebyshev(moments.xy, receiver, varianceFloor);
    if (method > 0.5 && method < 1.5)
    {
        vec2 warp = ShadowExponentialWarp(clamp(receiver, 0.0, 1.0));
        vec2 derivative = ShadowExponentialSlope(clamp(receiver, 0.0, 1.0));
        visibility = min(MomentChebyshev(moments.xy, warp.x, varianceFloor * derivative.x * derivative.x),
                         MomentChebyshev(moments.zw, warp.y, varianceFloor * derivative.y * derivative.y));
    }
    else if (method > 1.5)
    {
        // A small uniform-depth mixture regularizes the positive moment matrix.
        vec4 b = moments * 0.9999 + vec4(0.5, 1.0 / 3.0, 0.25, 0.2) * 0.0001;
        float d22 = b.y - b.x * b.x;
        float l32d22 = b.z - b.x * b.y;
        float d33d22 = (b.w - b.y * b.y) * d22 - l32d22 * l32d22;
        if (d22 > 1.0e-8 && d33d22 > 1.0e-12)
        {
            // Solve the Hankel moment system through its LDL transpose factors.
            float l32 = l32d22 / d22;
            vec3 polynomial = vec3(1.0, receiver - b.x, receiver * receiver - b.y);
            polynomial.z = (polynomial.z - l32 * polynomial.y) * d22 / d33d22;
            polynomial.y = polynomial.y / d22 - l32 * polynomial.z;
            polynomial.x -= dot(polynomial.yz, b.xy);
            if (abs(polynomial.z) > 1.0e-8)
            {
                float p = polynomial.y / polynomial.z, q = polynomial.x / polynomial.z;
                float root = sqrt(max(p * p * 0.25 - q, 0.0));
                float z1 = -0.5 * p - root, z2 = -0.5 * p + root;
                float occlusion = 0.0;
                if (receiver > z1)
                {
                    float first = receiver > z2 ? z1 : receiver;
                    float second = receiver > z2 ? receiver : z1;
                    float denominator = (z2 - second) * (receiver - z1);
                    if (abs(denominator) > 1.0e-12)
                    {
                        float weight = (first * z2 - b.x * (first + z2) + b.y) / denominator;
                        occlusion = (receiver > z2 ? 1.0 : 0.0) + weight;
                        visibility = 1.0 - clamp(occlusion, 0.0, 1.0);
                    }
                }
                else
                {
                    visibility = 1.0;
                }
            }
        }
    }
    return clamp((visibility - bleeding) / max(1.0 - bleeding, 0.0001), 0.0, 1.0);
}

#ifdef EVANS_VERTEX_STAGE

// Native line primitives have no face classification. Reject all endpoints of a
// back-facing original triangle, retaining the native line coverage and clipping.
invariant gl_Position;
layout(location = 15) in highp vec4 WireFacePlane;
uniform highp int WireFaceCull;
uniform highp vec4 WireFaceCamera;
void CullWireFace()
{
    if (WireFaceCull != 0 && dot(WireFacePlane, WireFaceCamera) <= 0.0)
    {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    }
}
#endif
// Anime environment shading, with a low-detail palette and a cool/warm ramp.
// Artistic defaults inspired by Cai's GDC 2021 art-direction presentation,
// "Genshin Impact: Crafting an Anime Style Open World"; no authored ramp asset.
precision highp float;
precision highp int;
const float ToonShadingModel = 4.0;
const float ToonAlbedoExponent = 0.8;
const float ToonPaletteSteps = 16.0;
const float ToonColorSaturation = 1.12;
const float ToonNormalStrength = 0.12;
const float ToonLightScale = 0.45;
const float ToonBandSoftness = 0.4;
const float ToonShadowFloor = 0.18;
const float ToonHighlightThreshold = 0.8;
const float ToonHighlightStrength = 0.18;
const vec3 ToonLuma = vec3(0.2126, 0.7152, 0.0722);
const vec3 ToonCoolShadow = vec3(0.56, 0.68, 1.0);
const vec3 ToonWarmLight = vec3(1.0, 0.94, 0.82);
const vec3 ToonSkyFill = vec3(0.24, 0.29, 0.4);
vec3 ToonAlbedo(vec3 value, float model)
{
    if (model != ToonShadingModel)
    {
        return value;
    }
    vec3 paint = pow(clamp(value, 0.0, 1.0), vec3(ToonAlbedoExponent));
    paint = floor(paint * ToonPaletteSteps + 0.5) / ToonPaletteSteps;
    return clamp(mix(vec3(dot(paint, ToonLuma)), paint, ToonColorSaturation), 0.0, 1.0);
}
vec3 ToonAmbient(vec3 albedo, vec3 ambient, float model)
{
    return model == ToonShadingModel ? max(ambient, albedo * ToonSkyFill) : ambient;
}
vec3 ToonResponse(float cosine, float bands)
{
    float angularBand = clamp(cosine, 0.0, 1.0) * bands;
    float transition = smoothstep(1.0 - ToonBandSoftness, 1.0, fract(angularBand));
    float level = min(floor(angularBand) + transition, bands - 1.0) / (bands - 1.0);
    return mix(ToonCoolShadow, ToonWarmLight, level) * mix(ToonShadowFloor, 1.0, level) * ToonLightScale;
}
float ToonHighlight(float value)
{
    return step(ToonHighlightThreshold, value) * ToonHighlightStrength;
}

// Average RGB over a screen footprint; center alpha keeps cutout coverage.
// Explicit gradients allow this helper to coexist with vertex entry points.
const float ToonTextureRadius = 1.25;
const int ToonTextureKernelRadius = 1;
const int ToonTextureKernelWidth = ToonTextureKernelRadius * 2 + 1;
const float ToonTextureSampleWeight = 1.0 / float(ToonTextureKernelWidth * ToonTextureKernelWidth);
vec3 ToonTextureColor(sampler2D image, vec2 uv, vec2 uvDx, vec2 uvDy, float virtualFlags)
{
    vec3 color = vec3(0.0);
    for (int row = -ToonTextureKernelRadius; row <= ToonTextureKernelRadius; ++row)
    {
        for (int column = -ToonTextureKernelRadius; column <= ToonTextureKernelRadius; ++column)
        {
            color += EVSampleGrad(image, uv + ToonTextureRadius * (float(column) * uvDx + float(row) * uvDy), uvDx,
                                  uvDy, virtualFlags)
                         .rgb;
        }
    }
    return color * ToonTextureSampleWeight;
}

#if defined(EVANS_TILED_DEFERRED_SURFACE) && !defined(EVANS_VERTEX_STAGE)
#include "ShadowRayQuery.glsl"

#endif

#ifndef EVANS_VERTEX_STAGE
precision highp float;
precision highp int;
#include "LumenTranslucentReceiver.glsl"

#endif

// Tiled deferred shading: G-buffer depth -> per-tile lists -> reconstructed lighting.
// Captures and transparent geometry retain independent complete-light paths.
// Lauritzen, "Deferred Rendering for Current and Future Rendering Pipelines" (SIGGRAPH 2010).
// https://www.intel.com/content/www/us/en/developer/articles/technical/deferred-rendering-for-current-and-future-rendering-pipelines.html
// Independent ES 3.1 Tiled Deferred surfaces. Storage uses top-left tile order while
// gl_FragCoord is bottom-left. Only the list lookup flips its pixel Y; material,
// fog and contact sampling retain their established ES conventions.
#if defined(EVANS_TILED_DEFERRED_SURFACE)
precision highp float;
precision highp int;
#ifdef EVANS_VERTEX_STAGE
// Depth capture and material replay require identical raster positions.

layout(location = 0) in vec3 InPosition;
layout(location = 1) in vec3 InNormal;
layout(location = 2) in vec4 InColor;
layout(location = 3) in vec2 InTexCoord;
uniform mat4 World, NormalWorld, ViewProjection;
out vec3 WorldPosition, WorldNormal;
out vec4 VertexColor;
out vec2 TexCoord;
void main()
{
#ifdef EVANS_TILED_DEFERRED_LIGHTING
    TexCoord = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(TexCoord * 2.0 - 1.0, 0.0, 1.0);
    WorldPosition = WorldNormal = vec3(0.0);
    VertexColor = vec4(1.0);
#else
    const float NormalFloor = 1.0e-12, HomogeneousFloor = 1.0e-7;
    const float SrgbThreshold = 0.04045, SrgbLinearDivisor = 12.92;
    const float SrgbOffset = 0.055, SrgbScale = 1.055, SrgbExponent = 2.4;
    vec4 world = World * vec4(InPosition, 1.0);
    vec4 clip = ViewProjection * world;
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    WorldPosition = world.xyz / max(abs(world.w), HomogeneousFloor);
    vec3 normal = mat3(NormalWorld) * InNormal;
    float squared = dot(normal, normal);
    WorldNormal = squared > NormalFloor ? normal * inversesqrt(squared) : vec3(0.0, 1.0, 0.0);
    vec3 encoded = clamp(InColor.rgb, 0.0, 1.0);
    vec3 low = encoded / SrgbLinearDivisor, high = pow((encoded + SrgbOffset) / SrgbScale, vec3(SrgbExponent));
    VertexColor = vec4(mix(high, low, lessThanEqual(encoded, vec3(SrgbThreshold))), InColor.a);
    TexCoord = vec2(InTexCoord.x, 1.0 - InTexCoord.y);
#endif
    CullWireFace();
}
#else
#ifndef EVANS_TILED_DEFERRED_FILTER
#define EVANS_TILED_DEFERRED_FILTER 0
#endif
const int PHONG_RECEIVER = 0, FLAT_RECEIVER = 1, PBR_RECEIVER = 3, TOON_RECEIVER = 4;
// Karis' smooth finite-radius window; Filament, Punctual lights.
// Explicit highp also permits this helper before either stage's declarations.
#ifndef EVANS_SPOT_CONE_WINDOW
#define EVANS_SPOT_CONE_WINDOW
// Smooth punctual cone attenuation; directions point from the emitter outward.
highp float SpotConeWindow(highp float kind, highp vec3 emission, highp vec3 toLight, highp vec2 cone)
{
    if (kind < 2.5 || kind > 3.5)
    {
        return 1.0;
    }
    highp float cosine =
        -dot(emission, toLight) * inversesqrt(max(dot(emission, emission) * dot(toLight, toLight), 1.0e-20));
    if (cone.x == cone.y)
    {
        return cosine >= cone.y ? 1.0 : 0.0;
    }
    highp float weight = clamp((cosine - cone.y) / (cone.x - cone.y), 0.0, 1.0);
    return weight * weight;
}
#endif

highp float LightRangeWindow(highp vec3 towardEmitter, highp float range)
{
    if (range == 0.0)
    {
        return 1.0;
    }
    highp vec3 absoluteOffset = abs(towardEmitter);
    if (max(max(absoluteOffset.x, absoluteOffset.y), absoluteOffset.z) >= range)
    {
        return 0.0;
    }
    highp vec3 relativeOffset = towardEmitter / range;
    highp float squaredDistance = dot(relativeOffset, relativeOffset);
    highp float fade = max(1.0 - squaredDistance * squaredDistance, 0.0);
    return fade * fade;
}

const int MaximumLights = 4, MaximumCascades = 4, MaximumProjections = 5;
const int DirectionalLight = 0, PointLight = 1;
const float Pi = 3.14159265358979323846;
const float NormalEpsilon = 1.0e-12, HomogeneousEpsilon = 1.0e-7;
const float HalfRadianceLimit = 65504.0, TexelCenter = 0.5;
const float MaximumMapFraction = 0.25, ShadowOpacity = 0.55;
const float ConstantBias = 0.00035, SlopeBias = 0.00060, MaximumBias = 0.0045, MinimumBiasCosine = 0.15;
uniform vec4 ShadowFiltering;
#if EVANS_TILED_DEFERRED_FILTER == 2
uniform vec4 PCSSProjection[MaximumProjections], PCSSEmitterLimits;
uniform uvec4 PCSSSamplesMaps;
#elif EVANS_TILED_DEFERRED_FILTER == 3
uniform vec4 MomentDepthEncoding[MaximumProjections], MomentSettings;
uniform uvec4 MomentOptions;
#endif
struct LightConstants
{
    vec4 PositionType;
    vec4 DirectionIntensity;
    vec4 ColorCastShadows;
    vec4 AreaSizePadding;
};
layout(std430, binding = 0) readonly buffer CompleteLights
{
    LightConstants Lights[];
};
layout(std430, binding = 1) readonly buffer TileRecords
{
    uvec4 Headers[];
};
layout(std430, binding = 2) readonly buffer TileEntries
{
    uint Entries[];
};
uniform uvec4 ForwardLightLayout;  // count, scene shadow index, mode, per-list capacity
uniform uvec4 ForwardSurfaceTiles; // tile side, columns, viewport width, viewport height
uniform vec4 CameraLightCount, ShadingParameters;
uniform mat4 LightViewProjection;
uniform mat4 CascadeLightMatrices[MaximumCascades];
uniform vec4 CascadeFarDistances, CascadeBlendStarts, CascadeEyeDepthPlane, CascadeParameters;
uniform highp sampler2D ShadowMap;
in vec3 WorldPosition, WorldNormal;
in vec4 VertexColor;
in vec2 TexCoord;

uniform highp sampler2D DiffuseMap, NormalMap, OpacityMap;
uniform vec4 PipelineColor, MaterialDiffuseColor, MaterialAmbientColor, MaterialSpecularColor, MaterialEmissiveColor;
uniform vec4 MaterialParameters, AmbientColorStrength, RenderParameters, TextureFlags;
#include "SurfaceFog.glsl"
layout(location = 0) out vec4 OutColor;
#ifdef EVANS_WEIGHTED_TRANSPARENCY
uniform vec4 TransparencyWeights;
layout(location = 1) out float OutRevealage;
#endif
uniform highp sampler2D CascadeDepth0, CascadeDepth1, CascadeDepth2, CascadeDepth3;
uniform highp sampler2DArray ContactVisibility;
uniform int ContactEnabled, ContactSample;
// Combine raw contact visibility with the primary map before applying shadow
// strength once. ES image coordinates and the current sample layer stay native.
float ContactShadow(float primary, float strength)
{
    if (ContactEnabled == 0)
    {
        return primary;
    }
    float contact = texelFetch(ContactVisibility, ivec3(ivec2(gl_FragCoord.xy), ContactSample), 0).r;
    return mix(1.0 - strength, primary, contact);
}
vec3 UnitVector(vec3 value, vec3 fallback)
{
    float squared = dot(value, value);
    return squared > NormalEpsilon ? value * inversesqrt(squared) : fallback;
}
#if EVANS_TILED_DEFERRED_FILTER == 3
vec4 MomentTexel(highp sampler2D image, ivec2 pixel)
{
    ivec2 size = textureSize(image, 0);
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, size)))
    {
        return vec4(1.0);
    }
    return texelFetch(image, ivec2(pixel.x, size.y - 1 - pixel.y), 0).rgba;
}
vec4 FilteredMoment(highp sampler2D image, vec2 uv)
{
    vec2 pixel = uv * vec2(textureSize(image, 0)) - TexelCenter;
    ivec2 lower = ivec2(floor(pixel));
    vec2 weight = fract(pixel);
    vec4 top = mix(MomentTexel(image, lower), MomentTexel(image, lower + ivec2(1, 0)), weight.x);
    vec4 bottom = mix(MomentTexel(image, lower + ivec2(0, 1)), MomentTexel(image, lower + ivec2(1)), weight.x);
    return mix(top, bottom, weight.y);
}
float EvaluateMoments(highp sampler2D image, int projectionIndex, vec4 clip, float bias)
{
    if (clip.w <= HomogeneousEpsilon || (MomentOptions.x & (1u << uint(projectionIndex))) == 0u)
    {
        return 1.0;
    }
    vec3 projected = clip.xyz / clip.w;
    vec2 uv = vec2(projected.x + 1.0, 1.0 - projected.y) * 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    float receiver = dot(MomentDepthEncoding[projectionIndex].xyz, vec3(clip.zw, 1.0));
    vec4 moments = FilteredMoment(image, uv);
    return MomentShadowVisibility(moments, receiver - bias, MomentSettings.x, MomentSettings.y,
                                  MomentDepthEncoding[projectionIndex].w);
}
float CascadeShadow(int cascade, vec3 world, float bias)
{
    if (cascade >= int(CascadeParameters.z))
    {
        return 1.0;
    }
    vec4 clip = CascadeLightMatrices[cascade] * vec4(world, 1.0);
    if (cascade == 0)
    {
        return EvaluateMoments(CascadeDepth0, 1, clip, bias);
    }
    if (cascade == 1)
    {
        return EvaluateMoments(CascadeDepth1, 2, clip, bias);
    }
    if (cascade == 2)
    {
        return EvaluateMoments(CascadeDepth2, 3, clip, bias);
    }
    return EvaluateMoments(CascadeDepth3, 4, clip, bias);
}
float LightVisibility(vec3 world, float bias, bool cascaded)
{
    if (!cascaded)
    {
        return EvaluateMoments(ShadowMap, 0, LightViewProjection * vec4(world, 1.0), bias);
    }
    float eyeDistance = dot(CascadeEyeDepthPlane, vec4(world, 1.0));
    if (eyeDistance < CascadeParameters.x || eyeDistance > CascadeParameters.y)
    {
        return 1.0;
    }
    int cascade = 0;
    while (cascade + 1 < int(CascadeParameters.z) && eyeDistance > CascadeFarDistances[cascade])
    {
        ++cascade;
    }
    float visibility = CascadeShadow(cascade, world, bias);
    float overlap = CascadeFarDistances[cascade] - CascadeBlendStarts[cascade];
    if (overlap > 0.0 && eyeDistance >= CascadeBlendStarts[cascade])
    {
        visibility = mix(visibility, CascadeShadow(cascade + 1, world, bias),
                         clamp((eyeDistance - CascadeBlendStarts[cascade]) / overlap, 0.0, 1.0));
    }
    return visibility;
}

#else
#if EVANS_TILED_DEFERRED_FILTER == 2
float TopLeftDepth(highp sampler2D image, ivec2 location)
{
    ivec2 extent = textureSize(image, 0);
    if (any(lessThan(location, ivec2(0))) || any(greaterThanEqual(location, extent)))
    {
        return 1.0;
    }
    return texelFetch(image, ivec2(location.x, extent.y - 1 - location.y), 0).r;
}
float Comparison(highp sampler2D image, ivec2 location, float receiver)
{
    return receiver <= TopLeftDepth(image, location) ? 1.0 : 0.0;
}
float BilinearVisibility(highp sampler2D image, vec2 uv, float receiver)
{
    vec2 footprint = uv * vec2(textureSize(image, 0)) - TexelCenter;
    ivec2 first = ivec2(floor(footprint));
    vec2 weight = fract(footprint);
    float upper = mix(Comparison(image, first, receiver), Comparison(image, first + ivec2(1, 0), receiver), weight.x);
    float lower =
        mix(Comparison(image, first + ivec2(0, 1), receiver), Comparison(image, first + ivec2(1), receiver), weight.x);
    return mix(upper, lower, weight.y);
}
float LightAxisDistance(float depth, vec4 metric)
{
    if (metric.x == 0.0)
    {
        return depth * metric.y;
    }
    return 1.0 / mix(1.0 / metric.x, 1.0 / metric.y, depth);
}
vec2 DiskLocation(uint index, uint count)
{
    const float GoldenAngle = Pi * (3.0 - sqrt(5.0));
    float angle = GoldenAngle * float(index);
    float radius = sqrt((float(index) + TexelCenter) / float(count));
    return radius * vec2(cos(angle), sin(angle));
}
vec2 ShadowFootprint(float radius, vec2 plane, vec2 resolution, float requestedLimit)
{
    vec2 projected = radius / plane;
    float span = max(projected.x * resolution.x, projected.y * resolution.y);
    float limit = min(requestedLimit, min(resolution.x, resolution.y) * MaximumMapFraction);
    return span > limit ? projected * (limit / span) : projected;
}
float EvaluatePCSS(highp sampler2D image, int projectionIndex, vec4 clip, float bias)
{
    if (clip.w <= HomogeneousEpsilon || (PCSSSamplesMaps.z & (1u << uint(projectionIndex))) == 0u)
    {
        return 1.0;
    }
    vec3 projected = clip.xyz / clip.w;
    vec2 center = vec2(projected.x + 1.0, 1.0 - projected.y) * 0.5;
    if (any(lessThan(center, vec2(0.0))) || any(greaterThan(center, vec2(1.0))) || projected.z < 0.0 ||
        projected.z > 1.0)
    {
        return 1.0;
    }
    vec4 metric = PCSSProjection[projectionIndex];
    vec2 resolution = vec2(textureSize(image, 0));
    bool perspective = metric.x > 0.0;
    float lightSize = perspective ? PCSSEmitterLimits.x : PCSSEmitterLimits.y;
    float comparisonDepth = projected.z - bias;
    if (lightSize == 0.0)
    {
        return Comparison(image, ivec2(floor(center * resolution)), comparisonDepth);
    }
    float receiverDistance = LightAxisDistance(projected.z, metric);
    float searchRadius =
        perspective ? lightSize * (receiverDistance - metric.x) / receiverDistance : lightSize * receiverDistance;
    vec2 searchFootprint = ShadowFootprint(searchRadius, metric.zw, resolution, PCSSEmitterLimits.z);
    float distanceSum = 0.0;
    uint blockerCount = 0u;
    for (uint index = 0u; index < PCSSSamplesMaps.x; ++index)
    {
        vec2 uv = center + DiskLocation(index, PCSSSamplesMaps.x) * searchFootprint;
        float blocker = TopLeftDepth(image, ivec2(floor(uv * resolution)));
        if (blocker < comparisonDepth)
        {
            distanceSum += LightAxisDistance(blocker, metric);
            ++blockerCount;
        }
    }
    if (blockerCount == 0u)
    {
        return 1.0;
    }
    float blockerDistance = distanceSum / float(blockerCount);
    float separation = max(receiverDistance - blockerDistance, 0.0);
    float filterRadius = lightSize * separation;
    if (perspective)
    {
        filterRadius *= metric.x / (blockerDistance * receiverDistance);
    }
    vec2 filterFootprint = ShadowFootprint(filterRadius, metric.zw, resolution, PCSSEmitterLimits.w);
    float visibility = 0.0;
    for (uint index = 0u; index < PCSSSamplesMaps.y; ++index)
    {
        visibility += BilinearVisibility(image, center + DiskLocation(index, PCSSSamplesMaps.y) * filterFootprint,
                                         comparisonDepth);
    }
    return visibility / float(PCSSSamplesMaps.y);
}
#else
float FixedCompare(highp sampler2D image, ivec2 pixel, float receiver)
{
    ivec2 size = textureSize(image, 0);
    pixel = clamp(pixel, ivec2(0), size - 1);
    return receiver <= texelFetch(image, ivec2(pixel.x, size.y - 1 - pixel.y), 0).r ? 1.0 : 0.0;
}
float EvaluatePCSS(highp sampler2D image, int projectionIndex, vec4 clip, float bias)
{
    if (clip.w <= HomogeneousEpsilon)
    {
        return 1.0;
    }
    vec3 projected = clip.xyz / clip.w;
    vec2 uv = vec2(projected.x + 1.0, 1.0 - projected.y) * 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    vec2 dimensions = vec2(textureSize(image, 0));
    float receiver = projected.z - bias;
    if (ShadowFiltering.x == 0.0)
    {
        return FixedCompare(image, ivec2(floor(uv * dimensions)), receiver);
    }
    vec2 texel = uv * dimensions - TexelCenter, fraction = fract(texel);
    ivec2 base = ivec2(floor(texel));
    float sum = 0.0;
    for (int y = -int(ShadowFiltering.x); y <= int(ShadowFiltering.x); ++y)
    {
        for (int x = -int(ShadowFiltering.x); x <= int(ShadowFiltering.x); ++x)
        {
            ivec2 p = base + ivec2(x, y);
            float top =
                mix(FixedCompare(image, p, receiver), FixedCompare(image, p + ivec2(1, 0), receiver), fraction.x);
            float bottom =
                mix(FixedCompare(image, p + ivec2(0, 1), receiver), FixedCompare(image, p + 1, receiver), fraction.x);
            sum += mix(top, bottom, fraction.y);
        }
    }
    return sum / ShadowFiltering.y;
}
#endif
float CascadeShadow(int cascade, vec3 world, float bias)
{
    if (cascade >= int(CascadeParameters.z))
    {
        return 1.0;
    }
    vec4 clip = CascadeLightMatrices[cascade] * vec4(world, 1.0);
    if (cascade == 0)
    {
        return EvaluatePCSS(CascadeDepth0, 1, clip, bias);
    }
    if (cascade == 1)
    {
        return EvaluatePCSS(CascadeDepth1, 2, clip, bias);
    }
    if (cascade == 2)
    {
        return EvaluatePCSS(CascadeDepth2, 3, clip, bias);
    }
    return EvaluatePCSS(CascadeDepth3, 4, clip, bias);
}
float LightVisibility(vec3 world, float bias, bool cascaded)
{
    if (!cascaded)
    {
        return EvaluatePCSS(ShadowMap, 0, LightViewProjection * vec4(world, 1.0), bias);
    }
    float eyeDistance = dot(CascadeEyeDepthPlane, vec4(world, 1.0));
    if (eyeDistance < CascadeParameters.x || eyeDistance > CascadeParameters.y)
    {
        return 1.0;
    }
    int cascade = 0;
    while (cascade + 1 < int(CascadeParameters.z) && eyeDistance > CascadeFarDistances[cascade])
    {
        ++cascade;
    }
    float visibility = CascadeShadow(cascade, world, bias);
    float overlap = CascadeFarDistances[cascade] - CascadeBlendStarts[cascade];
    if (overlap > 0.0 && eyeDistance >= CascadeBlendStarts[cascade])
    {
        visibility = mix(visibility, CascadeShadow(cascade + 1, world, bias),
                         clamp((eyeDistance - CascadeBlendStarts[cascade]) / overlap, 0.0, 1.0));
    }
    return visibility;
}

#endif
// Virtual receiver metadata occupies the exclusive cascade uniforms. Directory
// rows are uploaded verbatim; only rasterized atlas depth needs an ES Y flip.
// Filtering compares each logical corner after independent ancestor lookup.
#define EVANS_VIRTUAL_RECEIVER_DATA 1
#include "VirtualShadowReceiver.glsl"
#undef EVANS_VIRTUAL_RECEIVER_DATA

// Resolve the receiver plane before entering a varying light-list loop.
vec3 VirtualReceiverData(vec3 position)
{
    if (ShadowFiltering.z == 0.0)
    {
        return vec3(0.0, 0.0, 0.0);
    }
    vec4 light = CascadeLightMatrices[0] * vec4(position, 1.0);
    vec2 uv = light.xy / max(light.w, CascadeEyeDepthPlane.w) * vec2(0.5, -0.5);
    float footprint = max(length(dFdx(uv)) * CascadeEyeDepthPlane.y, length(dFdy(uv)) * CascadeEyeDepthPlane.z) *
                      CascadeFarDistances.x;
    return vec3(VirtualReceiverGradient(uv, light.z / max(light.w, CascadeEyeDepthPlane.w)),
                clamp(floor(log2(max(1.0, footprint)) + CascadeEyeDepthPlane.x), 0.0, CascadeFarDistances.z - 1.0));
}

float SurfaceShadow(vec3 position, vec3 normal, vec3 towardLight, vec3 receiverData)
{
    if (ShadowRayEnabled())
    {
        return 1.0 - ShadowOpacity * (1.0 - ShadowRayVisibility(position, normal, towardLight));
    }
    float cosine = max(dot(UnitVector(normal, vec3(0.0, 1.0, 0.0)), UnitVector(towardLight, vec3(0.0, 1.0, 0.0))), 0.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, MinimumBiasCosine);
    float bias = min(ConstantBias + slope * SlopeBias, MaximumBias);
    if (ShadowFiltering.z != 0.0)
    {
        return 1.0 - ShadowOpacity * (1.0 - VirtualVisibility(position, bias, receiverData));
    }
    return 1.0 - ShadowOpacity * (1.0 - LightVisibility(position, bias, CascadeParameters.z > 0.0));
}
struct Material
{
    vec3 Position, Normal, EyeDirection, Diffuse, Specular;
    float Roughness, Metallic, Shininess, Bands;
    int Model;
    vec3 VirtualReceiver;
};
vec3 ReflectSample(Material material, vec3 towardLight, vec3 radiance)
{
    const float RoughnessFloor = 0.045, DistributionFloor = 1.0e-12, DenominatorFloor = 1.0e-6;
    const float DielectricF0 = 0.04, SchlickExponent = 5.0, HighlightThreshold = 0.5;
    const float MaximumBands = 16.0;
    if (dot(towardLight, towardLight) <= NormalEpsilon)
    {
        return vec3(0.0);
    }
    vec3 light = UnitVector(towardLight, material.Normal);
    vec3 halfway = UnitVector(light + material.EyeDirection, material.Normal);
    float nl = clamp(dot(material.Normal, light), 0.0, 1.0), nh = clamp(dot(material.Normal, halfway), 0.0, 1.0);
    if (material.Model == PBR_RECEIVER)
    {
        float nv = clamp(dot(material.Normal, material.EyeDirection), 0.0, 1.0);
        if (nl == 0.0 || nv == 0.0)
        {
            return vec3(0.0);
        }
        float vh = clamp(dot(material.EyeDirection, halfway), 0.0, 1.0);
        float roughness = clamp(material.Roughness, RoughnessFloor, 1.0);
        float alpha = roughness * roughness, variance = alpha * alpha;
        float denominator = 1.0 + (variance - 1.0) * nh * nh;
        float distribution = variance / max(Pi * denominator * denominator, DistributionFloor);
        float smithEye = 2.0 * nv / max(nv + sqrt(variance + (1.0 - variance) * nv * nv), DenominatorFloor);
        float smithLight = 2.0 * nl / max(nl + sqrt(variance + (1.0 - variance) * nl * nl), DenominatorFloor);
        vec3 f0 = mix(vec3(DielectricF0), clamp(material.Diffuse, 0.0, 1.0), material.Metallic);
        vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - vh, SchlickExponent);
        vec3 diffuse = material.Diffuse * (1.0 - fresnel) * (1.0 - material.Metallic) / Pi;
        vec3 specular = (fresnel * MicrofacetEnergyCompensation(f0, nv, roughness)) * distribution * smithEye *
                        smithLight / max(4.0 * nl * nv, DenominatorFloor);
        if (UsesSurfaceLobes())
        {
            LobeResponse layers =
                EvaluateSurfaceLobes(material.Normal, material.EyeDirection, light, material.Diffuse, f0,
                                     material.Roughness, material.Metallic, PixelCoatSheen, PixelAnisotropy);
            diffuse = material.Diffuse * layers.Diffuse;
            specular = layers.Specular;
        }
        return radiance * nl * (diffuse + specular);
    }
    float specular = nl > 0.0 ? pow(nh, max(material.Shininess, 1.0)) : 0.0;
    if (material.Model == TOON_RECEIVER)
    {
        float bands = clamp(round(material.Bands), 2.0, MaximumBands);
        return radiance * (material.Diffuse * ToonResponse(nl, bands) + material.Specular * ToonHighlight(specular));
    }
    return radiance * (material.Diffuse * nl + material.Specular * specular);
}
#include "LTCAreaLight.glsl"

vec3 ShadeLight(Material material, int index, bool shadows, int shadowIndex)
{
    const float DistanceFloor = 1.0e-6, ParallelAxis = 0.999;
    const int RectangleAxisSamples = 2;
    const float RectangleWeight = 1.0 / float(RectangleAxisSamples * RectangleAxisSamples);
    // Member loads avoid ANGLE's whole-struct SSBO lowering issue.
    LightConstants light;
    light.PositionType = Lights[index].PositionType;
    light.DirectionIntensity = Lights[index].DirectionIntensity;
    light.ColorCastShadows = Lights[index].ColorCastShadows;
    light.AreaSizePadding = Lights[index].AreaSizePadding;
    int type = int(light.PositionType.w + 0.5);
    vec3 direction =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - material.Position;
    float visibility = shadows && index == shadowIndex && light.ColorCastShadows.w > 0.5
                           ? SurfaceShadow(material.Position, material.Normal, direction, material.VirtualReceiver)
                           : 1.0;
    if (light.ColorCastShadows.w > 1.5)
    {
        visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, material.Position, material.Normal,
                                            direction, shadows);
    }
    if (index == shadowIndex && light.ColorCastShadows.w > 0.5)
    {
        visibility = ContactShadow(visibility, ShadowOpacity);
    }
    vec3 radiance = max(light.ColorCastShadows.rgb, vec3(0.0)) * max(light.DirectionIntensity.w, 0.0) * visibility;
    if (type == DirectionalLight)
    {
        return ReflectSample(material, direction, radiance);
    }
    if ((type == PointLight || int(type) == 3))
    {
        return ReflectSample(material, direction,
                             radiance *
                                 (LightRangeWindow(direction, light.AreaSizePadding.z) *
                                  SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, direction,
                                                 light.AreaSizePadding.xy)) /
                                 max(dot(direction, direction), DistanceFloor));
    }
    vec3 emission = UnitVector(light.DirectionIntensity.xyz, vec3(0.0, -1.0, 0.0));
    vec3 helper = abs(emission.y) < ParallelAxis ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = UnitVector(cross(helper, emission), vec3(1.0, 0.0, 0.0));
    vec3 bitangent = UnitVector(cross(emission, tangent), vec3(0.0, 0.0, 1.0));
    vec3 result = vec3(0.0);
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    if (material.Model == 3 && light.AreaSizePadding.w > 0.0 && !UsesSurfaceLobes() &&
        fract(light.AreaSizePadding.w) > 0.25)
    {
        vec3 ltcDiffuse, ltcSpecular;
        LTCEvaluate(light.PositionType.xyz - material.Position, emission, tangent * (0.5 * light.AreaSizePadding.x),
                    bitangent * (0.5 * light.AreaSizePadding.y), material.Normal, material.EyeDirection,
                    material.Roughness, material.Metallic,
                    mix(clamp(material.Specular, 0.0, 1.0), clamp(material.Diffuse, 0.0, 1.0), material.Metallic),
                    ltcDiffuse, ltcSpecular);
        return radiance * LightRangeWindow(light.PositionType.xyz - material.Position, light.AreaSizePadding.z) *
               (material.Diffuse * ltcDiffuse + ltcSpecular);
    }
    bool physicalEmitter = light.AreaSizePadding.w > 0.0;
    int emitterGrid = physicalEmitter ? int(clamp(light.AreaSizePadding.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                      : RectangleAxisSamples;
    float emitterSampleWeight = (physicalEmitter ? abs(light.AreaSizePadding.x * light.AreaSizePadding.y) : 1.0) /
                                float(emitterGrid * emitterGrid);
    for (int row = 0; row < emitterGrid; ++row)
    {
        for (int column = 0; column < emitterGrid; ++column)
        {
            vec2 offset =
                ((vec2(column, row) + TexelCenter) / float(emitterGrid) - TexelCenter) * light.AreaSizePadding.xy;
            vec3 delta = light.PositionType.xyz + tangent * offset.x + bitangent * offset.y - material.Position;
            float squared = max(dot(delta, delta), DistanceFloor);
            float emitterCosine = max(dot(emission, -delta * inversesqrt(squared)), 0.0);
            result += ReflectSample(material, delta,
                                    radiance * (emitterSampleWeight * emitterCosine *
                                                (LightRangeWindow(delta, light.AreaSizePadding.z) *
                                                 SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                                                delta, light.AreaSizePadding.xy)) /
                                                squared));
        }
    }
    return result;
}
vec3 SurfaceNormal()
{
    const float UvDeterminantFloor = 1.0e-10, ParallelAxis = 0.999;
    vec3 normal = UnitVector(WorldNormal, vec3(0.0, 1.0, 0.0));
    if (int(TextureFlags.w) == FLAT_RECEIVER)
    {
        normal = UnitVector(cross(dFdx(WorldPosition), dFdy(WorldPosition)), normal);
        if (dot(normal, WorldNormal) < 0.0)
        {
            normal = -normal;
        }
    }
    if (!gl_FrontFacing)
    {
        normal = -normal;
    }
    if (int(TextureFlags.w) != FLAT_RECEIVER && TextureFlags.y > 0.5)
    {
        vec3 dx = dFdx(WorldPosition), dy = dFdy(WorldPosition);
        vec2 tx = dFdx(TexCoord), ty = dFdy(TexCoord);
        float determinant = tx.x * ty.y - tx.y * ty.x;
        if (abs(determinant) >= UvDeterminantFloor)
        {
            vec3 tangent = (dx * ty.y - dy * tx.y) / determinant;
            vec3 sourceBitangent = (dy * tx.x - dx * ty.x) / determinant;
            vec3 helper = abs(normal.y) < ParallelAxis ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
            tangent = UnitVector(tangent - normal * dot(normal, tangent),
                                 UnitVector(cross(helper, normal), vec3(1.0, 0.0, 0.0)));
            float handedness = dot(cross(normal, tangent), sourceBitangent) < 0.0 ? -1.0 : 1.0;
            vec3 bitangent = UnitVector(cross(normal, tangent) * handedness, vec3(0.0, 0.0, 1.0));
            vec3 mapped = EVSample(NormalMap, TexCoord, float(TextureFlags.y)).xyz * 2.0 - 1.0;
            if (float(TextureFlags.w) == ToonShadingModel)
            {
                mapped = mix(vec3(0.0, 0.0, 1.0), mapped, ToonNormalStrength);
            }
            normal = UnitVector(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
        }
    }
    return normal;
}
vec3 LinearColor(vec3 encoded)
{
    const float LinearThreshold = 0.04045, LinearDivisor = 12.92, Offset = 0.055, PowerScale = 1.055, Power = 2.4;
    vec3 low = encoded / LinearDivisor, high = pow((encoded + Offset) / PowerScale, vec3(Power));
    return mix(high, low, lessThanEqual(encoded, vec3(LinearThreshold)));
}

// Overflow restores the full loop; total counts never become truncated light counts.
uvec2 SelectLightSpan(out bool indexed)
{
    uvec2 span = uvec2(0u, ForwardLightLayout.x);
    indexed = false;
    if (ForwardLightLayout.z != 0u)
    {
        uvec2 pixel = min(uvec2(gl_FragCoord.xy), ForwardSurfaceTiles.zw - 1u);
        pixel.y = ForwardSurfaceTiles.w - 1u - pixel.y;
        uvec2 tile = pixel / ForwardSurfaceTiles.x;
        uvec4 header = Headers[tile.y * ForwardSurfaceTiles.y + tile.x];
        uvec2 candidate = ForwardLightLayout.z == 1u ? header.xy : header.zw;
        if (candidate.y <= ForwardLightLayout.w)
        {
            indexed = true;
            span = candidate;
        }
    }
    return span;
}
vec4 ShadeSurface()
{
    vec4 diffuseSample = TextureFlags.x > 0.5 ? EVSample(DiffuseMap, TexCoord, float(TextureFlags.x)) : vec4(1.0);
    if (float(TextureFlags.w) == ToonShadingModel && float(TextureFlags.x) > 0.5)
    {
        diffuseSample.rgb =
            ToonTextureColor(DiffuseMap, TexCoord, dFdx(TexCoord), dFdy(TexCoord), float(TextureFlags.x));
    }
    vec3 surfaceMap = TextureFlags.z > 0.5 ? EVSample(OpacityMap, TexCoord, float(TextureFlags.z)).rgb : vec3(1, 1, 1);
    vec2 roughnessMetallic = ShadingParameters.xy;
    if ((uint(TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= surfaceMap.gb;
    }
    if (float(TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x =
            ToksvigRoughness(roughnessMetallic.x, EVSample(NormalMap, TexCoord, float(TextureFlags.y)).xyz * 2.0 - 1.0);
    }
    float opacitySample = surfaceMap.r;
    float opacity = clamp(VertexColor.a * MaterialParameters.y * diffuseSample.a * opacitySample, 0.0, 1.0);
    if (MaterialParameters.z > 0.0 && opacity < MaterialParameters.z)
    {
        discard;
    }
    // Rasterize the same triangle depth as the fill; keep a pixel-width edge.
    if (RenderParameters.y > 1.0 && RenderParameters.y < 1.5)
    {
        vec3 wireBary = VertexColor.rgb;
        vec3 wireDx = dFdx(wireBary), wireDy = dFdy(wireBary);
        vec3 wireDistance = wireBary / max(sqrt(wireDx * wireDx + wireDy * wireDy), vec3(1.0e-8));
        if (min(wireDistance.x, min(wireDistance.y, wireDistance.z)) > 0.75)
        {
            discard;
        }
    }
    if (RenderParameters.y > 0.5)
    {
        return vec4(ApplySurfaceFog(LinearColor(clamp(PipelineColor.rgb, 0.0, 1.0))), opacity);
    }
    vec3 base = ToonAlbedo(VertexColor.rgb * max(PipelineColor.rgb, vec3(0.0)) * max(diffuseSample.rgb, vec3(0.0)),
                           float(TextureFlags.w));
    Material material;
    material.Position = WorldPosition;
    material.VirtualReceiver = VirtualReceiverData(material.Position);
    material.Normal = SurfaceNormal();
    PixelCoatSheen = CoatSheen;
    PixelAnisotropy = PackSurfaceAnisotropy(material.Normal, dFdx(WorldPosition), dFdy(WorldPosition), dFdx(TexCoord),
                                            dFdy(TexCoord), Anisotropy);
    material.EyeDirection = UnitVector(CameraLightCount.xyz - WorldPosition, material.Normal);
    material.Diffuse = base * max(MaterialDiffuseColor.rgb, vec3(0.0));
    material.Specular = max(MaterialSpecularColor.rgb, vec3(0.0));
    material.Roughness = roughnessMetallic.x;
    material.Metallic = clamp(roughnessMetallic.y, 0.0, 1.0);
    material.Shininess = MaterialParameters.x;
    material.Bands = ShadingParameters.z;
    material.Model = int(TextureFlags.w);
    vec3 color = ToonAmbient(base * max(MaterialDiffuseColor.rgb, vec3(0.0)),
                             base * max(MaterialAmbientColor.rgb, vec3(0.0)) *
                                 max(AmbientColorStrength.rgb, vec3(0.0)) * max(AmbientColorStrength.w, 0.0),
                             float(TextureFlags.w));
    if (material.Model == PBR_RECEIVER)
    {
        color *= 1.0 - material.Metallic;
    }
    color += max(MaterialEmissiveColor.rgb, vec3(0.0));
    bool indexed;
    uvec2 span = SelectLightSpan(indexed);
    for (uint offset = 0u; offset < span.y; ++offset)
    {
        uint index = indexed ? Entries[span.x + offset] : offset;
        color += ShadeLight(material, int(index), RenderParameters.x > 0.5, int(ForwardLightLayout.y));
    }

    color += material.Diffuse *
             (material.Model == PBR_RECEIVER ? (1.0 - LumenDielectricReflectance) * (1.0 - material.Metallic) : 1.0) *
             LumenTranslucentIrradiance(material.Position, material.Normal);
    color = max(ApplySurfaceFog(color), vec3(0.0));
    color = ShadingParameters.w > 0.5 ? min(color, vec3(HalfRadianceLimit))
                                      : clamp(color / max(1.0, max(color.r, max(color.g, color.b))), 0.0, 1.0);
    return vec4(color, opacity);
}
#if defined(EVANS_TILED_DEFERRED_LIGHTING)
uniform mat4 InverseViewProjection;
uniform vec4 BackgroundColor;
uniform uvec4 LightingOptions;
#ifdef EVANS_MULTISAMPLE
uniform int LightingSample;
uniform vec4 SampleLocation;
uniform highp sampler2DMS DiffuseOpacity, NormalRoughness, SpecularShininess, AmbientMetallic, EmissionColor,
    SceneDepth;
uniform highp sampler2DMS CoatSheenImage, AnisotropyImage;
#else
uniform highp sampler2D DiffuseOpacity, NormalRoughness, SpecularShininess, AmbientMetallic, EmissionColor, SceneDepth;
uniform highp sampler2D CoatSheenImage, AnisotropyImage;
#endif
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
    return texelFetch(SceneDepth, pixel, int(sampleIndex)).r;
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
    vec4 world = InverseViewProjection * vec4((coordinate * 2.0 - 1.0), depth, 1.0);
    vec4 light = CascadeLightMatrices[0] * vec4(world.xyz / world.w, 1.0);
    vec3 projected = light.xyz / max(light.w, CascadeEyeDepthPlane.w);
    return vec3(projected.xy * vec2(0.5, -0.5) + 0.5, projected.z);
}
vec3 DeferredVirtualReceiverData(vec2 coordinate, float depth, uint sampleIndex)
{
    if (ShadowFiltering.z == 0.0)
    {
        return vec3(0.0);
    }
#if defined(EVANS_MULTISAMPLE)
    uvec2 size = uvec2(textureSize(SceneDepth));
#else
    uvec2 size = uvec2(textureSize(SceneDepth, 0));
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
    float footprint =
        max(length(x.xy * CascadeEyeDepthPlane.y), length(y.xy * CascadeEyeDepthPlane.z)) * CascadeFarDistances.x;
    float mip = clamp(floor(log2(max(1.0, footprint)) + CascadeEyeDepthPlane.x), 0.0, CascadeFarDistances.z - 1.0);
    return vec3(gradient, mip);
}

void main()
{
#if !defined(EVANS_MULTISAMPLE)
    if (!EVRateLeader(ivec2(gl_FragCoord.xy)))
    {
        discard;
    }
#endif

    ivec2 pixel = ivec2(gl_FragCoord.xy);
#ifdef EVANS_MULTISAMPLE
    int sampleIndex = LightingSample;
    vec2 uv = (vec2(pixel) + SampleLocation.xy) / vec2(textureSize(SceneDepth));
#else
    int sampleIndex = 0;
    vec2 uv = TexCoord;
#endif
    vec4 normal = texelFetch(NormalRoughness, pixel, sampleIndex);
    vec4 diffuse = texelFetch(DiffuseOpacity, pixel, sampleIndex);
    vec3 emission = texelFetch(EmissionColor, pixel, sampleIndex).rgb;
    PixelCoatSheen = texelFetch(CoatSheenImage, pixel, sampleIndex);
    PixelAnisotropy = texelFetch(AnisotropyImage, pixel, sampleIndex);
    if (normal.w < 0.0)
    {
        OutColor = vec4(emission, diffuse.a);
        return;
    }
    const float ClearDepth = 1.0;
    float depth = texelFetch(SceneDepth, pixel, sampleIndex).r;
    if (depth >= ClearDepth)
    {
        OutColor = BackgroundColor;
        return;
    }
    vec4 specular = texelFetch(SpecularShininess, pixel, sampleIndex);
    vec4 ambient = texelFetch(AmbientMetallic, pixel, sampleIndex);
    vec4 world = InverseViewProjection * vec4(uv * 2.0 - 1.0, depth, 1.0);
    Material material;
    material.Position = world.xyz / world.w;
    material.VirtualReceiver = DeferredVirtualReceiverData(uv, depth, uint(sampleIndex));
    material.Normal = UnitVector(normal.xyz, vec3(0.0, 1.0, 0.0));
    material.EyeDirection = UnitVector(CameraLightCount.xyz - material.Position, material.Normal);
    material.Diffuse = diffuse.rgb;
    material.Specular = specular.rgb;
    material.Roughness = normal.w;
    material.Metallic = clamp(ambient.w, 0.0, 1.0);
    material.Shininess = specular.w;
    material.Bands = ShadingParameters.x;
    material.Model = int(LightingOptions.x);
    vec3 radiance = ambient.rgb + emission;
    bool indexed;
    uvec2 span = SelectLightSpan(indexed);
    for (uint ordinal = 0u; ordinal < span.y; ++ordinal)
    {
        uint light = indexed ? Entries[span.x + ordinal] : ordinal;
        radiance += ShadeLight(material, int(light), LightingOptions.y != 0u, int(ForwardLightLayout.y));
    }
    OutColor = vec4(clamp(radiance, 0.0, HalfRadianceLimit), diffuse.a);
}
#elif defined(EVANS_TILED_DEFERRED_DEPTH)
void main()
{
    float alpha = VertexColor.a * MaterialParameters.y;
    if (TextureFlags.x > 0.5)
    {
        alpha *= EVSample(DiffuseMap, TexCoord, float(TextureFlags.x)).a;
    }
    if (TextureFlags.z > 0.5)
    {
        alpha *= EVSample(OpacityMap, TexCoord, float(TextureFlags.z)).r;
    }
    if (MaterialParameters.z > 0.0 && clamp(alpha, 0.0, 1.0) < MaterialParameters.z)
    {
        discard;
    }
}
#else
void main()
{
    OutColor = ShadeSurface();
#ifdef EVANS_WEIGHTED_TRANSPARENCY
    float opacity = clamp(OutColor.a, 0.0, 1.0);
    float preference = max(1.0 - clamp(gl_FragCoord.z, 0.0, 1.0) * TransparencyWeights.z, 0.0);
    float weight =
        max(pow(opacity, TransparencyWeights.x) * pow(preference, TransparencyWeights.y), TransparencyWeights.w);
    OutRevealage = opacity;
    OutColor = vec4(OutColor.rgb * (opacity * weight), opacity * weight);
#endif
}
#endif
#endif
#else
// Independent ES 3.1 Tiled Deferred assignment; all list offsets use top-left tiles.
// Harada, McKee and Yang, "Forward+: Bringing Deferred Lighting to the Next
// Level" (2012): https://takahiroharada.github.io/forward%2B/
// Two membership bitsets feed a Blelloch exclusive scan and ordered scatter.
// Scan background: Harris, Sengupta and Owens, GPU Gems 3, Chapter 39:
// https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda
// Depth is stored bottom-left but encodes the renderer's increasing [0,1] Z.
// The supplied camera rows belong to that canonical projection, before the
// raster vertex shader converts clip Z to the ES [-W,+W] convention.
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler2DMS;

#define FORWARD_PLUS_LANES 64
layout(local_size_x = FORWARD_PLUS_LANES, local_size_y = 1, local_size_z = 1) in;
const uint LaneCount = uint(FORWARD_PLUS_LANES);
const uint WordWidth = 32u;
const uint MaximumLights = 4096u;
const uint WordCount = MaximumLights / WordWidth; // power-of-two scan tree
const uint TileSides = 4u;
const uint OpaqueDepthPlanes = TileSides;
const uint TransparentDepthPlanes = OpaqueDepthPlanes + 2u;
const uint FrustumPlanes = TransparentDepthPlanes + 2u;
const uint ListsPerTile = 2u;
const uint NegativeZeroBits = 0x80000000u; // IEEE single-precision sign bit
const float FloatEpsilon = 1.1920928955078125e-7;
const float PlaneErrorOperations = 16.0;
const float PlaneTolerance = PlaneErrorOperations * FloatEpsilon;
const float SmallestNormal = 1.1754943508222875e-38;
const float FlushOperations = 64.0;
const float FlushTolerance = FlushOperations * SmallestNormal;

struct Bound
{
    vec4 CenterRadius;
    uvec4 Flags;
};
layout(std430, binding = 0) readonly buffer LightSupport
{
    Bound Bounds[];
};
layout(std430, binding = 1) writeonly buffer TileRecords
{
    uvec4 Headers[];
};
layout(std430, binding = 2) writeonly buffer TileIndices
{
    uint Indices[];
};
uniform vec4 CameraRows[4];
uniform uvec4 ExtentAndLights; // width, height, depth samples, light count
uniform uvec4 TileLayout;      // tile side, list capacity, grid width/height
#ifdef EVANS_TILED_DEFERRED_MULTISAMPLE
uniform sampler2DMS CameraDepth;
#else
uniform sampler2D CameraDepth;
#endif

shared uint MinimumDepth, MaximumDepth;
shared vec4 Planes[FrustumPlanes], Uncertainty[FrustumPlanes];
shared uvec2 Members[WordCount], Prefix[WordCount];
shared uvec2 Totals;

float Largest(vec4 value)
{
    return max(max(value.x, value.y), max(value.z, value.w));
}
void SetBoundary(uint destination, vec4 row, float edge, float signIntoTile)
{
    float scale = max(SmallestNormal, max(Largest(abs(row)), Largest(abs(CameraRows[3]))));
    vec4 a = row / scale, w = CameraRows[3] / scale, b = edge * w;
    Planes[destination] = signIntoTile * (a - b);
    // Include original rows before subtraction and absolute NDC conversion
    // error. Relative error of the resulting plane alone misses cancellation.
    Uncertainty[destination] = PlaneTolerance * (abs(a) + abs(b) + abs(w));
}
bool Inside(uint planeIndex, vec4 center, float radius)
{
    vec4 plane = Planes[planeIndex], error = Uncertainty[planeIndex];
    vec4 products = plane * center;
    float distance = (products.x + products.y) + (products.z + products.w);
    float support = radius * length(plane.xyz);
    float allowance = dot(error, abs(center)) + radius * length(error.xyz);
    allowance += PlaneTolerance * (dot(abs(products), vec4(1.0)) + support) + FlushTolerance;
    return distance + support >= -allowance;
}
bvec2 Accept(vec4 centerRadius, uint unbounded)
{
    if (unbounded != 0u)
    {
        return bvec2(true);
    }
    float divisor = max(1.0, Largest(abs(centerRadius)));
    vec4 center = vec4(centerRadius.xyz, 1.0) / divisor;
    float radius = centerRadius.w / divisor;
    for (uint side = 0u; side < TileSides; ++side)
    {
        if (!Inside(side, center, radius))
        {
            return bvec2(false);
        }
    }
    return bvec2(Inside(OpaqueDepthPlanes, center, radius) && Inside(OpaqueDepthPlanes + 1u, center, radius),
                 Inside(TransparentDepthPlanes, center, radius) && Inside(TransparentDepthPlanes + 1u, center, radius));
}
void WriteMembers(uint bits, uint firstOrdinal, uint destination, uint word)
{
    uint ordinal = firstOrdinal;
    while (bits != 0u)
    {
        uint light = word * WordWidth + uint(findLSB(bits));
        if (ordinal < TileLayout.y)
        {
            Indices[destination + ordinal] = light;
        }
        ++ordinal;
        bits &= bits - 1u;
    }
}
void main()
{
    uint lane = gl_LocalInvocationIndex;
    uvec2 tile = gl_WorkGroupID.xy;
    if (lane == 0u)
    {
        MinimumDepth = floatBitsToUint(1.0);
        MaximumDepth = floatBitsToUint(0.0);
    }
    for (uint word = lane; word < WordCount; word += LaneCount)
    {
        Members[word] = uvec2(0u);
    }
    barrier();
    for (uint cell = lane; cell < TileLayout.x * TileLayout.x; cell += LaneCount)
    {
        uvec2 pixel = tile * TileLayout.x + uvec2(cell % TileLayout.x, cell / TileLayout.x);
        if (any(greaterThanEqual(pixel, ExtentAndLights.xy)))
        {
            continue;
        }
        ivec2 nativePixel = ivec2(pixel.x, ExtentAndLights.y - 1u - pixel.y);
        for (uint depthSample = 0u; depthSample < ExtentAndLights.z; ++depthSample)
        {
#ifdef EVANS_TILED_DEFERRED_MULTISAMPLE
            float depth = texelFetch(CameraDepth, nativePixel, int(depthSample)).r;
#else
            float depth = texelFetch(CameraDepth, nativePixel, 0).r;
#endif
            uint encoded = floatBitsToUint(depth);
            if (encoded == NegativeZeroBits)
            {
                encoded = 0u;
            }
            // Nonnegative normalized float encodings are ordered integers.
            // NaNs, infinities and negative values all exceed the encoding of one.
            bool valid = encoded <= floatBitsToUint(1.0);
            atomicMin(MinimumDepth, valid ? encoded : 0u);
            atomicMax(MaximumDepth, valid ? encoded : floatBitsToUint(1.0));
        }
    }
    barrier();
    vec2 first = vec2(tile * TileLayout.x) * 2.0 / vec2(ExtentAndLights.xy) - 1.0;
    vec2 last = vec2(min((tile + 1u) * TileLayout.x, ExtentAndLights.xy)) * 2.0 / vec2(ExtentAndLights.xy) - 1.0;
    if (lane == 0u)
    {
        SetBoundary(lane, CameraRows[0], first.x, 1.0);
    }
    if (lane == 1u)
    {
        SetBoundary(lane, CameraRows[0], last.x, -1.0);
    }
    if (lane == 2u)
    {
        SetBoundary(lane, CameraRows[1], -first.y, -1.0);
    }
    if (lane == 3u)
    {
        SetBoundary(lane, CameraRows[1], -last.y, 1.0);
    }
    if (lane == OpaqueDepthPlanes)
    {
        SetBoundary(lane, CameraRows[2], uintBitsToFloat(MinimumDepth), 1.0);
    }
    if (lane == OpaqueDepthPlanes + 1u)
    {
        SetBoundary(lane, CameraRows[2], uintBitsToFloat(MaximumDepth), -1.0);
    }
    if (lane == TransparentDepthPlanes)
    {
        SetBoundary(lane, CameraRows[2], 0.0, 1.0);
    }
    if (lane == TransparentDepthPlanes + 1u)
    {
        SetBoundary(lane, CameraRows[2], 1.0, -1.0);
    }
    barrier();
    for (uint light = lane; light < ExtentAndLights.w; light += LaneCount)
    {
        // Member loads preserve the std430 ABI without requiring a compiler to
        // materialize an aggregate value from a runtime-sized storage array.
        bvec2 accepted = Accept(Bounds[light].CenterRadius, Bounds[light].Flags.x);
        uint word = light / WordWidth, bit = 1u << (light % WordWidth);
        if (accepted.x)
        {
            atomicOr(Members[word].x, bit);
        }
        if (accepted.y)
        {
            atomicOr(Members[word].y, bit);
        }
    }
    barrier();
    for (uint word = lane; word < WordCount; word += LaneCount)
    {
        Prefix[word] = uvec2(bitCount(Members[word]));
    }
    barrier();
    // Blelloch upsweep combines disjoint pairs; the downsweep distributes each
    // subtree's exclusive start. All invocations reach every shared-memory
    // barrier, including tiles containing no accepted lights.
    for (uint span = 2u; span <= WordCount; span *= 2u)
    {
        uint right = (lane + 1u) * span - 1u;
        if (right < WordCount)
        {
            Prefix[right] += Prefix[right - span / 2u];
        }
        barrier();
    }
    if (lane == 0u)
    {
        Totals = Prefix[WordCount - 1u];
        Prefix[WordCount - 1u] = uvec2(0u);
    }
    barrier();
    for (uint span = WordCount; span >= 2u; span /= 2u)
    {
        uint right = (lane + 1u) * span - 1u;
        if (right < WordCount)
        {
            uint left = right - span / 2u;
            uvec2 subtotal = Prefix[left];
            Prefix[left] = Prefix[right];
            Prefix[right] += subtotal;
        }
        barrier();
    }
    uint tileIndex = tile.y * TileLayout.z + tile.x;
    uint base = tileIndex * ListsPerTile * TileLayout.y;
    for (uint word = lane; word < WordCount; word += LaneCount)
    {
        WriteMembers(Members[word].x, Prefix[word].x, base, word);
        WriteMembers(Members[word].y, Prefix[word].y, base + TileLayout.y, word);
    }
    // Header counts deliberately exceed capacity on overflow. Pixel lighting
    // must then use every scene light; it must not shade with only this prefix.
    if (lane == 0u)
    {
        Headers[tileIndex] = uvec4(base, Totals.x, base + TileLayout.y, Totals.y);
    }
}

#endif
