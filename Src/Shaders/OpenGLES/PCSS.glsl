#version 300 es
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

#ifndef EVANS_VERTEX_STAGE
precision highp float;
precision highp int;
#include "LumenTranslucentReceiver.glsl"

#endif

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

// Independent OpenGL ES PCSS receivers. Fernando, "Percentage-Closer Soft
// Shadows" (2005): blocker search, linear-distance penumbra, filtered comparison.
// https://developer.download.nvidia.com/shaderlibrary/docs/shadow_PCSS.pdf
// Shadow sampling uses canonical top-left coordinates and flips only depth
// fetches. Camera reconstruction and the fog atlas keep native GL coordinates.
// The host links surface fragments with native ordinary or instanced vertices.
#define PHONG_RECEIVER 0
#define FLAT_RECEIVER 1
#define GOURAUD_RECEIVER 2
#define PBR_RECEIVER 3
#define TOON_RECEIVER 4
#define DEFERRED_RECEIVER 5
#define MULTISAMPLE_RECEIVER 6
#define VOLUME_RECEIVER 7
#ifndef EVANS_PCSS_PROGRAM
#define EVANS_PCSS_PROGRAM PHONG_RECEIVER
#endif
precision highp float;
precision highp int;

#if defined(EVANS_CONTACT_RECEIVER) && !defined(EVANS_VERTEX_STAGE)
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
#endif

#ifdef EVANS_VERTEX_STAGE
out vec2 ScreenUV;
void main()
{
    const float FullscreenExtent = 3.0;
    vec2 position = gl_VertexID == 1   ? vec2(FullscreenExtent, -1.0)
                    : gl_VertexID == 2 ? vec2(-1.0, FullscreenExtent)
                                       : vec2(-1.0);
    ScreenUV = (position + 1.0) * 0.5;
    gl_Position = vec4(position, 0.0, 1.0);
}
#else
const int MaximumLights = 4, MaximumCascades = 4, MaximumProjections = 5;
const int DirectionalLight = 0, PointLight = 1;
const float Pi = 3.14159265358979323846;
const float NormalEpsilon = 1.0e-12, HomogeneousEpsilon = 1.0e-7;
const float HalfRadianceLimit = 65504.0, TexelCenter = 0.5;
const float MaximumMapFraction = 0.25, ShadowOpacity = 0.55;
const float ConstantBias = 0.00035, SlopeBias = 0.00060, MaximumBias = 0.0045, MinimumBiasCosine = 0.15;
uniform vec4 PCSSProjection[MaximumProjections]; // near, far, width, height; orthographic near is zero
uniform vec4 PCSSEmitterLimits;                  // finite radius, angular tangent, search/filter texel caps
uniform uvec4 PCSSSamplesMaps;                   // blocker/filter counts, valid projection mask, reserved

#if EVANS_PCSS_PROGRAM == VOLUME_RECEIVER
uniform mat4 FogInverseCamera;
uniform vec4 FogMedium, FogRadiance, FogViewGrid;
uniform uvec4 FogControl;
uniform vec4 VolumeScattering, VolumeParameters;
uniform uvec4 VolumeControl;
uniform mat4 VolumeShadowMatrix;
uniform vec4 VolumeLightPosition[MaximumLights], VolumeLightDirection[MaximumLights];
uniform vec4 VolumeLightColor[MaximumLights], VolumeLightArea[MaximumLights];
struct VolumeEmitter
{
    vec4 PositionKind, DirectionPower, ColorShadow, AreaExtent;
};
#ifdef EVANS_VOLUME_FULL_LIGHTS
// Every scattering point reads the complete scene's incident emitters.
layout(std430, binding = 0) readonly buffer VolumeSceneStorage
{
    vec4 VolumeSceneWords[];
};
#endif
VolumeEmitter ReadVolumeEmitter(int index)
{
#ifdef EVANS_VOLUME_FULL_LIGHTS
    // Scalar-vector loads avoid aggregate SSBO-return bugs in ANGLE's HLSL path.
    const int WordsPerEmitter = 4;
    const int PositionWord = 0, DirectionWord = 1, ColorWord = 2, AreaWord = 3;
    int first = index * WordsPerEmitter;
    return VolumeEmitter(VolumeSceneWords[first + PositionWord], VolumeSceneWords[first + DirectionWord],
                         VolumeSceneWords[first + ColorWord], VolumeSceneWords[first + AreaWord]);
#else
    return VolumeEmitter(VolumeLightPosition[index], VolumeLightDirection[index], VolumeLightColor[index],
                         VolumeLightArea[index]);
#endif
}

uniform mat4 VolumeCascadeMatrix[MaximumCascades];
uniform vec4 VolumeCascadeEnds, VolumeBlendBegin, VolumeEyeDepth, VolumeCascadeRange;
uniform highp sampler2D PrimaryDepth;
// These aliases describe this API's two receiver uniform interfaces; no shader
// source is included or generated from another technique or another API.
#define ShadowMap PrimaryDepth
#define LightViewProjection VolumeShadowMatrix
#define CascadeLightMatrices VolumeCascadeMatrix
#define CascadeFarDistances VolumeCascadeEnds
#define CascadeBlendStarts VolumeBlendBegin
#define CascadeEyeDepthPlane VolumeEyeDepth
#define CascadeParameters VolumeCascadeRange
layout(location = 0) out vec4 OutTransport;
#else
struct LightConstants
{
    vec4 PositionType;
    vec4 DirectionIntensity;
    vec4 ColorCastShadows;
    vec4 AreaSizePadding;
};
uniform LightConstants Lights[MaximumLights];
uniform vec4 CameraLightCount, ShadingParameters;
uniform mat4 LightViewProjection;
uniform mat4 CascadeLightMatrices[MaximumCascades];
uniform vec4 CascadeFarDistances, CascadeBlendStarts, CascadeEyeDepthPlane, CascadeParameters;
uniform highp sampler2D ShadowMap;
#if EVANS_PCSS_PROGRAM < DEFERRED_RECEIVER
in vec3 WorldPosition, WorldNormal;
in vec4 VertexColor;
in vec2 TexCoord;
#if EVANS_PCSS_PROGRAM == GOURAUD_RECEIVER
in vec3 VertexDiffuseFront, VertexSpecularFront, VertexDiffuseBack, VertexSpecularBack;
in vec3 ShadowDiffuseFront, ShadowSpecularFront, ShadowDiffuseBack, ShadowSpecularBack;
#endif
uniform highp sampler2D DiffuseMap, NormalMap, OpacityMap;
uniform vec4 PipelineColor, MaterialDiffuseColor, MaterialAmbientColor, MaterialSpecularColor, MaterialEmissiveColor;
uniform vec4 MaterialParameters, AmbientColorStrength, RenderParameters, TextureFlags;
#include "SurfaceFog.glsl"
layout(location = 0) out vec4 OutColor;
#ifdef EVANS_WEIGHTED_TRANSPARENCY
uniform vec4 TransparencyWeights;
layout(location = 1) out float OutRevealage;
#endif
#else
in vec2 ScreenUV;
uniform mat4 InverseViewProjection;
uniform vec4 BackgroundColor;
uniform uvec4 LightingOptions;
#if EVANS_PCSS_PROGRAM == MULTISAMPLE_RECEIVER
uniform highp sampler2DMS DiffuseOpacity, NormalRoughness, SpecularShininess, AmbientMetallic, EmissionColor,
    SceneDepth;
uniform highp sampler2DMS CoatSheenImage, AnisotropyImage;
uniform int LightingSample;
uniform vec4 SampleLocation;
#else
uniform highp sampler2D DiffuseOpacity, NormalRoughness, SpecularShininess, AmbientMetallic, EmissionColor, SceneDepth;
uniform highp sampler2D CoatSheenImage, AnisotropyImage;
#endif
layout(location = 0) out vec4 OutRadiance;
#endif
#endif
uniform highp sampler2D CascadeDepth0, CascadeDepth1, CascadeDepth2, CascadeDepth3;

vec3 UnitVector(vec3 value, vec3 fallback)
{
    float squared = dot(value, value);
    return squared > NormalEpsilon ? value * inversesqrt(squared) : fallback;
}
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

#if EVANS_PCSS_PROGRAM != VOLUME_RECEIVER
float SurfaceShadow(vec3 position, vec3 normal, vec3 towardLight)
{
    float cosine = max(dot(UnitVector(normal, vec3(0.0, 1.0, 0.0)), UnitVector(towardLight, vec3(0.0, 1.0, 0.0))), 0.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, MinimumBiasCosine);
    float bias = min(ConstantBias + slope * SlopeBias, MaximumBias);
    return 1.0 - ShadowOpacity * (1.0 - LightVisibility(position, bias, CascadeParameters.z > 0.0));
}
struct Material
{
    vec3 Position, Normal, EyeDirection, Diffuse, Specular;
    float Roughness, Metallic, Shininess, Bands;
    int Model;
};
// Separate direct diffuse before screen-space diffusion; ordinary lighting is unchanged.
const uint DirectDiffuseOutput = 1u;
bool DirectDiffuseOnly()
{
#if EVANS_PCSS_PROGRAM >= DEFERRED_RECEIVER && EVANS_PCSS_PROGRAM < VOLUME_RECEIVER
    return LightingOptions.w == DirectDiffuseOutput;
#else
    return false;
#endif
}
vec3 ReflectSample(Material material, vec3 towardLight, vec3 radiance)
{
    const float RoughnessFloor = 0.045, DistributionFloor = 1.0e-12, DenominatorFloor = 1.0e-6;
    const float DielectricF0 = 0.04, SchlickExponent = 5.0, HighlightThreshold = 0.5;
#if EVANS_PCSS_PROGRAM < DEFERRED_RECEIVER
    const float MaximumBands = 16.0;
    if (dot(towardLight, towardLight) <= NormalEpsilon)
    {
        return vec3(0.0);
    }
#else
    const float MaximumBands = 12.0;
#endif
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
        if (DirectDiffuseOnly())
        {
            return radiance * nl * diffuse;
        }
        return radiance * nl * (diffuse + specular);
    }
    float specular = nl > 0.0 ? pow(nh, max(material.Shininess, 1.0)) : 0.0;
    if (material.Model == TOON_RECEIVER)
    {
        float bands = clamp(round(material.Bands), 2.0, MaximumBands);
        return radiance * (material.Diffuse * ToonResponse(nl, bands) +
                           (DirectDiffuseOnly() ? vec3(0.0) : material.Specular * ToonHighlight(specular)));
    }
    if (DirectDiffuseOnly())
    {
        return radiance * material.Diffuse * nl;
    }
    return radiance * (material.Diffuse * nl + material.Specular * specular);
}
#include "LTCAreaLight.glsl"

vec3 ShadeLight(Material material, int index, bool shadows, int shadowIndex)
{
    const float DistanceFloor = 1.0e-6, ParallelAxis = 0.999;
    const int RectangleAxisSamples = 2;
    const float RectangleWeight = 1.0 / float(RectangleAxisSamples * RectangleAxisSamples);
    LightConstants light = Lights[index];
    int type = int(light.PositionType.w + 0.5);
    vec3 direction =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - material.Position;
    float visibility = shadows && index == shadowIndex && light.ColorCastShadows.w > 0.5
                           ? SurfaceShadow(material.Position, material.Normal, direction)
                           : 1.0;
    if (light.ColorCastShadows.w > 1.5)
    {
        visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, material.Position, material.Normal,
                                            direction, shadows);
    }
#ifdef EVANS_CONTACT_RECEIVER
    if (index == shadowIndex && light.ColorCastShadows.w > 0.5)
    {
        visibility = ContactShadow(visibility, ShadowOpacity);
    }
#endif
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
               (material.Diffuse * ltcDiffuse + (DirectDiffuseOnly() ? vec3(0, 0, 0) : ltcSpecular));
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
#endif

#if EVANS_PCSS_PROGRAM < DEFERRED_RECEIVER
vec3 SurfaceNormal()
{
    const float UvDeterminantFloor = 1.0e-10, ParallelAxis = 0.999;
    vec3 normal = UnitVector(WorldNormal, vec3(0.0, 1.0, 0.0));
#if EVANS_PCSS_PROGRAM == FLAT_RECEIVER
    normal = UnitVector(cross(dFdx(WorldPosition), dFdy(WorldPosition)), normal);
    if (dot(normal, WorldNormal) < 0.0)
    {
        normal = -normal;
    }
#endif
    if (!gl_FrontFacing)
    {
        normal = -normal;
    }
#if EVANS_PCSS_PROGRAM != FLAT_RECEIVER && EVANS_PCSS_PROGRAM != GOURAUD_RECEIVER
    if (TextureFlags.y > 0.5)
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
#endif
    return normal;
}
vec3 LinearColor(vec3 encoded)
{
    const float LinearThreshold = 0.04045, LinearDivisor = 12.92, Offset = 0.055, PowerScale = 1.055, Power = 2.4;
    vec3 low = encoded / LinearDivisor, high = pow((encoded + Offset) / PowerScale, vec3(Power));
    return mix(high, low, lessThanEqual(encoded, vec3(LinearThreshold)));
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
    material.Model = EVANS_PCSS_PROGRAM;
    vec3 color = ToonAmbient(base * max(MaterialDiffuseColor.rgb, vec3(0.0)),
                             base * max(MaterialAmbientColor.rgb, vec3(0.0)) *
                                 max(AmbientColorStrength.rgb, vec3(0.0)) * max(AmbientColorStrength.w, 0.0),
                             float(TextureFlags.w));
#if EVANS_PCSS_PROGRAM == PBR_RECEIVER
    color *= 1.0 - material.Metallic;
#endif
    color += max(MaterialEmissiveColor.rgb, vec3(0.0));
#if EVANS_PCSS_PROGRAM == GOURAUD_RECEIVER
    int shadowIndex = int(RenderParameters.z);
    float visibility = 1.0;
    if (RenderParameters.x > 0.5 && shadowIndex >= 0 && shadowIndex < MaximumLights)
    {
        LightConstants light = Lights[shadowIndex];
        vec3 direction = int(light.PositionType.w + 0.5) == DirectionalLight ? light.DirectionIntensity.xyz
                                                                             : light.PositionType.xyz - WorldPosition;
        visibility = SurfaceShadow(WorldPosition, material.Normal, direction);
        if (light.ColorCastShadows.w > 1.5)
        {
            visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, WorldPosition, material.Normal,
                                                direction, RenderParameters.x > 0.5);
        }
    }
#ifdef EVANS_CONTACT_RECEIVER
    if (shadowIndex >= 0 && shadowIndex < MaximumLights && Lights[shadowIndex].ColorCastShadows.w > 0.5)
    {
        visibility = ContactShadow(visibility, ShadowOpacity);
    }
#endif
    // ES Gouraud vertices carry total irradiance plus the primary light's share.
    // Remove only its occluded contribution, including the instanced interface.
    vec3 diffuse = gl_FrontFacing ? VertexDiffuseFront - (1.0 - visibility) * ShadowDiffuseFront
                                  : VertexDiffuseBack - (1.0 - visibility) * ShadowDiffuseBack;
    vec3 specular = gl_FrontFacing ? VertexSpecularFront - (1.0 - visibility) * ShadowSpecularFront
                                   : VertexSpecularBack - (1.0 - visibility) * ShadowSpecularBack;
    color += material.Diffuse * diffuse + material.Specular * specular;
#else
    int lightCount = min(int(CameraLightCount.w + 0.5), MaximumLights);
    for (int index = 0; index < lightCount; ++index)
    {
        color += ShadeLight(material, index, RenderParameters.x > 0.5, int(RenderParameters.z));
    }
#endif
    color += material.Diffuse *
             (material.Model == PBR_RECEIVER ? (1.0 - LumenDielectricReflectance) * (1.0 - material.Metallic) : 1.0) *
             LumenTranslucentIrradiance(material.Position, material.Normal);
    color = max(ApplySurfaceFog(color), vec3(0.0));
    color = ShadingParameters.w > 0.5 ? min(color, vec3(HalfRadianceLimit))
                                      : clamp(color / max(1.0, max(color.r, max(color.g, color.b))), 0.0, 1.0);
    return vec4(color, opacity);
}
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
#elif EVANS_PCSS_PROGRAM != VOLUME_RECEIVER
void main()
{
#if !defined(EVANS_MULTISAMPLE) && EVANS_PCSS_PROGRAM != 6
    if (!EVRateLeader(ivec2(gl_FragCoord.xy)))
    {
        discard;
    }
#endif

    ivec2 pixel = ivec2(gl_FragCoord.xy);
#if EVANS_PCSS_PROGRAM == MULTISAMPLE_RECEIVER
    int selectedSample = LightingSample;
    vec2 uv = (vec2(pixel) + SampleLocation.xy) / vec2(textureSize(SceneDepth));
#else
    int selectedSample = 0;
    vec2 uv = ScreenUV;
#endif
    vec4 normal = texelFetch(NormalRoughness, pixel, selectedSample);
    vec4 diffuse = texelFetch(DiffuseOpacity, pixel, selectedSample);
    vec4 emission = texelFetch(EmissionColor, pixel, selectedSample);
    PixelCoatSheen = texelFetch(CoatSheenImage, pixel, selectedSample);
    PixelAnisotropy = texelFetch(AnisotropyImage, pixel, selectedSample);
    if (normal.w < 0.0)
    {
        OutRadiance = DirectDiffuseOnly() ? vec4(0.0) : vec4(emission.rgb, diffuse.a);
        return;
    }
    float depth = texelFetch(SceneDepth, pixel, selectedSample).r;
    if (depth >= 1.0)
    {
        OutRadiance = DirectDiffuseOnly() ? vec4(0.0) : BackgroundColor;
        return;
    }
    vec4 specular = texelFetch(SpecularShininess, pixel, selectedSample);
    vec4 ambient = texelFetch(AmbientMetallic, pixel, selectedSample);
    vec4 world = InverseViewProjection * vec4(uv * 2.0 - 1.0, depth, 1.0);
    Material material;
    material.Position = world.xyz / world.w;
    material.Normal = UnitVector(normal.xyz, vec3(0.0, 1.0, 0.0));
    material.EyeDirection = UnitVector(CameraLightCount.xyz - material.Position, material.Normal);
    material.Diffuse = diffuse.rgb;
    material.Specular = specular.rgb;
    material.Roughness = normal.w;
    material.Metallic = clamp(ambient.w, 0.0, 1.0);
    material.Shininess = specular.w;
    material.Bands = ShadingParameters.x;
    material.Model = int(LightingOptions.x);
    vec3 radiance = DirectDiffuseOnly() ? vec3(0.0) : ambient.rgb + emission.rgb;
    int count = min(int(CameraLightCount.w + 0.5), MaximumLights);
    for (int index = 0; index < count; ++index)
    {
        radiance += ShadeLight(material, index, LightingOptions.y != 0u, int(LightingOptions.z));
    }
    float coverage =
        DirectDiffuseOnly() ? (LightingOptions.x == uint(PBR_RECEIVER) ? 1.0 - material.Metallic : 1.0) : diffuse.a;
    if (DirectDiffuseOnly())
    {
        radiance *= emission.a;
        coverage *= emission.a;
    }
    OutRadiance = vec4(clamp(radiance, 0.0, HalfRadianceLimit), coverage);
}
#else
// Inject local single-scattering transport. The separate volume-light program
// still owns the associative prefix scan and its floating intermediate targets.
const float MediumDistanceFloor = 1.0e-6, LightDistanceSquaredFloor = 1.0e-4;
const float OpticalDepthLimit = 80.0, ParallelThreshold = 0.99;
vec3 MediumDirection(vec3 value, vec3 fallback)
{
    float squared = dot(value, value);
    return squared > LightDistanceSquaredFloor ? value * inversesqrt(squared) : fallback;
}
vec3 MediumPoint(vec2 uv, float depth)
{
    vec4 world = FogInverseCamera * vec4(uv * 2.0 - 1.0, depth, 1.0);
    return world.xyz / world.w;
}
float AngularDensity(vec3 towardLight, vec3 cameraDirection)
{
    float cosine = clamp(dot(towardLight, cameraDirection), -1.0, 1.0), g = VolumeScattering.w;
    float denominator = 1.0 + g * g - 2.0 * g * cosine;
    return (1.0 - g * g) / (4.0 * Pi * denominator * sqrt(denominator));
}
float MediumLightGeometry(VolumeEmitter light, vec3 world, vec3 cameraDirection)
{
    const int AxisSamples = 2;
    const float SampleWeight = 1.0 / float(AxisSamples * AxisSamples);
    int type = int(light.PositionKind.w);
    vec3 direction = MediumDirection(light.DirectionPower.xyz, vec3(0.0, 1.0, 0.0));
    if (type == DirectionalLight)
    {
        return AngularDensity(direction, cameraDirection);
    }
    if ((type == PointLight || int(type) == 3))
    {
        vec3 delta = light.PositionKind.xyz - world;
        return AngularDensity(MediumDirection(delta, direction), cameraDirection) *
               (LightRangeWindow(delta, light.AreaExtent.z) *
                SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.AreaExtent.xy)) /
               max(dot(delta, delta), LightDistanceSquaredFloor);
    }
    vec3 helper = abs(direction.y) < ParallelThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(helper, direction)), bitangent = cross(direction, tangent);
    float integral = 0.0;
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    bool physicalEmitter = light.AreaExtent.w > 0.0;
    int emitterGrid =
        physicalEmitter ? int(clamp(light.AreaExtent.w, MinimumEmitterGrid, MaximumEmitterGrid)) : AxisSamples;
    float emitterSampleWeight = 1.0 / float(emitterGrid * emitterGrid);
    for (int row = 0; row < emitterGrid; ++row)
    {
        for (int column = 0; column < emitterGrid; ++column)
        {
            vec2 offset = ((vec2(column, row) + TexelCenter) / float(emitterGrid) - TexelCenter) * light.AreaExtent.xy;
            vec3 delta = light.PositionKind.xyz + tangent * offset.x + bitangent * offset.y - world;
            vec3 towardLight = MediumDirection(delta, -direction);
            integral += emitterSampleWeight * max(dot(direction, -towardLight), 0.0) *
                        AngularDensity(towardLight, cameraDirection) *
                        (LightRangeWindow(delta, light.AreaExtent.z) *
                         SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.AreaExtent.xy)) /
                        max(dot(delta, delta), LightDistanceSquaredFloor);
        }
    }
    return integral * light.AreaExtent.x * light.AreaExtent.y;
}
vec3 MediumSource(vec3 world, vec3 cameraDirection)
{
    float visibility = VolumeControl.y != 0u ? LightVisibility(world, VolumeParameters.y, VolumeControl.y == 2u) : 1.0;
    vec3 direct = vec3(0.0);
    for (int index = 0; index < int(VolumeControl.x); ++index)
    {
        float visible = VolumeControl.y != 0u && uint(index) == VolumeControl.z ? visibility : 1.0;
        VolumeEmitter light = ReadVolumeEmitter(index);
        if (light.ColorShadow.w > 1.5)
        {
            visible = AtlasVisibility(PrimaryDepth, light.ColorShadow.w, world, 0.0001);
        }
        vec3 radiance =
            min(light.ColorShadow.rgb, vec3(HalfRadianceLimit)) * min(light.DirectionPower.w, HalfRadianceLimit);
        direct += radiance * (visible * MediumLightGeometry(light, world, cameraDirection));
    }
    return FogRadiance.rgb + VolumeScattering.rgb * VolumeParameters.x * direct;
}
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    int columns = int(FogViewGrid.z), slice = pixel.x / columns;
    vec2 uv = (vec2(pixel.x % columns, pixel.y) + TexelCenter) / FogViewGrid.zw;
    vec3 origin = MediumPoint(uv, 0.0), ray = MediumPoint(uv, 1.0) - origin;
    float rayLength = max(length(ray), MediumDistanceFloor);
    vec3 direction = ray / rayLength;
    float stepDistance = min(rayLength, FogMedium.w) / float(FogControl.y * FogControl.z);
    vec4 transport = vec4(0.0, 0.0, 0.0, 1.0);
    for (uint index = 0u; index < FogControl.z; ++index)
    {
        float distance = (float(uint(slice) * FogControl.z + index) + TexelCenter) * stepDistance;
        vec3 world = origin + direction * distance;
        float sigma = FogMedium.x * exp(-min(FogMedium.z * max(world.y - FogMedium.y, 0.0), OpticalDepthLimit));
        float transmission = exp(-min(sigma * stepDistance, OpticalDepthLimit));
        transport.rgb += transport.a * (1.0 - transmission) * MediumSource(world, direction);
        transport.a *= transmission;
    }
    OutTransport = transport;
}
#endif
#endif
