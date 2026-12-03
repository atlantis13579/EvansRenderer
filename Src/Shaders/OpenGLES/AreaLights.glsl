#version 300 es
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

layout(std140) uniform LTCLookup
{
    vec4 LTCValues[864];
};

#define EVANS_PIXEL_MATERIAL_LOBES 1
#include "LayeredMaterial.glsl"
#undef EVANS_PIXEL_MATERIAL_LOBES

#include "MaterialRoughness.glsl"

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

#ifndef EVANS_VERTEX_STAGE
#include "ShadowRayQuery.glsl"

const float ShadowRaySurfaceStrength = 0.55;

#endif
#ifndef EVANS_VERTEX_STAGE
precision highp float;
precision highp int;
#include "LumenTranslucentReceiver.glsl"

#endif

// OpenGLES physically based rectangle emitters: midpoint surface quadrature of the
// full GGX/Smith/Schlick BRDF. CPU preparation converts one-sided total power
// to radiance (Phi = pi * area * Le); W selects the N x N integration grid.
// Visibility comes from the selected raster shadow method, shared by emitter
// samples. This does not claim exact per-sample visibility or analytic GGX.
// Reference: PBRT 4e, Area Lights, https://pbr-book.org/4ed/Light_Sources/Area_Lights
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

// Cook-Torrance microfacet BRDF with GGX distribution, Smith masking and Schlick Fresnel. Walter et al., Microfacet Models for Refraction through Rough Surfaces (2007).
#ifdef EVANS_VERTEX_STAGE
// Depth capture and material replay require identical raster positions.

precision highp float;
precision highp int;
const int MaximumLights = 4;

const float ShadowStrength = 0.55;
const float Pi = 3.141592653589793;
const float MinimumRoughness = 0.045;
const float BrdfEpsilon = 1.0e-6;
const float DistributionEpsilon = 1.0e-12;
const float DielectricReflectance = 0.04;
const float SrgbLinearScale = 12.92;
const float SrgbPowerOffset = 0.055;
const float SrgbPowerScale = 1.055;
const float SrgbExponent = 2.4;
const float SrgbLinearThreshold = 0.04045;
const float NormalizeEpsilon = 1.0e-12;
const float HomogeneousEpsilon = 1.0e-7;
const float UvDeterminantEpsilon = 1.0e-10;
const float DistanceEpsilon = 1.0e-6;
const float ParallelAxisThreshold = 0.999;
const float OutlineWorldScale = 0.01;
const float MinimumShadowCosine = 0.15;
const float MaximumReceiverBias = 0.0045;
const float ReceiverBias = 0.00035;
const float ReceiverSlopeBias = 0.00060;
const float AreaSampleWeight = 0.25;
const float OutlineMode = 1.5;
const int DirectionalLight = 0;
const int PointLight = 1;
const int RectangularLight = 2;
const int AreaGridSize = 2;

layout(location = 0) in vec3 InPosition;
layout(location = 1) in vec3 InNormal;
layout(location = 2) in vec4 InColor;
layout(location = 3) in vec2 InTexCoord;
uniform mat4 World;
uniform mat4 NormalWorld;
uniform mat4 ViewProjection;
uniform mat4 LightViewProjection;
uniform vec4 MaterialParameters;
uniform vec4 RenderParameters;
out vec3 WorldPosition;
out vec3 WorldNormal;
out vec4 VertexColor;
out vec4 LightPosition;
out vec2 TexCoord;
vec3 SRGBToLinear(vec3 color)
{
    vec3 low = color / SrgbLinearScale;
    vec3 high = pow((color + SrgbPowerOffset) / SrgbPowerScale, vec3(SrgbExponent));
    return mix(high, low, lessThanEqual(color, vec3(SrgbLinearThreshold)));
}
vec3 NormalizeSafe(vec3 value, vec3 fallbackValue)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > NormalizeEpsilon ? value * inversesqrt(lengthSquared) : fallbackValue;
}
void main()
{
    vec4 world = World * vec4(InPosition, 1.0);
    vec3 normal = NormalizeSafe(mat3(NormalWorld) * InNormal, vec3(0.0, 1.0, 0.0));
    if (RenderParameters.y > OutlineMode)
    {
        world.xyz += normal * (MaterialParameters.w * OutlineWorldScale);
    }
    vec4 clip = ViewProjection * world;
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    WorldPosition = world.xyz / max(abs(world.w), HomogeneousEpsilon);
    WorldNormal = normal;
    VertexColor = vec4(SRGBToLinear(clamp(InColor.rgb, 0.0, 1.0)), InColor.a);
    LightPosition = LightViewProjection * world;
    TexCoord = vec2(InTexCoord.x, 1.0 - InTexCoord.y);
    CullWireFace();
}

#else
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
const int MaximumLights = 4;

const float ShadowStrength = 0.55;
const float Pi = 3.141592653589793;
const float MinimumRoughness = 0.045;
const float BrdfEpsilon = 1.0e-6;
const float DistributionEpsilon = 1.0e-12;
const float DielectricReflectance = 0.04;
const float SrgbLinearScale = 12.92;
const float SrgbPowerOffset = 0.055;
const float SrgbPowerScale = 1.055;
const float SrgbExponent = 2.4;
const float SrgbLinearThreshold = 0.04045;
const float NormalizeEpsilon = 1.0e-12;
const float HomogeneousEpsilon = 1.0e-7;
const float UvDeterminantEpsilon = 1.0e-10;
const float DistanceEpsilon = 1.0e-6;
const float ParallelAxisThreshold = 0.999;
const float OutlineWorldScale = 0.01;
const float MinimumShadowCosine = 0.15;
const float MaximumReceiverBias = 0.0045;
const float ReceiverBias = 0.00035;
const float ReceiverSlopeBias = 0.00060;
const float AreaSampleWeight = 0.25;
const float OutlineMode = 1.5;
const int DirectionalLight = 0;
const int PointLight = 1;
const int RectangularLight = 2;
const int AreaGridSize = 2;

struct LightConstants
{
    vec4 PositionType;
    vec4 DirectionIntensity;
    vec4 ColorCastShadows;
    vec4 AreaSizePadding;
};
in vec3 WorldPosition;
in vec3 WorldNormal;
in vec4 VertexColor;
in vec4 LightPosition;
in vec2 TexCoord;
uniform sampler2D ShadowMap;
uniform sampler2D DiffuseMap;
uniform sampler2D NormalMap;
uniform sampler2D OpacityMap;
uniform vec4 PipelineColor;
uniform vec4 MaterialDiffuseColor;
uniform vec4 MaterialAmbientColor;
uniform vec4 MaterialSpecularColor;
uniform vec4 MaterialEmissiveColor;
uniform vec4 MaterialParameters;
uniform vec4 AmbientColorStrength;
uniform vec4 CameraLightCount;
uniform vec4 RenderParameters;
uniform vec4 TextureFlags;
uniform vec4 ShadingParameters;
uniform LightConstants Lights[MaximumLights];
layout(location = 0) out vec4 OutColor;
#ifdef EVANS_WEIGHTED_TRANSPARENCY
layout(location = 1) out float OutRevealage;
uniform vec4 TransparencyWeights; // opacity/depth exponents, depth scale, weight floor
#endif

vec3 SRGBToLinear(vec3 color)
{
    vec3 low = color / SrgbLinearScale;
    vec3 high = pow((color + SrgbPowerOffset) / SrgbPowerScale, vec3(SrgbExponent));
    return mix(high, low, lessThanEqual(color, vec3(SrgbLinearThreshold)));
}
vec3 PrepareDisplayLinear(vec3 color)
{
    color = max(color, vec3(0.0));
    color /= max(1.0, max(color.r, max(color.g, color.b)));
    return clamp(color, 0.0, 1.0);
}
vec3 NormalizeSafe(vec3 value, vec3 fallbackValue)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > NormalizeEpsilon ? value * inversesqrt(lengthSquared) : fallbackValue;
}
#include "MaterialCoverage.glsl"
#include "MaterialParameters.glsl"
// Native ES CSM sampling: positive camera depth selects a fitted interval.
// The CPU includes the previous interval's overlap in each receiver footprint.
// Separate sampler names keep texture selection legal in GLSL ES 3.00.
const int CascadeLimit = 4;
uniform mat4 CascadeLightMatrices[CascadeLimit];
uniform vec4 CascadeFarDistances;
uniform vec4 CascadeBlendStarts;
uniform vec4 CascadeEyeDepthPlane;
uniform vec4 CascadeParameters; // near, far, count, map resolution
uniform vec4 ShadowFiltering;   // radius (zero means hard), comparison count, reserved
uniform highp sampler2D CascadeDepth0;
uniform highp sampler2D CascadeDepth1;
uniform highp sampler2D CascadeDepth2;
uniform highp sampler2D CascadeDepth3;
const float CascadeNormalizeEpsilon = 1.0e-12;
const float CascadeHomogeneousEpsilon = 1.0e-7;
const float CascadeIntervalEpsilon = 1.0e-6;
const float CascadeCosineFloor = 0.15;
const float CascadeConstantBias = 0.00035;
const float CascadeSlopeBias = 0.00060;
const float CascadeMaximumBias = 0.0045;
const float CascadeShadowStrength = 0.55;

#include "CascadedShadowReceiver.glsl"

float SampleShadow(vec3 surfaceNormal, vec3 directionToLight)
{
    if (RenderParameters.x >= 0.5 && ShadowRayEnabled())
    {
        return 1.0 -
               ShadowRaySurfaceStrength * (1.0 - ShadowRayVisibility(WorldPosition, surfaceNormal, directionToLight));
    }
    if (RenderParameters.x >= 0.5 && CascadeParameters.z > 0.0)
    {
        return CascadedVisibility(WorldPosition, surfaceNormal, directionToLight);
    }
    if (RenderParameters.x < 0.5 || abs(LightPosition.w) < HomogeneousEpsilon)
    {
        return 1.0;
    }
    vec3 projected = LightPosition.xyz / LightPosition.w;
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    ivec2 size = textureSize(ShadowMap, 0);
    if (size.x <= 0 || size.y <= 0)
    {
        return 1.0;
    }
    float directionLengthSquared = dot(directionToLight, directionToLight);
    vec3 direction = directionLengthSquared > NormalizeEpsilon ? directionToLight * inversesqrt(directionLengthSquared)
                                                               : surfaceNormal;
    float normalToLight = clamp(dot(surfaceNormal, direction), 0.0, 1.0);
    float sineToLight = sqrt(max(1.0 - normalToLight * normalToLight, 0.0));
    float slope = sineToLight / max(normalToLight, MinimumShadowCosine);
    float receiverBias = min(MaximumReceiverBias, ReceiverBias + ReceiverSlopeBias * slope);
    // Nearest hard comparison is separate from bilinear PCF.
    if (ShadowFiltering.x == 0.0)
    {
        ivec2 pixel = clamp(ivec2(floor(uv * vec2(size))), ivec2(0), size - 1);
        return 1.0 - ShadowStrength * ((projected.z - receiverBias) > texelFetch(ShadowMap, pixel, 0).r ? 1.0 : 0.0);
    }
    vec2 texelPosition = uv * vec2(size) - 0.5;
    vec2 interpolation = fract(texelPosition);
    ivec2 basePixel = ivec2(floor(texelPosition));
    float occluded = 0.0;
    for (int y = -int(ShadowFiltering.x); y <= int(ShadowFiltering.x); ++y)
    {
        for (int x = -int(ShadowFiltering.x); x <= int(ShadowFiltering.x); ++x)
        {
            ivec2 pixel00 = clamp(basePixel + ivec2(x, y), ivec2(0), size - ivec2(1));
            ivec2 pixel10 = clamp(pixel00 + ivec2(1, 0), ivec2(0), size - ivec2(1));
            ivec2 pixel01 = clamp(pixel00 + ivec2(0, 1), ivec2(0), size - ivec2(1));
            ivec2 pixel11 = clamp(pixel00 + ivec2(1, 1), ivec2(0), size - ivec2(1));
            float comparisonDepth = projected.z - receiverBias;
            float comparison00 = comparisonDepth > texelFetch(ShadowMap, pixel00, 0).r ? 1.0 : 0.0;
            float comparison10 = comparisonDepth > texelFetch(ShadowMap, pixel10, 0).r ? 1.0 : 0.0;
            float comparison01 = comparisonDepth > texelFetch(ShadowMap, pixel01, 0).r ? 1.0 : 0.0;
            float comparison11 = comparisonDepth > texelFetch(ShadowMap, pixel11, 0).r ? 1.0 : 0.0;
            float comparisonTop = mix(comparison00, comparison10, interpolation.x);
            float comparisonBottom = mix(comparison01, comparison11, interpolation.x);
            occluded += mix(comparisonTop, comparisonBottom, interpolation.y);
        }
    }
    return 1.0 - ShadowStrength * occluded / ShadowFiltering.y;
}
#include "MaterialNormal.glsl"
vec3 SurfaceAlbedo;
void AccumulateLightSample(vec2 roughnessMetallic, vec3 lightDirection, vec3 radiance, float visibility, vec3 normal,
                           vec3 viewDirection, inout vec3 diffuseLight, inout vec3 specularLight)
{
    if (UsesSurfaceLobes())
    {
        vec3 layeredDirection = LobeUnit(lightDirection, normal);
        LobeResponse layers = EvaluateSurfaceLobes(
            normal, viewDirection, layeredDirection, SurfaceAlbedo,
            mix(vec3(0.04, 0.04, 0.04), clamp(SurfaceAlbedo, 0.0, 1.0), clamp(roughnessMetallic.y, 0.0, 1.0)),
            roughnessMetallic.x, roughnessMetallic.y, PixelCoatSheen, PixelAnisotropy);
        vec3 incident = radiance * visibility * max(dot(normal, layeredDirection), 0.0);
        diffuseLight += incident * layers.Diffuse;
        specularLight += incident * layers.Specular;
        return;
    }
    float lengthSquared = dot(lightDirection, lightDirection);
    if (lengthSquared <= NormalizeEpsilon)
    {
        return;
    }
    vec3 direction = lightDirection * inversesqrt(lengthSquared);
    float normalToLight = clamp(dot(normal, direction), 0.0, 1.0);
    if (normalToLight <= 0.0)
    {
        return;
    }
    vec3 visibleRadiance = radiance * visibility;
    vec3 halfVector = NormalizeSafe(direction + viewDirection, normal);
    float normalToView = clamp(dot(normal, viewDirection), 0.0, 1.0);
    if (normalToView <= 0.0)
    {
        return;
    }
    float normalToHalf = clamp(dot(normal, halfVector), 0.0, 1.0);
    float viewToHalf = clamp(dot(viewDirection, halfVector), 0.0, 1.0);
    float roughness = clamp(roughnessMetallic.x, MinimumRoughness, 1.0);
    float metallic = clamp(roughnessMetallic.y, 0.0, 1.0);
    float alpha = roughness * roughness;
    float alphaSquared = alpha * alpha;
    float denominator = normalToHalf * normalToHalf * (alphaSquared - 1.0) + 1.0;
    float distribution = alphaSquared / max(Pi * denominator * denominator, DistributionEpsilon);
    float smithView =
        2.0 * normalToView / (normalToView + sqrt(alphaSquared + (1.0 - alphaSquared) * normalToView * normalToView));
    float smithLight = 2.0 * normalToLight /
                       (normalToLight + sqrt(alphaSquared + (1.0 - alphaSquared) * normalToLight * normalToLight));
    vec3 reflectance = mix(vec3(DielectricReflectance), clamp(SurfaceAlbedo, 0.0, 1.0), metallic);
    const float SchlickExponent = 5.0;
    vec3 fresnel = reflectance + (1.0 - reflectance) * pow(1.0 - viewToHalf, SchlickExponent);
    const float MicrofacetNormalization = 4.0;
    vec3 specular = (fresnel * MicrofacetEnergyCompensation(reflectance, normalToView, roughness)) * distribution *
                    smithView * smithLight / max(MicrofacetNormalization * normalToView * normalToLight, BrdfEpsilon);
    diffuseLight += visibleRadiance * (1.0 - fresnel) * (1.0 - metallic) * normalToLight / Pi;
    specularLight += visibleRadiance * specular * normalToLight;
}
#include "LTCAreaLight.glsl"

void AccumulateSceneLight(vec2 roughnessMetallic, int lightIndex, vec3 normal, vec3 viewDirection,
                          inout vec3 diffuseLight, inout vec3 specularLight)
{
    LightConstants light = Lights[lightIndex];
    int type = int(light.PositionType.w + 0.5);
    vec3 shadowDirection =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - WorldPosition;
    bool isShadowLight = lightIndex == int(RenderParameters.z) && light.ColorCastShadows.w > 0.5;
    float visibility = isShadowLight ? SampleShadow(normal, shadowDirection) : 1.0;
    if (light.ColorCastShadows.w > 1.5)
    {
        visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, WorldPosition, normal, shadowDirection,
                                            RenderParameters.x > 0.5);
    }
#ifdef EVANS_CONTACT_RECEIVER
    if (isShadowLight)
    {
        visibility = ContactShadow(visibility, ShadowStrength);
    }
#endif
    vec3 radiance = max(light.ColorCastShadows.rgb, vec3(0.0)) * max(light.DirectionIntensity.w, 0.0);
    if (type == DirectionalLight)
    {
        AccumulateLightSample(roughnessMetallic, light.DirectionIntensity.xyz, radiance, visibility, normal,
                              viewDirection, diffuseLight, specularLight);
        return;
    }
    if ((type == PointLight || int(type) == 3))
    {
        vec3 toLight = light.PositionType.xyz - WorldPosition;
        float distanceSquared = max(dot(toLight, toLight), DistanceEpsilon);
        AccumulateLightSample(roughnessMetallic, toLight,
                              radiance *
                                  (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                   SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, toLight,
                                                  light.AreaSizePadding.xy)) /
                                  distanceSquared,
                              visibility, normal, viewDirection, diffuseLight, specularLight);
        return;
    }
    vec3 emissionDirection = NormalizeSafe(light.DirectionIntensity.xyz, vec3(0.0, -1.0, 0.0));
    vec3 helper = abs(emissionDirection.y) < ParallelAxisThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = NormalizeSafe(cross(helper, emissionDirection), vec3(1.0, 0.0, 0.0));
    vec3 bitangent = NormalizeSafe(cross(emissionDirection, tangent), vec3(0.0, 0.0, 1.0));
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    if (true && light.AreaSizePadding.w > 0.0 && !UsesSurfaceLobes() && fract(light.AreaSizePadding.w) > 0.25)
    {
        vec3 ltcDiffuse, ltcSpecular;
        LTCEvaluate(light.PositionType.xyz - WorldPosition, emissionDirection,
                    tangent * (0.5 * light.AreaSizePadding.x), bitangent * (0.5 * light.AreaSizePadding.y), normal,
                    viewDirection, roughnessMetallic.x, roughnessMetallic.y,
                    mix(vec3(0.04, 0.04, 0.04), clamp(SurfaceAlbedo, 0.0, 1.0), clamp(roughnessMetallic.y, 0.0, 1.0)),
                    ltcDiffuse, ltcSpecular);
        vec3 ltcRadiance =
            radiance * visibility * LightRangeWindow(light.PositionType.xyz - WorldPosition, light.AreaSizePadding.z);
        diffuseLight += ltcRadiance * ltcDiffuse;
        specularLight += ltcRadiance * ltcSpecular;
        return;
    }
    bool physicalEmitter = light.AreaSizePadding.w > 0.0;
    int emitterGrid =
        physicalEmitter ? int(clamp(light.AreaSizePadding.w, MinimumEmitterGrid, MaximumEmitterGrid)) : AreaGridSize;
    float emitterSampleWeight = (physicalEmitter ? abs(light.AreaSizePadding.x * light.AreaSizePadding.y) : 1.0) /
                                float(emitterGrid * emitterGrid);
    for (int sampleY = 0; sampleY < emitterGrid; ++sampleY)
    {
        for (int sampleX = 0; sampleX < emitterGrid; ++sampleX)
        {
            float offsetX = ((float(sampleX) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter);
            float offsetY = ((float(sampleY) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter);
            vec3 samplePosition = light.PositionType.xyz + tangent * (offsetX * light.AreaSizePadding.x) +
                                  bitangent * (offsetY * light.AreaSizePadding.y);
            vec3 toLight = samplePosition - WorldPosition;
            float distanceSquared = max(dot(toLight, toLight), DistanceEpsilon);
            vec3 direction = toLight * inversesqrt(distanceSquared);
            float emitterCosine = max(dot(emissionDirection, -direction), 0.0);
            AccumulateLightSample(roughnessMetallic, direction,
                                  radiance * (emitterSampleWeight * emitterCosine *
                                              (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                               SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                                              toLight, light.AreaSizePadding.xy)) /
                                              distanceSquared),
                                  visibility, normal, viewDirection, diffuseLight, specularLight);
        }
    }
}
#include "SurfaceFog.glsl"

void ShadeSurface()
{
    vec2 roughnessMetallic = ReadMaterialParameters();
    EVMaterialCoverage material = ReadMaterialCoverage();
    vec4 diffuseSample = material.Diffuse;
    float alpha = material.Alpha;
    ApplyAlphaClip(alpha);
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
        OutColor = vec4(ApplySurfaceFog(SRGBToLinear(clamp(PipelineColor.rgb, 0.0, 1.0))), alpha);
        return;
    }
    vec3 surfaceBase = VertexColor.rgb * max(PipelineColor.rgb, vec3(0.0)) * max(diffuseSample.rgb, vec3(0.0));
    SurfaceAlbedo = surfaceBase * max(MaterialDiffuseColor.rgb, vec3(0.0));
    vec3 normal = ResolveSurfaceNormal();
    PixelCoatSheen = CoatSheen;
    PixelAnisotropy = PackSurfaceAnisotropy(normal, dFdx(WorldPosition), dFdy(WorldPosition), dFdx(TexCoord),
                                            dFdy(TexCoord), Anisotropy);
    vec3 viewDirection = NormalizeSafe(CameraLightCount.xyz - WorldPosition, normal);
    vec3 diffuseLight = vec3(0.0);
    vec3 specularLight = vec3(0.0);
    int lightCount = min(int(CameraLightCount.w + 0.5), MaximumLights);
    for (int lightIndex = 0; lightIndex < MaximumLights; ++lightIndex)
    {
        if (lightIndex >= lightCount)
        {
            break;
        }
        AccumulateSceneLight(roughnessMetallic, lightIndex, normal, viewDirection, diffuseLight, specularLight);
    }
    vec3 color = surfaceBase * max(MaterialAmbientColor.rgb, vec3(0.0)) * max(AmbientColorStrength.rgb, vec3(0.0)) *
                     max(AmbientColorStrength.w, 0.0) * (1.0 - clamp(roughnessMetallic.y, 0.0, 1.0)) +
                 surfaceBase * max(MaterialDiffuseColor.rgb, vec3(0.0)) * diffuseLight + specularLight +
                 max(MaterialEmissiveColor.rgb, vec3(0.0));
    color += surfaceBase * max(MaterialDiffuseColor.rgb, vec3(0.0)) * (1.0 - LumenDielectricReflectance) *
             (1.0 - clamp(roughnessMetallic.y, 0.0, 1.0)) * LumenTranslucentIrradiance(WorldPosition, normal);
    color = ApplySurfaceFog(color);
    // HDR keeps scene radiance above one until the separate tone-map pass.
    const float MaximumHalfFloatRadiance = 65504.0;
    OutColor = vec4(
        ShadingParameters.w > 0.5 ? clamp(color, 0.0, MaximumHalfFloatRadiance) : PrepareDisplayLinear(color), alpha);
}

void main()
{
    ShadeSurface();
#ifdef EVANS_WEIGHTED_TRANSPARENCY
    // Lighting and fragment-depth fog precede order-independent statistics.
    // Independent MRT blending adds the first output and multiplies revealage
    // by one minus the opacity carried by the second output.
    float opacity = clamp(OutColor.a, 0.0, 1.0);
    OutRevealage = opacity;
    if (opacity <= 0.0)
    {
        OutColor = vec4(0.0);
        return;
    }
    float depthPreference = 1.0 - clamp(gl_FragCoord.z, 0.0, 1.0) * TransparencyWeights.z;
    float weight =
        max(pow(opacity, TransparencyWeights.x) * pow(depthPreference, TransparencyWeights.y), TransparencyWeights.w);
    float weightedOpacity = opacity * weight;
    OutColor = vec4(OutColor.rgb * weightedOpacity, weightedOpacity);
#endif
}

#endif
