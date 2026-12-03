#version 450

#include "TextureSampling.glsl"

#include "ShadowAtlasReceiver.glsl"

#include "MaterialTangent.glsl"

#include "MaterialRoughness.glsl"

layout(set = 3, binding = 7, std140) uniform LTCLookup
{
    vec4 LTCValues[864];
};

#define EVANS_PIXEL_MATERIAL_LOBES 1
#include "LayeredMaterial.glsl"
#undef EVANS_PIXEL_MATERIAL_LOBES

#ifndef EVANS_VERTEX_STAGE
#include "ShadowRayQuery.glsl"

const float ShadowRaySurfaceStrength = 0.55;

#endif
#ifndef EVANS_VERTEX_STAGE
#include "LumenTranslucentReceiver.glsl"

#endif

// Vulkan physically based rectangle emitters: midpoint surface quadrature of the
// full GGX/Smith/Schlick BRDF. CPU preparation converts one-sided total power
// to radiance (Phi = pi * area * Le); W selects the N x N integration grid.
// Visibility comes from the selected raster shadow method, shared by emitter
// samples. This does not claim exact per-sample visibility or analytic GGX.
// Reference: PBRT 4e, Area Lights, https://pbr-book.org/4ed/Light_Sources/Area_Lights
// Karis' smooth inverse-square window (Filament, Punctual lights).
// Range is measured at each emitter sample; zero keeps infinite support.
#ifndef EVANS_SPOT_CONE_WINDOW
#define EVANS_SPOT_CONE_WINDOW
// Smooth punctual cone attenuation; directions point from the emitter outward.
float SpotConeWindow(float kind, vec3 emission, vec3 toLight, vec2 cone)
{
    if (kind < 2.5 || kind > 3.5)
    {
        return 1.0;
    }
    float cosine = -dot(emission, toLight) * inversesqrt(max(dot(emission, emission) * dot(toLight, toLight), 1.0e-20));
    if (cone.x == cone.y)
    {
        return cosine >= cone.y ? 1.0 : 0.0;
    }
    float weight = clamp((cosine - cone.y) / (cone.x - cone.y), 0.0, 1.0);
    return weight * weight;
}
#endif

float LightRangeWindow(vec3 delta, float range)
{
    if (range <= 0.0)
    {
        return 1.0;
    }
    if (any(greaterThanEqual(abs(delta), vec3(range))))
    {
        return 0.0;
    }
    vec3 ratio = delta / range;
    float radiusFractionSquared = dot(ratio, ratio);
    float window = clamp(1.0 - radiusFractionSquared * radiusFractionSquared, 0.0, 1.0);
    return window * window;
}

// Cook-Torrance microfacet reflection: GGX, separable Smith masking, Schlick Fresnel.
// Walter et al. (2007), Microfacet Models for Refraction through Rough Surfaces.
// Vulkan uses independent GLSL, explicit descriptor bindings, and row-major host matrices.
const int MaximumLights = 4;
const float Pi = 3.141592653589793;
const float MinimumRoughness = 0.045;
const float DistributionEpsilon = 1.0e-12;
const float BrdfEpsilon = 1.0e-6;
const float DielectricFresnel = 0.04;
const float SchlickExponent = 5.0;
const float MicrofacetNormalization = 4.0;
const int DirectionalLight = 0;
const int PointLight = 1;
const int AreaLight = 2;
const int AreaGridSize = 2;
const float AreaSampleWeight = 0.25;
const float AreaSampleOffset = 0.25;
const float NormalizeEpsilon = 1.0e-12;
const float HomogeneousEpsilon = 1.0e-7;
const float DistanceEpsilon = 1.0e-6;
const float UvDeterminantEpsilon = 1.0e-10;
const float ParallelAxisThreshold = 0.999;
const float OutlineWorldScale = 0.01;
const float OverlayMode = 0.5;
const float OutlineMode = 1.5;

const float ShadowStrength = 0.55;
const float MinimumShadowCosine = 0.15;
const float MaximumReceiverBias = 0.0045;
const float ReceiverBias = 0.00035;
const float ReceiverSlopeBias = 0.00060;
const float SrgbLinearThreshold = 0.04045;
const float SrgbLinearScale = 12.92;
const float SrgbPowerOffset = 0.055;
const float SrgbPowerScale = 1.055;
const float SrgbExponent = 2.4;

struct SceneLight
{
    vec4 PositionType;
    vec4 DirectionIntensity;
    vec4 ColorCastShadows;
    vec4 AreaSizePadding;
};
layout(set = 0, binding = 0, std140, row_major) uniform DrawConstants
{
    mat4 World;
    mat4 NormalWorld;
    mat4 ViewProjection;
    mat4 LightViewProjection;
    vec4 PipelineColor;
    vec4 MaterialDiffuseColor;
    vec4 MaterialAmbientColor;
    vec4 MaterialSpecularColor;
    vec4 MaterialEmissiveColor;
    vec4 MaterialParameters;
    vec4 AmbientColorStrength;
    vec4 CameraLightCount;
    vec4 RenderParameters;
    uvec4 TextureFlags;
    SceneLight Lights[MaximumLights];
    vec4 ShadingParameters;
    vec4 CoatSheen, Anisotropy;
}
Draw;

vec3 NormalizeOr(vec3 value, vec3 fallback)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > NormalizeEpsilon ? value * inversesqrt(lengthSquared) : fallback;
}
vec3 DecodeSrgb(vec3 color)
{
    vec3 linear = color / SrgbLinearScale;
    vec3 power = pow((color + SrgbPowerOffset) / SrgbPowerScale, vec3(SrgbExponent));
    return mix(power, linear, lessThanEqual(color, vec3(SrgbLinearThreshold)));
}

void EvaluateSample(vec2 roughnessMetallic, vec3 lightVector, vec3 radiance, float visibility, vec3 normal,
                    vec3 viewDirection, vec3 albedo, inout vec3 diffuse, inout vec3 specular)
{
    if (UsesSurfaceLobes())
    {
        vec3 layeredDirection = LobeUnit(lightVector, normal);
        LobeResponse layers = EvaluateSurfaceLobes(
            normal, viewDirection, layeredDirection, albedo,
            mix(vec3(0.04, 0.04, 0.04), clamp(albedo, 0.0, 1.0), clamp(roughnessMetallic.y, 0.0, 1.0)),
            roughnessMetallic.x, roughnessMetallic.y, PixelCoatSheen, PixelAnisotropy);
        vec3 incident = radiance * visibility * max(dot(normal, layeredDirection), 0.0);
        diffuse += incident * layers.Diffuse;
        specular += incident * layers.Specular;
        return;
    }
    float distanceSquared = dot(lightVector, lightVector);
    if (distanceSquared <= NormalizeEpsilon)
    {
        return;
    }
    vec3 direction = lightVector * inversesqrt(distanceSquared);
    float cosine = clamp(dot(normal, direction), 0.0, 1.0);
    if (cosine <= 0.0)
    {
        return;
    }
    vec3 visibleRadiance = radiance * visibility;
    vec3 halfway = NormalizeOr(direction + viewDirection, normal);
    float nDotV = clamp(dot(normal, viewDirection), 0.0, 1.0);
    if (nDotV <= 0.0)
    {
        return;
    }
    float nDotH = clamp(dot(normal, halfway), 0.0, 1.0);
    float vDotH = clamp(dot(viewDirection, halfway), 0.0, 1.0);
    float roughness = clamp(roughnessMetallic.x, MinimumRoughness, 1.0);
    float metallic = clamp(roughnessMetallic.y, 0.0, 1.0);
    float alpha = roughness * roughness;
    float alphaSquared = alpha * alpha;
    float ggxBase = nDotH * nDotH * (alphaSquared - 1.0) + 1.0;
    float distribution = alphaSquared / max(Pi * ggxBase * ggxBase, DistributionEpsilon);
    float masking = 2.0 * nDotV / (nDotV + sqrt(alphaSquared + (1.0 - alphaSquared) * nDotV * nDotV));
    float shadowing = 2.0 * cosine / (cosine + sqrt(alphaSquared + (1.0 - alphaSquared) * cosine * cosine));
    vec3 f0 = mix(vec3(DielectricFresnel), clamp(albedo, 0.0, 1.0), metallic);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - vDotH, SchlickExponent);
    vec3 microfacet = (fresnel * MicrofacetEnergyCompensation(f0, nDotV, roughness)) * distribution * masking *
                      shadowing / max(MicrofacetNormalization * nDotV * cosine, BrdfEpsilon);
    diffuse += visibleRadiance * (1.0 - fresnel) * (1.0 - metallic) * cosine / Pi;
    specular += visibleRadiance * microfacet * cosine;
}

#include "LTCAreaLight.glsl"

void EvaluateSceneLight(vec2 roughnessMetallic, int index, vec3 position, vec3 normal, vec3 viewDirection, vec3 albedo,
                        float visibility, inout vec3 diffuse, inout vec3 specular)
{
    SceneLight light = Draw.Lights[index];
    int type = int(light.PositionType.w + 0.5);
    vec3 radiance = max(light.ColorCastShadows.rgb, vec3(0.0)) * max(light.DirectionIntensity.w, 0.0);
    if (type == DirectionalLight)
    {
        EvaluateSample(roughnessMetallic, light.DirectionIntensity.xyz, radiance, visibility, normal, viewDirection,
                       albedo, diffuse, specular);
        return;
    }
    if ((type == PointLight || int(type) == 3))
    {
        vec3 displacement = light.PositionType.xyz - position;
        float distanceSquared = max(dot(displacement, displacement), DistanceEpsilon);
        EvaluateSample(roughnessMetallic, displacement,
                       radiance *
                           (LightRangeWindow(displacement, light.AreaSizePadding.z) *
                            SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, displacement,
                                           light.AreaSizePadding.xy)) /
                           distanceSquared,
                       visibility, normal, viewDirection, albedo, diffuse, specular);
        return;
    }
    vec3 emission = NormalizeOr(light.DirectionIntensity.xyz, vec3(0.0, -1.0, 0.0));
    vec3 axis = abs(emission.y) < ParallelAxisThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = NormalizeOr(cross(axis, emission), vec3(1.0, 0.0, 0.0));
    vec3 bitangent = NormalizeOr(cross(emission, tangent), vec3(0.0, 0.0, 1.0));
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    if (true && light.AreaSizePadding.w > 0.0 && !UsesSurfaceLobes() && fract(light.AreaSizePadding.w) > 0.25)
    {
        vec3 ltcDiffuse, ltcSpecular;
        LTCEvaluate(light.PositionType.xyz - position, emission, tangent * (0.5 * light.AreaSizePadding.x),
                    bitangent * (0.5 * light.AreaSizePadding.y), normal, viewDirection, roughnessMetallic.x,
                    roughnessMetallic.y,
                    mix(vec3(0.04, 0.04, 0.04), clamp(albedo, 0.0, 1.0), clamp(roughnessMetallic.y, 0.0, 1.0)),
                    ltcDiffuse, ltcSpecular);
        vec3 ltcRadiance =
            radiance * visibility * LightRangeWindow(light.PositionType.xyz - position, light.AreaSizePadding.z);
        diffuse += ltcRadiance * ltcDiffuse;
        specular += ltcRadiance * ltcSpecular;
        return;
    }
    bool physicalEmitter = light.AreaSizePadding.w > 0.0;
    int emitterGrid =
        physicalEmitter ? int(clamp(light.AreaSizePadding.w, MinimumEmitterGrid, MaximumEmitterGrid)) : AreaGridSize;
    float emitterSampleWeight = (physicalEmitter ? abs(light.AreaSizePadding.x * light.AreaSizePadding.y) : 1.0) /
                                float(emitterGrid * emitterGrid);
    for (int y = 0; y < emitterGrid; ++y)
    {
        for (int x = 0; x < emitterGrid; ++x)
        {
            vec2 offset = vec2(((float(x) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter),
                               ((float(y) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter));
            vec3 samplePosition = light.PositionType.xyz + tangent * offset.x * light.AreaSizePadding.x +
                                  bitangent * offset.y * light.AreaSizePadding.y;
            vec3 displacement = samplePosition - position;
            float distanceSquared = max(dot(displacement, displacement), DistanceEpsilon);
            vec3 direction = displacement * inversesqrt(distanceSquared);
            float emitterCosine = max(dot(emission, -direction), 0.0);
            EvaluateSample(roughnessMetallic, direction,
                           radiance * (emitterSampleWeight * emitterCosine *
                                       (LightRangeWindow(displacement, light.AreaSizePadding.z) *
                                        SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, displacement,
                                                       light.AreaSizePadding.xy)) /
                                       distanceSquared),
                           visibility, normal, viewDirection, albedo, diffuse, specular);
        }
    }
}

#ifdef EVANS_VERTEX_STAGE
// Depth capture and material replay require identical raster positions.
invariant gl_Position;
precise gl_Position;
layout(location = 0) in vec3 InPosition;
layout(location = 1) in vec3 InNormal;
layout(location = 2) in vec4 InColor;
layout(location = 3) in vec2 InTexCoord;
layout(location = 0) out vec3 WorldPosition;
layout(location = 1) out vec3 WorldNormal;
layout(location = 2) out vec4 VertexColor;
layout(location = 3) out vec4 LightPosition;
layout(location = 4) out vec2 TexCoord;
void main()
{
    vec4 position = Draw.World * vec4(InPosition, 1.0);
    vec3 normal = NormalizeOr(mat3(Draw.NormalWorld) * InNormal, vec3(0.0, 1.0, 0.0));
    if (Draw.RenderParameters.y > OutlineMode)
    {
        position.xyz += normal * Draw.MaterialParameters.w * OutlineWorldScale;
    }
    gl_Position = Draw.ViewProjection * position;
    gl_Position.y = -gl_Position.y;
    WorldPosition = position.xyz / max(abs(position.w), HomogeneousEpsilon);
    WorldNormal = normal;
    VertexColor = vec4(DecodeSrgb(clamp(InColor.rgb, 0.0, 1.0)), InColor.a);
    LightPosition = Draw.LightViewProjection * position;
    TexCoord = vec2(InTexCoord.x, 1.0 - InTexCoord.y);
}
#else
layout(location = 0) in vec3 WorldPosition;
layout(location = 1) in vec3 WorldNormal;
layout(location = 2) in vec4 VertexColor;
layout(location = 3) in vec4 LightPosition;
layout(location = 4) in vec2 TexCoord;
layout(set = 0, binding = 1) uniform texture2D ShadowDepth;
layout(set = 0, binding = 2) uniform texture2D DiffuseImage;
layout(set = 0, binding = 3) uniform texture2D NormalImage;
layout(set = 0, binding = 4) uniform texture2D OpacityImage;
layout(set = 0, binding = 5) uniform sampler SurfaceSampler;

// Sample-frequency contact lookup must not move the existing pixel-centred
// material/alpha evaluation. In particular, cutouts must match the depth pass.
#if defined(EVANS_CONTACT_RECEIVER) && defined(EVANS_MULTISAMPLE)
#define WorldPosition interpolateAtOffset(WorldPosition, vec2(0.0))
#define WorldNormal interpolateAtOffset(WorldNormal, vec2(0.0))
#define VertexColor interpolateAtOffset(VertexColor, vec2(0.0))
#define LightPosition interpolateAtOffset(LightPosition, vec2(0.0))
#define TexCoord interpolateAtOffset(TexCoord, vec2(0.0))
#endif

// Contact is a separate camera-depth producer. Apply artistic strength once:
// (1 - strength) + strength * rawMapVisibility * rawContactVisibility.
#if defined(EVANS_CONTACT_RECEIVER)
layout(set = 0, binding = 6) uniform texture2DArray ContactImage;
#endif
float ComposeContact(float primaryVisibility)
{
#if defined(EVANS_CONTACT_RECEIVER)
    const float ContactShadowStrength = 0.55;
#ifdef EVANS_MULTISAMPLE
    int sampleIndex = gl_SampleID;
#else
    int sampleIndex = 0;
#endif
    float contact =
        texelFetch(sampler2DArray(ContactImage, SurfaceSampler), ivec3(ivec2(gl_FragCoord.xy), sampleIndex), 0).r;
    return mix(1.0 - ContactShadowStrength, primaryVisibility, contact);
#else
    return primaryVisibility;
#endif
}

layout(location = 0) out vec4 OutColor;
#ifdef EVANS_WEIGHTED_TRANSPARENCY
layout(location = 1) out float RevealageOpacity;
layout(push_constant) uniform WeightedCoverageParameters
{
    vec4 Weights; // opacity exponent, depth exponent, depth scale, minimum weight
}
Transparency;
#endif

float CompareShadow(ivec2 pixel, float receiverDepth)
{
    return receiverDepth > texelFetch(sampler2D(ShadowDepth, SurfaceSampler), pixel, 0).r ? 1.0 : 0.0;
}
// Set 1 is shared by Vulkan lighting layouts; images are separate descriptors
// so this path requires neither descriptor indexing nor non-uniform indexing.
const int CsmMaximumSplits = 4;
layout(set = 1, binding = 0, std140, row_major) uniform CascadeConstants
{
    mat4 LightMatrices[CsmMaximumSplits];
    vec4 FarDepths;
    vec4 BlendDepths;
    vec4 EyeDepthPlane;
    vec4 Parameters; // near, far, count, resolution
    vec4 Filtering;  // radius (zero means hard), comparison count, reserved
}
Csm;
layout(set = 1, binding = 1) uniform texture2D CsmDepth0;
layout(set = 1, binding = 2) uniform texture2D CsmDepth1;
layout(set = 1, binding = 3) uniform texture2D CsmDepth2;
layout(set = 1, binding = 4) uniform texture2D CsmDepth3;
layout(set = 1, binding = 5) uniform sampler CsmNearest;
const float CsmDirectionEpsilon = 1.0e-12;
const float CsmProjectionEpsilon = 1.0e-7;
const float CsmBlendEpsilon = 1.0e-6;
const float CsmCosineFloor = 0.15;
const float CsmBaseBias = 0.00035;
const float CsmSlopeBias = 0.00060;
const float CsmBiasCeiling = 0.0045;
const float CsmOcclusionStrength = 0.55;

#include "CascadedShadowReceiver.glsl"

float ShadowVisibility(vec3 normal, vec3 lightVector)
{
    if (Draw.RenderParameters.x >= OverlayMode && ShadowRayEnabled())
    {
        return 1.0 - ShadowRaySurfaceStrength * (1.0 - ShadowRayVisibility(WorldPosition, normal, lightVector));
    }
    if (Draw.RenderParameters.x >= OverlayMode && Csm.Parameters.z > 0.0)
    {
        return CsmVisibility(WorldPosition, normal, lightVector);
    }
    if (Draw.RenderParameters.x < OverlayMode || abs(LightPosition.w) < HomogeneousEpsilon)
    {
        return 1.0;
    }
    vec3 projected = LightPosition.xyz / LightPosition.w;
    vec2 uv = vec2(projected.x * 0.5 + 0.5, -projected.y * 0.5 + 0.5);
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    ivec2 extent = textureSize(sampler2D(ShadowDepth, SurfaceSampler), 0);
    float cosine = clamp(dot(normal, NormalizeOr(lightVector, normal)), 0.0, 1.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, MinimumShadowCosine);
    float bias = min(MaximumReceiverBias, ReceiverBias + ReceiverSlopeBias * slope);
    // Manual depth fetch keeps hard edges distinct from comparison filtering.
    if (Csm.Filtering.x == 0.0)
    {
        ivec2 pixel = clamp(ivec2(floor(uv * vec2(extent))), ivec2(0), extent - 1);
        return 1.0 - ShadowStrength * CompareShadow(pixel, (projected.z - bias));
    }
    vec2 position = uv * vec2(extent) - 0.5;
    ivec2 base = ivec2(floor(position));
    vec2 fraction = fract(position);
    float occlusion = 0.0;
    for (int y = -int(Csm.Filtering.x); y <= int(Csm.Filtering.x); ++y)
    {
        for (int x = -int(Csm.Filtering.x); x <= int(Csm.Filtering.x); ++x)
        {
            ivec2 p00 = clamp(base + ivec2(x, y), ivec2(0), extent - 1);
            ivec2 p10 = clamp(p00 + ivec2(1, 0), ivec2(0), extent - 1);
            ivec2 p01 = clamp(p00 + ivec2(0, 1), ivec2(0), extent - 1);
            ivec2 p11 = clamp(p00 + ivec2(1, 1), ivec2(0), extent - 1);
            float depth = projected.z - bias;
            occlusion += mix(mix(CompareShadow(p00, depth), CompareShadow(p10, depth), fraction.x),
                             mix(CompareShadow(p01, depth), CompareShadow(p11, depth), fraction.x), fraction.y);
        }
    }
    return 1.0 - ShadowStrength * occlusion / Csm.Filtering.y;
}

#include "MaterialCoverage.glsl"
#include "MaterialParameters.glsl"

#include "MaterialNormal.glsl"

// Transparent fragments read their own cumulative medium before source-over.
// Density integration lives in the independent VolumetricFog technique source.
#include "SurfaceFog.glsl"
#ifdef EVANS_WEIGHTED_TRANSPARENCY
void EvaluateMaterialSurface()
#else
void main()
#endif
{
    EVMaterialCoverage material = ReadMaterialCoverage();
    vec4 texel = material.Diffuse;
    vec3 surfaceMap = material.SurfaceMap;
    vec2 roughnessMetallic = ReadMaterialParameters(surfaceMap);
    float alpha = material.Alpha;
    ApplyAlphaClip(alpha);
    // Rasterize the same triangle depth as the fill; keep a pixel-width edge.
    if (Draw.RenderParameters.y > 1.0 && Draw.RenderParameters.y < 1.5)
    {
        vec3 wireBary = VertexColor.rgb;
        vec3 wireDx = dFdx(wireBary), wireDy = dFdy(wireBary);
        vec3 wireDistance = wireBary / max(sqrt(wireDx * wireDx + wireDy * wireDy), vec3(1.0e-8));
        if (min(wireDistance.x, min(wireDistance.y, wireDistance.z)) > 0.75)
        {
            discard;
        }
    }
    if (Draw.RenderParameters.y > OverlayMode)
    {
        OutColor = vec4(ApplySurfaceFog(DecodeSrgb(clamp(Draw.PipelineColor.rgb, 0.0, 1.0))), alpha);
        return;
    }
    vec3 base = VertexColor.rgb * max(Draw.PipelineColor.rgb, vec3(0.0)) * max(texel.rgb, vec3(0.0));
    vec3 albedo = base * max(Draw.MaterialDiffuseColor.rgb, vec3(0.0));
    vec3 normal = SurfaceNormal();
    PixelCoatSheen = Draw.CoatSheen;
    PixelAnisotropy = PackSurfaceAnisotropy(normal, dFdx(WorldPosition), dFdy(WorldPosition), dFdx(TexCoord),
                                            dFdy(TexCoord), Draw.Anisotropy);
    vec3 viewDirection = NormalizeOr(Draw.CameraLightCount.xyz - WorldPosition, normal);
    vec3 diffuse = vec3(0.0);
    vec3 specular = vec3(0.0);
    for (int index = 0; index < min(int(Draw.CameraLightCount.w + 0.5), MaximumLights); ++index)
    {
        SceneLight light = Draw.Lights[index];
        vec3 shadowVector = int(light.PositionType.w + 0.5) == DirectionalLight
                                ? light.DirectionIntensity.xyz
                                : light.PositionType.xyz - WorldPosition;
        float visibility = index == int(Draw.RenderParameters.z) && light.ColorCastShadows.w > OverlayMode
                               ? ComposeContact(ShadowVisibility(normal, shadowVector))
                               : 1.0;
        if (light.ColorCastShadows.w > 1.5)
        {
            visibility =
                AtlasSurfaceVisibilitySeparate(ShadowDepth, SurfaceSampler, light.ColorCastShadows.w, WorldPosition,
                                               normal, shadowVector, Draw.RenderParameters.x >= OverlayMode);
            if (index == int(Draw.RenderParameters.z))
            {
                visibility = ComposeContact(visibility);
            }
        }
        EvaluateSceneLight(roughnessMetallic, index, WorldPosition, normal, viewDirection, albedo, visibility, diffuse,
                           specular);
    }
    vec3 color = base * max(Draw.MaterialAmbientColor.rgb, vec3(0.0)) * max(Draw.AmbientColorStrength.rgb, vec3(0.0)) *
                     max(Draw.AmbientColorStrength.w, 0.0) * (1.0 - clamp(roughnessMetallic.y, 0.0, 1.0)) +
                 albedo * diffuse + specular + max(Draw.MaterialEmissiveColor.rgb, vec3(0.0));
    color = max(color, vec3(0.0));
    color += albedo * (1 - LumenDielectricReflectance) * (1.0 - clamp(roughnessMetallic.y, 0.0, 1.0)) *
             LumenTranslucentIrradiance(WorldPosition, normal);
    color = ApplySurfaceFog(color);
    // HDR attachments retain radiance; the legacy display path remains exact.
    if (Draw.ShadingParameters.w <= 0.5)
    {
        color /= max(1.0, max(color.r, max(color.g, color.b)));
        color = clamp(color, 0.0, 1.0);
    }
    const float MaximumHalfFloatRadiance = 65504.0;
    OutColor = vec4(min(color, vec3(MaximumHalfFloatRadiance)), alpha);
}
#ifdef EVANS_WEIGHTED_TRANSPARENCY
void main()
{
    EvaluateMaterialSurface();
    // Preserve this shader's material lighting and fragment-depth fog, then
    // emit the two statistics consumed by the independent Vulkan resolve.
    float coverage = clamp(OutColor.a, 0.0, 1.0);
    RevealageOpacity = coverage;
    if (coverage == 0.0)
    {
        OutColor = vec4(0.0);
        return;
    }
    float depthFactor = 1.0 - clamp(gl_FragCoord.z, 0.0, 1.0) * Transparency.Weights.z;
    float weightedCoverage =
        coverage *
        max(pow(coverage, Transparency.Weights.x) * pow(depthFactor, Transparency.Weights.y), Transparency.Weights.w);
    OutColor = vec4(OutColor.rgb * weightedCoverage, weightedCoverage);
}
#endif
#endif
