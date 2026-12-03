#version 450

#ifndef EVANS_VERTEX_STAGE
layout(set = 0, binding = 15) uniform sampler2D ShadingRateImage;
bool EVRateLeader(ivec2 pixel)
{
    ivec2 cell = min(pixel / 4, max(textureSize(ShadingRateImage, 0), ivec2(1)) - 1);
    int rate = int(clamp(round(texelFetch(ShadingRateImage, cell, 0).x), 1.0, 4.0));
    return all(equal(pixel % rate, ivec2(0)));
}
#endif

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
vec3 ToonTextureColor(texture2D image, sampler imageSampler, vec2 uv, vec2 uvDx, vec2 uvDy, float virtualFlags)
{
    vec3 color = vec3(0.0);
    for (int row = -ToonTextureKernelRadius; row <= ToonTextureKernelRadius; ++row)
    {
        for (int column = -ToonTextureKernelRadius; column <= ToonTextureKernelRadius; ++column)
        {
            color += EVSampleGradSeparate(image, imageSampler,
                                          uv + ToonTextureRadius * (float(column) * uvDx + float(row) * uvDy), uvDx,
                                          uvDy, virtualFlags)
                         .rgb;
        }
    }
    return color * ToonTextureSampleWeight;
}

#ifndef EVANS_VERTEX_STAGE
#include "LumenTranslucentReceiver.glsl"

#endif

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

// Independent native Vulkan PCSS receivers. Programs 0..4 retain the Vulkan
// forward material interfaces, 5/6 light the single-/multisample G-buffer, and
// 7 injects shadowed volume segments. The volume prefix scan remains a separate
// technique. No shader includes or cross-API source translation are used.
// PCSSConstants extends each existing dynamic UBO, preserving the four-set
// forward layout and immutable per-draw uploads on Vulkan 1.0 devices.
#ifndef EVANS_PCSS_PROGRAM
#define EVANS_PCSS_PROGRAM 0
#endif
#if EVANS_PCSS_PROGRAM == 6
#define EVANS_MULTISAMPLE 1
#endif
#ifdef EVANS_VERTEX_STAGE
layout(location = 0) out vec2 ScreenUV;
void main()
{
    const float FullscreenEdge = 3.0;
    vec2 corner = gl_VertexIndex == 1   ? vec2(FullscreenEdge, -1.0)
                  : gl_VertexIndex == 2 ? vec2(-1.0, FullscreenEdge)
                                        : vec2(-1.0);
    ScreenUV = corner * 0.5 + 0.5;
    gl_Position = vec4(corner, 0.0, 1.0);
}
#else
const int PCSSMapCount = 5; // One single map and four cascade intervals.
struct PCSSData
{
    vec4 ProjectionMetrics[PCSSMapCount];
    vec4 EmitterAndLimits;
    uvec4 SamplesAndMaps;
};
const int MaximumLights = 4;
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
#if EVANS_PCSS_PROGRAM < 5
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
    PCSSData PCSS;
}
Draw;

#define Pcss Draw.PCSS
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
layout(location = 0) out vec4 OutColor;
#ifdef EVANS_WEIGHTED_TRANSPARENCY
layout(location = 1) out float RevealageOpacity;
layout(push_constant) uniform WeightedCoverageParameters
{
    vec4 Weights; // opacity exponent, depth exponent, depth scale, minimum weight
}
Transparency;
#endif

#if EVANS_PCSS_PROGRAM == 2
layout(location = 5) in vec3 DiffuseFront;
layout(location = 6) in vec3 SpecularFront;
layout(location = 7) in vec3 DiffuseBack;
layout(location = 8) in vec3 SpecularBack;
layout(location = 9) in vec3 ShadowDiffuseFront;
layout(location = 10) in vec3 ShadowSpecularFront;
layout(location = 11) in vec3 ShadowDiffuseBack;
layout(location = 12) in vec3 ShadowSpecularBack;
#endif
#elif EVANS_PCSS_PROGRAM < 7
layout(location = 0) in vec2 ScreenUV;
layout(location = 0) out vec4 OutRadiance;
layout(set = 0, binding = 0, std140, row_major) uniform LightingConstants
{
    mat4 InverseViewProjection;
    mat4 LightViewProjection;
    vec4 CameraLightCount;
    vec4 ShadingParameters;
    uvec4 Options;
    vec4 BackgroundColor;
    SceneLight Lights[MaximumLights];
    PCSSData PCSS;
}
Lighting;
#if defined(EVANS_MULTISAMPLE)
layout(set = 0, binding = 1) uniform texture2DMS DiffuseOpacityImage;
layout(set = 0, binding = 2) uniform texture2DMS NormalRoughnessImage;
layout(set = 0, binding = 3) uniform texture2DMS SpecularShininessImage;
layout(set = 0, binding = 4) uniform texture2DMS AmbientMetallicImage;
layout(set = 0, binding = 5) uniform texture2DMS EmissionImage;
layout(set = 0, binding = 13) uniform texture2DMS CoatSheenImage;
layout(set = 0, binding = 14) uniform texture2DMS AnisotropyImage;
layout(set = 0, binding = 6) uniform texture2DMS SceneDepth;
#else
layout(set = 0, binding = 1) uniform texture2D DiffuseOpacityImage;
layout(set = 0, binding = 2) uniform texture2D NormalRoughnessImage;
layout(set = 0, binding = 3) uniform texture2D SpecularShininessImage;
layout(set = 0, binding = 4) uniform texture2D AmbientMetallicImage;
layout(set = 0, binding = 5) uniform texture2D EmissionImage;
layout(set = 0, binding = 13) uniform texture2D CoatSheenImage;
layout(set = 0, binding = 14) uniform texture2D AnisotropyImage;
layout(set = 0, binding = 6) uniform texture2D SceneDepth;
#endif
layout(set = 0, binding = 7) uniform texture2D ShadowDepth;
layout(set = 0, binding = 8) uniform sampler NearestSampler;
#define Pcss Lighting.PCSS
#else
const uint SceneLightLimit = 4u;
const uint ShadowCascadeLimit = 4u;
struct LightRecord
{
    vec4 PositionKind;
    vec4 DirectionStrength;
    vec4 ColorCastsShadow;
    vec4 RectangleExtent;
};
// The host packs the 128-byte medium followed by the 704-byte lighting block.
// Each pass owns a distinct dynamic UBO range and immutable descriptor set.
layout(set = 0, binding = 0, std140, row_major) uniform TransportParameters
{
    mat4 InverseCamera;
    vec4 DensityHeightRange;
    vec4 AmbientRadiance;
    vec4 ViewportCells;
    uvec4 MediumControl;
    vec4 AlbedoPhase;
    vec4 IntensityBias;
    uvec4 LightControl;
    mat4 PrimaryShadowMatrix;
    LightRecord SceneLights[SceneLightLimit];
    mat4 CascadeMatrices[ShadowCascadeLimit];
    vec4 CascadeFarPlanes;
    vec4 CascadeBlendPlanes;
    vec4 EyeDepthPlane;
    vec4 CascadeParameters;
    vec4 ShadowFilter;
    PCSSData PCSS;
}
Parameters;
layout(set = 0, binding = 1) uniform sampler2D PreviousTransport;
// Full-scene storage preserves lights before the opaque depth interval.
layout(set = 0, binding = 7, std430) readonly buffer VolumeSceneStorage
{
    LightRecord VolumeSceneLights[];
};
layout(set = 0, binding = 2) uniform sampler2D PrimaryShadowDepth;
layout(set = 0, binding = 3) uniform sampler2D FirstCascadeDepth;
layout(set = 0, binding = 4) uniform sampler2D SecondCascadeDepth;
layout(set = 0, binding = 5) uniform sampler2D ThirdCascadeDepth;
layout(set = 0, binding = 6) uniform sampler2D FourthCascadeDepth;
layout(location = 0) out vec4 IntegratedTransport;

#define Pcss Parameters.PCSS
#endif
#if EVANS_PCSS_PROGRAM < 7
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
#if EVANS_PCSS_PROGRAM < 5
#define PrimaryImage sampler2D(ShadowDepth, SurfaceSampler)
#define EVAtlasSource ShadowDepth, SurfaceSampler
#define EVAtlasSurfaceVisibility AtlasSurfaceVisibilitySeparate
#define EVAtlasVisibility AtlasVisibilitySeparate
#else
#define PrimaryImage sampler2D(ShadowDepth, NearestSampler)
#define EVAtlasSource ShadowDepth, NearestSampler
#define EVAtlasSurfaceVisibility AtlasSurfaceVisibilitySeparate
#define EVAtlasVisibility AtlasVisibilitySeparate
#endif
#define CascadeImage0 sampler2D(CsmDepth0, CsmNearest)
#define CascadeImage1 sampler2D(CsmDepth1, CsmNearest)
#define CascadeImage2 sampler2D(CsmDepth2, CsmNearest)
#define CascadeImage3 sampler2D(CsmDepth3, CsmNearest)
#else
#define PrimaryImage PrimaryShadowDepth
#define EVAtlasSource PrimaryShadowDepth
#define EVAtlasSurfaceVisibility AtlasSurfaceVisibility
#define EVAtlasVisibility AtlasVisibility
#define CascadeImage0 FirstCascadeDepth
#define CascadeImage1 SecondCascadeDepth
#define CascadeImage2 ThirdCascadeDepth
#define CascadeImage3 FourthCascadeDepth
#endif
#if defined(EVANS_CONTACT_RECEIVER)
#if EVANS_PCSS_PROGRAM < 5
#define CONTACT_BINDING 6
#define CONTACT_SAMPLER SurfaceSampler
#else
#define CONTACT_BINDING 9
#define CONTACT_SAMPLER NearestSampler
#endif
#endif

// Sample-frequency contact lookup must not move the existing pixel-centred
// material/alpha evaluation. In particular, cutouts must match the depth pass.
#if defined(EVANS_CONTACT_RECEIVER) && defined(EVANS_MULTISAMPLE) && EVANS_PCSS_PROGRAM < 5
#define WorldPosition interpolateAtOffset(WorldPosition, vec2(0.0))
#define WorldNormal interpolateAtOffset(WorldNormal, vec2(0.0))
#define VertexColor interpolateAtOffset(VertexColor, vec2(0.0))
#define LightPosition interpolateAtOffset(LightPosition, vec2(0.0))
#define TexCoord interpolateAtOffset(TexCoord, vec2(0.0))
#define DiffuseFront interpolateAtOffset(DiffuseFront, vec2(0.0))
#define SpecularFront interpolateAtOffset(SpecularFront, vec2(0.0))
#define DiffuseBack interpolateAtOffset(DiffuseBack, vec2(0.0))
#define SpecularBack interpolateAtOffset(SpecularBack, vec2(0.0))
#define ShadowDiffuseFront interpolateAtOffset(ShadowDiffuseFront, vec2(0.0))
#define ShadowSpecularFront interpolateAtOffset(ShadowSpecularFront, vec2(0.0))
#define ShadowDiffuseBack interpolateAtOffset(ShadowDiffuseBack, vec2(0.0))
#define ShadowSpecularBack interpolateAtOffset(ShadowSpecularBack, vec2(0.0))
#endif

// Contact is a separate camera-depth producer. Apply artistic strength once:
// (1 - strength) + strength * rawMapVisibility * rawContactVisibility.
#if defined(EVANS_CONTACT_RECEIVER)
layout(set = 0, binding = CONTACT_BINDING) uniform texture2DArray ContactImage;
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
        texelFetch(sampler2DArray(ContactImage, CONTACT_SAMPLER), ivec3(ivec2(gl_FragCoord.xy), sampleIndex), 0).r;
    return mix(1.0 - ContactShadowStrength, primaryVisibility, contact);
#else
    return primaryVisibility;
#endif
}

// Constant descriptor choices avoid descriptor-indexing extensions. Vulkan GLSL
// combines separate images and samplers only at the texture instruction itself.
ivec2 ShadowExtent(uint map)
{
    if (map == 0u)
    {
        return textureSize(PrimaryImage, 0);
    }
    if (map == 1u)
    {
        return textureSize(CascadeImage0, 0);
    }
    if (map == 2u)
    {
        return textureSize(CascadeImage1, 0);
    }
    if (map == 3u)
    {
        return textureSize(CascadeImage2, 0);
    }
    return textureSize(CascadeImage3, 0);
}
float ShadowDepthAt(uint map, ivec2 pixel)
{
    if (map == 0u)
    {
        return texelFetch(PrimaryImage, pixel, 0).r;
    }
    if (map == 1u)
    {
        return texelFetch(CascadeImage0, pixel, 0).r;
    }
    if (map == 2u)
    {
        return texelFetch(CascadeImage1, pixel, 0).r;
    }
    if (map == 3u)
    {
        return texelFetch(CascadeImage2, pixel, 0).r;
    }
    return texelFetch(CascadeImage3, pixel, 0).r;
}
// Fernando, "Percentage-Closer Soft Shadows" (SIGGRAPH 2005 sketch).
// https://developer.download.nvidia.com/shaderlibrary/docs/shadow_PCSS.pdf
// Blockers are averaged in linear light distance, not projected depth. Bias
// classifies blockers/comparisons but does not change the penumbra geometry.
// The disk quadrature is deterministic; both loops have independent GUI budgets.
const float PcssPi = 3.14159265358979323846;
const float GoldenAngle = PcssPi * (3.0 - sqrt(5.0));
const float PcssProjectionEpsilon = 1.0e-7;
const float MaximumMapFraction = 0.25;

vec2 DiskSample(uint index, uint count)
{
    float angle = float(index) * GoldenAngle;
    float radius = sqrt((float(index) + 0.5) / float(count));
    return radius * vec2(cos(angle), sin(angle));
}
float LinearLightDistance(float depth, vec4 projection)
{
    if (projection.x == 0.0)
    {
        return depth * projection.y;
    }
    return projection.x * projection.y / (projection.y - depth * (projection.y - projection.x));
}
vec2 CappedFootprint(vec2 radius, ivec2 extent, float requestedLimit)
{
    vec2 texels = radius * vec2(extent);
    float largest = max(texels.x, texels.y);
    float limit = min(requestedLimit, float(min(extent.x, extent.y)) * MaximumMapFraction);
    // A uniform scale preserves non-square projection/texture ellipses.
    return largest > limit ? radius * (limit / largest) : radius;
}
float VisibilityTexel(uint map, ivec2 pixel, float receiver)
{
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, ShadowExtent(map))))
    {
        return 1.0;
    }
    return receiver <= ShadowDepthAt(map, pixel) ? 1.0 : 0.0;
}
float ComparisonBilinear(uint map, vec2 uv, float receiver)
{
    vec2 texel = uv * vec2(ShadowExtent(map)) - 0.5;
    ivec2 origin = ivec2(floor(texel));
    vec2 fraction = fract(texel);
    float upper =
        mix(VisibilityTexel(map, origin, receiver), VisibilityTexel(map, origin + ivec2(1, 0), receiver), fraction.x);
    float lower = mix(VisibilityTexel(map, origin + ivec2(0, 1), receiver),
                      VisibilityTexel(map, origin + ivec2(1, 1), receiver), fraction.x);
    return mix(upper, lower, fraction.y);
}
float PcssVisibility(uint map, vec4 clip, float bias)
{
    if ((Pcss.SamplesAndMaps.z & (1u << map)) == 0u || clip.w <= PcssProjectionEpsilon)
    {
        return 1.0;
    }
    vec3 ndc = clip.xyz / clip.w;
    // Native Vulkan depth producers flip clip Y for a positive-height viewport.
    // The resulting image and this kernel both use top-left coordinates.
    vec2 uv = ndc.xy * vec2(0.5, -0.5) + 0.5;
    if (ndc.z < 0.0 || ndc.z > 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    {
        return 1.0;
    }
    ivec2 extent = ShadowExtent(map);
    vec4 projection = Pcss.ProjectionMetrics[map];
    bool perspective = projection.x > 0.0;
    float emitter = perspective ? Pcss.EmitterAndLimits.x : Pcss.EmitterAndLimits.y;
    float receiver = ndc.z - bias;
    if (emitter == 0.0)
    {
        return VisibilityTexel(map, min(ivec2(uv * vec2(extent)), extent - 1), receiver);
    }
    float receiverDistance = LinearLightDistance(ndc.z, projection);
    if (receiverDistance <= 0.0)
    {
        return 1.0;
    }
    float searchWidth = perspective ? emitter * max(receiverDistance - projection.x, 0.0) / receiverDistance
                                    : emitter * receiverDistance;
    vec2 searchRadius = CappedFootprint(searchWidth / projection.zw, extent, Pcss.EmitterAndLimits.z);
    float blockerDistance = 0.0;
    uint blockers = 0u;
    for (uint index = 0u; index < Pcss.SamplesAndMaps.x; ++index)
    {
        ivec2 pixel = ivec2(floor((uv + DiskSample(index, Pcss.SamplesAndMaps.x) * searchRadius) * vec2(extent)));
        if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, extent)))
        {
            continue;
        }
        float depth = ShadowDepthAt(map, pixel);
        if (depth < receiver)
        {
            blockerDistance += LinearLightDistance(depth, projection);
            ++blockers;
        }
    }
    if (blockers == 0u)
    {
        return 1.0;
    }
    blockerDistance /= float(blockers);
    float separation = max(receiverDistance - blockerDistance, 0.0);
    // Perspective widths are measured at the near plane. An orthographic
    // directional emitter uses tan(angular half-angle) times the separation.
    float filterWidth = emitter * separation;
    if (perspective)
    {
        filterWidth *= projection.x / (blockerDistance * receiverDistance);
    }
    vec2 filterRadius = CappedFootprint(filterWidth / projection.zw, extent, Pcss.EmitterAndLimits.w);
    float visible = 0.0;
    for (uint index = 0u; index < Pcss.SamplesAndMaps.y; ++index)
    {
        visible += ComparisonBilinear(map, uv + DiskSample(index, Pcss.SamplesAndMaps.y) * filterRadius, receiver);
    }
    return visible / float(Pcss.SamplesAndMaps.y);
}

#if EVANS_PCSS_PROGRAM < 7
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

float CascadePCSS(int split, vec3 world, float bias)
{
    vec4 clip = Csm.LightMatrices[split] * vec4(world, 1.0);
    uint map = uint(split + 1);
    return PcssVisibility(map, clip, bias);
}
float SurfaceVisibility(vec3 world, vec3 normal, vec3 towardLight, vec4 singleClip, bool enabled)
{
    if (!enabled)
    {
        return 1.0;
    }
    float cosine = clamp(dot(normal, NormalizeOr(towardLight, normal)), 0.0, 1.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, MinimumShadowCosine);
    float bias = min(ReceiverBias + ReceiverSlopeBias * slope, MaximumReceiverBias);
    float visibility;
    int count = int(Csm.Parameters.z);
    if (count > 0)
    {
        float eyeDepth = dot(Csm.EyeDepthPlane, vec4(world, 1.0));
        if (eyeDepth < Csm.Parameters.x || eyeDepth > Csm.Parameters.y)
        {
            return 1.0;
        }
        int split = 0;
        while (split + 1 < count && eyeDepth > Csm.FarDepths[split])
        {
            ++split;
        }
        visibility = CascadePCSS(split, world, bias);
        float overlap = Csm.FarDepths[split] - Csm.BlendDepths[split];
        if (overlap > DistanceEpsilon && eyeDepth > Csm.BlendDepths[split])
        {
            float neighbor = split + 1 < count ? CascadePCSS(split + 1, world, bias) : 1.0;
            visibility = mix(visibility, neighbor, clamp((eyeDepth - Csm.BlendDepths[split]) / overlap, 0.0, 1.0));
        }
    }
    else
    {
        visibility = PcssVisibility(0u, singleClip, bias);
    }
    return 1.0 - ShadowStrength * (1.0 - visibility);
}
#endif
#if EVANS_PCSS_PROGRAM < 5
float ShadowVisibility(vec3 normal, vec3 lightVector)
{
    return SurfaceVisibility(WorldPosition, normal, lightVector, LightPosition, Draw.RenderParameters.x >= OverlayMode);
}
#if EVANS_PCSS_PROGRAM == 3
const float Pi = 3.141592653589793;
const float MinimumRoughness = 0.045;
const float DistributionEpsilon = 1.0e-12;
const float BrdfEpsilon = 1.0e-6;
const float DielectricFresnel = 0.04;
const float SchlickExponent = 5.0;
const float MicrofacetNormalization = 4.0;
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

#elif EVANS_PCSS_PROGRAM == 4
void EvaluateSample(vec2 roughnessMetallic, vec3 lightVector, vec3 radiance, float visibility, vec3 normal,
                    vec3 viewDirection, vec3 albedo, inout vec3 diffuse, inout vec3 specular)
{
    float distanceSquared = dot(lightVector, lightVector);
    if (distanceSquared <= NormalizeEpsilon)
    {
        return;
    }
    vec3 direction = lightVector * inversesqrt(distanceSquared);
    float cosine = max(dot(normal, direction), 0.0);
    vec3 visibleRadiance = radiance * visibility;
    float bands = max(Draw.ShadingParameters.z, 2.0);
    vec3 toonResponse = ToonResponse(cosine, bands);
    diffuse += visibleRadiance * toonResponse;
    vec3 halfway = NormalizeOr(direction + viewDirection, normal);
    float highlight = pow(max(dot(normal, halfway), 0.0), max(Draw.MaterialParameters.x, 1.0));

    specular += visibleRadiance * ToonHighlight(highlight);
}

#else
void EvaluateSample(vec2 roughnessMetallic, vec3 lightVector, vec3 radiance, float visibility, vec3 normal,
                    vec3 viewDirection, vec3 albedo, inout vec3 diffuse, inout vec3 specular)
{
    float distanceSquared = dot(lightVector, lightVector);
    if (distanceSquared <= NormalizeEpsilon)
    {
        return;
    }
    vec3 direction = lightVector * inversesqrt(distanceSquared);
    float cosine = max(dot(normal, direction), 0.0);
    if (cosine <= 0.0)
    {
        return;
    }
    vec3 visibleRadiance = radiance * visibility;
    diffuse += visibleRadiance * cosine;
    vec3 halfway = NormalizeOr(direction + viewDirection, normal);
    float highlight = pow(max(dot(normal, halfway), 0.0), max(Draw.MaterialParameters.x, 1.0));
    specular += visibleRadiance * highlight;
}

#endif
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
    if (Draw.TextureFlags.w == 3u && light.AreaSizePadding.w > 0.0 && !UsesSurfaceLobes() &&
        fract(light.AreaSizePadding.w) > 0.25)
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

#if EVANS_PCSS_PROGRAM == 1
vec3 SurfaceNormal()
{
    vec3 reference = NormalizeOr(WorldNormal, vec3(0.0, 1.0, 0.0));
    vec3 plane = NormalizeOr(cross(dFdx(WorldPosition), dFdy(WorldPosition)), reference);
    if (dot(plane, reference) < 0.0)
    {
        plane = -plane;
    }
    return gl_FrontFacing ? plane : -plane;
}

#else
vec3 SurfaceNormal()
{
    vec3 normal = NormalizeOr(WorldNormal, vec3(0.0, 1.0, 0.0));
    if (!gl_FrontFacing)
    {
        normal = -normal;
    }
    if (Draw.TextureFlags.y == 0)
    {
        return normal;
    }
    vec3 dx = dFdx(WorldPosition);
    vec3 dy = dFdy(WorldPosition);
    vec2 uvDx = dFdx(TexCoord);
    vec2 uvDy = dFdy(TexCoord);
    float determinant = uvDx.x * uvDy.y - uvDx.y * uvDy.x;
    if (abs(determinant) < UvDeterminantEpsilon)
    {
        return normal;
    }
    vec3 tangent = (dx * uvDy.y - dy * uvDx.y) / determinant;
    vec3 sourceBitangent = (-dx * uvDy.x + dy * uvDx.x) / determinant;
    tangent -= normal * dot(normal, tangent);
    vec3 axis = abs(normal.y) < ParallelAxisThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    tangent = NormalizeOr(tangent, NormalizeOr(cross(axis, normal), vec3(1.0, 0.0, 0.0)));
    float handedness = dot(cross(normal, tangent), sourceBitangent) < 0.0 ? -1.0 : 1.0;
    vec3 bitangent = NormalizeOr(cross(normal, tangent) * handedness, vec3(0.0, 0.0, 1.0));
    vec3 mapped = EVSampleSeparate(NormalImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.y)).xyz * 2.0 - 1.0;
    if (float(Draw.TextureFlags.w) == ToonShadingModel)
    {
        mapped = mix(vec3(0.0, 0.0, 1.0), mapped, ToonNormalStrength);
    }
    return NormalizeOr(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
}

#endif
// Transparent fragments read their own cumulative medium before source-over.
// Density integration lives in the independent VolumetricFog technique source.
#include "SurfaceFog.glsl"
#ifdef EVANS_WEIGHTED_TRANSPARENCY
void EvaluateMaterialSurface()
#else
void main()
#endif
{
    vec4 texel = Draw.TextureFlags.x != 0
                     ? EVSampleSeparate(DiffuseImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.x))
                     : vec4(1.0);
    if (float(Draw.TextureFlags.w) == ToonShadingModel && float(Draw.TextureFlags.x) > 0.5)
    {
        texel.rgb = ToonTextureColor(DiffuseImage, SurfaceSampler, TexCoord, dFdx(TexCoord), dFdy(TexCoord),
                                     float(Draw.TextureFlags.x));
    }
    vec3 surfaceMap = Draw.TextureFlags.z != 0
                          ? EVSampleSeparate(OpacityImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.z)).rgb
                          : vec3(1, 1, 1);
    vec2 roughnessMetallic = Draw.ShadingParameters.xy;
    if ((uint(Draw.TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= surfaceMap.gb;
    }
    if (float(Draw.TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x,
            EVSampleSeparate(NormalImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.y)).xyz * 2.0 - 1.0);
    }
    float opacity = surfaceMap.r;
    float alpha = clamp(VertexColor.a * Draw.MaterialParameters.y * texel.a * opacity, 0.0, 1.0);
    if (Draw.MaterialParameters.z > 0.0 && alpha < Draw.MaterialParameters.z)
    {
        discard;
    }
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
    vec3 base = ToonAlbedo(VertexColor.rgb * max(Draw.PipelineColor.rgb, vec3(0.0)) * max(texel.rgb, vec3(0.0)),
                           float(Draw.TextureFlags.w));
    vec3 albedo = base * max(Draw.MaterialDiffuseColor.rgb, vec3(0.0));
    vec3 normal = SurfaceNormal();
    PixelCoatSheen = Draw.CoatSheen;
    PixelAnisotropy = PackSurfaceAnisotropy(normal, dFdx(WorldPosition), dFdy(WorldPosition), dFdx(TexCoord),
                                            dFdy(TexCoord), Draw.Anisotropy);
    vec3 viewDirection = NormalizeOr(Draw.CameraLightCount.xyz - WorldPosition, normal);
#if EVANS_PCSS_PROGRAM == 2
    vec3 diffuse = gl_FrontFacing ? DiffuseFront : DiffuseBack;
    vec3 specular = gl_FrontFacing ? SpecularFront : SpecularBack;
    int shadowIndex = int(Draw.RenderParameters.z);
    if (shadowIndex >= 0 && shadowIndex < MaximumLights && Draw.Lights[shadowIndex].ColorCastShadows.w > OverlayMode)
    {
        SceneLight light = Draw.Lights[shadowIndex];
        vec3 direction = int(light.PositionType.w + 0.5) == DirectionalLight ? light.DirectionIntensity.xyz
                                                                             : light.PositionType.xyz - WorldPosition;
        float primaryVisibility =
            light.ColorCastShadows.w > 1.5
                ? EVAtlasSurfaceVisibility(EVAtlasSource, light.ColorCastShadows.w, WorldPosition, normal, direction,
                                           Draw.RenderParameters.x >= OverlayMode)
                : ShadowVisibility(normal, direction);
        float occlusion = 1.0 - ComposeContact(primaryVisibility);
        diffuse -= occlusion * (gl_FrontFacing ? ShadowDiffuseFront : ShadowDiffuseBack);
        specular -= occlusion * (gl_FrontFacing ? ShadowSpecularFront : ShadowSpecularBack);
    }
#else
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
            visibility = EVAtlasSurfaceVisibility(EVAtlasSource, light.ColorCastShadows.w, WorldPosition, normal,
                                                  shadowVector, Draw.RenderParameters.x >= OverlayMode);
            if (index == int(Draw.RenderParameters.z))
            {
                visibility = ComposeContact(visibility);
            }
        }
        EvaluateSceneLight(roughnessMetallic, index, WorldPosition, normal, viewDirection, albedo, visibility, diffuse,
                           specular);
    }
#endif
#if EVANS_PCSS_PROGRAM == 3
    vec3 color = ToonAmbient(base * max(Draw.MaterialDiffuseColor.rgb, vec3(0.0)),
                             base * max(Draw.MaterialAmbientColor.rgb, vec3(0.0)) *
                                 max(Draw.AmbientColorStrength.rgb, vec3(0.0)) * max(Draw.AmbientColorStrength.w, 0.0),
                             float(Draw.TextureFlags.w)) *
                     (1.0 - clamp(roughnessMetallic.y, 0.0, 1.0)) +
                 albedo * diffuse + specular + max(Draw.MaterialEmissiveColor.rgb, vec3(0.0));
#else
    vec3 color = ToonAmbient(base * max(Draw.MaterialDiffuseColor.rgb, vec3(0.0)),
                             base * max(Draw.MaterialAmbientColor.rgb, vec3(0.0)) *
                                 max(Draw.AmbientColorStrength.rgb, vec3(0.0)) * max(Draw.AmbientColorStrength.w, 0.0),
                             float(Draw.TextureFlags.w)) +
                 albedo * diffuse + max(Draw.MaterialSpecularColor.rgb, vec3(0.0)) * specular +
                 max(Draw.MaterialEmissiveColor.rgb, vec3(0.0));
#endif
    color = max(color, vec3(0.0));
    color += albedo *
             (EVANS_PCSS_PROGRAM == 3 ? (1 - LumenDielectricReflectance) * (1.0 - clamp(roughnessMetallic.y, 0.0, 1.0))
                                      : 1.0) *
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
#elif EVANS_PCSS_PROGRAM < 7
const uint PhysicalModel = 3u, ToonModel = 4u;
const float MinimumRoughness = 0.045;
const float HalfFloatMaximum = 65504.0;
const float ParallelAxisLimit = 0.999;
vec3 UnitDirection(vec3 value, vec3 fallback)
{
    return NormalizeOr(value, fallback);
}
struct Surface
{
    vec3 Position;
    vec3 Normal;
    vec3 View;
    vec3 Diffuse;
    vec3 Specular;
    float Roughness;
    float Shininess;
    float Metallic;
};
float ShadowVisibility(Surface surface, vec3 towardLight)
{
    return SurfaceVisibility(surface.Position, surface.Normal, towardLight,
                             Lighting.LightViewProjection * vec4(surface.Position, 1.0), Lighting.Options.y != 0u);
}
// Separate direct diffuse before screen-space diffusion; ordinary lighting is unchanged.
const uint DirectDiffuseOutput = 1u;
bool DirectDiffuseOnly()
{
    return Lighting.Options.w == DirectDiffuseOutput;
}
vec3 ShadeSample(Surface surface, vec3 lightVector, vec3 radiance)
{
    float distanceSquared = dot(lightVector, lightVector);
    if (distanceSquared <= NormalizeEpsilon)
    {
        return vec3(0.0);
    }
    vec3 direction = lightVector * inversesqrt(distanceSquared);
    float nl = max(dot(surface.Normal, direction), 0.0);
    if (nl <= 0.0 && Lighting.Options.x != ToonModel)
    {
        return vec3(0.0);
    }
    vec3 halfway = UnitDirection(direction + surface.View, surface.Normal);
    float nh = clamp(dot(surface.Normal, halfway), 0.0, 1.0);
    if (Lighting.Options.x == PhysicalModel)
    {
        // GGX with separable exact Smith masking and Schlick Fresnel.
        // Walter et al., "Microfacet Models for Refraction through Rough Surfaces" (2007).
        const float Pi = 3.141592653589793;
        const float DielectricF0 = 0.04;
        const float FresnelExponent = 5.0;
        const float BrdfEpsilon = 1.0e-6;
        const float DistributionEpsilon = 1.0e-12;
        float nv = clamp(dot(surface.Normal, surface.View), 0.0, 1.0);
        if (nv <= 0.0)
        {
            return vec3(0.0);
        }
        float vh = clamp(dot(surface.View, halfway), 0.0, 1.0);
        float alpha = surface.Roughness * surface.Roughness;
        float alphaSquared = alpha * alpha;
        float denominator = nh * nh * (alphaSquared - 1.0) + 1.0;
        float distribution = alphaSquared / max(Pi * denominator * denominator, DistributionEpsilon);
        float smithView = 2.0 * nv / max(nv + sqrt(alphaSquared + (1.0 - alphaSquared) * nv * nv), BrdfEpsilon);
        float smithLight = 2.0 * nl / max(nl + sqrt(alphaSquared + (1.0 - alphaSquared) * nl * nl), BrdfEpsilon);
        vec3 f0 = mix(vec3(DielectricF0), clamp(surface.Diffuse, 0.0, 1.0), surface.Metallic);
        vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - vh, FresnelExponent);
        vec3 diffuse = surface.Diffuse * (1.0 - fresnel) * (1.0 - surface.Metallic) / Pi;
        vec3 specular = distribution * smithView * smithLight *
                        (fresnel * MicrofacetEnergyCompensation(f0, nv, surface.Roughness)) /
                        max(4.0 * nv * nl, BrdfEpsilon);
        if (UsesSurfaceLobes())
        {
            LobeResponse layers =
                EvaluateSurfaceLobes(surface.Normal, surface.View, direction, surface.Diffuse, f0, surface.Roughness,
                                     surface.Metallic, PixelCoatSheen, PixelAnisotropy);
            diffuse = surface.Diffuse * layers.Diffuse;
            specular = layers.Specular;
        }
        if (DirectDiffuseOnly())
        {
            return radiance * nl * diffuse;
        }
        return radiance * nl * (diffuse + specular);
    }
    float highlight = pow(nh, surface.Shininess);
    if (Lighting.Options.x == ToonModel)
    {
        const float MinimumBands = 2.0;

        float bands = max(Lighting.ShadingParameters.x, MinimumBands);
        return radiance * (surface.Diffuse * ToonResponse(nl, bands) +
                           (DirectDiffuseOnly() ? vec3(0.0) : surface.Specular * ToonHighlight(highlight)));
    }
    if (DirectDiffuseOnly())
    {
        return radiance * surface.Diffuse * nl;
    }
    return radiance * (surface.Diffuse * nl + surface.Specular * highlight);
}
vec3 ShadeLight(Surface surface, int index)
{
    const int DirectionalLight = 0;
    const int PointLight = 1;
    const float MinimumDistanceSquared = 1.0e-6;
    const float EnabledThreshold = 0.5;
    SceneLight light = Lighting.Lights[index];
    int type = int(round(light.PositionType.w));
    vec3 toLight = type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - surface.Position;
    float visibility = uint(index) == Lighting.Options.z && light.ColorCastShadows.w > EnabledThreshold
                           ? ComposeContact(ShadowVisibility(surface, toLight))
                           : 1.0;
    if (light.ColorCastShadows.w > 1.5)
    {
        visibility = EVAtlasSurfaceVisibility(EVAtlasSource, light.ColorCastShadows.w, surface.Position, surface.Normal,
                                              toLight, Lighting.Options.y != 0u);
        if (uint(index) == Lighting.Options.z)
        {
            visibility = ComposeContact(visibility);
        }
    }
    vec3 radiance = max(light.ColorCastShadows.rgb, vec3(0.0)) * max(light.DirectionIntensity.w, 0.0) * visibility;
    if (type == DirectionalLight)
    {
        return ShadeSample(surface, toLight, radiance);
    }
    if ((type == PointLight || int(type) == 3))
    {
        return ShadeSample(surface, toLight,
                           radiance *
                               (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, toLight,
                                               light.AreaSizePadding.xy)) /
                               max(dot(toLight, toLight), MinimumDistanceSquared));
    }
    // Prepared emitters integrate physical area; legacy lights retain normalized energy.
    const int SamplesPerAxis = 2;
    const float SampleOffset = 0.25;
    const float SampleWeight = 0.25;
    vec3 emissionDirection = UnitDirection(light.DirectionIntensity.xyz, vec3(0.0, -1.0, 0.0));
    vec3 helper = abs(emissionDirection.y) < ParallelAxisLimit ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = UnitDirection(cross(helper, emissionDirection), vec3(1.0, 0.0, 0.0));
    vec3 bitangent = UnitDirection(cross(emissionDirection, tangent), vec3(0.0, 0.0, 1.0));
    vec3 result = vec3(0.0);
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    bool physicalEmitter = light.AreaSizePadding.w > 0.0;
    int emitterGrid =
        physicalEmitter ? int(clamp(light.AreaSizePadding.w, MinimumEmitterGrid, MaximumEmitterGrid)) : SamplesPerAxis;
    float emitterSampleWeight = (physicalEmitter ? abs(light.AreaSizePadding.x * light.AreaSizePadding.y) : 1.0) /
                                float(emitterGrid * emitterGrid);
    for (int y = 0; y < emitterGrid; ++y)
    {
        for (int x = 0; x < emitterGrid; ++x)
        {
            vec2 offset = vec2(((float(x) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter),
                               ((float(y) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter));
            vec3 position = light.PositionType.xyz + tangent * offset.x * light.AreaSizePadding.x +
                            bitangent * offset.y * light.AreaSizePadding.y;
            vec3 displacement = position - surface.Position;
            float distanceSquared = max(dot(displacement, displacement), MinimumDistanceSquared);
            float emitterCosine = max(dot(emissionDirection, -displacement * inversesqrt(distanceSquared)), 0.0);
            result += ShadeSample(surface, displacement,
                                  radiance * emitterSampleWeight * emitterCosine *
                                      (LightRangeWindow(displacement, light.AreaSizePadding.z) *
                                       SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, displacement,
                                                      light.AreaSizePadding.xy)) /
                                      distanceSquared);
        }
    }
    return result;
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
#if defined(EVANS_MULTISAMPLE)
    // Sample-rate lighting reads one surface and reconstructs at its own raster
    // location; no fixed pattern or averaged normal is substituted at silhouettes.
    int materialSample = gl_SampleID;
    vec2 coordinate = (vec2(pixel) + gl_SamplePosition) / vec2(textureSize(sampler2DMS(SceneDepth, NearestSampler)));
#define MaterialSampler sampler2DMS
#else
    int materialSample = 0;
    vec2 coordinate = ScreenUV;
#define MaterialSampler sampler2D
#endif
    vec4 normal = texelFetch(MaterialSampler(NormalRoughnessImage, NearestSampler), pixel, materialSample);
    vec4 diffuse = texelFetch(MaterialSampler(DiffuseOpacityImage, NearestSampler), pixel, materialSample);
    vec4 emission = texelFetch(MaterialSampler(EmissionImage, NearestSampler), pixel, materialSample);
    PixelCoatSheen = texelFetch(MaterialSampler(CoatSheenImage, NearestSampler), pixel, materialSample);
    PixelAnisotropy = texelFetch(MaterialSampler(AnisotropyImage, NearestSampler), pixel, materialSample);
    // An unlit overlay can cover a pixel whose depth is still clear because
    // solid-wire rendering preserves the opaque depth buffer.
    if (normal.w < 0.0)
    {
        OutRadiance = DirectDiffuseOnly() ? vec4(0.0) : vec4(emission.rgb, diffuse.a);
        return;
    }
    const float ClearDepth = 1.0;
    float depth = texelFetch(MaterialSampler(SceneDepth, NearestSampler), pixel, materialSample).r;
    if (depth >= ClearDepth)
    {
        OutRadiance = DirectDiffuseOnly() ? vec4(0.0) : Lighting.BackgroundColor;
        return;
    }
    vec4 specular = texelFetch(MaterialSampler(SpecularShininessImage, NearestSampler), pixel, materialSample);
    vec4 ambient = texelFetch(MaterialSampler(AmbientMetallicImage, NearestSampler), pixel, materialSample);
    vec2 cameraNdc = vec2(coordinate.x * 2.0 - 1.0, 1.0 - coordinate.y * 2.0);
    vec4 world = Lighting.InverseViewProjection * vec4(cameraNdc, depth, 1.0);
    Surface surface;
    surface.Position = world.xyz / world.w;
    surface.Normal = UnitDirection(normal.xyz, vec3(0.0, 1.0, 0.0));
    surface.View = UnitDirection(Lighting.CameraLightCount.xyz - surface.Position, surface.Normal);
    surface.Diffuse = diffuse.rgb;
    surface.Specular = specular.rgb;
    surface.Roughness = max(normal.w, MinimumRoughness);
    surface.Shininess = max(specular.w, 1.0);
    surface.Metallic = clamp(ambient.w, 0.0, 1.0);
    vec3 radiance = DirectDiffuseOnly() ? vec3(0.0) : ambient.rgb + emission.rgb;
    int count = min(int(round(Lighting.CameraLightCount.w)), MaximumLights);
    for (int index = 0; index < MaximumLights; ++index)
    {
        if (index >= count)
        {
            break;
        }
        radiance += ShadeLight(surface, index);
    }
    float coverage =
        DirectDiffuseOnly() ? (Lighting.Options.x == PhysicalModel ? 1.0 - surface.Metallic : 1.0) : diffuse.a;
    if (DirectDiffuseOnly())
    {
        radiance *= emission.a;
        coverage *= emission.a;
    }
    OutRadiance = vec4(clamp(radiance, 0.0, HalfFloatMaximum), coverage);
}
#else
const float Pi = 3.14159265358979323846;
const float OpticalDepthCeiling = 80.0;
const float SmallRayDistance = 1.0e-6;
const float SmallSquaredLightDistance = 1.0e-4;
const float SmallProjectiveW = 1.0e-7;
const float HalfFloatCeiling = 65504.0;
const float ParallelNormalThreshold = 0.99;
const uint DirectionalKind = 0u, PointKind = 1u;
const uint PrimaryShadowMode = 1u, CascadeShadowMode = 2u;
const int RectangleSamplesPerAxis = 2;
const float RectangleSampleWeight = 1.0 / float(RectangleSamplesPerAxis * RectangleSamplesPerAxis);

vec3 DirectionOr(vec3 value, vec3 fallback)
{
    float squaredLength = dot(value, value);
    return squaredLength > SmallSquaredLightDistance ? value * inversesqrt(squaredLength) : fallback;
}
vec3 CameraRayPosition(vec2 uv, float depth)
{
    // Positive-height viewports address images from the top left. Undo the
    // surface vertex shader's clip-Y flip before applying the canonical inverse.
    vec2 clipXY = vec2(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
    vec4 homogeneous = Parameters.InverseCamera * vec4(clipXY, depth, 1.0);
    return homogeneous.xyz / homogeneous.w;
}
float PhaseProbability(vec3 towardEmitter, vec3 outwardCameraRay)
{
    float cosine = clamp(dot(towardEmitter, outwardCameraRay), -1.0, 1.0);
    float g = Parameters.AlbedoPhase.w;
    // Actual incoming and outgoing travel vectors are both negated here.
    // Positive g peaks at equal travel directions (cosine = +1).
    float denominator = 1.0 + g * g - 2.0 * g * cosine;
    return (1.0 - g * g) / (4.0 * Pi * denominator * sqrt(denominator));
}
float MapVisibility(uint map, vec4 clip)
{
    return PcssVisibility(map, clip, Parameters.IntensityBias.y);
}
float CascadeVisibility(uint cascade, vec3 world)
{
    vec4 clip = Parameters.CascadeMatrices[cascade] * vec4(world, 1.0);
    return MapVisibility(cascade + 1u, clip);
}
float OpaqueVisibility(vec3 world)
{
    if (Parameters.LightControl.y == PrimaryShadowMode)
    {
        return MapVisibility(0u, Parameters.PrimaryShadowMatrix * vec4(world, 1.0));
    }
    if (Parameters.LightControl.y != CascadeShadowMode)
    {
        return 1.0;
    }
    float eyeDepth = dot(Parameters.EyeDepthPlane, vec4(world, 1.0));
    if (eyeDepth < Parameters.CascadeParameters.x || eyeDepth > Parameters.CascadeParameters.y)
    {
        return 1.0;
    }
    uint count = uint(Parameters.CascadeParameters.z), cascade = 0u;
    while (cascade + 1u < count && eyeDepth > Parameters.CascadeFarPlanes[cascade])
    {
        ++cascade;
    }
    float visibility = CascadeVisibility(cascade, world);
    float span = Parameters.CascadeFarPlanes[cascade] - Parameters.CascadeBlendPlanes[cascade];
    if (span > SmallRayDistance && eyeDepth > Parameters.CascadeBlendPlanes[cascade])
    {
        // Raw visibility fades to unoccluded light after the final interval,
        // matching the surface receiver without its artistic shadow strength.
        float neighbor = cascade + 1u < count ? CascadeVisibility(cascade + 1u, world) : 1.0;
        float blend = clamp((eyeDepth - Parameters.CascadeBlendPlanes[cascade]) / span, 0.0, 1.0);
        visibility = mix(visibility, neighbor, blend);
    }
    return visibility;
}
float EmitterIntegral(LightRecord light, vec3 world, vec3 cameraRay)
{
    vec3 normal = DirectionOr(light.DirectionStrength.xyz, vec3(0.0, 1.0, 0.0));
    uint kind = uint(light.PositionKind.w);
    if (kind == DirectionalKind)
    {
        return PhaseProbability(normal, cameraRay);
    }
    if ((kind == PointKind || int(kind) == 3))
    {
        vec3 delta = light.PositionKind.xyz - world;
        return PhaseProbability(DirectionOr(delta, normal), cameraRay) *
               (LightRangeWindow(delta, light.RectangleExtent.z) *
                SpotConeWindow(light.PositionKind.w, light.DirectionStrength.xyz, delta, light.RectangleExtent.xy)) /
               max(dot(delta, delta), SmallSquaredLightDistance);
    }
    vec3 helper = abs(normal.y) < ParallelNormalThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(helper, normal)), bitangent = cross(normal, tangent);
    float integral = 0.0;
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    bool physicalEmitter = light.RectangleExtent.w > 0.0;
    int emitterGrid = physicalEmitter ? int(clamp(light.RectangleExtent.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                      : RectangleSamplesPerAxis;
    float emitterSampleWeight = 1.0 / float(emitterGrid * emitterGrid);
    for (int y = 0; y < emitterGrid; ++y)
    {
        for (int x = 0; x < emitterGrid; ++x)
        {
            vec2 offset = ((vec2(x, y) + 0.5) / float(emitterGrid) - 0.5) * light.RectangleExtent.xy;
            vec3 delta = light.PositionKind.xyz + tangent * offset.x + bitangent * offset.y - world;
            vec3 towardEmitter = DirectionOr(delta, -normal);
            integral +=
                emitterSampleWeight * clamp(dot(normal, -towardEmitter), 0.0, 1.0) *
                PhaseProbability(towardEmitter, cameraRay) *
                (LightRangeWindow(delta, light.RectangleExtent.z) *
                 SpotConeWindow(light.PositionKind.w, light.DirectionStrength.xyz, delta, light.RectangleExtent.xy)) /
                max(dot(delta, delta), SmallSquaredLightDistance);
        }
    }
    return integral * light.RectangleExtent.x * light.RectangleExtent.y;
}
vec3 ScatteringSource(vec3 world, vec3 cameraRay)
{
    float primaryVisibility = Parameters.LightControl.y == 0u ? 1.0 : OpaqueVisibility(world);
    vec3 irradiance = vec3(0.0);
    for (uint index = 0u; index < Parameters.LightControl.x; ++index)
    {
        LightRecord light;
        if (Parameters.IntensityBias.z != 0.0)
        {
            light = VolumeSceneLights[index];
        }
        else
        {
            light = Parameters.SceneLights[index];
        }
        vec3 radiance =
            min(light.ColorCastsShadow.rgb, vec3(HalfFloatCeiling)) * min(light.DirectionStrength.w, HalfFloatCeiling);
        float visibility =
            Parameters.LightControl.y != 0u && index == Parameters.LightControl.z ? primaryVisibility : 1.0;
        if (light.ColorCastsShadow.w > 1.5)
        {
            visibility = AtlasVisibility(PrimaryShadowDepth, light.ColorCastsShadow.w, world, 0.0001);
        }
        irradiance += radiance * (EmitterIntegral(light, world, cameraRay) * visibility);
    }
    return Parameters.AmbientRadiance.rgb + Parameters.AlbedoPhase.rgb * Parameters.IntensityBias.x * irradiance;
}
vec4 LocalSegment(ivec2 pixel)
{
    int columns = int(Parameters.ViewportCells.z), slice = pixel.x / columns;
    vec2 uv = (vec2(pixel.x % columns, pixel.y) + 0.5) / Parameters.ViewportCells.zw;
    vec3 nearPosition = CameraRayPosition(uv, 0.0);
    vec3 ray = CameraRayPosition(uv, 1.0) - nearPosition;
    float rayLength = max(length(ray), SmallRayDistance);
    vec3 direction = ray / rayLength;
    float interval = min(rayLength, Parameters.DensityHeightRange.w) /
                     float(Parameters.MediumControl.y * Parameters.MediumControl.z);
    vec4 segment = vec4(0.0, 0.0, 0.0, 1.0);
    for (uint stepIndex = 0u; stepIndex < Parameters.MediumControl.z; ++stepIndex)
    {
        float distance = (float(uint(slice) * Parameters.MediumControl.z + stepIndex) + 0.5) * interval;
        vec3 world = nearPosition + direction * distance;
        float heightExponent = min(
            Parameters.DensityHeightRange.z * max(world.y - Parameters.DensityHeightRange.y, 0.0), OpticalDepthCeiling);
        float sigmaT = Parameters.DensityHeightRange.x * exp(-heightExponent);
        float transmission = exp(-min(sigmaT * interval, OpticalDepthCeiling));
        segment.rgb += segment.a * (1.0 - transmission) * ScatteringSource(world, direction);
        segment.a *= transmission;
    }
    return segment;
}
void main()
{
    IntegratedTransport = LocalSegment(ivec2(gl_FragCoord.xy));
}
#endif
#endif
