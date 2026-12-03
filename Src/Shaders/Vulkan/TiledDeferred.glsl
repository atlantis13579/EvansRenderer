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

#if defined(EVANS_TILED_DEFERRED_SURFACE) && !defined(EVANS_VERTEX_STAGE)
#include "ShadowRayQuery.glsl"

#endif

#ifndef EVANS_VERTEX_STAGE
#include "LumenTranslucentReceiver.glsl"

#endif

// Tiled deferred shading: G-buffer depth -> per-tile lists -> reconstructed lighting.
// Captures and transparent geometry retain independent complete-light paths.
// Lauritzen, "Deferred Rendering for Current and Future Rendering Pipelines" (SIGGRAPH 2010).
// https://www.intel.com/content/www/us/en/developer/articles/technical/deferred-rendering-for-current-and-future-rendering-pipelines.html
// Native Vulkan Tiled Deferred surface/depth programs. The material set adds three
// storage buffers; the existing instance and fog sets remain independent.
// Scene-order indices survive tile overflow and capture-camera full traversal.
#if defined(EVANS_TILED_DEFERRED_SURFACE)
#ifndef EVANS_TILED_DEFERRED_FILTER
#define EVANS_TILED_DEFERRED_FILTER 0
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

const int PCSSMapCount = 5; // One single map and four cascade intervals.
struct ForwardShadowData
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
    ForwardShadowData Filter;
    uvec4 LightLayout;  // count, scene shadow index, list mode, capacity
    uvec4 SurfaceTiles; // tile side, columns, viewport extent
#ifdef EVANS_TILED_DEFERRED_LIGHTING
    mat4 InverseViewProjection;
    vec4 BackgroundColor;
#endif
}
Draw;

#define Pcss Draw.Filter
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
#ifdef EVANS_TILED_DEFERRED_LIGHTING
    TexCoord = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(TexCoord * 2.0 - 1.0, 0.0, 1.0);
    WorldPosition = WorldNormal = vec3(0.0);
    VertexColor = LightPosition = vec4(0.0);
#else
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
#endif
}
#else
layout(location = 0) in vec3 WorldPosition;
layout(location = 1) in vec3 WorldNormal;
layout(location = 2) in vec4 VertexColor;
layout(location = 3) in vec4 LightPosition;
layout(location = 4) in vec2 TexCoord;
#ifdef EVANS_TILED_DEFERRED_LIGHTING
layout(set = 0, binding = 7) uniform texture2D ShadowDepth;
layout(set = 0, binding = 8) uniform sampler SurfaceSampler;
#define CONTACT_BINDING 9
#define LIGHT_STORAGE_BINDING 10
#define HEADER_STORAGE_BINDING 11
#define INDEX_STORAGE_BINDING 12
#ifdef EVANS_MULTISAMPLE
layout(set = 0, binding = 1) uniform texture2DMS DiffuseOpacity;
layout(set = 0, binding = 2) uniform texture2DMS NormalRoughness;
layout(set = 0, binding = 3) uniform texture2DMS SpecularShininess;
layout(set = 0, binding = 4) uniform texture2DMS AmbientMetallic;
layout(set = 0, binding = 5) uniform texture2DMS EmissionColor;
layout(set = 0, binding = 13) uniform texture2DMS CoatSheenImage;
layout(set = 0, binding = 14) uniform texture2DMS AnisotropyImage;
layout(set = 0, binding = 6) uniform texture2DMS OpaqueDepth;
#else
layout(set = 0, binding = 1) uniform texture2D DiffuseOpacity;
layout(set = 0, binding = 2) uniform texture2D NormalRoughness;
layout(set = 0, binding = 3) uniform texture2D SpecularShininess;
layout(set = 0, binding = 4) uniform texture2D AmbientMetallic;
layout(set = 0, binding = 5) uniform texture2D EmissionColor;
layout(set = 0, binding = 13) uniform texture2D CoatSheenImage;
layout(set = 0, binding = 14) uniform texture2D AnisotropyImage;
layout(set = 0, binding = 6) uniform texture2D OpaqueDepth;
#endif
#else
layout(set = 0, binding = 1) uniform texture2D ShadowDepth;
layout(set = 0, binding = 2) uniform texture2D DiffuseImage;
layout(set = 0, binding = 3) uniform texture2D NormalImage;
layout(set = 0, binding = 4) uniform texture2D OpacityImage;
layout(set = 0, binding = 5) uniform sampler SurfaceSampler;
#define CONTACT_BINDING 6
#define LIGHT_STORAGE_BINDING 7
#define HEADER_STORAGE_BINDING 8
#define INDEX_STORAGE_BINDING 9
#endif
layout(location = 0) out vec4 OutColor;
#ifdef EVANS_WEIGHTED_TRANSPARENCY
layout(location = 1) out float RevealageOpacity;
layout(push_constant) uniform WeightedCoverageParameters
{
    vec4 Weights; // opacity exponent, depth exponent, depth scale, minimum weight
}
Transparency;
#endif

layout(std430, set = 0, binding = LIGHT_STORAGE_BINDING) readonly buffer SceneEmitterBuffer
{
    SceneLight SceneEmitters[];
};
layout(std430, set = 0, binding = HEADER_STORAGE_BINDING) readonly buffer MaterialTileBuffer
{
    uvec4 MaterialTiles[];
};
layout(std430, set = 0, binding = INDEX_STORAGE_BINDING) readonly buffer MaterialIndexBuffer
{
    uint MaterialIndices[];
};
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
#define PrimaryImage sampler2D(ShadowDepth, SurfaceSampler)
#define EVAtlasSource ShadowDepth, SurfaceSampler
#define EVAtlasSurfaceVisibility AtlasSurfaceVisibilitySeparate
#define EVAtlasVisibility AtlasVisibilitySeparate
#define CascadeImage0 sampler2D(CsmDepth0, CsmNearest)
#define CascadeImage1 sampler2D(CsmDepth1, CsmNearest)
#define CascadeImage2 sampler2D(CsmDepth2, CsmNearest)
#define CascadeImage3 sampler2D(CsmDepth3, CsmNearest)
#define CONTACT_SAMPLER SurfaceSampler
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
#if EVANS_TILED_DEFERRED_FILTER == 3
vec4 MomentTexel(uint map, ivec2 pixel)
{
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, ShadowExtent(map))))
    {
        return vec4(1.0);
    }
    if (map == 0u)
    {
        return texelFetch(PrimaryImage, pixel, 0).rgba;
    }
    if (map == 1u)
    {
        return texelFetch(CascadeImage0, pixel, 0).rgba;
    }
    if (map == 2u)
    {
        return texelFetch(CascadeImage1, pixel, 0).rgba;
    }
    if (map == 3u)
    {
        return texelFetch(CascadeImage2, pixel, 0).rgba;
    }
    return texelFetch(CascadeImage3, pixel, 0).rgba;
}
vec4 FilteredMoments(uint map, vec2 uv)
{
    const float TexelCenter = 0.5;
    vec2 pixel = uv * vec2(ShadowExtent(map)) - TexelCenter;
    ivec2 lower = ivec2(floor(pixel));
    vec2 weight = fract(pixel);
    vec4 upper = mix(MomentTexel(map, lower), MomentTexel(map, lower + ivec2(1, 0)), weight.x);
    vec4 bottom = mix(MomentTexel(map, lower + ivec2(0, 1)), MomentTexel(map, lower + ivec2(1)), weight.x);
    return mix(upper, bottom, weight.y);
}
float PcssVisibility(uint map, vec4 clip, float linearBias)
{
    if ((Draw.Filter.SamplesAndMaps.x & (1u << map)) == 0u || clip.w <= HomogeneousEpsilon)
    {
        return 1.0;
    }
    vec3 device = clip.xyz / clip.w;
    vec2 uv = vec2(device.x + 1.0, 1.0 - device.y) * 0.5;
    if (device.z < 0.0 || device.z > 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    {
        return 1.0;
    }
    float depth = dot(Draw.Filter.ProjectionMetrics[map].xyz, vec3(clip.zw, 1.0));
    vec4 distribution = FilteredMoments(map, uv);
    return MomentShadowVisibility(distribution, depth - linearBias, Draw.Filter.EmitterAndLimits.x,
                                  Draw.Filter.EmitterAndLimits.y, Draw.Filter.ProjectionMetrics[map].w);
}

#elif EVANS_TILED_DEFERRED_FILTER == 2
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

#else
float FixedDepth(uint map, ivec2 pixel)
{
    pixel = clamp(pixel, ivec2(0), ShadowExtent(map) - 1);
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
float FixedCompare(uint map, ivec2 pixel, float receiver)
{
    return receiver <= FixedDepth(map, pixel) ? 1.0 : 0.0;
}
float PcssVisibility(uint map, vec4 clip, float bias)
{
    const float PixelCenter = 0.5;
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
    vec2 extent = vec2(ShadowExtent(map));
    float receiver = projected.z - bias;
    if (Csm.Filtering.x == 0.0)
    {
        return FixedCompare(map, ivec2(uv * extent), receiver);
    }
    vec2 texel = uv * extent - PixelCenter, fraction = fract(texel);
    ivec2 base = ivec2(floor(texel));
    float sum = 0.0;
    for (int row = -int(Csm.Filtering.x); row <= int(Csm.Filtering.x); ++row)
    {
        for (int column = -int(Csm.Filtering.x); column <= int(Csm.Filtering.x); ++column)
        {
            ivec2 cell = base + ivec2(column, row);
            float top =
                mix(FixedCompare(map, cell, receiver), FixedCompare(map, cell + ivec2(1, 0), receiver), fraction.x);
            float bottom =
                mix(FixedCompare(map, cell + ivec2(0, 1), receiver), FixedCompare(map, cell + 1, receiver), fraction.x);
            sum += mix(top, bottom, fraction.y);
        }
    }
    return sum / Csm.Filtering.y;
}
#endif
float CascadePCSS(int split, vec3 world, float bias)
{
    vec4 clip = Csm.LightMatrices[split] * vec4(world, 1.0);
    uint map = uint(split + 1);
    return PcssVisibility(map, clip, bias);
}
// The virtual hierarchy shares set 1 with CSM. FarDepths packs logical extent;
// BlendDepths packs physical extent. Normalized directory entries decode exact
// integer slots, and every comparison corner performs its own coarse fallback.
#define EVANS_VIRTUAL_RECEIVER_DATA 1
#include "VirtualShadowReceiver.glsl"
#undef EVANS_VIRTUAL_RECEIVER_DATA

// Resolve the receiver plane before entering a varying light-list loop.
vec3 VirtualReceiverData(vec3 world)
{
    if (Csm.Filtering.z == 0.0)
    {
        return vec3(0.0, 0.0, 0.0);
    }
    vec4 clip = Csm.LightMatrices[0] * vec4(world, 1.0);
    vec2 uv = clip.xy / max(clip.w, Csm.EyeDepthPlane.w) * vec2(0.5, -0.5);
    float size = max(length(dFdx(uv)) * Csm.EyeDepthPlane.y, length(dFdy(uv)) * Csm.EyeDepthPlane.z) * Csm.FarDepths.x;
    return vec3(VirtualReceiverGradient(uv, clip.z / max(clip.w, Csm.EyeDepthPlane.w)),
                clamp(floor(log2(max(1.0, size)) + Csm.EyeDepthPlane.x), 0.0, Csm.FarDepths.z - 1.0));
}

float SurfaceVisibility(vec3 world, vec3 normal, vec3 towardLight, vec4 singleClip, bool enabled, vec3 receiverData)
{
    if (enabled && ShadowRayEnabled())
    {
        return 1.0 - ShadowStrength * (1.0 - ShadowRayVisibility(world, normal, towardLight));
    }
    if (!enabled)
    {
        return 1.0;
    }
    float cosine = clamp(dot(normal, NormalizeOr(towardLight, normal)), 0.0, 1.0);
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, MinimumShadowCosine);
    float bias = min(ReceiverBias + ReceiverSlopeBias * slope, MaximumReceiverBias);
    if (Csm.Filtering.z != 0.0)
    {
        return 1.0 - ShadowStrength * (1.0 - VirtualVisibility(world, bias, receiverData));
    }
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
float ShadowVisibility(vec3 normal, vec3 lightVector, vec3 receiverData)
{
    return SurfaceVisibility(WorldPosition, normal, lightVector, LightPosition, Draw.RenderParameters.x >= OverlayMode,
                             receiverData);
}
const float Pi = 3.141592653589793;
const float MinimumRoughness = 0.045;
const float DistributionEpsilon = 1.0e-12;
const float BrdfEpsilon = 1.0e-6;
const float DielectricFresnel = 0.04;
const float SchlickExponent = 5.0;
const float MicrofacetNormalization = 4.0;
void EvaluatePBR(vec3 lightVector, vec3 radiance, float visibility, vec3 normal, vec3 viewDirection, vec3 albedo,
                 vec4 material, inout vec3 diffuse, inout vec3 specular)
{
    if (UsesSurfaceLobes())
    {
        vec3 layeredDirection = LobeUnit(lightVector, normal);
        LobeResponse layers =
            EvaluateSurfaceLobes(normal, viewDirection, layeredDirection, albedo,
                                 mix(vec3(0.04, 0.04, 0.04), clamp(albedo, 0.0, 1.0), clamp(material.y, 0.0, 1.0)),
                                 material.x, material.y, PixelCoatSheen, PixelAnisotropy);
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
    float roughness = clamp(material.x, MinimumRoughness, 1.0);
    float metallic = clamp(material.y, 0.0, 1.0);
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

void EvaluateToon(vec3 lightVector, vec3 radiance, float visibility, vec3 normal, vec3 viewDirection, vec3 albedo,
                  vec4 material, inout vec3 diffuse, inout vec3 specular)
{
    float distanceSquared = dot(lightVector, lightVector);
    if (distanceSquared <= NormalizeEpsilon)
    {
        return;
    }
    vec3 direction = lightVector * inversesqrt(distanceSquared);
    float cosine = max(dot(normal, direction), 0.0);
    vec3 visibleRadiance = radiance * visibility;
    float bands = max(material.z, 2.0);
    vec3 toonResponse = ToonResponse(cosine, bands);
    diffuse += visibleRadiance * toonResponse;
    vec3 halfway = NormalizeOr(direction + viewDirection, normal);
    float highlight = pow(max(dot(normal, halfway), 0.0), max(material.w, 1.0));

    specular += visibleRadiance * ToonHighlight(highlight);
}
void EvaluatePhong(vec3 lightVector, vec3 radiance, float visibility, vec3 normal, vec3 viewDirection, vec3 albedo,
                   vec4 material, inout vec3 diffuse, inout vec3 specular)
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
    float highlight = pow(max(dot(normal, halfway), 0.0), max(material.w, 1.0));
    specular += visibleRadiance * highlight;
}
void EvaluateSample(vec3 lightVector, vec3 radiance, float visibility, vec3 normal, vec3 viewDirection, vec3 albedo,
                    vec4 material, inout vec3 diffuse, inout vec3 specular)
{
    const uint PhysicalModel = 3u, ToonModel = 4u;
    if (Draw.TextureFlags.w == PhysicalModel)
    {
        EvaluatePBR(lightVector, radiance, visibility, normal, viewDirection, albedo, material, diffuse, specular);
    }
    else if (Draw.TextureFlags.w == ToonModel)
    {
        EvaluateToon(lightVector, radiance, visibility, normal, viewDirection, albedo, material, diffuse, specular);
    }
    else
    {
        EvaluatePhong(lightVector, radiance, visibility, normal, viewDirection, albedo, material, diffuse, specular);
    }
}
#include "LTCAreaLight.glsl"

void EvaluateSceneLight(int index, vec3 position, vec3 normal, vec3 viewDirection, vec3 albedo, float visibility,
                        vec4 material, inout vec3 diffuse, inout vec3 specular)
{
    SceneLight light = SceneEmitters[index];
    int type = int(light.PositionType.w + 0.5);
    vec3 radiance = max(light.ColorCastShadows.rgb, vec3(0.0)) * max(light.DirectionIntensity.w, 0.0);
    if (type == DirectionalLight)
    {
        EvaluateSample(light.DirectionIntensity.xyz, radiance, visibility, normal, viewDirection, albedo, material,
                       diffuse, specular);
        return;
    }
    if ((type == PointLight || int(type) == 3))
    {
        vec3 displacement = light.PositionType.xyz - position;
        float distanceSquared = max(dot(displacement, displacement), DistanceEpsilon);
        EvaluateSample(displacement,
                       radiance *
                           (LightRangeWindow(displacement, light.AreaSizePadding.z) *
                            SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, displacement,
                                           light.AreaSizePadding.xy)) /
                           distanceSquared,
                       visibility, normal, viewDirection, albedo, material, diffuse, specular);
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
                    bitangent * (0.5 * light.AreaSizePadding.y), normal, viewDirection, material.x, material.y,
                    mix(vec3(0.04, 0.04, 0.04), clamp(albedo, 0.0, 1.0), clamp(material.y, 0.0, 1.0)), ltcDiffuse,
                    ltcSpecular);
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
            EvaluateSample(direction,
                           radiance * (emitterSampleWeight * emitterCosine *
                                       (LightRangeWindow(displacement, light.AreaSizePadding.z) *
                                        SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, displacement,
                                                       light.AreaSizePadding.xy)) /
                                       distanceSquared),
                           visibility, normal, viewDirection, albedo, material, diffuse, specular);
        }
    }
}

// Texture-space normal and fog reconstruction belong to forward consumers only.
#ifndef EVANS_TILED_DEFERRED_LIGHTING
vec3 SurfaceNormal()
{
    vec3 normal = NormalizeOr(WorldNormal, vec3(0.0, 1.0, 0.0));
    const uint FlatModel = 1u;
    if (Draw.TextureFlags.w == FlatModel)
    {
        vec3 plane = NormalizeOr(cross(dFdx(WorldPosition), dFdy(WorldPosition)), normal);
        if (dot(plane, normal) < 0.0)
        {
            plane = -plane;
        }
        return gl_FrontFacing ? plane : -plane;
    }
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
// Transparent fragments read their own cumulative medium before source-over.
// Density integration lives in the independent VolumetricFog technique source.
#include "SurfaceFog.glsl"
#endif
uvec2 LightSelection(out bool indexed)
{
    uvec2 span = uvec2(0u, Draw.LightLayout.x);
    indexed = false;
    if (Draw.LightLayout.z != 0u)
    {
        uvec2 pixel = min(uvec2(gl_FragCoord.xy), Draw.SurfaceTiles.zw - 1u);
        uvec2 tile = pixel / Draw.SurfaceTiles.x;
        uvec4 header = MaterialTiles[tile.y * Draw.SurfaceTiles.y + tile.x];
        uvec2 selected = Draw.LightLayout.z == 1u ? header.xy : header.zw;
        if (selected.y <= Draw.LightLayout.w)
        {
            span = selected;
            indexed = true;
        }
    }
    return span;
}
#if defined(EVANS_TILED_DEFERRED_LIGHTING)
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
#if defined(EVANS_MULTISAMPLE)
    return texelFetch(sampler2DMS(OpaqueDepth, SurfaceSampler), pixel, int(sampleIndex)).r;
#else
    return texelFetch(sampler2D(OpaqueDepth, SurfaceSampler), pixel, 0).r;
#endif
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
    vec4 world =
        Draw.InverseViewProjection * vec4(vec2(coordinate.x * 2.0 - 1.0, 1.0 - coordinate.y * 2.0), depth, 1.0);
    vec4 light = Csm.LightMatrices[0] * vec4(world.xyz / world.w, 1.0);
    vec3 projected = light.xyz / max(light.w, Csm.EyeDepthPlane.w);
    return vec3(projected.xy * vec2(0.5, -0.5) + 0.5, projected.z);
}
vec3 DeferredVirtualReceiverData(vec2 coordinate, float depth, uint sampleIndex)
{
    if (Csm.Filtering.z == 0.0)
    {
        return vec3(0.0);
    }
#if defined(EVANS_MULTISAMPLE)
    uvec2 size = uvec2(textureSize(sampler2DMS(OpaqueDepth, SurfaceSampler)));
#else
    uvec2 size = uvec2(textureSize(sampler2D(OpaqueDepth, SurfaceSampler), 0));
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
    float footprint = max(length(x.xy * Csm.EyeDepthPlane.y), length(y.xy * Csm.EyeDepthPlane.z)) * Csm.FarDepths.x;
    float mip = clamp(floor(log2(max(1.0, footprint)) + Csm.EyeDepthPlane.x), 0.0, Csm.FarDepths.z - 1.0);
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
    int sampleIndex = gl_SampleID;
    vec2 uv = (vec2(pixel) + gl_SamplePosition) / vec2(textureSize(sampler2DMS(OpaqueDepth, SurfaceSampler)));
    vec4 diffuse = texelFetch(sampler2DMS(DiffuseOpacity, SurfaceSampler), pixel, sampleIndex);
    vec4 normal = texelFetch(sampler2DMS(NormalRoughness, SurfaceSampler), pixel, sampleIndex);
    vec4 specular = texelFetch(sampler2DMS(SpecularShininess, SurfaceSampler), pixel, sampleIndex);
    vec4 ambient = texelFetch(sampler2DMS(AmbientMetallic, SurfaceSampler), pixel, sampleIndex);
    vec3 emission = texelFetch(sampler2DMS(EmissionColor, SurfaceSampler), pixel, sampleIndex).rgb;
    PixelCoatSheen = texelFetch(sampler2DMS(CoatSheenImage, SurfaceSampler), pixel, sampleIndex);
    PixelAnisotropy = texelFetch(sampler2DMS(AnisotropyImage, SurfaceSampler), pixel, sampleIndex);
    float depth = texelFetch(sampler2DMS(OpaqueDepth, SurfaceSampler), pixel, sampleIndex).r;
#else
    const int sampleIndex = 0;
    vec2 uv = TexCoord;
    vec4 diffuse = texelFetch(sampler2D(DiffuseOpacity, SurfaceSampler), pixel, 0);
    vec4 normal = texelFetch(sampler2D(NormalRoughness, SurfaceSampler), pixel, 0);
    vec4 specular = texelFetch(sampler2D(SpecularShininess, SurfaceSampler), pixel, 0);
    vec4 ambient = texelFetch(sampler2D(AmbientMetallic, SurfaceSampler), pixel, 0);
    vec3 emission = texelFetch(sampler2D(EmissionColor, SurfaceSampler), pixel, 0).rgb;
    PixelCoatSheen = texelFetch(sampler2D(CoatSheenImage, SurfaceSampler), pixel, 0);
    PixelAnisotropy = texelFetch(sampler2D(AnisotropyImage, SurfaceSampler), pixel, 0);
    float depth = texelFetch(sampler2D(OpaqueDepth, SurfaceSampler), pixel, 0).r;
#endif
    const float ClearDepth = 1.0, HalfFloatRadiance = 65504.0;
    if (normal.w < 0.0)
    {
        OutColor = vec4(emission, diffuse.a);
        return;
    }
    if (depth >= ClearDepth)
    {
        OutColor = Draw.BackgroundColor;
        return;
    }
    vec4 world = Draw.InverseViewProjection * vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), depth, 1.0);
    vec3 position = world.xyz / world.w;
    vec3 direction = NormalizeOr(normal.xyz, vec3(0.0, 1.0, 0.0));
    vec3 eye = NormalizeOr(Draw.CameraLightCount.xyz - position, direction);
    vec4 material = vec4(normal.w, clamp(ambient.w, 0.0, 1.0), Draw.ShadingParameters.z, specular.w);
    vec3 diffuseLight = vec3(0.0), specularLight = vec3(0.0);
    bool indexed;
    uvec2 span = LightSelection(indexed);
    vec3 virtualReceiver = DeferredVirtualReceiverData(uv, depth, uint(sampleIndex));
    for (uint ordinal = 0u; ordinal < span.y; ++ordinal)
    {
        uint index = indexed ? MaterialIndices[span.x + ordinal] : ordinal;
        SceneLight light = SceneEmitters[index];
        vec3 toward = int(light.PositionType.w + 0.5) == DirectionalLight ? light.DirectionIntensity.xyz
                                                                          : light.PositionType.xyz - position;
        float visibility = 1.0;
        if (index == Draw.LightLayout.y && light.ColorCastShadows.w > OverlayMode)
        {
            visibility = ComposeContact(SurfaceVisibility(position, direction, toward,
                                                          Draw.LightViewProjection * vec4(position, 1.0),
                                                          Draw.RenderParameters.x >= OverlayMode, virtualReceiver));
        }
        if (light.ColorCastShadows.w > 1.5)
        {
            visibility = EVAtlasSurfaceVisibility(EVAtlasSource, light.ColorCastShadows.w, position, direction, toward,
                                                  Draw.RenderParameters.x >= OverlayMode);
            if (index == Draw.LightLayout.y)
            {
                visibility = ComposeContact(visibility);
            }
        }
        EvaluateSceneLight(int(index), position, direction, eye, diffuse.rgb, visibility, material, diffuseLight,
                           specularLight);
    }
    const uint PhysicalModel = 3u;
    if (Draw.TextureFlags.w != PhysicalModel)
    {
        specularLight *= max(specular.rgb, vec3(0.0));
    }
    vec3 radiance = ambient.rgb + emission + diffuse.rgb * diffuseLight + specularLight;
    OutColor = vec4(clamp(radiance, 0.0, HalfFloatRadiance), diffuse.a);
}
#elif defined(EVANS_TILED_DEFERRED_DEPTH)
void main()
{
    float alpha = VertexColor.a * Draw.MaterialParameters.y;
    if (Draw.TextureFlags.x != 0u)
    {
        alpha *= EVSampleSeparate(DiffuseImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.x)).a;
    }
    if (Draw.TextureFlags.z != 0u)
    {
        alpha *= EVSampleSeparate(OpacityImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.z)).r;
    }
    if (Draw.MaterialParameters.z > 0.0 && clamp(alpha, 0.0, 1.0) < Draw.MaterialParameters.z)
    {
        discard;
    }
}
#else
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
    vec3 diffuse = vec3(0.0), specular = vec3(0.0);
    bool indexed;
    uvec2 span = LightSelection(indexed);
    vec3 virtualReceiver = VirtualReceiverData(WorldPosition);
    for (uint entry = 0u; entry < span.y; ++entry)
    {
        uint index = indexed ? MaterialIndices[span.x + entry] : entry;
        SceneLight light = SceneEmitters[index];
        vec3 shadowVector = int(light.PositionType.w + 0.5) == DirectionalLight
                                ? light.DirectionIntensity.xyz
                                : light.PositionType.xyz - WorldPosition;
        float visibility = index == Draw.LightLayout.y && light.ColorCastShadows.w > OverlayMode
                               ? ComposeContact(ShadowVisibility(normal, shadowVector, virtualReceiver))
                               : 1.0;
        if (light.ColorCastShadows.w > 1.5)
        {
            visibility = EVAtlasSurfaceVisibility(EVAtlasSource, light.ColorCastShadows.w, WorldPosition, normal,
                                                  shadowVector, Draw.RenderParameters.x >= OverlayMode);
            if (index == Draw.LightLayout.y)
            {
                visibility = ComposeContact(visibility);
            }
        }
        EvaluateSceneLight(int(index), WorldPosition, normal, viewDirection, albedo, visibility,
                           vec4(vec3(roughnessMetallic, Draw.ShadingParameters.z), Draw.MaterialParameters.x), diffuse,
                           specular);
    }
    const uint PhysicalModel = 3u;
    vec3 ambient =
        ToonAmbient(base * max(Draw.MaterialDiffuseColor.rgb, vec3(0.0)),
                    base * max(Draw.MaterialAmbientColor.rgb, vec3(0.0)) *
                        max(Draw.AmbientColorStrength.rgb, vec3(0.0)) * max(Draw.AmbientColorStrength.w, 0.0),
                    float(Draw.TextureFlags.w));
    if (Draw.TextureFlags.w == PhysicalModel)
    {
        ambient *= 1.0 - clamp(roughnessMetallic.y, 0.0, 1.0);
    }
    else
    {
        specular *= max(Draw.MaterialSpecularColor.rgb, vec3(0.0));
    }
    vec3 color = ambient + albedo * diffuse + specular + max(Draw.MaterialEmissiveColor.rgb, vec3(0.0));
    color = max(color, vec3(0.0));
    color += albedo *
             (Draw.TextureFlags.w == PhysicalModel
                  ? (1 - LumenDielectricReflectance) * (1.0 - clamp(roughnessMetallic.y, 0.0, 1.0))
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
#endif
#endif
#else
// Independently authored Vulkan 1.0 Tiled Deferred light assignment.
// Harada, McKee and Yang, "Forward+: Bringing Deferred Lighting to the Next
// Level" (2012): https://takahiroharada.github.io/forward%2B/
// A two-level blocked prefix sum compacts membership in scene-light order.
// This uses workgroup memory/barriers, without assuming a subgroup width.
// The depth image and tile grid both use top-left pixels; CameraRows describe
// the canonical increasing [0,1] projection before raster clip-Y inversion.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
const uint GroupSize = 64u;
const uint BitsPerWord = 32u;
const uint LightLimit = 4096u;
const uint MembershipWords = LightLimit / BitsPerWord;
const uint WordsPerLane = MembershipWords / GroupSize;
const uint ScanBlockSize = 8u;
const uint ScanBlocks = GroupSize / ScanBlockSize;
const uint SidePlanes = 4u;
const uint NearOpaque = SidePlanes, FarOpaque = NearOpaque + 1u;
const uint NearTransparent = FarOpaque + 1u, FarTransparent = NearTransparent + 1u;
const uint PlaneCount = FarTransparent + 1u;
const float MachineEpsilon = 1.1920928955078125e-7;
const float RoundingOperations = 16.0;
const float RelativeAllowance = RoundingOperations * MachineEpsilon;
const float MinimumNormal = 1.1754943508222875e-38;
const float UnderflowOperations = 64.0;
const float UnderflowAllowance = UnderflowOperations * MinimumNormal;
const uint SignBit = 0x80000000u;

layout(push_constant) uniform GridSnapshot
{
    vec4 CameraRows[4];
    uvec4 ExtentAndLights; // width, height, original samples, light count
    uvec4 TileLayout;      // tile side, list capacity, columns, rows
};
struct LightBound
{
    vec4 CenterRadius;
    uvec4 Flags;
};
layout(std430, set = 0, binding = 0) readonly buffer SupportBounds
{
    LightBound Lights[];
};
layout(std430, set = 0, binding = 2) writeonly buffer TileHeaders
{
    uvec4 Headers[];
};
layout(std430, set = 0, binding = 3) writeonly buffer TileIndices
{
    uint Indices[];
};
#ifdef EVANS_MULTISAMPLE
layout(set = 0, binding = 1) uniform sampler2DMS Depth;
#else
layout(set = 0, binding = 1) uniform sampler2D Depth;
#endif
shared uint DepthMinimum, DepthMaximum;
shared vec4 Planes[PlaneCount], Errors[PlaneCount];
shared uvec2 Membership[MembershipWords], LaneOffsets[GroupSize], BlockOffsets[ScanBlocks];
shared uvec2 TotalCount;

float MaxComponent(vec4 value)
{
    return max(max(value.x, value.y), max(value.z, value.w));
}
void Plane(uint index, uint axis, float edge, float orientation)
{
    float scale = max(MinimumNormal, max(MaxComponent(abs(CameraRows[axis])), MaxComponent(abs(CameraRows[3]))));
    vec4 axisRow = CameraRows[axis] / scale, wRow = CameraRows[3] / scale;
    vec4 edgeRow = edge * wRow;
    Planes[index] = orientation * (axisRow - edgeRow);
    // Preserve the magnitudes BEFORE cancellation, including NDC edge error.
    Errors[index] = RelativeAllowance * (abs(axisRow) + abs(edgeRow) + abs(wRow));
}
bool Overlaps(uint index, vec4 center, float radius)
{
    vec4 product = Planes[index] * center;
    float distance = (product.x + product.y) + (product.z + product.w);
    float support = radius * length(Planes[index].xyz);
    float uncertainty = dot(Errors[index], abs(center)) + radius * length(Errors[index].xyz);
    uncertainty += RelativeAllowance * (dot(abs(product), vec4(1.0)) + support) + UnderflowAllowance;
    return distance + support >= -uncertainty;
}
bvec2 Classify(uint light)
{
    if (Lights[light].Flags.x != 0u)
    {
        return bvec2(true);
    }
    vec4 sphere = Lights[light].CenterRadius;
    float scale = max(1.0, MaxComponent(abs(sphere)));
    vec4 center = vec4(sphere.xyz, 1.0) / scale;
    float radius = sphere.w / scale;
    for (uint side = 0u; side < SidePlanes; ++side)
    {
        if (!Overlaps(side, center, radius))
        {
            return bvec2(false);
        }
    }
    return bvec2(Overlaps(NearOpaque, center, radius) && Overlaps(FarOpaque, center, radius),
                 Overlaps(NearTransparent, center, radius) && Overlaps(FarTransparent, center, radius));
}
void Scatter(uint bits, uint word, uint destination, uint ordinal)
{
    while (bits != 0u)
    {
        uint first = uint(findLSB(bits));
        if (ordinal < TileLayout.y)
        {
            Indices[destination + ordinal] = word * BitsPerWord + first;
        }
        bits &= bits - 1u;
        ++ordinal;
    }
}
void main()
{
    uint lane = gl_LocalInvocationIndex;
    uvec2 tile = gl_WorkGroupID.xy;
    if (lane == 0u)
    {
        DepthMinimum = floatBitsToUint(1.0);
        DepthMaximum = 0u;
    }
    for (uint word = lane; word < MembershipWords; word += GroupSize)
    {
        Membership[word] = uvec2(0u);
    }
    barrier();
    for (uint pixelIndex = lane; pixelIndex < TileLayout.x * TileLayout.x; pixelIndex += GroupSize)
    {
        uvec2 pixel = tile * TileLayout.x + uvec2(pixelIndex % TileLayout.x, pixelIndex / TileLayout.x);
        if (any(greaterThanEqual(pixel, ExtentAndLights.xy)))
        {
            continue;
        }
        for (uint sampleIndex = 0u; sampleIndex < ExtentAndLights.z; ++sampleIndex)
        {
#ifdef EVANS_MULTISAMPLE
            float z = texelFetch(Depth, ivec2(pixel), int(sampleIndex)).r;
#else
            float z = texelFetch(Depth, ivec2(pixel), 0).r;
#endif
            uint bits = floatBitsToUint(z);
            if (bits == SignBit)
            {
                bits = 0u;
            }
            // Positive [0,1] IEEE encodings preserve order. Invalid values widen
            // the interval, while clear depth is retained as a possible receiver.
            bool valid = bits <= floatBitsToUint(1.0);
            atomicMin(DepthMinimum, valid ? bits : 0u);
            atomicMax(DepthMaximum, valid ? bits : floatBitsToUint(1.0));
        }
    }
    barrier();
    vec2 lower = vec2(tile * TileLayout.x) * 2.0 / vec2(ExtentAndLights.xy) - 1.0;
    vec2 upper = vec2(min((tile + 1u) * TileLayout.x, ExtentAndLights.xy)) * 2.0 / vec2(ExtentAndLights.xy) - 1.0;
    if (lane == 0u)
    {
        Plane(lane, 0u, lower.x, 1.0);
    }
    if (lane == 1u)
    {
        Plane(lane, 0u, upper.x, -1.0);
    }
    if (lane == 2u)
    {
        Plane(lane, 1u, -lower.y, -1.0);
    }
    if (lane == 3u)
    {
        Plane(lane, 1u, -upper.y, 1.0);
    }
    if (lane == NearOpaque)
    {
        Plane(lane, 2u, uintBitsToFloat(DepthMinimum), 1.0);
    }
    if (lane == FarOpaque)
    {
        Plane(lane, 2u, uintBitsToFloat(DepthMaximum), -1.0);
    }
    if (lane == NearTransparent)
    {
        Plane(lane, 2u, 0.0, 1.0);
    }
    if (lane == FarTransparent)
    {
        Plane(lane, 2u, 1.0, -1.0);
    }
    barrier();
    for (uint light = lane; light < ExtentAndLights.w; light += GroupSize)
    {
        bvec2 keep = Classify(light);
        uint word = light / BitsPerWord, bit = 1u << (light % BitsPerWord);
        if (keep.x)
        {
            atomicOr(Membership[word].x, bit);
        }
        if (keep.y)
        {
            atomicOr(Membership[word].y, bit);
        }
    }
    barrier();
    uvec2 firstCount = uvec2(bitCount(Membership[lane * WordsPerLane]));
    LaneOffsets[lane] = firstCount + uvec2(bitCount(Membership[lane * WordsPerLane + 1u]));
    barrier();
    // Eight leaders independently scan eight lane counts each. A final scan of
    // the eight block totals supplies the common offset for each block: O(W)
    // work and four barriers, with no atomic append order or subgroup contract.
    if (lane < ScanBlocks)
    {
        uvec2 total = uvec2(0u);
        for (uint element = 0u; element < ScanBlockSize; ++element)
        {
            uint index = lane * ScanBlockSize + element;
            uvec2 count = LaneOffsets[index];
            LaneOffsets[index] = total;
            total += count;
        }
        BlockOffsets[lane] = total;
    }
    barrier();
    if (lane == 0u)
    {
        uvec2 total = uvec2(0u);
        for (uint block = 0u; block < ScanBlocks; ++block)
        {
            uvec2 count = BlockOffsets[block];
            BlockOffsets[block] = total;
            total += count;
        }
        TotalCount = total;
    }
    barrier();
    uvec2 ordinal = LaneOffsets[lane] + BlockOffsets[lane / ScanBlockSize];
    uint tileIndex = tile.y * TileLayout.z + tile.x;
    uint opaqueBase = tileIndex * 2u * TileLayout.y, transparentBase = opaqueBase + TileLayout.y;
    for (uint offset = 0u; offset < WordsPerLane; ++offset)
    {
        uint word = lane * WordsPerLane + offset;
        Scatter(Membership[word].x, word, opaqueBase, ordinal.x);
        Scatter(Membership[word].y, word, transparentBase, ordinal.y);
        ordinal += uvec2(bitCount(Membership[word]));
    }
    // Never clamp these totals: overflow consumers must evaluate ALL lights.
    if (lane == 0u)
    {
        Headers[tileIndex] = uvec4(opaqueBase, TotalCount.x, transparentBase, TotalCount.y);
    }
}

#endif
