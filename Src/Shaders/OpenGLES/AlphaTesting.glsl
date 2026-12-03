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

// Alpha testing: vertex alpha, scalar opacity, diffuse alpha and opacity-red
// form one coverage value. Discard below the cutoff before color/depth writes.
// Shadow, visibility and velocity producers retain their own coverage consumers.
// Standalone OpenGLES source. G-buffer and forward entry points share this
// file's material contract; specialized lighting pipelines own their consumers.
#if defined(EVANS_MATERIAL_GBUFFER)
// Material capture writes attributes; the independent Deferred/Tiled stage lights them.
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

// ES material capture selects its vertex stage with EVANS_VERTEX_STAGE.
// Five material MRTs preserve colored ambient separately from emission for later AO.
// Shishkovtsov, "Deferred Shading in S.T.A.L.K.E.R.", GPU Gems 2 (2005).
// https://developer.nvidia.com/gpugems/gpugems2/part-ii-shading-lighting-and-shadows/chapter-9-deferred-shading-stalker
precision highp float;
precision highp int;

const float NormalizeEpsilon = 1.0e-12;
const float HomogeneousEpsilon = 1.0e-7;
const float TangentDeterminantEpsilon = 1.0e-10;
const float ParallelAxisLimit = 0.999;
const float MinimumDistanceSquared = 1.0e-6;
const float HalfFloatMaximum = 65504.0;
const float MinimumRoughness = 0.045;
const uint FlatModel = 1u;
const uint PhysicalModel = 3u;
const uint ToonModel = 4u;
const int MaximumLights = 4;

vec3 UnitDirection(vec3 value, vec3 fallback)
{
    float squaredLength = dot(value, value);
    return squaredLength > NormalizeEpsilon ? value * inversesqrt(squaredLength) : fallback;
}
vec3 DecodeVertexColor(vec3 value)
{
    const float SrgbThreshold = 0.04045;
    const float SrgbLinearDivisor = 12.92;
    const float SrgbOffset = 0.055;
    const float SrgbDivisor = 1.055;
    const float SrgbExponent = 2.4;
    vec3 low = value / SrgbLinearDivisor;
    vec3 high = pow((value + SrgbOffset) / SrgbDivisor, vec3(SrgbExponent));
    return mix(high, low, lessThanEqual(value, vec3(SrgbThreshold)));
}

#ifdef EVANS_VERTEX_STAGE
// Match camera-depth producers and consumers across separately linked programs.
// GLSL ES 3.00, section 4.6: invariant raster positions prevent replay holes.

layout(location = 0) in vec3 InPosition;
layout(location = 1) in vec3 InNormal;
layout(location = 2) in vec4 InColor;
layout(location = 3) in vec2 InTexCoord;
uniform mat4 World;
uniform mat4 NormalWorld;
uniform mat4 ViewProjection;
out vec3 SurfacePosition;
out vec3 SurfaceNormal;
out vec4 VertexColor;
out vec2 UV;
void main()
{
    vec4 world = World * vec4(InPosition, 1.0);
    vec4 clipPosition = ViewProjection * world;
    // CPU cameras use [0,1] depth. ES clipping needs [-1,1], while the stored
    // window depth returns to [0,1] and can use the original inverse matrix.
    clipPosition.z = clipPosition.z * 2.0 - clipPosition.w;
    gl_Position = clipPosition;
    SurfacePosition = world.xyz / max(abs(world.w), HomogeneousEpsilon);
    SurfaceNormal = UnitDirection(mat3(NormalWorld) * InNormal, vec3(0.0, 1.0, 0.0));
    VertexColor = vec4(DecodeVertexColor(clamp(InColor.rgb, 0.0, 1.0)), InColor.a);
    UV = vec2(InTexCoord.x, 1.0 - InTexCoord.y);
    CullWireFace();
}
#else
in vec3 SurfacePosition;
in vec3 SurfaceNormal;
in vec4 VertexColor;
in vec2 UV;
uniform highp sampler2D DiffuseMap;
uniform highp sampler2D NormalMap;
uniform highp sampler2D OpacityMap;
uniform vec4 PipelineColor;
uniform vec4 MaterialDiffuseColor;
uniform vec4 MaterialAmbientColor;
uniform vec4 MaterialSpecularColor;
uniform vec4 MaterialEmissiveColor;
uniform vec4 MaterialParameters;
uniform vec4 AmbientColorStrength;
uniform vec4 ShadingParameters;
uniform vec4 RenderParameters;
uniform vec4 TextureFlags;
layout(location = 0) out vec4 OutDiffuseOpacity;
layout(location = 1) out vec4 OutNormalRoughness;
layout(location = 2) out vec4 OutSpecularShininess;
layout(location = 3) out vec4 OutAmbientMetallic;
layout(location = 4) out vec4 OutEmission;
layout(location = 5) out vec4 LobeCoatSheen;
layout(location = 6) out vec4 LobeAnisotropy;
vec3 ResolveNormal(uint model)
{
    vec3 normal = UnitDirection(SurfaceNormal, vec3(0.0, 1.0, 0.0));
    vec3 positionDx = dFdx(SurfacePosition);
    vec3 positionDy = dFdy(SurfacePosition);
    if (model == FlatModel)
    {
        vec3 geometric = UnitDirection(cross(positionDx, positionDy), normal);
        normal = dot(geometric, normal) < 0.0 ? -geometric : geometric;
    }
    if (!gl_FrontFacing)
    {
        normal = -normal;
    }
    if (model == FlatModel || TextureFlags.y < 0.5)
    {
        return normal;
    }
    vec2 uvDx = dFdx(UV);
    vec2 uvDy = dFdy(UV);
    float determinant = uvDx.x * uvDy.y - uvDx.y * uvDy.x;
    if (abs(determinant) < TangentDeterminantEpsilon)
    {
        return normal;
    }
    vec3 tangent = (positionDx * uvDy.y - positionDy * uvDx.y) / determinant;
    vec3 sourceBitangent = (positionDy * uvDx.x - positionDx * uvDy.x) / determinant;
    tangent -= normal * dot(normal, tangent);
    vec3 helper = abs(normal.y) < ParallelAxisLimit ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    tangent = UnitDirection(tangent, UnitDirection(cross(helper, normal), vec3(1.0, 0.0, 0.0)));
    float handedness = dot(cross(normal, tangent), sourceBitangent) < 0.0 ? -1.0 : 1.0;
    vec3 bitangent = UnitDirection(cross(normal, tangent) * handedness, vec3(0.0, 0.0, 1.0));
    vec3 mapped = EVSample(NormalMap, UV, float(TextureFlags.y)).xyz * 2.0 - 1.0;
    if (float(TextureFlags.w) == ToonShadingModel)
    {
        mapped = mix(vec3(0.0, 0.0, 1.0), mapped, ToonNormalStrength);
    }
    return UnitDirection(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
}
void main()
{
    vec4 albedo = TextureFlags.x > 0.5 ? EVSample(DiffuseMap, UV, float(TextureFlags.x)) : vec4(1.0);
    if (float(TextureFlags.w) == ToonShadingModel && float(TextureFlags.x) > 0.5)
    {
        albedo.rgb = ToonTextureColor(DiffuseMap, UV, dFdx(UV), dFdy(UV), float(TextureFlags.x));
    }
    vec3 surfaceMap = TextureFlags.z > 0.5 ? EVSample(OpacityMap, UV, float(TextureFlags.z)).rgb : vec3(1, 1, 1);
    vec2 roughnessMetallic = ShadingParameters.xy;
    if ((uint(TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= surfaceMap.gb;
    }
    if (float(TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x =
            ToksvigRoughness(roughnessMetallic.x, EVSample(NormalMap, UV, float(TextureFlags.y)).xyz * 2.0 - 1.0);
    }
    float opacityMap = surfaceMap.r;
    float opacity = clamp(VertexColor.a * MaterialParameters.y * albedo.a * opacityMap, 0.0, 1.0);
    if (MaterialParameters.z > 0.0 && opacity < MaterialParameters.z)
    {
        discard;
    }
    uint model = uint(round(TextureFlags.w));
    vec3 surface = ToonAlbedo(VertexColor.rgb * max(PipelineColor.rgb, vec3(0.0)) * max(albedo.rgb, vec3(0.0)),
                              float(TextureFlags.w));
    float metallic = clamp(roughnessMetallic.y, 0.0, 1.0);
    vec3 ambient = ToonAmbient(surface * max(MaterialDiffuseColor.rgb, vec3(0.0)),
                               surface * max(MaterialAmbientColor.rgb, vec3(0.0)) *
                                   max(AmbientColorStrength.rgb, vec3(0.0)) * max(AmbientColorStrength.w, 0.0),
                               float(TextureFlags.w));
    if (model == PhysicalModel)
    {
        ambient *= 1.0 - metallic;
    }
    OutDiffuseOpacity = vec4(clamp(surface * max(MaterialDiffuseColor.rgb, vec3(0.0)), 0.0, HalfFloatMaximum), opacity);
    OutSpecularShininess =
        clamp(vec4(MaterialSpecularColor.rgb, max(MaterialParameters.x, 1.0)), 0.0, HalfFloatMaximum);
    OutAmbientMetallic = vec4(clamp(ambient, 0.0, HalfFloatMaximum), metallic);
    OutEmission = vec4(clamp(MaterialEmissiveColor.rgb, 0.0, HalfFloatMaximum), clamp(MaterialParameters.w, 0.0, 1.0));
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
        const float UnlitCoverageMarker = -1.0;
        OutNormalRoughness = vec4(0.0, 0.0, 0.0, UnlitCoverageMarker);
        OutEmission.rgb = DecodeVertexColor(clamp(PipelineColor.rgb, 0.0, 1.0));
    }
    else
    {
        OutNormalRoughness = vec4(ResolveNormal(model), clamp(roughnessMetallic.x, MinimumRoughness, 1.0));
    }
    LobeCoatSheen = CoatSheen;
    LobeAnisotropy = PackSurfaceAnisotropy(OutNormalRoughness.xyz, dFdx(SurfacePosition), dFdy(SurfacePosition),
                                           dFdx(UV), dFdy(UV), Anisotropy);
}
#endif

#else
// Percentage-closer filtering: average visibility comparisons, not depths.
// Reeves, Salesin and Cook, Rendering Antialiased Shadows with Depth Maps (1987).
// Radius, reciprocal tap count and activation arrive in immutable frame controls.
precision highp float;
precision highp int;
uniform vec4 PcfKernel;
#include "LumenTranslucentReceiver.glsl"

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

// Independent OpenGLES percentage-closer filtering receivers.
// Reeves, Salesin and Cook, Rendering Antialiased Shadows with Depth Maps (1987).
// Average visibility comparisons, never depths. Every square-kernel tap uses
// bilinear comparisons; radius, normalization and activation are frame controls.
#define MATERIAL_FLAT 1
#define MATERIAL_GOURAUD 2
#define MATERIAL_PBR 3
#define MATERIAL_TOON 4
precision highp float;
precision highp int;

const int MaximumLights = 4, MaximumCascades = 4, MaximumProjections = 5;
const int DirectionalLight = 0, PointLight = 1;
const float Pi = 3.14159265358979323846;
const float NormalEpsilon = 1.0e-12, HomogeneousEpsilon = 1.0e-7;
const float HalfRadianceLimit = 65504.0, TexelCenter = 0.5;
const float MaximumMapFraction = 0.25, ShadowOpacity = 0.55;
const float ConstantBias = 0.00035, SlopeBias = 0.00060, MaximumBias = 0.0045, MinimumBiasCosine = 0.15;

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
in vec3 WorldPosition, WorldNormal;
in vec4 VertexColor;
in vec2 TexCoord;
#if EVANS_MATERIAL_PROGRAM == MATERIAL_GOURAUD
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
uniform highp sampler2D CascadeDepth0, CascadeDepth1, CascadeDepth2, CascadeDepth3;

vec3 UnitVector(vec3 value, vec3 fallback)
{
    float squared = dot(value, value);
    return squared > NormalEpsilon ? value * inversesqrt(squared) : fallback;
}
float TopLeftDepth(highp sampler2D image, ivec2 location, bool clampEdges)
{
    ivec2 extent = textureSize(image, 0);
    if (clampEdges)
    {
        location = clamp(location, ivec2(0), extent - 1);
    }
    if (any(lessThan(location, ivec2(0))) || any(greaterThanEqual(location, extent)))
    {
        return 1.0;
    }
    return texelFetch(image, ivec2(location.x, extent.y - 1 - location.y), 0).r;
}
float Comparison(highp sampler2D image, ivec2 location, float receiver, bool clampEdges)
{
    return receiver <= TopLeftDepth(image, location, clampEdges) ? 1.0 : 0.0;
}
float BilinearVisibility(highp sampler2D image, vec2 uv, float receiver, bool clampEdges)
{
    vec2 footprint = uv * vec2(textureSize(image, 0)) - TexelCenter;
    ivec2 first = ivec2(floor(footprint));
    vec2 weight = fract(footprint);
    float upper = mix(Comparison(image, first, receiver, clampEdges),
                      Comparison(image, first + ivec2(1, 0), receiver, clampEdges), weight.x);
    float lower = mix(Comparison(image, first + ivec2(0, 1), receiver, clampEdges),
                      Comparison(image, first + ivec2(1), receiver, clampEdges), weight.x);
    return mix(upper, lower, weight.y);
}

float EvaluatePCF(highp sampler2D image, int projectionIndex, vec4 clip, float bias)
{
    if (PcfKernel.z < 0.5 || clip.w <= HomogeneousEpsilon)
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
    vec2 resolution = vec2(textureSize(image, 0));
    if (PcfKernel.x == 0.0)
    {
        return Comparison(image, min(ivec2(floor(center * resolution)), ivec2(resolution) - 1), projected.z - bias,
                          projectionIndex == 0);
    }
    int radius = int(PcfKernel.x);
    float visibility = 0.0;
    for (int row = -radius; row <= radius; ++row)
    {
        for (int column = -radius; column <= radius; ++column)
        {
            visibility += BilinearVisibility(image, center + vec2(column, row) / resolution, projected.z - bias,
                                             projectionIndex == 0);
        }
    }
    return visibility * PcfKernel.y;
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
        return EvaluatePCF(CascadeDepth0, 1, clip, bias);
    }
    if (cascade == 1)
    {
        return EvaluatePCF(CascadeDepth1, 2, clip, bias);
    }
    if (cascade == 2)
    {
        return EvaluatePCF(CascadeDepth2, 3, clip, bias);
    }
    return EvaluatePCF(CascadeDepth3, 4, clip, bias);
}
float LightVisibility(vec3 world, float bias, bool cascaded)
{
    if (!cascaded)
    {
        return EvaluatePCF(ShadowMap, 0, LightViewProjection * vec4(world, 1.0), bias);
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
    return false;
}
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
    if (material.Model == MATERIAL_PBR)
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
    if (material.Model == MATERIAL_TOON)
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

vec3 SurfaceNormal()
{
    const float UvDeterminantFloor = 1.0e-10, ParallelAxis = 0.999;
    vec3 normal = UnitVector(WorldNormal, vec3(0.0, 1.0, 0.0));
#if EVANS_MATERIAL_PROGRAM == MATERIAL_FLAT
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
#if EVANS_MATERIAL_PROGRAM != MATERIAL_FLAT && EVANS_MATERIAL_PROGRAM != MATERIAL_GOURAUD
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
    material.Model = EVANS_MATERIAL_PROGRAM;
    vec3 color = ToonAmbient(base * max(MaterialDiffuseColor.rgb, vec3(0.0)),
                             base * max(MaterialAmbientColor.rgb, vec3(0.0)) *
                                 max(AmbientColorStrength.rgb, vec3(0.0)) * max(AmbientColorStrength.w, 0.0),
                             float(TextureFlags.w));
#if EVANS_MATERIAL_PROGRAM == MATERIAL_PBR
    color *= 1.0 - material.Metallic;
#endif
    color += max(MaterialEmissiveColor.rgb, vec3(0.0));
#if EVANS_MATERIAL_PROGRAM == MATERIAL_GOURAUD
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
             (material.Model == MATERIAL_PBR ? (1.0 - LumenDielectricReflectance) * (1.0 - material.Metallic) : 1.0) *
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

#endif
