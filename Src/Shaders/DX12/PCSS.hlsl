// A one-texel depth/zero fallback selects full-rate lighting when disabled.
Texture2D<float4> ShadingRateImage : register(t25);
bool EVRateLeader(uint2 pixel)
{
    uint width, height;
    ShadingRateImage.GetDimensions(width, height);
    uint2 cell = min(pixel / 4u, max(uint2(width, height), 1u) - 1u);
    uint rate = uint(clamp(round(ShadingRateImage.Load(int3(cell, 0)).x), 1.0, 4.0));
    return all(pixel % rate == uint2(0, 0));
}

#include "TextureSampling.hlsli"

#include "ShadowAtlasReceiver.hlsli"

#include "MaterialTangent.hlsli"

#include "MaterialRoughness.hlsli"

cbuffer LTCLookup : register(b10)
{
    float4 LTCValues[864];
};

#define EVANS_PIXEL_MATERIAL_LOBES 1
#include "LayeredMaterial.hlsli"
#undef EVANS_PIXEL_MATERIAL_LOBES

// Anime environment palette: lift photographic albedo, keep broad form lighting,
// tint the diffuse ramp and limit highlights. These are artistic defaults, not
// a reproduction of Genshin assets. Art direction: Cai, GDC 2021,
// "Genshin Impact: Crafting an Anime Style Open World".
static const float ToonShadingModel = 4.0;
static const float ToonAlbedoExponent = 0.8;
static const float ToonPaletteSteps = 16.0;
static const float ToonColorSaturation = 1.12;
static const float ToonNormalStrength = 0.12;
static const float ToonLightScale = 0.45;
static const float ToonBandSoftness = 0.4;
static const float ToonShadowFloor = 0.18;
static const float ToonHighlightThreshold = 0.8;
static const float ToonHighlightStrength = 0.18;
static const float3 ToonLuma = float3(0.2126, 0.7152, 0.0722);
static const float3 ToonCoolShadow = float3(0.56, 0.68, 1.0);
static const float3 ToonWarmLight = float3(1.0, 0.94, 0.82);
static const float3 ToonSkyFill = float3(0.24, 0.29, 0.4);
float3 ToonAlbedo(float3 color, float model)
{
    if (model != ToonShadingModel)
    {
        return color;
    }
    float3 paint = pow(saturate(color), ToonAlbedoExponent);
    paint = floor(paint * ToonPaletteSteps + 0.5) / ToonPaletteSteps;
    return saturate(lerp(dot(paint, ToonLuma).xxx, paint, ToonColorSaturation));
}
float3 ToonAmbient(float3 albedo, float3 ambient, float model)
{
    return model == ToonShadingModel ? max(ambient, albedo * ToonSkyFill) : ambient;
}
float3 ToonResponse(float cosine, float bands)
{
    float angularBand = saturate(cosine) * bands;
    float transition = smoothstep(1.0 - ToonBandSoftness, 1.0, frac(angularBand));
    float level = min(floor(angularBand) + transition, bands - 1.0) / (bands - 1.0);
    return lerp(ToonCoolShadow, ToonWarmLight, level) * lerp(ToonShadowFloor, 1.0, level) * ToonLightScale;
}
float ToonHighlight(float value)
{
    return step(ToonHighlightThreshold, value) * ToonHighlightStrength;
}

// Integrate a small screen-space footprint in the existing diffuse texture.
// Alpha remains the center sample, preserving foliage and curtain coverage.
static const float ToonTextureRadius = 1.25;
static const int ToonTextureKernelRadius = 1;
static const int ToonTextureKernelWidth = ToonTextureKernelRadius * 2 + 1;
static const float ToonTextureSampleWeight = 1.0 / (ToonTextureKernelWidth * ToonTextureKernelWidth);
float3 ToonTextureColor(Texture2D<float4> image, SamplerState surfaceSampler, float2 uv, float2 uvDx, float2 uvDy,
                        float virtualFlags)
{
    float3 color = 0;
    [unroll] for (int y = -ToonTextureKernelRadius; y <= ToonTextureKernelRadius;
                  ++y)[unroll] for (int x = -ToonTextureKernelRadius; x <= ToonTextureKernelRadius; ++x) color +=
        EVSampleGrad(image, surfaceSampler, uv + ToonTextureRadius * (x * uvDx + y * uvDy), uvDx, uvDy, virtualFlags)
            .rgb;
    return color * ToonTextureSampleWeight;
}

#include "LumenTranslucentReceiver.hlsli"

// Finite support is part of the light model, shared by every emitter sample.
// Karis' smooth attenuation window; Filament, Punctual lights.
#ifndef EVANS_SPOT_CONE_WINDOW
#define EVANS_SPOT_CONE_WINDOW
// Smooth punctual cone attenuation; directions point from the emitter outward.
float SpotConeWindow(float kind, float3 emission, float3 toLight, float2 cone)
{
    if (kind < 2.5 || kind > 3.5)
    {
        return 1.0;
    }
    float cosine = -dot(emission, toLight) * rsqrt(max(dot(emission, emission) * dot(toLight, toLight), 1.0e-20));
    if (cone.x == cone.y)
    {
        return cosine >= cone.y ? 1.0 : 0.0;
    }
    float weight = clamp((cosine - cone.y) / (cone.x - cone.y), 0.0, 1.0);
    return weight * weight;
}
#endif

float LightRangeWindow(float3 displacement, float range)
{
    if (range == 0.0f)
    {
        return 1.0f;
    }
    float3 magnitude = abs(displacement);
    if (max(magnitude.x, max(magnitude.y, magnitude.z)) >= range)
    {
        return 0.0f;
    }
    float3 scaled = displacement / range;
    float squaredRatio = dot(scaled, scaled);
    float fade = max(1.0f - squaredRatio * squaredRatio, 0.0f);
    return fade * fade;
}

// The independent contact producer supplies raw visibility for this raster sample.
// Only the selected direct light consumes it. Primary map filters already apply
// artistic strength, so the composition below applies that strength just once.
#if defined(EVANS_CONTACT_RECEIVER)
cbuffer ContactReceiver : register(b7)
{
    uint ContactEnabled;
};
Texture2DArray<float> ContactImage : register(t15);
#endif
float ReadContactVisibility(float4 pixel, uint sampleIndex)
{
#if defined(EVANS_CONTACT_RECEIVER)
    if (ContactEnabled != 0)
    {
        return ContactImage.Load(int4(int2(pixel.xy), sampleIndex, 0));
    }
#endif
    return 1.0f;
}
float CombineContactVisibility(float primary, float contact, float strength)
{
    return lerp(1.0f - strength, primary, contact);
}

// DX12 percentage-closer soft shadows: native receiver programs, no includes.
// Fernando, "Percentage-Closer Soft Shadows", SIGGRAPH 2005 sketch:
// https://developer.download.nvidia.com/shaderlibrary/docs/shadow_PCSS.pdf
// Blockers are averaged in linear light-axis distance before the penumbra is
// projected into each map. Golden-angle disks need no authored noise texture.
// b6 is an immutable root CBV, separate from surface/fog/transparent constants.
#define RECEIVER_PHONG 0
#define RECEIVER_FLAT 1
#define RECEIVER_GOURAUD 2
#define RECEIVER_PBR 3
#define RECEIVER_TOON 4
#define RECEIVER_DEFERRED 5
#define RECEIVER_MULTISAMPLE 6
#define RECEIVER_VOLUME 7
#ifndef EVANS_PCSS_PROGRAM
#define EVANS_PCSS_PROGRAM RECEIVER_PHONG
#endif

static const uint LightCountLimit = 4, CascadeCountLimit = 4, ProjectionCount = 5;
static const uint DirectionalKind = 0, PointKind = 1;
static const float Pi = 3.14159265358979323846;
static const float PixelCenterOffset = 0.5;
static const float ClipWMinimum = 1.0e-7, VectorLengthSquaredMinimum = 1.0e-12;
static const float HalfFloatMaximum = 65504;
static const float MapRadiusFraction = 0.25;
static const float ShadowStrength = 0.55;
static const float BiasConstant = 0.00035, BiasSlope = 0.00060, BiasMaximum = 0.0045, BiasCosineFloor = 0.15;
struct Emitter
{
    float4 PositionKind;
    float4 DirectionPower;
    float4 ColorShadow;
    float4 Rectangle;
};
cbuffer SoftShadowUpload : register(b6)
{
    float4 MapProjection[ProjectionCount]; // near, far, width, height; near zero denotes orthographic
    float4 EmitterFootprint;               // finite radius, tan(directional half-angle), search/filter texel caps
    uint4 SamplingBudget;                  // blocker samples, comparison samples, valid projection bits, reserved
};

#if EVANS_PCSS_PROGRAM == RECEIVER_VOLUME
// Volume samples use complete scene storage, never opaque surface lists.
StructuredBuffer<Emitter> VolumeSceneLights : register(t16);
cbuffer MediumRoot : register(b0)
{
    row_major float4x4 CameraInverse;
    float4 MediumDensity, AmbientSource, GridDimensions;
    uint4 IntegrationSteps;
};
cbuffer ScatteringUpload : register(b1)
{
    float4 ScatteringAlbedo, ScatteringScale;
    uint4 LightOptions;
    row_major float4x4 ShadowProjection;
    Emitter SceneLights[LightCountLimit];
    row_major float4x4 CascadeProjection[CascadeCountLimit];
    float4 CascadeEnds, CascadeOverlaps, EyeDepthPlane, CascadeSettings, UnusedFixedFilter;
};
Texture2D<float> SingleDepth : register(t1);
Texture2D<float> CascadeDepth0 : register(t2);
Texture2D<float> CascadeDepth1 : register(t3);
Texture2D<float> CascadeDepth2 : register(t4);
Texture2D<float> CascadeDepth3 : register(t5);
#else
#if EVANS_PCSS_PROGRAM < RECEIVER_DEFERRED
cbuffer SurfaceDraw : register(b0)
{
    row_major float4x4 ObjectTransform, ObjectNormalTransform, CameraProjection, ShadowProjection;
    float4 DrawColor, DiffuseReflectance, AmbientReflectance, SpecularReflectance, EmissionRadiance;
    float4 MaterialParameters, AmbientLighting, EyeLightCount, DrawOptions;
    uint4 MaterialImages;
    Emitter SceneLights[LightCountLimit];
    float4 SurfaceParameters; // roughness, metallic, toon bands, HDR output
    float4 CoatSheen, Anisotropy;
};
Texture2D<float4> DiffuseImage : register(t1);
Texture2D<float4> NormalImage : register(t2);
Texture2D<float4> OpacityImage : register(t3);
SamplerState MaterialSampler : register(s0);
#include "SurfaceFog.hlsli"
cbuffer TransparentRoot : register(b5)
{
    float4 TransparencyWeights;
    uint4 TransparencyOptions;
};
#else
cbuffer DeferredUpload : register(b1)
{
    row_major float4x4 CameraInverse, ShadowProjection;
    float4 EyeLightCount, SurfaceParameters;
    uint4 DeferredOptions;
    float4 EmptyColor;
    Emitter SceneLights[LightCountLimit];
};
#if EVANS_PCSS_PROGRAM == RECEIVER_MULTISAMPLE
Texture2DMS<float4> MaterialDiffuse : register(t4);
Texture2DMS<float4> MaterialNormal : register(t5);
Texture2DMS<float4> MaterialSpecular : register(t6);
Texture2DMS<float4> MaterialAmbient : register(t7);
Texture2DMS<float4> MaterialEmission : register(t8);
Texture2DMS<float4> CoatSheenImage : register(t21);
Texture2DMS<float4> AnisotropyImage : register(t22);
Texture2DMS<float> CameraDepth : register(t9);
#else
Texture2D<float4> MaterialDiffuse : register(t4);
Texture2D<float4> MaterialNormal : register(t5);
Texture2D<float4> MaterialSpecular : register(t6);
Texture2D<float4> MaterialAmbient : register(t7);
Texture2D<float4> MaterialEmission : register(t8);
Texture2D<float4> CoatSheenImage : register(t21);
Texture2D<float4> AnisotropyImage : register(t22);
Texture2D<float> CameraDepth : register(t9);
#endif
#endif
cbuffer CascadeUpload : register(b2)
{
    row_major float4x4 CascadeProjection[CascadeCountLimit];
    float4 CascadeEnds, CascadeOverlaps, EyeDepthPlane, CascadeSettings, UnusedFixedFilter;
};
Texture2D<float> SingleDepth : register(t0);
Texture2D<float> CascadeDepth0 : register(t10);
Texture2D<float> CascadeDepth1 : register(t11);
Texture2D<float> CascadeDepth2 : register(t12);
Texture2D<float> CascadeDepth3 : register(t13);
#endif

float3 Unit(float3 value, float3 fallback)
{
    float squared = dot(value, value);
    return squared > VectorLengthSquaredMinimum ? value * rsqrt(squared) : fallback;
}
float ReadShadowDepth(Texture2D<float> depth, int2 location, int2 extent)
{
    float result = 1;
    if (all(location >= 0) && all(location < extent))
    {
        result = depth.Load(int3(location, 0));
    }
    return result;
}
float CompareBilinear(Texture2D<float> depth, float2 uv, int2 extent, float receiver)
{
    float2 location = uv * extent - PixelCenterOffset;
    int2 cell = int2(floor(location));
    float2 fraction = frac(location);
    float upperLeft = receiver <= ReadShadowDepth(depth, cell, extent);
    float upperRight = receiver <= ReadShadowDepth(depth, cell + int2(1, 0), extent);
    float lowerLeft = receiver <= ReadShadowDepth(depth, cell + int2(0, 1), extent);
    float lowerRight = receiver <= ReadShadowDepth(depth, cell + 1, extent);
    return lerp(lerp(upperLeft, upperRight, fraction.x), lerp(lowerLeft, lowerRight, fraction.x), fraction.y);
}
float AxisDistance(float depth, float4 projection)
{
    return projection.x == 0 ? depth * projection.y
                             : projection.x * projection.y / lerp(projection.y, projection.x, depth);
}
float2 UnitDisk(uint index, uint count)
{
    const float GoldenAngle = Pi * (3 - sqrt(5.0));
    float radius = sqrt((index + PixelCenterOffset) / count);
    float sine, cosine;
    sincos(GoldenAngle * index, sine, cosine);
    return radius * float2(cosine, sine);
}
float2 ProjectRadius(float planeRadius, float2 planeSize, int2 extent, float texelBudget)
{
    float2 footprint = planeRadius / planeSize;
    float longestAxis = max(footprint.x * extent.x, footprint.y * extent.y);
    float cap = min(texelBudget, min(extent.x, extent.y) * MapRadiusFraction);
    if (longestAxis > cap)
    {
        footprint *= cap / longestAxis;
    }
    return footprint;
}
float SoftVisibility(Texture2D<float> depth, uint mapIndex, float4 clip, float bias)
{
    float result = 1;
    if (clip.w > ClipWMinimum && (SamplingBudget.z & (1u << mapIndex)) != 0)
    {
        float3 projected = clip.xyz / clip.w;
        float2 uv = float2(projected.x + 1, 1 - projected.y) / 2;
        if (all(uv >= 0) && all(uv <= 1) && projected.z >= 0 && projected.z <= 1)
        {
            uint width, height;
            depth.GetDimensions(width, height);
            int2 extent = int2(width, height);
            float4 projection = MapProjection[mapIndex];
            bool finiteLight = projection.x > 0;
            float emitterSize = finiteLight ? EmitterFootprint.x : EmitterFootprint.y;
            float comparisonDepth = projected.z - bias;
            if (emitterSize == 0)
            {
                result = comparisonDepth <= ReadShadowDepth(depth, int2(floor(uv * extent)), extent);
            }
            else
            {
                float receiverDistance = AxisDistance(projected.z, projection);
                float searchSize = finiteLight ? emitterSize * (receiverDistance - projection.x) / receiverDistance
                                               : emitterSize * receiverDistance;
                float2 search = ProjectRadius(searchSize, projection.zw, extent, EmitterFootprint.z);
                float linearBlockerSum = 0;
                uint blockerCount = 0;
                [loop] for (uint blockerIndex = 0; blockerIndex < SamplingBudget.x; ++blockerIndex)
                {
                    int2 location = int2(floor((uv + search * UnitDisk(blockerIndex, SamplingBudget.x)) * extent));
                    float candidate = ReadShadowDepth(depth, location, extent);
                    if (candidate < comparisonDepth)
                    {
                        linearBlockerSum += AxisDistance(candidate, projection);
                        ++blockerCount;
                    }
                }
                if (blockerCount != 0)
                {
                    float blockerDistance = linearBlockerSum / blockerCount;
                    float separation = max(receiverDistance - blockerDistance, 0);
                    float penumbraSize = emitterSize * separation;
                    if (finiteLight)
                    {
                        penumbraSize *= projection.x / (blockerDistance * receiverDistance);
                    }
                    float2 penumbra = ProjectRadius(penumbraSize, projection.zw, extent, EmitterFootprint.w);
                    float comparisonSum = 0;
                    [loop] for (uint tapIndex = 0; tapIndex < SamplingBudget.y; ++tapIndex) comparisonSum +=
                        CompareBilinear(depth, uv + penumbra * UnitDisk(tapIndex, SamplingBudget.y), extent,
                                        comparisonDepth);
                    result = comparisonSum / SamplingBudget.y;
                }
            }
        }
    }
    return result;
}
float CascadeVisibility(uint cascade, float3 world, float bias)
{
    float result = 1;
    if (cascade < uint(CascadeSettings.z))
    {
        float4 clip = mul(CascadeProjection[cascade], float4(world, 1));
        if (cascade == 0)
        {
            result = SoftVisibility(CascadeDepth0, 1, clip, bias);
        }
        else if (cascade == 1)
        {
            result = SoftVisibility(CascadeDepth1, 2, clip, bias);
        }
        else if (cascade == 2)
        {
            result = SoftVisibility(CascadeDepth2, 3, clip, bias);
        }
        else
        {
            result = SoftVisibility(CascadeDepth3, 4, clip, bias);
        }
    }
    return result;
}
float PrimaryVisibility(float3 world, float bias, bool cascaded)
{
    float visibility = 1;
    if (!cascaded)
    {
        visibility = SoftVisibility(SingleDepth, 0, mul(ShadowProjection, float4(world, 1)), bias);
    }
    else
    {
        float eyeDepth = dot(EyeDepthPlane, float4(world, 1));
        if (eyeDepth >= CascadeSettings.x && eyeDepth <= CascadeSettings.y)
        {
            uint index = 0;
            [loop] while (index + 1 < uint(CascadeSettings.z) && eyeDepth > CascadeEnds[index])++ index;
            visibility = CascadeVisibility(index, world, bias);
            float overlap = CascadeEnds[index] - CascadeOverlaps[index];
            if (overlap > 0 && eyeDepth >= CascadeOverlaps[index])
            {
                float following = CascadeVisibility(index + 1, world, bias);
                visibility = lerp(visibility, following, saturate((eyeDepth - CascadeOverlaps[index]) / overlap));
            }
        }
    }
    return visibility;
}

#if EVANS_PCSS_PROGRAM != RECEIVER_VOLUME
float SurfaceVisibility(float3 world, float3 normal, float3 toLight)
{
    float cosine = saturate(dot(Unit(normal, float3(0, 1, 0)), Unit(toLight, float3(0, 1, 0))));
    float tangent = sqrt(max(1 - cosine * cosine, 0)) / max(cosine, BiasCosineFloor);
    float bias = min(BiasConstant + BiasSlope * tangent, BiasMaximum);
    return 1 - ShadowStrength * (1 - PrimaryVisibility(world, bias, CascadeSettings.z > 0));
}
struct Surface
{
    float3 World, Normal, View, Diffuse, Specular;
    float Roughness, Metallic, Shininess, Bands;
    uint Model;
};
// Separate direct diffuse before screen-space diffusion; ordinary lighting is unchanged.
static const uint DirectDiffuseOutput = 1u;
bool DirectDiffuseOnly()
{
#if EVANS_PCSS_PROGRAM >= RECEIVER_DEFERRED && EVANS_PCSS_PROGRAM < RECEIVER_VOLUME
    return DeferredOptions.w == DirectDiffuseOutput;
#else
    return false;
#endif
}
float3 SampleReflectance(Surface material, float3 toLight, float3 radiance)
{
    const float RoughnessFloor = 0.045, DielectricF0 = 0.04;
    const float DenominatorFloor = 1.0e-6, DistributionFloor = 1.0e-12, FresnelPower = 5;
    const float SpecularThreshold = 0.5, MinimumBands = 2;
#if EVANS_PCSS_PROGRAM < RECEIVER_DEFERRED
    const float MaximumBands = 16;
#else
    const float MaximumBands = 12;
#endif
    float3 direction = Unit(toLight, material.Normal), halfway = Unit(direction + material.View, material.Normal);
    float nl = saturate(dot(material.Normal, direction)), nh = saturate(dot(material.Normal, halfway));
    float3 reflected = 0;
    if (material.Model == RECEIVER_PBR)
    {
        float nv = saturate(dot(material.Normal, material.View));
        if (nl > 0 && nv > 0)
        {
            float vh = saturate(dot(material.View, halfway));
            float roughness = clamp(material.Roughness, RoughnessFloor, 1);
            float alpha = roughness * roughness, variance = alpha * alpha;
            float ggxTerm = 1 + (variance - 1) * nh * nh;
            float distribution = variance / max(Pi * ggxTerm * ggxTerm, DistributionFloor);
            float maskingView = 2 * nv / max(nv + sqrt(variance + (1 - variance) * nv * nv), DenominatorFloor);
            float maskingLight = 2 * nl / max(nl + sqrt(variance + (1 - variance) * nl * nl), DenominatorFloor);
            float3 f0 = lerp(DielectricF0.xxx, saturate(material.Diffuse), material.Metallic);
            float3 fresnel = f0 + (1 - f0) * pow(1 - vh, FresnelPower);
            float3 diffuse = material.Diffuse * (1 - fresnel) * (1 - material.Metallic) / Pi;
            float3 specular = (fresnel * MicrofacetEnergyCompensation(f0, nv, roughness)) * distribution * maskingView *
                              maskingLight / max(4 * nl * nv, DenominatorFloor);
            if (UsesSurfaceLobes())
            {
                LobeResponse layers =
                    EvaluateSurfaceLobes(material.Normal, material.View, direction, material.Diffuse, f0,
                                         material.Roughness, material.Metallic, PixelCoatSheen, PixelAnisotropy);
                diffuse = material.Diffuse * layers.Diffuse;
                specular = layers.Specular;
            }
            reflected = radiance * nl * (diffuse + (DirectDiffuseOnly() ? 0.0 : specular));
        }
    }
    else
    {
        float specular = nl > 0 ? pow(nh, max(material.Shininess, 1)) : 0;
        if (material.Model == RECEIVER_TOON)
        {
            float bands = clamp(round(material.Bands), MinimumBands, MaximumBands);
            reflected = radiance * (material.Diffuse * ToonResponse(nl, bands) +
                                    (DirectDiffuseOnly() ? 0.0 : material.Specular * ToonHighlight(specular)));
        }
        else
        {
            reflected = radiance * (material.Diffuse * nl + (DirectDiffuseOnly() ? 0.0 : material.Specular * specular));
        }
#if EVANS_PCSS_PROGRAM < RECEIVER_DEFERRED
        if (material.Model <= RECEIVER_FLAT && dot(toLight, toLight) <= VectorLengthSquaredMinimum)
        {
            reflected = 0;
        }
#endif
    }
    return reflected;
}
#include "LTCAreaLight.hlsli"

float3 SurfaceLight(Surface material, uint index, bool shadowEnabled, int shadowLight, float contactVisibility)
{
    const float DistanceSquaredFloor = 1.0e-6, ParallelThreshold = 0.999;
    const uint RectangleSamplesPerAxis = 2;
    const float SampleWeight = 1.0 / (RectangleSamplesPerAxis * RectangleSamplesPerAxis);
    Emitter light = SceneLights[index];
    uint kind = uint(light.PositionKind.w + 0.5);
    float3 centerDirection =
        kind == DirectionalKind ? light.DirectionPower.xyz : light.PositionKind.xyz - material.World;
    float visibility = 1;
    if (shadowEnabled && light.ColorShadow.w > 1.5)
    {
        visibility = AtlasSurfaceVisibility(SingleDepth, light.ColorShadow.w, material.World, material.Normal,
                                            centerDirection, true);
    }
    if (int(index) == shadowLight && light.ColorShadow.w > 0.5)
    {
        if (shadowEnabled && light.ColorShadow.w < 1.5)
        {
            visibility = SurfaceVisibility(material.World, material.Normal, centerDirection);
        }
        visibility = CombineContactVisibility(visibility, contactVisibility, ShadowStrength);
    }
    float3 power = max(light.ColorShadow.rgb, 0) * max(light.DirectionPower.w, 0) * visibility;
    float3 result = 0;
    if (kind == DirectionalKind)
    {
        result = SampleReflectance(material, centerDirection, power);
    }
    else if ((kind == PointKind || int(kind) == 3))
    {
        result = SampleReflectance(
            material, centerDirection,
            power *
                (LightRangeWindow(centerDirection, light.Rectangle.z) *
                 SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, centerDirection, light.Rectangle.xy)) /
                max(dot(centerDirection, centerDirection), DistanceSquaredFloor));
    }
    else
    {
        float3 normal = Unit(light.DirectionPower.xyz, float3(0, -1, 0));
        float3 axis = abs(normal.y) < ParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 tangent = Unit(cross(axis, normal), float3(1, 0, 0));
        float3 bitangent = Unit(cross(normal, tangent), float3(0, 0, 1));
        // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
        const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
        const float EmitterStratumCenter = 0.5;
        if (material.Model == 3 && light.Rectangle.w > 0.0 && !UsesSurfaceLobes() && frac(light.Rectangle.w) > 0.25)
        {
            float3 ltcDiffuse, ltcSpecular;
            LTCEvaluate(light.PositionKind.xyz - material.World, normal, tangent * (0.5 * light.Rectangle.x),
                        bitangent * (0.5 * light.Rectangle.y), material.Normal, material.View, material.Roughness,
                        material.Metallic,
                        lerp(saturate(material.Specular), saturate(material.Diffuse), material.Metallic), ltcDiffuse,
                        ltcSpecular);
            result = power * LightRangeWindow(light.PositionKind.xyz - material.World, light.Rectangle.z) *
                     (material.Diffuse * ltcDiffuse + (DirectDiffuseOnly() ? float3(0, 0, 0) : ltcSpecular));
        }
        else
        {
            bool physicalEmitter = light.Rectangle.w > 0.0;
            uint emitterGrid = physicalEmitter ? uint(clamp(light.Rectangle.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                               : RectangleSamplesPerAxis;
            float emitterSampleWeight =
                (physicalEmitter ? abs(light.Rectangle.x * light.Rectangle.y) : 1.0) / float(emitterGrid * emitterGrid);
            [loop] for (uint row = 0; row < emitterGrid; ++row)[loop] for (uint column = 0; column < emitterGrid;
                                                                           ++column)
            {
                float2 samplePoint =
                    ((float2(column, row) + PixelCenterOffset) / emitterGrid - PixelCenterOffset) * light.Rectangle.xy;
                float3 delta =
                    light.PositionKind.xyz + samplePoint.x * tangent + samplePoint.y * bitangent - material.World;
                float squared = max(dot(delta, delta), DistanceSquaredFloor);
                float cosine = max(dot(normal, -delta * rsqrt(squared)), 0);
                result += SampleReflectance(material, delta,
                                            power * (emitterSampleWeight * cosine *
                                                     (LightRangeWindow(delta, light.Rectangle.z) *
                                                      SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz,
                                                                     delta, light.Rectangle.xy)) /
                                                     squared));
            }
        }
    }
    return result;
}
#endif

#if EVANS_PCSS_PROGRAM < RECEIVER_DEFERRED
struct SurfaceFragment
{
    float4 Pixel : SV_POSITION;
    float3 World : TEXCOORD0;
    float3 Normal : TEXCOORD1;
    float4 Color : COLOR0;
    float4 UnusedShadowPosition : TEXCOORD2;
    float2 UV : TEXCOORD3;
#if EVANS_PCSS_PROGRAM == RECEIVER_GOURAUD
    float3 DiffuseFront : TEXCOORD4;
    float3 SpecularFront : TEXCOORD5;
    float3 ShadowDiffuseFront : TEXCOORD6;
    float3 ShadowSpecularFront : TEXCOORD7;
    float3 DiffuseBack : TEXCOORD8;
    float3 SpecularBack : TEXCOORD9;
    float3 ShadowDiffuseBack : TEXCOORD10;
    float3 ShadowSpecularBack : TEXCOORD11;
#endif
};
float3 ShadingNormal(SurfaceFragment fragment, bool front)
{
    const float UvDeterminantFloor = 1.0e-10, ParallelThreshold = 0.999;
    float3 normal = Unit(fragment.Normal, float3(0, 1, 0));
#if EVANS_PCSS_PROGRAM == RECEIVER_FLAT
    normal = Unit(cross(ddx(fragment.World), ddy(fragment.World)), normal);
    if (dot(normal, fragment.Normal) < 0)
    {
        normal = -normal;
    }
#endif
    if (!front)
    {
        normal = -normal;
    }
#if EVANS_PCSS_PROGRAM != RECEIVER_FLAT && EVANS_PCSS_PROGRAM != RECEIVER_GOURAUD
    if (MaterialImages.y != 0)
    {
        float3 dx = ddx(fragment.World), dy = ddy(fragment.World);
        float2 du = ddx(fragment.UV), dv = ddy(fragment.UV);
        float determinant = du.x * dv.y - du.y * dv.x;
        if (abs(determinant) >= UvDeterminantFloor)
        {
            float3 tangent = (dx * dv.y - dy * du.y) / determinant;
            float3 referenceBitangent = (dy * du.x - dx * dv.x) / determinant;
            float3 helper = abs(normal.y) < ParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
            tangent = Unit(tangent - normal * dot(normal, tangent), Unit(cross(helper, normal), float3(1, 0, 0)));
            float handedness = dot(cross(normal, tangent), referenceBitangent) < 0 ? -1 : 1;
            float3 bitangent = Unit(cross(normal, tangent) * handedness, float3(0, 0, 1));
            float3 encoded = EVSample(NormalImage, MaterialSampler, fragment.UV, MaterialImages.y).xyz * 2 - 1;
            if (float(MaterialImages.w) == ToonShadingModel)
            {
                encoded = lerp(float3(0.0, 0.0, 1.0), encoded, ToonNormalStrength);
            }
            normal = Unit(tangent * encoded.x + bitangent * encoded.y + normal * encoded.z, normal);
        }
    }
#endif
    return normal;
}
float3 DecodeColor(float3 color)
{
    const float Threshold = 0.04045, LinearDivisor = 12.92, Offset = 0.055, Scale = 1.055, Gamma = 2.4;
    float3 low = color / LinearDivisor, high = pow((color + Offset) / Scale, Gamma);
    return float3(color.r <= Threshold ? low.r : high.r, color.g <= Threshold ? low.g : high.g,
                  color.b <= Threshold ? low.b : high.b);
}

#if defined(EVANS_CONTACT_RECEIVER)
float4 PSContact(SurfaceFragment fragment, bool front : SV_IsFrontFace, uint contactSample : SV_SampleIndex) : SV_TARGET
#else
float4 PSMain(SurfaceFragment fragment, bool front : SV_IsFrontFace) : SV_TARGET
#endif
{
#if !defined(EVANS_CONTACT_RECEIVER)
    const uint contactSample = 0;
#endif
    float4 diffuseSample =
        MaterialImages.x != 0 ? EVSample(DiffuseImage, MaterialSampler, fragment.UV, MaterialImages.x) : 1;
    if (float(MaterialImages.w) == ToonShadingModel && MaterialImages.x != 0u)
    {
        diffuseSample.rgb = ToonTextureColor(DiffuseImage, MaterialSampler, fragment.UV, ddx(fragment.UV),
                                             ddy(fragment.UV), MaterialImages.x);
    }
    float3 surfaceMap = MaterialImages.z != 0
                            ? EVSample(OpacityImage, MaterialSampler, fragment.UV, MaterialImages.z).rgb
                            : float3(1, 1, 1);
    float2 roughnessMetallic = SurfaceParameters.xy;
    if ((uint(MaterialImages.z) & 2u) != 0u)
    {
        roughnessMetallic *= surfaceMap.gb;
    }
    if (float(MaterialImages.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x, EVSample(NormalImage, MaterialSampler, fragment.UV, MaterialImages.y).xyz * 2.0 - 1.0);
    }
    float opacitySample = surfaceMap.r;
    float opacity = saturate(fragment.Color.a * MaterialParameters.y * diffuseSample.a * opacitySample);
    if (MaterialParameters.z > 0)
    {
        clip(opacity - MaterialParameters.z);
    }
    float3 color = 0;
    // Rasterize the same triangle depth as the fill; keep a pixel-width edge.
    if (DrawOptions.y > 1.0 && DrawOptions.y < 1.5)
    {
        float3 wireBary = fragment.Color.rgb;
        float3 wireDx = ddx(wireBary), wireDy = ddy(wireBary);
        float3 wireDistance = wireBary / max(sqrt(wireDx * wireDx + wireDy * wireDy), 1.0e-8);
        if (min(wireDistance.x, min(wireDistance.y, wireDistance.z)) > 0.75)
        {
            discard;
        }
    }
    if (DrawOptions.y > 0.5)
    {
        color = ApplySurfaceFog(DecodeColor(saturate(DrawColor.rgb)), fragment.Pixel);
    }
    else
    {
        float3 base =
            ToonAlbedo(fragment.Color.rgb * max(DrawColor.rgb, 0) * max(diffuseSample.rgb, 0), float(MaterialImages.w));
        Surface material;
        material.World = fragment.World;
        material.Normal = ShadingNormal(fragment, front);
        PixelCoatSheen = CoatSheen;
        PixelAnisotropy = PackSurfaceAnisotropy(material.Normal, ddx(fragment.World), ddy(fragment.World),
                                                ddx(fragment.UV), ddy(fragment.UV), Anisotropy);
        material.View = Unit(EyeLightCount.xyz - material.World, material.Normal);
        material.Diffuse = base * max(DiffuseReflectance.rgb, 0);
        material.Specular = max(SpecularReflectance.rgb, 0);
        material.Roughness = roughnessMetallic.x;
        material.Metallic = saturate(roughnessMetallic.y);
        material.Shininess = MaterialParameters.x;
        material.Bands = SurfaceParameters.z;
        material.Model = EVANS_PCSS_PROGRAM;
        color =
            ToonAmbient(base * max(DiffuseReflectance.rgb, 0.0),
                        base * max(AmbientReflectance.rgb, 0) * max(AmbientLighting.rgb, 0) * max(AmbientLighting.w, 0),
                        float(MaterialImages.w));
#if EVANS_PCSS_PROGRAM == RECEIVER_PBR
        color *= 1 - material.Metallic;
#endif
        color += max(EmissionRadiance.rgb, 0);
#if EVANS_PCSS_PROGRAM == RECEIVER_GOURAUD
        float visibility = 1;
        int shadowLight = int(DrawOptions.z);
        if (shadowLight >= 0 && shadowLight < int(LightCountLimit))
        {
            Emitter light = SceneLights[shadowLight];
            float3 direction = uint(light.PositionKind.w + 0.5) == DirectionalKind
                                   ? light.DirectionPower.xyz
                                   : light.PositionKind.xyz - material.World;
            if (DrawOptions.x > 0.5)
            {
                visibility = SurfaceVisibility(material.World, material.Normal, direction);
            }
            if (light.ColorShadow.w > 1.5)
            {
                visibility = AtlasSurfaceVisibility(SingleDepth, light.ColorShadow.w, material.World, material.Normal,
                                                    direction, DrawOptions.x > 0.5);
            }
            if (light.ColorShadow.w > 0.5)
            {
                visibility = CombineContactVisibility(visibility, ReadContactVisibility(fragment.Pixel, contactSample),
                                                      ShadowStrength);
            }
        }
        float3 diffuse = front ? fragment.DiffuseFront + visibility * fragment.ShadowDiffuseFront
                               : fragment.DiffuseBack + visibility * fragment.ShadowDiffuseBack;
        float3 specular = front ? fragment.SpecularFront + visibility * fragment.ShadowSpecularFront
                                : fragment.SpecularBack + visibility * fragment.ShadowSpecularBack;
        color += material.Diffuse * diffuse + material.Specular * specular;
#else
        [loop] for (uint index = 0; index < min(uint(EyeLightCount.w + 0.5), LightCountLimit); ++index) color +=
            SurfaceLight(material, index, DrawOptions.x > 0.5, int(DrawOptions.z),
                         ReadContactVisibility(fragment.Pixel, contactSample));
#endif
        color += material.Diffuse *
                 (material.Model == RECEIVER_PBR ? (1 - LumenDielectricReflectance) * (1 - material.Metallic) : 1) *
                 LumenTranslucentIrradiance(material.World, material.Normal);
        color = max(ApplySurfaceFog(color, fragment.Pixel), 0);
        if (SurfaceParameters.w > 0.5)
        {
            color = min(color, HalfFloatMaximum);
        }
        else
        {
            color = saturate(color / max(1, max(color.r, max(color.g, color.b))));
        }
    }
    return float4(color, opacity);
}
struct TransparentStatistics
{
    float4 Accumulation : SV_Target0;
    float Revealage : SV_Target1;
};
#if defined(EVANS_CONTACT_RECEIVER)
float4 PSMain(SurfaceFragment fragment, bool front : SV_IsFrontFace) : SV_TARGET
{
    return PSContact(fragment, front, 0);
}
#endif
TransparentStatistics PSWeighted(SurfaceFragment fragment, bool front : SV_IsFrontFace)
{
    float4 shaded = PSMain(fragment, front);
    float opacity = saturate(shaded.a);
    float depthWeight = pow(max(1 - saturate(fragment.Pixel.z) * TransparencyWeights.z, 0), TransparencyWeights.y);
    float weight = max(pow(opacity, TransparencyWeights.x) * depthWeight, TransparencyWeights.w);
    TransparentStatistics statistics;
    statistics.Accumulation = float4(shaded.rgb * opacity * weight, opacity * weight);
    statistics.Revealage = opacity;
    return statistics;
}
#elif EVANS_PCSS_PROGRAM < RECEIVER_VOLUME
struct DeferredFragment
{
    float4 Pixel : SV_POSITION;
    float2 UV : TEXCOORD0;
};
#if EVANS_PCSS_PROGRAM == RECEIVER_MULTISAMPLE
float4 PSMain(DeferredFragment fragment, uint sampleIndex : SV_SampleIndex) : SV_TARGET
#else
float4 PSMain(DeferredFragment fragment) : SV_TARGET
#endif
{
#if !defined(EVANS_MULTISAMPLE) && EVANS_PCSS_PROGRAM != 6
    if (!EVRateLeader(uint2(fragment.Pixel.xy)))
    {
        discard;
    }
#endif

#if EVANS_PCSS_PROGRAM == RECEIVER_MULTISAMPLE
    int2 pixel = int2(fragment.Pixel.xy);
    float depth = CameraDepth.Load(pixel, sampleIndex);
    float4 diffuse = MaterialDiffuse.Load(pixel, sampleIndex), normal = MaterialNormal.Load(pixel, sampleIndex);
    float4 specular = MaterialSpecular.Load(pixel, sampleIndex), ambient = MaterialAmbient.Load(pixel, sampleIndex);
    float4 emission = MaterialEmission.Load(pixel, sampleIndex);
    PixelCoatSheen = CoatSheenImage.Load(pixel, sampleIndex);
    PixelAnisotropy = AnisotropyImage.Load(pixel, sampleIndex);
    uint width, height, samples;
    CameraDepth.GetDimensions(width, height, samples);
    float2 uv = (pixel + PixelCenterOffset + CameraDepth.GetSamplePosition(sampleIndex)) / float2(width, height);
#else
    const uint sampleIndex = 0;
    int3 pixel = int3(fragment.Pixel.xy, 0);
    float depth = CameraDepth.Load(pixel);
    float4 diffuse = MaterialDiffuse.Load(pixel), normal = MaterialNormal.Load(pixel);
    float4 specular = MaterialSpecular.Load(pixel), ambient = MaterialAmbient.Load(pixel);
    float4 emission = MaterialEmission.Load(pixel);
    PixelCoatSheen = CoatSheenImage.Load(pixel);
    PixelAnisotropy = AnisotropyImage.Load(pixel);
    float2 uv = fragment.UV;
#endif
    float4 result = DirectDiffuseOnly() ? 0.0 : EmptyColor;
    if (normal.w < 0)
    {
        result = DirectDiffuseOnly() ? 0.0 : float4(emission.rgb, diffuse.a);
    }
    else if (depth < 1)
    {
        float4 world = mul(CameraInverse, float4(2 * uv.x - 1, 1 - 2 * uv.y, depth, 1));
        Surface material;
        material.World = world.xyz / world.w;
        material.Normal = Unit(normal.xyz, float3(0, 1, 0));
        material.View = Unit(EyeLightCount.xyz - material.World, material.Normal);
        material.Diffuse = diffuse.rgb;
        material.Specular = specular.rgb;
        material.Roughness = normal.w;
        material.Metallic = saturate(ambient.w);
        material.Shininess = specular.w;
        material.Bands = SurfaceParameters.x;
        material.Model = DeferredOptions.x;
        float3 radiance = DirectDiffuseOnly() ? 0.0 : ambient.rgb + emission.rgb;
        [loop] for (uint index = 0; index < min(uint(EyeLightCount.w + 0.5), LightCountLimit); ++index) radiance +=
            SurfaceLight(material, index, DeferredOptions.y != 0, int(DeferredOptions.z),
                         ReadContactVisibility(fragment.Pixel, sampleIndex));
        float coverage =
            DirectDiffuseOnly() ? (DeferredOptions.x == RECEIVER_PBR ? 1 - material.Metallic : 1) : diffuse.a;
        if (DirectDiffuseOnly())
        {
            radiance *= emission.a;
            coverage *= emission.a;
        }
        result = float4(clamp(radiance, 0, HalfFloatMaximum), coverage);
    }
    return result;
}
#else
// The prefix-scan program remains in VolumetricLighting. This receiver replaces
// only injection, evaluating visibility at every medium integration point.
static const float OpticalDepthMaximum = 80, MediumDistanceFloor = 1.0e-6;
static const float LightDistanceSquaredFloor = 1.0e-4, VolumeParallelThreshold = 0.99;
float3 MediumUnit(float3 value, float3 fallback)
{
    float squared = dot(value, value);
    return squared > LightDistanceSquaredFloor ? value * rsqrt(squared) : fallback;
}
float Phase(float3 towardLight, float3 cameraRay)
{
    float cosine = clamp(dot(towardLight, cameraRay), -1, 1), asymmetry = ScatteringAlbedo.w;
    float denominator = 1 + asymmetry * asymmetry - 2 * asymmetry * cosine;
    return (1 - asymmetry * asymmetry) / (4 * Pi * denominator * sqrt(denominator));
}
float MediumLightIntegral(Emitter light, float3 world, float3 cameraRay)
{
    const uint AxisSamples = 2;
    const float SampleWeight = 1.0 / (AxisSamples * AxisSamples);
    uint kind = uint(light.PositionKind.w);
    float3 normal = MediumUnit(light.DirectionPower.xyz, float3(0, 1, 0));
    float integral = 0;
    if (kind == DirectionalKind)
    {
        integral = Phase(normal, cameraRay);
    }
    else if ((kind == PointKind || int(kind) == 3))
    {
        float3 delta = light.PositionKind.xyz - world;
        integral = Phase(MediumUnit(delta, normal), cameraRay) *
                   (LightRangeWindow(delta, light.Rectangle.z) *
                    SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.Rectangle.xy)) /
                   max(dot(delta, delta), LightDistanceSquaredFloor);
    }
    else
    {
        float3 helper = abs(normal.y) < VolumeParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 tangent = normalize(cross(helper, normal)), bitangent = cross(normal, tangent);
        // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
        const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
        const float EmitterStratumCenter = 0.5;
        bool physicalEmitter = light.Rectangle.w > 0.0;
        uint emitterGrid =
            physicalEmitter ? uint(clamp(light.Rectangle.w, MinimumEmitterGrid, MaximumEmitterGrid)) : AxisSamples;
        float emitterSampleWeight = 1.0 / float(emitterGrid * emitterGrid);
        [loop] for (uint row = 0; row < emitterGrid; ++row)[loop] for (uint column = 0; column < emitterGrid; ++column)
        {
            float2 position =
                ((float2(column, row) + PixelCenterOffset) / emitterGrid - PixelCenterOffset) * light.Rectangle.xy;
            float3 delta = light.PositionKind.xyz + tangent * position.x + bitangent * position.y - world;
            float3 direction = MediumUnit(delta, -normal);
            integral += emitterSampleWeight * saturate(dot(normal, -direction)) * Phase(direction, cameraRay) *
                        (LightRangeWindow(delta, light.Rectangle.z) *
                         SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.Rectangle.xy)) /
                        max(dot(delta, delta), LightDistanceSquaredFloor);
        }
        integral *= light.Rectangle.x * light.Rectangle.y;
    }
    return integral;
}
float3 MediumRadiance(float3 world, float3 cameraRay)
{
    float visibility = 1;
    if (LightOptions.y != 0)
    {
        visibility = PrimaryVisibility(world, ScatteringScale.y, LightOptions.y == 2);
    }
    float3 direct = 0;
    [loop] for (uint index = 0; index < LightOptions.x; ++index)
    {
        Emitter light;
        if (ScatteringScale.z != 0.0)
        {
            light = VolumeSceneLights[index];
        }
        else
        {
            light = SceneLights[index];
        }
        float3 power = min(light.ColorShadow.rgb, HalfFloatMaximum) * min(light.DirectionPower.w, HalfFloatMaximum);
        float visible = LightOptions.y != 0 && index == LightOptions.z ? visibility : 1;
        if (light.ColorShadow.w > 1.5)
        {
            visible = AtlasVisibility(SingleDepth, light.ColorShadow.w, world, 0.0001);
        }
        direct += power * (visible * MediumLightIntegral(light, world, cameraRay));
    }
    return AmbientSource.rgb + ScatteringAlbedo.rgb * ScatteringScale.x * direct;
}
float3 MediumWorld(float2 uv, float depth)
{
    float4 world = mul(CameraInverse, float4(2 * uv.x - 1, 1 - 2 * uv.y, depth, 1));
    return world.xyz / world.w;
}
float4 PSMain(float4 fragment : SV_POSITION) : SV_TARGET
{
    uint2 pixel = uint2(fragment.xy);
    uint columns = uint(GridDimensions.z), slice = pixel.x / columns;
    float2 uv = (float2(pixel.x % columns, pixel.y) + PixelCenterOffset) / GridDimensions.zw;
    float3 origin = MediumWorld(uv, 0), ray = MediumWorld(uv, 1) - origin;
    float rayLength = max(length(ray), MediumDistanceFloor);
    float3 direction = ray / rayLength;
    float stepDistance = min(rayLength, MediumDensity.w) / (IntegrationSteps.y * IntegrationSteps.z);
    float4 transport = float4(0, 0, 0, 1);
    [loop] for (uint index = 0; index < IntegrationSteps.z; ++index)
    {
        float distance = (slice * IntegrationSteps.z + index + PixelCenterOffset) * stepDistance;
        float3 world = origin + direction * distance;
        float extinction =
            MediumDensity.x * exp(-min(MediumDensity.z * max(world.y - MediumDensity.y, 0), OpticalDepthMaximum));
        float transmission = exp(-min(extinction * stepDistance, OpticalDepthMaximum));
        transport.rgb += transport.a * (1 - transmission) * MediumRadiance(world, direction);
        transport.a *= transmission;
    }
    return transport;
}
#endif
