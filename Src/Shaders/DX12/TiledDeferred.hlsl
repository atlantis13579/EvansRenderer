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

// Filterable exponential variance and Hamburger four-moment shadows.
// Lauritzen (2008); Peters and Klein, Moment Shadow Mapping (2015).
// Affine-normalized exponential warps keep the clear value (1,1,1,1).
float2 ShadowExponentialWarp(float depth)
{
    const float Exponent = 5.0;
    return float2((exp(Exponent * depth) - 1.0) / (exp(Exponent) - 1.0),
                  (1.0 - exp(-Exponent * depth)) / (1.0 - exp(-Exponent)));
}
float2 ShadowExponentialSlope(float depth)
{
    const float Exponent = 5.0;
    return float2(Exponent * exp(Exponent * depth) / (exp(Exponent) - 1.0),
                  Exponent * exp(-Exponent * depth) / (1.0 - exp(-Exponent)));
}
float4 EncodeShadowMoments(float depth, float variance, uint method)
{
    if (method == 1u)
    {
        float2 warped = ShadowExponentialWarp(depth), slope = ShadowExponentialSlope(depth);
        float2 second = warped * warped + variance * slope * slope;
        return float4(warped.x, second.x, warped.y, second.y);
    }
    float squared = depth * depth;
    return float4(depth, squared + variance, depth * (squared + 3.0 * variance),
                  squared * squared + 6.0 * squared * variance + 3.0 * variance * variance);
}
float MomentChebyshev(float2 moments, float receiver, float minimumVariance)
{
    float difference = receiver - moments.x;
    if (difference <= 0.0)
    {
        return 1.0;
    }
    float variance = max(moments.y - moments.x * moments.x, minimumVariance);
    return variance / max(variance + difference * difference, 1.0e-20);
}
float MomentShadowVisibility(float4 moments, float receiver, float varianceFloor, float bleeding, float method)
{
    float visibility = MomentChebyshev(moments.xy, receiver, varianceFloor);
    if (method > 0.5 && method < 1.5)
    {
        float2 warp = ShadowExponentialWarp(clamp(receiver, 0.0, 1.0));
        float2 derivative = ShadowExponentialSlope(clamp(receiver, 0.0, 1.0));
        visibility = min(MomentChebyshev(moments.xy, warp.x, varianceFloor * derivative.x * derivative.x),
                         MomentChebyshev(moments.zw, warp.y, varianceFloor * derivative.y * derivative.y));
    }
    else if (method > 1.5)
    {
        // A small uniform-depth mixture regularizes the positive moment matrix.
        float4 b = moments * 0.9999 + float4(0.5, 1.0 / 3.0, 0.25, 0.2) * 0.0001;
        float d22 = b.y - b.x * b.x;
        float l32d22 = b.z - b.x * b.y;
        float d33d22 = (b.w - b.y * b.y) * d22 - l32d22 * l32d22;
        if (d22 > 1.0e-8 && d33d22 > 1.0e-12)
        {
            // Solve the Hankel moment system through its LDL transpose factors.
            float l32 = l32d22 / d22;
            float3 polynomial = float3(1.0, receiver - b.x, receiver * receiver - b.y);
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

#if defined(EVANS_TILED_DEFERRED_SURFACE) && !defined(EVANS_VERTEX_STAGE)
#include "ShadowRayQuery.hlsli"

#endif

#include "LumenTranslucentReceiver.hlsli"

// Tiled deferred shading: G-buffer depth -> per-tile lists -> reconstructed lighting.
// Captures and transparent geometry retain independent complete-light paths.
// Lauritzen, "Deferred Rendering for Current and Future Rendering Pipelines" (SIGGRAPH 2010).
// https://www.intel.com/content/www/us/en/developer/articles/technical/deferred-rendering-for-current-and-future-rendering-pipelines.html
// Native DX12 Tiled Deferred material/depth stages. Full scene-order emitter storage
// is independent of the inline compatibility constants. Transparent tiles span
// the entire camera interval; overflow and captures traverse every emitter.
#if defined(EVANS_TILED_DEFERRED_SURFACE)
#ifndef EVANS_TILED_DEFERRED_FILTER
#define EVANS_TILED_DEFERRED_FILTER 0
#endif
#define FILTER_PCSS 2
#define FILTER_VSM 3
static const uint RECEIVER_PHONG = 0, RECEIVER_FLAT = 1, RECEIVER_PBR = 3, RECEIVER_TOON = 4;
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
cbuffer ContactReceiver : register(b7)
{
    uint ContactEnabled;
};
Texture2DArray<float> ContactImage : register(t15);
float ReadContactVisibility(float4 pixel, uint sampleIndex)
{
    float visibility = 1.0f;
    if (ContactEnabled != 0)
    {
        visibility = ContactImage.Load(int4(int2(pixel.xy), sampleIndex, 0));
    }
    return visibility;
}
float CombineContactVisibility(float primary, float contact, float strength)
{
    return lerp(1.0f - strength, primary, contact);
}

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
cbuffer SurfaceDraw : register(b0)
{
    row_major float4x4 ObjectTransform, ObjectNormalTransform, CameraProjection, ShadowProjection;
    float4 DrawColor, DiffuseReflectance, AmbientReflectance, SpecularReflectance, EmissionRadiance;
    float4 MaterialParameters, AmbientLighting, EyeLightCount, DrawOptions;
    uint4 MaterialImages;
    Emitter InlineLights[LightCountLimit];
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
cbuffer ForwardLightRoot : register(b8)
{
    uint4 SceneLightLayout; // complete count, complete shadow index, list mode, capacity
    uint4 ScreenTileLayout; // tile side, column count, viewport extent
};
StructuredBuffer<Emitter> SceneLights : register(t16);
StructuredBuffer<uint4> LightingTiles : register(t17);
StructuredBuffer<uint> LightingIndices : register(t18);
cbuffer CascadeUpload : register(b2)
{
    row_major float4x4 CascadeProjection[CascadeCountLimit];
    float4 CascadeEnds, CascadeOverlaps, EyeDepthPlane, CascadeSettings, UnusedFixedFilter;
};
#if EVANS_TILED_DEFERRED_FILTER == FILTER_VSM
cbuffer VarianceUpload : register(b6)
{
    float4 LinearDepthEncoding[ProjectionCount]; // raw clip Z/W coefficients, offset, reserved
    float4 MomentSettings; // variance floor, bleeding suppression, raster variance cap, Gaussian sigma
    uint4 MomentOptions;   // valid projection bits, filter radius, reserved, filter axis
};

Texture2D<float4> SingleMoments : register(t0);
Texture2D<float4> CascadeMoments0 : register(t10);
Texture2D<float4> CascadeMoments1 : register(t11);
Texture2D<float4> CascadeMoments2 : register(t12);
Texture2D<float4> CascadeMoments3 : register(t13);
#else
Texture2D<float> SingleDepth : register(t0);
Texture2D<float> CascadeDepth0 : register(t10);
Texture2D<float> CascadeDepth1 : register(t11);
Texture2D<float> CascadeDepth2 : register(t12);
Texture2D<float> CascadeDepth3 : register(t13);
#if EVANS_TILED_DEFERRED_FILTER == FILTER_PCSS
cbuffer SoftShadowUpload : register(b6)
{
    float4 MapProjection[ProjectionCount]; // near, far, width, height; near zero denotes orthographic
    float4 EmitterFootprint;               // finite radius, tan(directional half-angle), search/filter texel caps
    uint4 SamplingBudget;                  // blocker samples, comparison samples, valid projection bits, reserved
};

#endif
#endif
float3 Unit(float3 value, float3 fallback)
{
    float squared = dot(value, value);
    return squared > VectorLengthSquaredMinimum ? value * rsqrt(squared) : fallback;
}
#if EVANS_TILED_DEFERRED_FILTER == FILTER_VSM
float4 ReadMoments(Texture2D<float4> image, int2 pixel, int2 extent)
{
    // The far clear plane also represents samples outside a map.
    if (any(pixel < 0) || any(pixel >= extent))
    {
        return float4(1, 1, 1, 1);
    }
    return image.Load(int3(pixel, 0));
}
float4 FilteredMoments(Texture2D<float4> image, float2 uv)
{
    uint width, height;
    image.GetDimensions(width, height);
    int2 extent = int2(width, height);
    float2 position = uv * extent - PixelCenterOffset;
    int2 lower = int2(floor(position));
    float2 blend = frac(position);
    float4 upperRow = lerp(ReadMoments(image, lower, extent), ReadMoments(image, lower + int2(1, 0), extent), blend.x);
    float4 lowerRow =
        lerp(ReadMoments(image, lower + int2(0, 1), extent), ReadMoments(image, lower + 1, extent), blend.x);
    return lerp(upperRow, lowerRow, blend.y);
}
float MomentVisibility(Texture2D<float4> image, uint projection, float4 clip, float linearBias)
{
    if (clip.w <= ClipWMinimum || (MomentOptions.x & (1u << projection)) == 0)
    {
        return 1;
    }
    float3 device = clip.xyz / clip.w;
    float2 uv = float2(device.x + 1, 1 - device.y) / 2;
    if (any(uv < 0) || any(uv > 1) || device.z < 0 || device.z > 1)
    {
        return 1;
    }
    float receiver = dot(LinearDepthEncoding[projection].xyz, float3(clip.zw, 1));
    float4 moments = FilteredMoments(image, uv);
    return MomentShadowVisibility(moments, receiver - linearBias, MomentSettings.x, MomentSettings.y,
                                  LinearDepthEncoding[projection].w);
}
float CascadeVisibility(uint cascade, float3 world, float bias)
{
    float result = 1;
    if (cascade < uint(CascadeSettings.z))
    {
        float4 clip = mul(CascadeProjection[cascade], float4(world, 1));
        if (cascade == 0)
        {
            result = MomentVisibility(CascadeMoments0, 1, clip, bias);
        }
        else if (cascade == 1)
        {
            result = MomentVisibility(CascadeMoments1, 2, clip, bias);
        }
        else if (cascade == 2)
        {
            result = MomentVisibility(CascadeMoments2, 3, clip, bias);
        }
        else
        {
            result = MomentVisibility(CascadeMoments3, 4, clip, bias);
        }
    }
    return result;
}
float PrimaryVisibility(float3 world, float bias, bool cascaded)
{
    float visibility = 1;
    if (!cascaded)
    {
        visibility = MomentVisibility(SingleMoments, 0, mul(ShadowProjection, float4(world, 1)), bias);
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

#else
#if EVANS_TILED_DEFERRED_FILTER == FILTER_PCSS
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
#else
float FixedVisibility(Texture2D<float> image, float4 clip, float bias)
{
    if (clip.w <= ClipWMinimum)
    {
        return 1;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = float2(projected.x + 1, 1 - projected.y) / 2;
    if (any(uv < 0) || any(uv > 1) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    uint width, height;
    image.GetDimensions(width, height);
    int2 last = int2(width, height) - 1;
    float receiver = projected.z - bias;
    if (UnusedFixedFilter.x == 0)
    {
        return receiver <= image.Load(int3(clamp(int2(uv * float2(width, height)), 0, last), 0));
    }
    float2 texel = uv * float2(width, height) - PixelCenterOffset;
    int2 cell = int2(floor(texel));
    float2 fraction = frac(texel);
    float sum = 0;
    [loop] for (int row = -int(UnusedFixedFilter.x); row <= int(UnusedFixedFilter.x);
                ++row)[loop] for (int column = -int(UnusedFixedFilter.x); column <= int(UnusedFixedFilter.x); ++column)
    {
        int2 p = cell + int2(column, row);
        float topLeft = receiver <= image.Load(int3(clamp(p, 0, last), 0));
        float topRight = receiver <= image.Load(int3(clamp(p + int2(1, 0), 0, last), 0));
        float bottomLeft = receiver <= image.Load(int3(clamp(p + int2(0, 1), 0, last), 0));
        float bottomRight = receiver <= image.Load(int3(clamp(p + 1, 0, last), 0));
        sum += lerp(lerp(topLeft, topRight, fraction.x), lerp(bottomLeft, bottomRight, fraction.x), fraction.y);
    }
    return sum / UnusedFixedFilter.y;
}
float SoftVisibility(Texture2D<float> depth, uint mapIndex, float4 clip, float bias)
{
    return FixedVisibility(depth, clip, bias);
}
#endif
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

#endif
#if EVANS_TILED_DEFERRED_FILTER != 3
// Virtual shadows share the cascade receiver slots. End distances describe the
// logical hierarchy; fade distances describe the physical atlas and directory.
// Point reads plus per-corner indirection keep unrelated physical tiles apart.
#define EVANS_VIRTUAL_PACKED_CASCADES 1
#define EVANS_VIRTUAL_RECEIVER_DATA 1
#include "VirtualShadowReceiver.hlsli"
#undef EVANS_VIRTUAL_RECEIVER_DATA
#undef EVANS_VIRTUAL_PACKED_CASCADES

#endif

// Resolve the receiver plane before entering a varying light-list loop.
float3 VirtualReceiverData(float3 position)
{
#if EVANS_TILED_DEFERRED_FILTER != 3
    if (UnusedFixedFilter.z == 0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float4 projected = mul(CascadeProjection[0], float4(position, 1));
    float2 uv = projected.xy / max(projected.w, EyeDepthPlane.w) * float2(0.5, -0.5);
    float footprint = max(length(ddx(uv)) * EyeDepthPlane.y, length(ddy(uv)) * EyeDepthPlane.z) * CascadeEnds.x;
    return float3(VirtualReceiverGradient(uv, projected.z / max(projected.w, EyeDepthPlane.w)),
                  clamp(floor(log2(max(1, footprint)) + EyeDepthPlane.x), 0, CascadeEnds.z - 1));
#else
    return float3(0.0, 0.0, 0.0);
#endif
}

float SurfaceVisibility(float3 world, float3 normal, float3 toLight, float3 receiverData)
{
    float result = 1.0;
    if (ShadowRayEnabled())
    {
        result = 1.0 - ShadowStrength * (1.0 - ShadowRayVisibility(world, normal, toLight));
    }
    else
    {
        float cosine = saturate(dot(Unit(normal, float3(0, 1, 0)), Unit(toLight, float3(0, 1, 0))));
        float tangent = sqrt(max(1 - cosine * cosine, 0)) / max(cosine, BiasCosineFloor);
        float bias = min(BiasConstant + BiasSlope * tangent, BiasMaximum);
        float visibility = 1;
#if EVANS_TILED_DEFERRED_FILTER != 3
        if (UnusedFixedFilter.z != 0)
        {
            visibility = VirtualVisibility(world, bias, receiverData);
        }
        else
#endif
            visibility = PrimaryVisibility(world, bias, CascadeSettings.z > 0);
        result = 1 - ShadowStrength * (1 - visibility);
    }
    return result;
}
struct Surface
{
    float3 World, Normal, View, Diffuse, Specular;
    float Roughness, Metallic, Shininess, Bands;
    uint Model;
    float3 VirtualReceiver;
};
float3 SampleReflectance(Surface material, float3 toLight, float3 radiance)
{
    const float RoughnessFloor = 0.045, DielectricF0 = 0.04;
    const float DenominatorFloor = 1.0e-6, DistributionFloor = 1.0e-12, FresnelPower = 5;
    const float SpecularThreshold = 0.5, MinimumBands = 2;
    const float MaximumBands = 16;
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
            reflected = radiance * nl * (diffuse + specular);
        }
    }
    else
    {
        float specular = nl > 0 ? pow(nh, max(material.Shininess, 1)) : 0;
        if (material.Model == RECEIVER_TOON)
        {
            float bands = clamp(round(material.Bands), MinimumBands, MaximumBands);
            reflected =
                radiance * (material.Diffuse * ToonResponse(nl, bands) + material.Specular * ToonHighlight(specular));
        }
        else
        {
            reflected = radiance * (material.Diffuse * nl + material.Specular * specular);
        }
        if (material.Model <= RECEIVER_FLAT && dot(toLight, toLight) <= VectorLengthSquaredMinimum)
        {
            reflected = 0;
        }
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
#if EVANS_TILED_DEFERRED_FILTER == 3
        visibility = AtlasSurfaceVisibility(SingleMoments, light.ColorShadow.w, material.World, material.Normal,
                                            centerDirection, true);
#else
        visibility = AtlasSurfaceVisibility(SingleDepth, light.ColorShadow.w, material.World, material.Normal,
                                            centerDirection, true);
#endif
    }
    if (int(index) == shadowLight && light.ColorShadow.w > 0.5)
    {
        if (shadowEnabled && light.ColorShadow.w < 1.5)
        {
            visibility = SurfaceVisibility(material.World, material.Normal, centerDirection, material.VirtualReceiver);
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
                     (material.Diffuse * ltcDiffuse + ltcSpecular);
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
struct SurfaceFragment
{
    precise float4 Pixel : SV_POSITION;
    float3 World : TEXCOORD0;
    float3 Normal : TEXCOORD1;
    float4 Color : COLOR0;
    float4 UnusedShadowPosition : TEXCOORD2;
    float2 UV : TEXCOORD3;
};
float3 ShadingNormal(SurfaceFragment fragment, bool front)
{
    const float UvDeterminantFloor = 1.0e-10, ParallelThreshold = 0.999;
    float3 normal = Unit(fragment.Normal, float3(0, 1, 0));
    if (MaterialImages.w == RECEIVER_FLAT)
    {
        normal = Unit(cross(ddx(fragment.World), ddy(fragment.World)), normal);
        if (dot(normal, fragment.Normal) < 0)
        {
            normal = -normal;
        }
    }
    if (!front)
    {
        normal = -normal;
    }
    if (MaterialImages.w != RECEIVER_FLAT)
    {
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
    }
    return normal;
}
float3 DecodeColor(float3 color)
{
    const float Threshold = 0.04045, LinearDivisor = 12.92, Offset = 0.055, Scale = 1.055, Gamma = 2.4;
    float3 low = color / LinearDivisor, high = pow((color + Offset) / Scale, Gamma);
    return float3(color.r <= Threshold ? low.r : high.r, color.g <= Threshold ? low.g : high.g,
                  color.b <= Threshold ? low.b : high.b);
}

struct MeshInput
{
    float3 Position : POSITION;
    float3 Normal : NORMAL;
    float4 Color : COLOR0;
    float2 UV : TEXCOORD0;
};
SurfaceFragment VSMain(MeshInput input)
{
    SurfaceFragment fragment;
    float4 world = mul(ObjectTransform, float4(input.Position, 1));
    fragment.Pixel = mul(CameraProjection, world);
    fragment.World = world.xyz / max(abs(world.w), ClipWMinimum);
    fragment.Normal = Unit(mul((float3x3)ObjectNormalTransform, input.Normal), float3(0, 1, 0));
    fragment.Color = float4(DecodeColor(saturate(input.Color.rgb)), input.Color.a);
    fragment.UnusedShadowPosition = mul(ShadowProjection, world);
    fragment.UV = float2(input.UV.x, 1 - input.UV.y);
    return fragment;
}
void PSDepth(SurfaceFragment fragment)
{
    float alpha = fragment.Color.a * MaterialParameters.y;
    if (MaterialImages.x != 0)
    {
        alpha *= EVSample(DiffuseImage, MaterialSampler, fragment.UV, MaterialImages.x).a;
    }
    if (MaterialImages.z != 0)
    {
        alpha *= EVSample(OpacityImage, MaterialSampler, fragment.UV, MaterialImages.z).r;
    }
    if (MaterialParameters.z > 0)
    {
        clip(saturate(alpha) - MaterialParameters.z);
    }
}
// mode 0 = complete scene, 1 = opaque tile, 2 = transparent full-depth tile.
uint2 LightSpan(float2 pixelPosition, out bool indirect)
{
    uint2 span = uint2(0, SceneLightLayout.x);
    indirect = false;
    if (SceneLightLayout.z != 0)
    {
        uint2 pixel = min(uint2(pixelPosition), ScreenTileLayout.zw - 1);
        uint2 tile = pixel / ScreenTileLayout.x;
        uint4 record = LightingTiles[tile.x + tile.y * ScreenTileLayout.y];
        uint2 tileSpan = SceneLightLayout.z == 1 ? record.xy : record.zw;
        if (tileSpan.y <= SceneLightLayout.w)
        {
            indirect = true;
            span = tileSpan;
        }
    }
    return span;
}
float4 ShadeFragment(SurfaceFragment fragment, bool front, uint contactSample)
{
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
        Surface material = (Surface)0;
        material.World = fragment.World;
        material.VirtualReceiver = VirtualReceiverData(material.World);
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
        material.Model = MaterialImages.w;
        color =
            ToonAmbient(base * max(DiffuseReflectance.rgb, 0.0),
                        base * max(AmbientReflectance.rgb, 0) * max(AmbientLighting.rgb, 0) * max(AmbientLighting.w, 0),
                        float(MaterialImages.w));
        if (material.Model == RECEIVER_PBR)
        {
            color *= 1 - material.Metallic;
        }
        color += max(EmissionRadiance.rgb, 0);
        bool indirect = false;
        uint2 span = LightSpan(fragment.Pixel.xy, indirect);
        float contact = ReadContactVisibility(fragment.Pixel, contactSample);
        [loop] for (uint offset = 0; offset < span.y; ++offset)
        {
            uint index = indirect ? LightingIndices[span.x + offset] : offset;
            color += SurfaceLight(material, index, DrawOptions.x > 0.5, int(SceneLightLayout.y), contact);
        }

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
float4 PSMain(SurfaceFragment fragment, bool front : SV_IsFrontFace) : SV_TARGET
{
    return ShadeFragment(fragment, front, 0);
}
float4 PSContact(SurfaceFragment fragment, bool front : SV_IsFrontFace, uint sampleIndex : SV_SampleIndex) : SV_TARGET
{
    return ShadeFragment(fragment, front, sampleIndex);
}
struct TransparentStatistics
{
    float4 Accumulation : SV_Target0;
    float Revealage : SV_Target1;
};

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
#if defined(EVANS_TILED_DEFERRED_LIGHTING)
cbuffer LightingCamera : register(b1)
{
    row_major float4x4 InverseCamera;
    float4 ClearRadiance;
};
#ifdef EVANS_MULTISAMPLE
Texture2DMS<float4> MaterialDiffuse : register(t4);
Texture2DMS<float4> MaterialNormal : register(t5);
Texture2DMS<float4> MaterialSpecular : register(t6);
Texture2DMS<float4> MaterialAmbient : register(t7);
Texture2DMS<float4> MaterialEmission : register(t8);
Texture2DMS<float4> CoatSheenImage : register(t21);
Texture2DMS<float4> AnisotropyImage : register(t22);
Texture2DMS<float> MaterialDepth : register(t9);
#else
Texture2D<float4> MaterialDiffuse : register(t4);
Texture2D<float4> MaterialNormal : register(t5);
Texture2D<float4> MaterialSpecular : register(t6);
Texture2D<float4> MaterialAmbient : register(t7);
Texture2D<float4> MaterialEmission : register(t8);
Texture2D<float4> CoatSheenImage : register(t21);
Texture2D<float4> AnisotropyImage : register(t22);
Texture2D<float> MaterialDepth : register(t9);
#endif
// Reconstruct one-sided depth slopes on the same geometric surface.
// Fragment-quad derivatives can cross a G-buffer silhouette or intersection.
// Camera depth is affine within a rasterized triangle; lower second difference
// chooses the side that best preserves that plane without using shading normals.
float DeferredReceiverDepth(int2 pixel, uint sampleIndex, uint2 size)
{
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return 1.0;
    }
#if defined(EVANS_MULTISAMPLE)
    return MaterialDepth.Load(pixel, sampleIndex);
#else
    return MaterialDepth.Load(int3(pixel, 0));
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
float3 DeferredReceiverLightPoint(float2 coordinate, float depth)
{
    float4 world = mul(InverseCamera, float4(coordinate.x * 2.0 - 1.0, 1.0 - coordinate.y * 2.0, depth, 1.0));
    float4 light = mul(CascadeProjection[0], float4(world.xyz / world.w, 1.0));
    float3 projected = light.xyz / max(light.w, EyeDepthPlane.w);
    return float3(projected.xy * float2(0.5, -0.5) + 0.5, projected.z);
}
float3 DeferredVirtualReceiverData(float2 coordinate, float depth, uint sampleIndex)
{
    if (UnusedFixedFilter.z == 0)
    {
        return 0.0;
    }
    uint width, height;
#if defined(EVANS_MULTISAMPLE)
    uint sampleCount;
    MaterialDepth.GetDimensions(width, height, sampleCount);
#else
    MaterialDepth.GetDimensions(width, height);
#endif
    uint2 size = uint2(width, height);
    int2 pixel = int2(coordinate * float2(size));
    float dx = DeferredReceiverSlope(depth, DeferredReceiverDepth(pixel + int2(-1, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(-2, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(1, 0), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(2, 0), sampleIndex, size));
    float dy = DeferredReceiverSlope(depth, DeferredReceiverDepth(pixel + int2(0, -1), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(0, -2), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(0, 1), sampleIndex, size),
                                     DeferredReceiverDepth(pixel + int2(0, 2), sampleIndex, size));
    float3 center = DeferredReceiverLightPoint(coordinate, depth);
    float3 x = DeferredReceiverLightPoint(coordinate + float2(1.0 / width, 0), depth + dx) - center;
    float3 y = DeferredReceiverLightPoint(coordinate + float2(0, 1.0 / height), depth + dy) - center;
    float determinant = x.x * y.y - x.y * y.x;
    float scale = max(dot(x.xy, x.xy) * dot(y.xy, y.xy), 1.0e-30);
    float2 gradient = determinant * determinant > scale * 1.0e-12
                          ? float2(y.y * x.z - x.y * y.z, x.x * y.z - y.x * x.z) / determinant
                          : float2(0, 0);
    float footprint = max(length(x.xy * EyeDepthPlane.y), length(y.xy * EyeDepthPlane.z)) * CascadeEnds.x;
    float mip = clamp(floor(log2(max(1.0, footprint)) + EyeDepthPlane.x), 0.0, CascadeEnds.z - 1.0);
    return float3(gradient, mip);
}

struct LightingRaster
{
    float4 Pixel : SV_POSITION;
    float2 Coordinate : TEXCOORD0;
};
LightingRaster VSLighting(uint vertex : SV_VertexID)
{
    LightingRaster result;
    result.Coordinate = float2((vertex << 1) & 2, vertex & 2);
    result.Pixel = float4(2 * result.Coordinate.x - 1, 1 - 2 * result.Coordinate.y, 0, 1);
    return result;
}
#ifdef EVANS_MULTISAMPLE
float4 PSLighting(LightingRaster raster, uint sampleIndex : SV_SampleIndex) : SV_TARGET
#else
float4 PSLighting(LightingRaster raster) : SV_TARGET
#endif
{
#ifndef EVANS_MULTISAMPLE
    if (!EVRateLeader(uint2(raster.Pixel.xy)))
    {
        discard;
    }
#endif

#ifdef EVANS_MULTISAMPLE
    int2 address = int2(raster.Pixel.xy);
    float4 diffuse = MaterialDiffuse.Load(address, sampleIndex), normal = MaterialNormal.Load(address, sampleIndex);
    float4 specular = MaterialSpecular.Load(address, sampleIndex), ambient = MaterialAmbient.Load(address, sampleIndex);
    float3 emission = MaterialEmission.Load(address, sampleIndex).rgb;
    PixelCoatSheen = CoatSheenImage.Load(address, sampleIndex);
    PixelAnisotropy = AnisotropyImage.Load(address, sampleIndex);
    float depth = MaterialDepth.Load(address, sampleIndex);
    uint width, height, samples;
    MaterialDepth.GetDimensions(width, height, samples);
    float2 uv =
        (float2(address) + PixelCenterOffset + MaterialDepth.GetSamplePosition(sampleIndex)) / float2(width, height);
#else
    const uint sampleIndex = 0;
    int3 address = int3(int2(raster.Pixel.xy), 0);
    float4 diffuse = MaterialDiffuse.Load(address), normal = MaterialNormal.Load(address);
    float4 specular = MaterialSpecular.Load(address), ambient = MaterialAmbient.Load(address);
    float3 emission = MaterialEmission.Load(address).rgb;
    PixelCoatSheen = CoatSheenImage.Load(address);
    PixelAnisotropy = AnisotropyImage.Load(address);
    float depth = MaterialDepth.Load(address);
    float2 uv = raster.Coordinate;
#endif
    const float ClearedDepth = 1.0;
    if (normal.w < 0)
    {
        return float4(emission, diffuse.a);
    }
    if (depth >= ClearedDepth)
    {
        return ClearRadiance;
    }
    float4 projected = mul(InverseCamera, float4(2 * uv.x - 1, 1 - 2 * uv.y, depth, 1));
    Surface material = (Surface)0;
    material.World = projected.xyz / projected.w;
    material.VirtualReceiver = DeferredVirtualReceiverData(uv, depth, sampleIndex);
    material.Normal = Unit(normal.xyz, float3(0, 1, 0));
    material.View = Unit(EyeLightCount.xyz - material.World, material.Normal);
    material.Diffuse = diffuse.rgb;
    material.Specular = specular.rgb;
    material.Roughness = normal.w;
    material.Metallic = saturate(ambient.w);
    material.Shininess = specular.w;
    material.Bands = SurfaceParameters.z;
    material.Model = MaterialImages.w;
    bool indirect;
    uint2 span = LightSpan(raster.Pixel.xy, indirect);
    float3 radiance = ambient.rgb + emission;
    float visibility = ReadContactVisibility(raster.Pixel, sampleIndex);
    [loop] for (uint offset = 0; offset < span.y; ++offset)
    {
        uint light = indirect ? LightingIndices[span.x + offset] : offset;
        radiance += SurfaceLight(material, light, DrawOptions.x > 0.5, int(SceneLightLayout.y), visibility);
    }
    return float4(clamp(radiance, 0, HalfFloatMaximum), diffuse.a);
}
#endif
#else
// Native DX12 Tiled Deferred assignment, authored independently for this API.
// Harada, McKee and Yang, "Forward+: Bringing Deferred Lighting to the Next
// Level" (2012): https://takahiroharada.github.io/forward%2B/
// A tile group reduces original depth samples, tests conservative light support,
// then compacts two membership bitsets using parallel population-count scans.
// Scan background: Harris, Sengupta and Owens, GPU Gems 3, Chapter 39:
// https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda
// Opaque lists use observed depth; transparent lists span the camera interval.
// Overflow headers retain the full count: consumers must evaluate every scene
// light instead of treating the stored prefix as a complete list.
#ifndef EVANS_TILED_DEFERRED_MULTISAMPLE
#define EVANS_TILED_DEFERRED_MULTISAMPLE 0
#endif

static const uint GroupSize = 64u;
static const uint WordBits = 32u;
static const uint LightLimit = 4096u;
static const uint WordLimit = LightLimit / WordBits;
static const uint SideCount = 4u;
static const uint OpaqueDepthStart = SideCount;
static const uint TransparentDepthStart = OpaqueDepthStart + 2u;
static const uint PlaneCount = TransparentDepthStart + 2u;
static const uint ListsInTile = 2u;
static const uint OpaqueMember = 1u, TransparentMember = 2u;
static const float UnitRoundoff = 1.1920928955078125e-7f;
static const float ErrorOperations = 16.0f;
static const float ErrorScale = ErrorOperations * UnitRoundoff;
static const float NormalFloatMinimum = 1.1754943508222875e-38f;
static const float FlushOperations = 64.0f;
static const float FlushAllowance = FlushOperations * NormalFloatMinimum;

// Explicit rows avoid dynamic indexing into DX12 root constants. The host's
// 96-byte ForwardPlusConstants layout is identical to these four rows and uint4s.
cbuffer TileCamera : register(b0)
{
    float4 ClipX, ClipY, ClipZ, ClipW;
    uint4 Image; // width, height, depth sample count, number of light bounds
    uint4 Tiles; // pixels per tile, stored capacity, tile counts X/Y
};
struct SupportSphere
{
    float4 CenterRadius;
    uint4 Flags;
};
StructuredBuffer<SupportSphere> LightSupport : register(t1);
#if EVANS_TILED_DEFERRED_MULTISAMPLE
Texture2DMS<float> CameraDepth : register(t0);
#else
Texture2D<float> CameraDepth : register(t0);
#endif
RWStructuredBuffer<uint4> Headers : register(u0);
RWStructuredBuffer<uint> Indices : register(u1);

groupshared uint NearBits, FarBits;
groupshared float4 RegionPlanes[PlaneCount], RegionErrors[PlaneCount];
groupshared uint OpaqueBits[WordLimit], TransparentBits[WordLimit];
groupshared uint OpaquePrefix[WordLimit], TransparentPrefix[WordLimit];

float GreatestAbsolute(float4 value)
{
    float4 magnitude = abs(value);
    return max(max(magnitude.x, magnitude.y), max(magnitude.z, magnitude.w));
}
void MakePlane(uint slot, float4 axis, float coordinate, float facing)
{
    // Homogeneous half-space: facing * (clip-axis - coordinate * clip-W).
    // Common scaling precedes subtraction and prevents finite rows overflowing.
    float divisor = max(NormalFloatMinimum, max(GreatestAbsolute(axis), GreatestAbsolute(ClipW)));
    precise float4 a = axis / divisor, w = ClipW / divisor;
    precise float4 b = coordinate * w;
    RegionPlanes[slot] = facing * (a - b);
    RegionErrors[slot] = ErrorScale * (abs(a) + abs(b) + abs(w));
}
bool SphereInHalfSpace(uint slot, float4 center, float radius)
{
    float4 plane = RegionPlanes[slot];
    precise float4 product = plane * center;
    precise float distance = (product.x + product.y) + (product.z + product.w);
    precise float reach = radius * length(plane.xyz);
    precise float uncertainty = dot(RegionErrors[slot], abs(center)) + radius * length(RegionErrors[slot].xyz);
    uncertainty += ErrorScale * (dot(abs(product), float4(1, 1, 1, 1)) + reach) + FlushAllowance;
    return distance + reach >= -uncertainty;
}
uint Membership(SupportSphere light)
{
    if (light.Flags.x != 0u)
    {
        return OpaqueMember | TransparentMember;
    }
    float divisor = max(1.0f, GreatestAbsolute(light.CenterRadius));
    float4 center = float4(light.CenterRadius.xyz, 1.0f) / divisor;
    float radius = light.CenterRadius.w / divisor;
    [unroll] for (uint side = 0u; side < SideCount; ++side) if (!SphereInHalfSpace(side, center, radius)) return 0u;
    bool opaque =
        SphereInHalfSpace(OpaqueDepthStart, center, radius) && SphereInHalfSpace(OpaqueDepthStart + 1u, center, radius);
    bool transparent = SphereInHalfSpace(TransparentDepthStart, center, radius) &&
                       SphereInHalfSpace(TransparentDepthStart + 1u, center, radius);
    return (opaque ? OpaqueMember : 0u) | (transparent ? TransparentMember : 0u);
}
void ScatterWord(uint word, bool transparent, uint tileBase)
{
    uint members = transparent ? TransparentBits[word] : OpaqueBits[word];
    uint inclusive = transparent ? TransparentPrefix[word] : OpaquePrefix[word];
    uint ordinal = inclusive - countbits(members);
    uint start = tileBase + (transparent ? Tiles.y : 0u);
    while (members != 0u)
    {
        uint light = word * WordBits + firstbitlow(members);
        if (ordinal < Tiles.y)
        {
            Indices[start + ordinal] = light;
        }
        ++ordinal;
        members &= members - 1u;
    }
}

[numthreads(GroupSize, 1, 1)] void CSAssign(uint3 tile : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (lane == 0u)
    {
        NearBits = asuint(1.0f);
        FarBits = asuint(0.0f);
    }
    for (uint clearWord = lane; clearWord < WordLimit; clearWord += GroupSize)
    {
        OpaqueBits[clearWord] = TransparentBits[clearWord] = OpaquePrefix[clearWord] = TransparentPrefix[clearWord] =
            0u;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint localPixel = lane; localPixel < Tiles.x * Tiles.x; localPixel += GroupSize)
    {
        uint2 pixel = tile.xy * Tiles.x + uint2(localPixel % Tiles.x, localPixel / Tiles.x);
        if (pixel.x >= Image.x || pixel.y >= Image.y)
        {
            continue;
        }
        for (uint sample = 0u; sample < Image.z; ++sample)
        {
#if EVANS_TILED_DEFERRED_MULTISAMPLE
            float value = CameraDepth.Load(int2(pixel), sample);
#else
            float value = CameraDepth.Load(int3(pixel, 0));
#endif
            bool finiteDepth = isfinite(value) && value >= 0.0f && value <= 1.0f;
            // Unsigned bit ordering agrees with nonnegative IEEE depth only
            // after signed zero is canonicalized. Invalid samples widen bounds.
            float canonical = value > 0.0f ? value : 0.0f;
            InterlockedMin(NearBits, asuint(finiteDepth ? canonical : 0.0f));
            InterlockedMax(FarBits, asuint(finiteDepth ? canonical : 1.0f));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float2 first = float2(tile.xy * Tiles.x) * 2.0f / float2(Image.xy) - 1.0f;
    float2 last = float2(min((tile.xy + 1u) * Tiles.x, Image.xy)) * 2.0f / float2(Image.xy) - 1.0f;
    if (lane == 0u)
        MakePlane(lane, ClipX, first.x, 1.0f);
    if (lane == 1u)
        MakePlane(lane, ClipX, last.x, -1.0f);
    if (lane == 2u)
        MakePlane(lane, ClipY, -first.y, -1.0f);
    if (lane == 3u)
        MakePlane(lane, ClipY, -last.y, 1.0f);
    if (lane == OpaqueDepthStart)
        MakePlane(lane, ClipZ, asfloat(NearBits), 1.0f);
    if (lane == OpaqueDepthStart + 1u)
        MakePlane(lane, ClipZ, asfloat(FarBits), -1.0f);
    if (lane == TransparentDepthStart)
        MakePlane(lane, ClipZ, 0.0f, 1.0f);
    if (lane == TransparentDepthStart + 1u)
        MakePlane(lane, ClipZ, 1.0f, -1.0f);
    GroupMemoryBarrierWithGroupSync();
    for (uint light = lane; light < Image.w; light += GroupSize)
    {
        uint mask = Membership(LightSupport[light]);
        uint lightWord = light / WordBits, flag = 1u << (light % WordBits);
        if ((mask & OpaqueMember) != 0u)
            InterlockedOr(OpaqueBits[lightWord], flag);
        if ((mask & TransparentMember) != 0u)
            InterlockedOr(TransparentBits[lightWord], flag);
    }
    GroupMemoryBarrierWithGroupSync();
    uint usedWords = (Image.w + WordBits - 1u) / WordBits;
    for (uint prefixWord = lane; prefixWord < usedWords; prefixWord += GroupSize)
    {
        OpaquePrefix[prefixWord] = countbits(OpaqueBits[prefixWord]);
        TransparentPrefix[prefixWord] = countbits(TransparentBits[prefixWord]);
    }
    GroupMemoryBarrierWithGroupSync();
    // Inclusive Hillis-Steele scan over at most two words per thread. Every
    // predecessor is read before any thread writes that iteration's new sums.
    // No wave instructions or assumed hardware subgroup width are needed.
    for (uint distance = 1u; distance < usedWords; distance *= 2u)
    {
        uint upper = lane + GroupSize;
        // Predicated expressions can evaluate both operands. Keep every load
        // in bounds, including inactive lanes and the first scan elements.
        uint lowerSource = min(max(lane, distance) - distance, usedWords - 1u);
        uint upperSource = min(max(upper, distance) - distance, usedWords - 1u);
        uint2 opaque = uint2(lane >= distance && lane < usedWords ? OpaquePrefix[lowerSource] : 0u,
                             upper >= distance && upper < usedWords ? OpaquePrefix[upperSource] : 0u);
        uint2 transparent = uint2(lane >= distance && lane < usedWords ? TransparentPrefix[lowerSource] : 0u,
                                  upper >= distance && upper < usedWords ? TransparentPrefix[upperSource] : 0u);
        GroupMemoryBarrierWithGroupSync();
        if (lane < usedWords)
        {
            OpaquePrefix[lane] += opaque.x;
            TransparentPrefix[lane] += transparent.x;
        }
        if (upper < usedWords)
        {
            OpaquePrefix[upper] += opaque.y;
            TransparentPrefix[upper] += transparent.y;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint tileIndex = tile.y * Tiles.z + tile.x;
    uint base = tileIndex * ListsInTile * Tiles.y;
    for (uint outputWord = lane; outputWord < usedWords; outputWord += GroupSize)
    {
        ScatterWord(outputWord, false, base);
        ScatterWord(outputWord, true, base);
    }
    if (lane == 0u)
    {
        uint lastWord = max(usedWords, 1u) - 1u;
        uint opaqueCount = usedWords > 0u ? OpaquePrefix[lastWord] : 0u;
        uint transparentCount = usedWords > 0u ? TransparentPrefix[lastWord] : 0u;
        Headers[tileIndex] = uint4(base, opaqueCount, base + Tiles.y, transparentCount);
    }
}

#endif
