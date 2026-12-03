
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

#if defined(EVANS_CLUSTERED_FORWARD_SURFACE) && !defined(EVANS_VERTEX_STAGE)
#include "ShadowRayQuery.hlsli"

#endif

#include "LumenTranslucentReceiver.hlsli"

// DX11 Clustered Forward materials and light assignment, authored for this API.
// Olsson et al., "Clustered Deferred and Forward Shading", HPG 2012.
// Opaque and transparent receivers share the dense 3D grid. Overflow and
// capture cameras use the complete scene in its original light-index order.
#if defined(EVANS_CLUSTERED_FORWARD_SURFACE)
#ifndef EVANS_CLUSTERED_FORWARD_FILTER
#define EVANS_CLUSTERED_FORWARD_FILTER 0
#endif
#define FILTER_PCSS 2
#define FILTER_VSM 3
static const uint ShadingPhong = 0, ShadingFlat = 1, ShadingPBR = 3, ShadingToon = 4;
static const uint InlineLightCapacity = 4, CascadeCapacity = 4, MapCapacity = 5;
static const uint DirectionalLight = 0, PointLight = 1;
static const uint FullSceneList = 0;
static const float Pi = 3.14159265358979323846;
static const float NormalEpsilon = 1.0e-12, ProjectionEpsilon = 1.0e-7;
static const float HalfRadianceLimit = 65504.0, PixelCenter = 0.5;
static const float MaximumMapFraction = 0.25;
static const float SurfaceShadowStrength = 0.55;
static const float MinimumCosine = 0.15, ConstantBias = 0.00035, SlopeBias = 0.00060, MaximumBias = 0.0045;
struct Light
{
    float4 PositionType;
    float4 DirectionIntensity;
    float4 ColorCastShadows;
    float4 AreaSize;
};
cbuffer DrawConstants : register(b0)
{
    row_major float4x4 World, NormalWorld, ViewProjection, LightViewProjection;
    float4 PipelineColor, MaterialDiffuseColor, MaterialAmbientColor, MaterialSpecularColor, MaterialEmissiveColor;
    float4 MaterialParameters, AmbientColorStrength, CameraLightCount, RenderParameters;
    uint4 TextureFlags;
    Light InlineLights[InlineLightCapacity];
    float4 ShadingParameters;
    float4 CoatSheen, Anisotropy;
};
cbuffer ForwardLightConstants : register(b7)
{
    uint4 LightLayout;  // full count, full shadow index (UINT_MAX = none), list mode, capacity
    uint4 SurfaceTiles; // tile size, tiles X, viewport width, viewport height
};
StructuredBuffer<Light> SceneLights : register(t16);
StructuredBuffer<uint4> SurfaceTileHeaders : register(t17);
StructuredBuffer<uint> SurfaceLightIndices : register(t18);
cbuffer CascadedShadowConstants : register(b2)
{
    row_major float4x4 CascadeLightViewProjection[CascadeCapacity];
    float4 CascadeFarDistances, CascadeBlendStarts, CascadeEyeDepthPlane, CascadeParameters, ShadowFiltering;
};
#if EVANS_CLUSTERED_FORWARD_FILTER == FILTER_VSM
Texture2D<float4> ShadowMap : register(t0);
Texture2D<float4> CascadeMaps[CascadeCapacity] : register(t10);
cbuffer ShadowReceiverConstants : register(b5)
{
    float4 DepthEncoding[MapCapacity];
    float4 MomentParameters;
    uint4 MomentControl;
};
#else
Texture2D<float> ShadowMap : register(t0);
Texture2D<float> CascadeMaps[CascadeCapacity] : register(t10);
#if EVANS_CLUSTERED_FORWARD_FILTER == FILTER_PCSS
cbuffer ShadowReceiverConstants : register(b5)
{
    float4 ProjectionMetrics[MapCapacity];
    float4 EmitterAndLimits;
    uint4 SamplesAndMaps;
};
#endif
#endif
Texture2D<float4> DiffuseMap : register(t1);
Texture2D<float4> NormalMap : register(t2);
Texture2D<float4> OpacityMap : register(t3);
SamplerState SurfaceSampler : register(s0);
#include "SurfaceFog.hlsli"
cbuffer WeightedTransparencyConstants : register(b4)
{
    float4 TransparencyWeights;
    uint4 TransparencyOptions;
};
cbuffer ContactReceiverConstants : register(b6)
{
    uint4 ContactControl;
};
Texture2DArray<float> ContactMask : register(t15);
float ReadContact(float4 position, uint sampleIndex)
{
    return ContactControl.x != 0 ? ContactMask.Load(int4(int2(position.xy), sampleIndex, 0)) : 1;
}
float ComposeContact(float primary, float contact)
{
    return lerp(1 - SurfaceShadowStrength, primary, contact);
}
// Smooth finite support for inverse-square point and rectangle samples.
// Karis' attenuation window; Filament, Punctual lights / Attenuation function.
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

float LightRangeWindow(float3 toEmitter, float radius)
{
    if (radius <= 0.0f)
    {
        return 1.0f;
    }
    if (any(abs(toEmitter) >= radius))
    {
        return 0.0f;
    }
    float3 relative = toEmitter / radius;
    float distanceRatioSquared = dot(relative, relative);
    float window = saturate(1.0f - distanceRatioSquared * distanceRatioSquared);
    return window * window;
}

float3 SafeNormal(float3 value, float3 fallback)
{
    float squared = dot(value, value);
    return squared > NormalEpsilon ? value * rsqrt(squared) : fallback;
}
uint2 MapSize(uint map)
{
    uint width = 1, height = 1;
    if (map == 0)
    {
        ShadowMap.GetDimensions(width, height);
    }
    else
    {
        CascadeMaps[0].GetDimensions(width, height);
    }
    return uint2(width, height);
}
#if EVANS_CLUSTERED_FORWARD_FILTER == FILTER_VSM
float4 MomentsAt(uint map, int2 pixel, uint2 size)
{
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return float4(1, 1, 1, 1);
    }
    // Literal resource indices preserve the SM5 texture-array contract.
    if (map == 0)
    {
        return ShadowMap.Load(int3(pixel, 0));
    }
    if (map == 1)
    {
        return CascadeMaps[0].Load(int3(pixel, 0));
    }
    if (map == 2)
    {
        return CascadeMaps[1].Load(int3(pixel, 0));
    }
    if (map == 3)
    {
        return CascadeMaps[2].Load(int3(pixel, 0));
    }
    return CascadeMaps[3].Load(int3(pixel, 0));
}
float4 BilinearMoments(uint map, float2 uv)
{
    uint2 size = MapSize(map);
    float2 texel = uv * size - PixelCenter;
    int2 base = int2(floor(texel));
    float2 weight = frac(texel);
    float4 top = lerp(MomentsAt(map, base, size), MomentsAt(map, base + int2(1, 0), size), weight.x);
    float4 bottom = lerp(MomentsAt(map, base + int2(0, 1), size), MomentsAt(map, base + int2(1, 1), size), weight.x);
    return lerp(top, bottom, weight.y);
}
float MapVisibility(uint map, float4 clip, float bias)
{
    if ((MomentControl.x & (1u << map)) == 0 || clip.w <= ProjectionEpsilon)
    {
        return 1;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0) || any(uv > 1) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    float linearDepth = dot(float3(clip.zw, 1), DepthEncoding[map].xyz);
    float4 moments = BilinearMoments(map, uv);
    return MomentShadowVisibility(moments, linearDepth - bias, MomentParameters.x, MomentParameters.y,
                                  DepthEncoding[map].w);
}
#elif EVANS_CLUSTERED_FORWARD_FILTER == FILTER_PCSS
float DepthAt(uint map, int2 pixel, uint2 size)
{
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return 1;
    }
    // SM5 resource arrays require literal indices. Map zero is the single map.
    if (map == 0)
    {
        return ShadowMap.Load(int3(pixel, 0));
    }
    if (map == 1)
    {
        return CascadeMaps[0].Load(int3(pixel, 0));
    }
    if (map == 2)
    {
        return CascadeMaps[1].Load(int3(pixel, 0));
    }
    if (map == 3)
    {
        return CascadeMaps[2].Load(int3(pixel, 0));
    }
    return CascadeMaps[3].Load(int3(pixel, 0));
}
float LinearDistance(float depth, float4 metric)
{
    return metric.x > 0 ? rcp((1 - depth) / metric.x + depth / metric.y) : depth * metric.y;
}
float2 DiskPoint(uint index, uint count)
{
    const float GoldenAngle = Pi * (3 - sqrt(5.0));
    float angle = index * GoldenAngle;
    return sqrt((index + PixelCenter) / count) * float2(cos(angle), sin(angle));
}
float2 BoundedRadius(float worldRadius, float4 metric, uint2 size, float budget)
{
    float2 radius = worldRadius / metric.zw;
    float extent = max(radius.x * size.x, radius.y * size.y);
    float limit = min(budget, min(size.x, size.y) * MaximumMapFraction);
    return extent > limit ? radius * (limit / extent) : radius;
}
float FilterComparison(uint map, float2 uv, uint2 size, float receiver)
{
    float2 texel = uv * size - PixelCenter;
    int2 base = int2(floor(texel));
    float2 weight = frac(texel);
    float a = DepthAt(map, base, size) >= receiver;
    float b = DepthAt(map, base + int2(1, 0), size) >= receiver;
    float c = DepthAt(map, base + int2(0, 1), size) >= receiver;
    float d = DepthAt(map, base + int2(1, 1), size) >= receiver;
    return lerp(lerp(a, b, weight.x), lerp(c, d, weight.x), weight.y);
}
float MapVisibility(uint map, float4 clip, float bias)
{
    if ((SamplesAndMaps.z & (1u << map)) == 0 || clip.w <= ProjectionEpsilon)
    {
        return 1;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0) || any(uv > 1) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    uint2 size = MapSize(map);
    float4 metric = ProjectionMetrics[map];
    float comparison = projected.z - bias;
    float emitter = metric.x > 0 ? EmitterAndLimits.x : EmitterAndLimits.y;
    if (emitter == 0)
    {
        return DepthAt(map, int2(floor(uv * size)), size) >= comparison;
    }
    float receiver = LinearDistance(projected.z, metric);
    float searchWorld = metric.x > 0 ? emitter * (receiver - metric.x) / receiver : emitter * receiver;
    float2 search = BoundedRadius(searchWorld, metric, size, EmitterAndLimits.z);
    float blockerSum = 0;
    uint blockers = 0;
    [loop] for (uint sampleIndex = 0; sampleIndex < SamplesAndMaps.x; ++sampleIndex)
    {
        float2 sampleUV = uv + DiskPoint(sampleIndex, SamplesAndMaps.x) * search;
        float depth = DepthAt(map, int2(floor(sampleUV * size)), size);
        if (depth < comparison)
        {
            blockerSum += LinearDistance(depth, metric);
            ++blockers;
        }
    }
    if (blockers == 0)
    {
        return 1;
    }
    float meanBlocker = blockerSum / blockers;
    float gap = max(receiver - meanBlocker, 0);
    float penumbra = metric.x > 0 ? emitter * gap / meanBlocker * metric.x / receiver : emitter * gap;
    float2 radius = BoundedRadius(penumbra, metric, size, EmitterAndLimits.w);
    float visibility = 0;
    [loop] for (uint filterIndex = 0; filterIndex < SamplesAndMaps.y; ++filterIndex) visibility +=
        FilterComparison(map, uv + DiskPoint(filterIndex, SamplesAndMaps.y) * radius, size, comparison);
    return visibility / SamplesAndMaps.y;
}
#else
float DepthAt(uint map, int2 pixel, uint2 size)
{
    const int2 clampedPixel = clamp(pixel, 0, int2(size) - 1);
    float depth = 1;
    if (map == 0)
    {
        depth = ShadowMap.Load(int3(clampedPixel, 0));
    }
    else if (map == 1)
    {
        depth = CascadeMaps[0].Load(int3(clampedPixel, 0));
    }
    else if (map == 2)
    {
        depth = CascadeMaps[1].Load(int3(clampedPixel, 0));
    }
    else if (map == 3)
    {
        depth = CascadeMaps[2].Load(int3(clampedPixel, 0));
    }
    else
    {
        depth = CascadeMaps[3].Load(int3(clampedPixel, 0));
    }
    return depth;
}
float MapVisibility(uint map, float4 clip, float bias)
{
    if (clip.w <= ProjectionEpsilon)
    {
        return 1;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0) || any(uv > 1) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    uint2 size = MapSize(map);
    float receiver = projected.z - bias;
    if (ShadowFiltering.x == 0)
    {
        return DepthAt(map, int2(floor(uv * size)), size) >= receiver;
    }
    float2 texel = uv * size - PixelCenter, weight = frac(texel);
    int2 base = int2(floor(texel));
    float visibility = 0;
    [loop] for (int y = -int(ShadowFiltering.x); y <= int(ShadowFiltering.x);
                ++y)[loop] for (int x = -int(ShadowFiltering.x); x <= int(ShadowFiltering.x); ++x)
    {
        int2 p = base + int2(x, y);
        float a = DepthAt(map, p, size) >= receiver;
        float b = DepthAt(map, p + int2(1, 0), size) >= receiver;
        float c = DepthAt(map, p + int2(0, 1), size) >= receiver;
        float d = DepthAt(map, p + 1, size) >= receiver;
        visibility += lerp(lerp(a, b, weight.x), lerp(c, d, weight.x), weight.y);
    }
    return visibility / ShadowFiltering.y;
}
#endif
float PrimaryVisibility(float3 world, float bias, bool cascades)
{
    float result = 1;
    if (!cascades)
    {
        result = MapVisibility(0, mul(LightViewProjection, float4(world, 1)), bias);
    }
    else
    {
        float eyeDistance = dot(CascadeEyeDepthPlane, float4(world, 1));
        uint count = uint(CascadeParameters.z);
        if (eyeDistance >= CascadeParameters.x && eyeDistance <= CascadeParameters.y)
        {
            uint cascade = 0;
            [loop] while (cascade + 1 < count && eyeDistance > CascadeFarDistances[cascade])++ cascade;
            result = MapVisibility(cascade + 1, mul(CascadeLightViewProjection[cascade], float4(world, 1)), bias);
            float interval = CascadeFarDistances[cascade] - CascadeBlendStarts[cascade];
            if (interval > 0 && eyeDistance >= CascadeBlendStarts[cascade])
            {
                float next = 1;
                if (cascade + 1 < count)
                {
                    next = MapVisibility(cascade + 2, mul(CascadeLightViewProjection[cascade + 1], float4(world, 1)),
                                         bias);
                }
                result = lerp(result, next, saturate((eyeDistance - CascadeBlendStarts[cascade]) / interval));
            }
        }
    }
    return result;
}

// Virtual-map receiver ABI reuses the mutually exclusive cascade block:
// Far = logical resolution/page side/mips/directory width; Blend = atlas extent/
// columns/directory denominator. Every PCF corner resolves its own ancestor.
#define EVANS_VIRTUAL_RECEIVER_DATA 1
#include "VirtualShadowReceiver.hlsli"
#undef EVANS_VIRTUAL_RECEIVER_DATA

// Resolve the receiver plane before entering a varying light-list loop.
float3 VirtualReceiverData(float3 world)
{
    if (ShadowFiltering.z == 0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float4 light = mul(CascadeLightViewProjection[0], float4(world, 1));
    float2 uv = light.xy / max(light.w, CascadeEyeDepthPlane.w) * float2(0.5, -0.5);
    float footprint =
        max(length(ddx(uv) * CascadeEyeDepthPlane.y), length(ddy(uv) * CascadeEyeDepthPlane.z)) * CascadeFarDistances.x;
    return float3(VirtualReceiverGradient(uv, light.z / max(light.w, CascadeEyeDepthPlane.w)),
                  clamp(floor(log2(max(1, footprint)) + CascadeEyeDepthPlane.x), 0, CascadeFarDistances.z - 1));
}

float SurfaceVisibility(float3 world, float3 normal, float3 toLight, float3 receiverData)
{
    float result = 1.0;
    if (ShadowRayEnabled())
    {
        result = 1.0 - SurfaceShadowStrength * (1.0 - ShadowRayVisibility(world, normal, toLight));
    }
    else
    {
        float cosine = max(dot(SafeNormal(normal, float3(0, 1, 0)), SafeNormal(toLight, float3(0, 1, 0))), 0);
        float slope = sqrt(max(1 - cosine * cosine, 0)) / max(cosine, MinimumCosine);
        float bias = min(ConstantBias + SlopeBias * slope, MaximumBias);
        float visibility = ShadowFiltering.z != 0 ? VirtualVisibility(world, bias, receiverData)
                                                  : PrimaryVisibility(world, bias, CascadeParameters.z > 0);
        result = 1 - SurfaceShadowStrength * (1 - visibility);
    }
    return result;
}
struct MaterialSurface
{
    float3 Position, Normal, View, Diffuse, Specular;
    float Roughness, Metallic, Shininess, Bands;
    uint Model;
    float3 VirtualReceiver;
};
float3 LightSample(MaterialSurface surface, float3 toLight, float3 radiance)
{
    const float MinimumRoughness = 0.045, DielectricReflectance = 0.04;
    const float BrdfEpsilon = 1.0e-6, DistributionEpsilon = 1.0e-12, FresnelExponent = 5;
    const float MinimumBands = 2;
    const float MaximumBands = 16;
    if (surface.Model <= ShadingFlat && dot(toLight, toLight) <= NormalEpsilon)
    {
        return 0;
    }
    float3 direction = SafeNormal(toLight, surface.Normal);
    float noL = saturate(dot(surface.Normal, direction));
    float3 halfway = SafeNormal(direction + surface.View, surface.Normal);
    float3 result = 0;
    if (surface.Model == ShadingPBR)
    {
        float noV = saturate(dot(surface.Normal, surface.View));
        if (noL > 0 && noV > 0)
        {
            float noH = saturate(dot(surface.Normal, halfway)), voH = saturate(dot(surface.View, halfway));
            float roughness = clamp(surface.Roughness, MinimumRoughness, 1);
            float alpha = roughness * roughness, alphaSquared = alpha * alpha;
            float denominator = noH * noH * (alphaSquared - 1) + 1;
            float distribution = alphaSquared / max(Pi * denominator * denominator, DistributionEpsilon);
            float smithV = 2 * noV / max(noV + sqrt(alphaSquared + (1 - alphaSquared) * noV * noV), BrdfEpsilon);
            float smithL = 2 * noL / max(noL + sqrt(alphaSquared + (1 - alphaSquared) * noL * noL), BrdfEpsilon);
            float3 f0 = lerp(DielectricReflectance.xxx, saturate(surface.Diffuse), surface.Metallic);
            float3 fresnel = f0 + (1 - f0) * pow(1 - voH, FresnelExponent);
            if (UsesSurfaceLobes())
            {
                LobeResponse layers =
                    EvaluateSurfaceLobes(surface.Normal, surface.View, direction, surface.Diffuse, f0,
                                         surface.Roughness, surface.Metallic, PixelCoatSheen, PixelAnisotropy);
                return radiance * noL * (surface.Diffuse * layers.Diffuse + layers.Specular);
            }
            result = radiance * noL *
                     (surface.Diffuse * (1 - fresnel) * (1 - surface.Metallic) / Pi +
                      distribution * smithV * smithL * (fresnel * MicrofacetEnergyCompensation(f0, noV, roughness)) /
                          max(4 * noV * noL, BrdfEpsilon));
        }
    }
    else
    {
        float specular = noL > 0 ? pow(saturate(dot(surface.Normal, halfway)), max(surface.Shininess, 1)) : 0;
        if (surface.Model == ShadingToon)
        {
            float bands = clamp(round(surface.Bands), MinimumBands, MaximumBands);
            result =
                radiance * (surface.Diffuse * ToonResponse(noL, bands) + surface.Specular * ToonHighlight(specular));
        }
        else
        {
            result = radiance * (surface.Diffuse * noL + surface.Specular * specular);
        }
    }
    return result;
}
#include "LTCAreaLight.hlsli"

float3 SceneLight(MaterialSurface surface, uint index, bool shadows, int shadowIndex, float contactVisibility)
{
    const float DistanceEpsilon = 1.0e-6, ParallelThreshold = 0.999;
    const int AreaSamplesPerAxis = 2;
    const float AreaSampleOffset = 0.25, AreaSampleWeight = 0.25;
    Light light = SceneLights[index];
    uint type = uint(light.PositionType.w + 0.5);
    float3 shadowDirection =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - surface.Position;
    float visibility =
        shadows && int(index) == shadowIndex && light.ColorCastShadows.w > 0.5
            ? SurfaceVisibility(surface.Position, surface.Normal, shadowDirection, surface.VirtualReceiver)
            : 1;
    if (light.ColorCastShadows.w > 1.5)
    {
        visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, surface.Position, surface.Normal,
                                            shadowDirection, shadows);
    }
    if (int(index) == shadowIndex && light.ColorCastShadows.w > 0.5)
    {
        visibility = ComposeContact(visibility, contactVisibility);
    }
    float3 radiance = max(light.ColorCastShadows.rgb, 0) * max(light.DirectionIntensity.w, 0) * visibility;
    float3 contribution = 0;
    if (type == DirectionalLight)
    {
        contribution = LightSample(surface, light.DirectionIntensity.xyz, radiance);
    }
    else if ((type == PointLight || int(type) == 3))
    {
        float3 delta = light.PositionType.xyz - surface.Position;
        contribution = LightSample(
            surface, delta,
            radiance *
                (LightRangeWindow(delta, light.AreaSize.z) *
                 SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                max(dot(delta, delta), DistanceEpsilon));
    }
    else
    {
        float3 emission = SafeNormal(light.DirectionIntensity.xyz, float3(0, -1, 0));
        float3 helper = abs(emission.y) < ParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 tangent = SafeNormal(cross(helper, emission), float3(1, 0, 0));
        float3 bitangent = SafeNormal(cross(emission, tangent), float3(0, 0, 1));
        // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
        const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
        const float EmitterStratumCenter = 0.5;
        if (surface.Model == 3 && light.AreaSize.w > 0.0 && !UsesSurfaceLobes() && frac(light.AreaSize.w) > 0.25)
        {
            float3 ltcDiffuse, ltcSpecular;
            LTCEvaluate(light.PositionType.xyz - surface.Position, emission, tangent * (0.5 * light.AreaSize.x),
                        bitangent * (0.5 * light.AreaSize.y), surface.Normal, surface.View, surface.Roughness,
                        surface.Metallic, lerp(saturate(surface.Specular), saturate(surface.Diffuse), surface.Metallic),
                        ltcDiffuse, ltcSpecular);
            contribution = radiance * LightRangeWindow(light.PositionType.xyz - surface.Position, light.AreaSize.z) *
                           (surface.Diffuse * ltcDiffuse + ltcSpecular);
        }
        else
        {
            bool physicalEmitter = light.AreaSize.w > 0.0;
            int emitterGrid = physicalEmitter ? int(clamp(light.AreaSize.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                              : AreaSamplesPerAxis;
            float emitterSampleWeight =
                (physicalEmitter ? abs(light.AreaSize.x * light.AreaSize.y) : 1.0) / float(emitterGrid * emitterGrid);
            [loop] for (int y = 0; y < emitterGrid; ++y)[loop] for (int x = 0; x < emitterGrid; ++x)
            {
                float2 offset = float2(((float(x) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter),
                                       ((float(y) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter));
                float3 delta = light.PositionType.xyz + tangent * offset.x * light.AreaSize.x +
                               bitangent * offset.y * light.AreaSize.y - surface.Position;
                float distanceSquared = max(dot(delta, delta), DistanceEpsilon);
                float emitterCosine = max(dot(emission, -delta * rsqrt(distanceSquared)), 0);
                contribution += LightSample(
                    surface, delta,
                    radiance * emitterCosine * emitterSampleWeight *
                        (LightRangeWindow(delta, light.AreaSize.z) *
                         SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                        distanceSquared);
            }
        }
    }
    return contribution;
}
struct MeshVertex
{
    float3 Position : POSITION;
    float3 Normal : NORMAL;
    float4 Color : COLOR0;
    float2 TexCoord : TEXCOORD0;
};
struct SurfaceVertex
{
    precise float4 Position : SV_POSITION;
    float3 WorldPosition : TEXCOORD0;
    float3 Normal : TEXCOORD1;
    float4 Color : COLOR0;
    float4 LightPosition : TEXCOORD2;
    float2 TexCoord : TEXCOORD3;
};
float3 SurfaceNormal(SurfaceVertex input, bool front)
{
    const float TangentEpsilon = 1.0e-10, ParallelThreshold = 0.999;
    float3 normal = SafeNormal(input.Normal, float3(0, 1, 0));
    if (TextureFlags.w == ShadingFlat)
    {
        normal = SafeNormal(cross(ddx(input.WorldPosition), ddy(input.WorldPosition)), normal);
        if (dot(normal, input.Normal) < 0)
        {
            normal = -normal;
        }
    }

    if (!front)
    {
        normal = -normal;
    }
    if (TextureFlags.w == ShadingFlat)
    {
        return normal;
    }

    if (TextureFlags.y == 0)
    {
        return normal;
    }
    float3 dx = ddx(input.WorldPosition), dy = ddy(input.WorldPosition);
    float2 tx = ddx(input.TexCoord), ty = ddy(input.TexCoord);
    float determinant = tx.x * ty.y - tx.y * ty.x;
    if (abs(determinant) < TangentEpsilon)
    {
        return normal;
    }
    float3 tangent = (dx * ty.y - dy * tx.y) / determinant;
    float3 originalBitangent = (-dx * ty.x + dy * tx.x) / determinant;
    float3 helper = abs(normal.y) < ParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
    tangent = SafeNormal(tangent - normal * dot(normal, tangent), SafeNormal(cross(helper, normal), float3(1, 0, 0)));
    float handedness = dot(cross(normal, tangent), originalBitangent) < 0 ? -1 : 1;
    float3 bitangent = SafeNormal(cross(normal, tangent) * handedness, float3(0, 0, 1));
    float3 bump = EVSample(NormalMap, SurfaceSampler, input.TexCoord, TextureFlags.y).xyz * 2 - 1;
    if (float(TextureFlags.w) == ToonShadingModel)
    {
        bump = lerp(float3(0.0, 0.0, 1.0), bump, ToonNormalStrength);
    }
    return SafeNormal(tangent * bump.x + bitangent * bump.y + normal * bump.z, normal);
}
float3 DecodeSRGB(float3 color)
{
    const float LinearScale = 12.92, Offset = 0.055, Scale = 1.055, Gamma = 2.4, Threshold = 0.04045;
    float3 low = color / LinearScale, high = pow((color + Offset) / Scale, Gamma);
    return float3(color.x <= Threshold ? low.x : high.x, color.y <= Threshold ? low.y : high.y,
                  color.z <= Threshold ? low.z : high.z);
}

SurfaceVertex VSMain(MeshVertex input)
{
    SurfaceVertex output;
    float4 world = mul(World, float4(input.Position, 1));
    output.Position = mul(ViewProjection, world);
    output.WorldPosition = world.xyz / max(abs(world.w), ProjectionEpsilon);
    output.Normal = SafeNormal(mul((float3x3)NormalWorld, input.Normal), float3(0, 1, 0));
    output.Color = float4(DecodeSRGB(saturate(input.Color.rgb)), input.Color.a);
    output.LightPosition = mul(LightViewProjection, world);
    output.TexCoord = float2(input.TexCoord.x, 1 - input.TexCoord.y);
    return output;
}
float SurfaceAlpha(SurfaceVertex input, float4 textureColor)
{
    float opacity = TextureFlags.z != 0 ? EVSample(OpacityMap, SurfaceSampler, input.TexCoord, TextureFlags.z).r : 1;
    float alpha = saturate(input.Color.a * MaterialParameters.y * textureColor.a * opacity);
    if (MaterialParameters.z > 0)
    {
        clip(alpha - MaterialParameters.z);
    }
    return alpha;
}
void PSDepth(SurfaceVertex input)
{
    float4 textureColor =
        TextureFlags.x != 0 ? EVSample(DiffuseMap, SurfaceSampler, input.TexCoord, TextureFlags.x) : 1;
    if (float(TextureFlags.w) == ToonShadingModel && TextureFlags.x != 0u)
    {
        textureColor.rgb = ToonTextureColor(DiffuseMap, SurfaceSampler, input.TexCoord, ddx(input.TexCoord),
                                            ddy(input.TexCoord), TextureFlags.x);
    }
    SurfaceAlpha(input, textureColor);
}
// Match the producer's rounded depth planes, including collapsed intervals.
// Upper-bound search sends a shared boundary to the next nonempty slice.
uint2 SurfaceSelection(float4 position, out bool indexed)
{
    static const uint BoundaryHeaderCount = 65;
    indexed = false;
    uint2 selection = uint2(0, LightLayout.x);
    if (LightLayout.z != FullSceneList)
    {
        uint lower = 0, upper = LightLayout.z;
        [loop] while (lower < upper)
        {
            uint middle = (lower + upper + 1) / 2;
            if (position.z >= asfloat(SurfaceTileHeaders[middle].x))
            {
                lower = middle;
            }
            else
            {
                upper = middle - 1;
            }
        }
        uint slice = min(lower, LightLayout.z - 1);
        uint2 pixel = min(uint2(position.xy), SurfaceTiles.zw - 1);
        uint2 tile = pixel / SurfaceTiles.x;
        uint rows = (SurfaceTiles.w + SurfaceTiles.x - 1) / SurfaceTiles.x;
        uint cluster = (slice * rows + tile.y) * SurfaceTiles.y + tile.x;
        uint2 candidate = SurfaceTileHeaders[BoundaryHeaderCount + cluster].xy;
        if (candidate.y <= LightLayout.w)
        {
            selection = candidate;
            indexed = true;
        }
    }
    return selection;
}
float4 ShadeSurface(SurfaceVertex input, bool front, uint contactSample)
{
    float2 roughnessMetallic = ShadingParameters.xy;
    if ((uint(TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= EVSample(OpacityMap, SurfaceSampler, input.TexCoord, TextureFlags.z).gb;
    }
    if (float(TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x, EVSample(NormalMap, SurfaceSampler, input.TexCoord, TextureFlags.y).xyz * 2.0 - 1.0);
    }
    float4 textureColor =
        TextureFlags.x != 0 ? EVSample(DiffuseMap, SurfaceSampler, input.TexCoord, TextureFlags.x) : 1;
    if (float(TextureFlags.w) == ToonShadingModel && TextureFlags.x != 0u)
    {
        textureColor.rgb = ToonTextureColor(DiffuseMap, SurfaceSampler, input.TexCoord, ddx(input.TexCoord),
                                            ddy(input.TexCoord), TextureFlags.x);
    }
    float alpha = SurfaceAlpha(input, textureColor);
    float3 color = 0;
    // Rasterize the same triangle depth as the fill; keep a pixel-width edge.
    if (RenderParameters.y > 1.0 && RenderParameters.y < 1.5)
    {
        float3 wireBary = input.Color.rgb;
        float3 wireDx = ddx(wireBary), wireDy = ddy(wireBary);
        float3 wireDistance = wireBary / max(sqrt(wireDx * wireDx + wireDy * wireDy), 1.0e-8);
        if (min(wireDistance.x, min(wireDistance.y, wireDistance.z)) > 0.75)
        {
            discard;
        }
    }
    if (RenderParameters.y > 0.5)
    {
        color = ApplySurfaceFog(DecodeSRGB(saturate(PipelineColor.rgb)), input.Position);
    }
    else
    {
        float3 base =
            ToonAlbedo(input.Color.rgb * max(PipelineColor.rgb, 0) * max(textureColor.rgb, 0), float(TextureFlags.w));
        MaterialSurface surface = (MaterialSurface)0;
        surface.Position = input.WorldPosition;
        surface.VirtualReceiver = VirtualReceiverData(surface.Position);
        surface.Normal = SurfaceNormal(input, front);
        PixelCoatSheen = CoatSheen;
        PixelAnisotropy = PackSurfaceAnisotropy(surface.Normal, ddx(input.WorldPosition), ddy(input.WorldPosition),
                                                ddx(input.TexCoord), ddy(input.TexCoord), Anisotropy);
        surface.View = SafeNormal(CameraLightCount.xyz - surface.Position, surface.Normal);
        surface.Diffuse = base * max(MaterialDiffuseColor.rgb, 0);
        surface.Specular = max(MaterialSpecularColor.rgb, 0);
        surface.Roughness = roughnessMetallic.x;
        surface.Metallic = saturate(roughnessMetallic.y);
        surface.Shininess = MaterialParameters.x;
        surface.Bands = ShadingParameters.z;
        surface.Model = TextureFlags.w;
        color = ToonAmbient(base * max(MaterialDiffuseColor.rgb, 0.0),
                            base * max(MaterialAmbientColor.rgb, 0) * max(AmbientColorStrength.rgb, 0) *
                                max(AmbientColorStrength.w, 0),
                            float(TextureFlags.w));
        if (surface.Model == ShadingPBR)
        {
            color *= 1 - surface.Metallic;
        }
        color += max(MaterialEmissiveColor.rgb, 0);
        bool indexed = false;
        uint2 selection = SurfaceSelection(input.Position, indexed);
        float contact = ReadContact(input.Position, contactSample);
        [loop] for (uint entry = 0; entry < selection.y; ++entry)
        {
            uint index = indexed ? SurfaceLightIndices[selection.x + entry] : entry;
            color += SceneLight(surface, index, RenderParameters.x > 0.5, int(LightLayout.y), contact);
        }
        color += surface.Diffuse *
                 (surface.Model == ShadingPBR ? (1 - LumenDielectricReflectance) * (1 - surface.Metallic) : 1) *
                 LumenTranslucentIrradiance(surface.Position, surface.Normal);
        color = max(ApplySurfaceFog(color, input.Position), 0);
        color = ShadingParameters.w > 0.5 ? min(color, HalfRadianceLimit)
                                          : saturate(color / max(1, max(color.r, max(color.g, color.b))));
    }
    return float4(color, alpha);
}
float4 PSMain(SurfaceVertex input, bool front : SV_IsFrontFace) : SV_TARGET
{
    return ShadeSurface(input, front, 0);
}
float4 PSContact(SurfaceVertex input, bool front : SV_IsFrontFace, uint sampleIndex : SV_SampleIndex) : SV_TARGET
{
    return ShadeSurface(input, front, sampleIndex);
}
struct WeightedOutput
{
    float4 Accumulation : SV_Target0;
    float Revealage : SV_Target1;
};
WeightedOutput PSWeighted(SurfaceVertex input, bool front : SV_IsFrontFace)
{
    float4 color = ShadeSurface(input, front, 0);
    WeightedOutput output = (WeightedOutput)0;
    float alpha = saturate(color.a);
    if (alpha == 0)
    {
        return output;
    }
    float weight = max(pow(alpha, TransparencyWeights.x) *
                           pow(max(1 - saturate(input.Position.z) * TransparencyWeights.z, 0), TransparencyWeights.y),
                       TransparencyWeights.w);
    output.Accumulation = float4(color.rgb * alpha * weight, alpha * weight);
    output.Revealage = alpha;
    return output;
}
#else
// Independent DX11 clustered assignment. Olsson et al., HPG 2012,
// "Clustered Deferred and Forward Shading". A dense 3D view grid covers
// opaque, transparent and empty space without sampling camera depth.
static const uint GroupWidth = 64, MaximumLights = 4096, BitsPerWord = 32;
static const uint MembershipWords = MaximumLights / BitsPerWord;
static const uint DepthBoundarySlots = 65, PlaneCount = 6;
static const float FloatEpsilon = 1.1920928955078125e-7;
static const float PlaneRoundoff = 16 * FloatEpsilon;
cbuffer ClusterAssignment : register(b0)
{
    float4 CameraRows[4];
    uint4 ExtentAndLights; // width, height, light count, slices
    uint4 GridLayout;      // tile side, columns, rows, capacity
    float4 DepthBoundaries[DepthBoundarySlots];
};
struct LightSupport
{
    float4 CenterRadius;
    uint4 Flags;
};
StructuredBuffer<LightSupport> Supports : register(t0);
RWStructuredBuffer<uint4> ClusterHeaders : register(u0);
RWStructuredBuffer<uint> LightIndices : register(u1);
groupshared float4 ClusterPlanes[PlaneCount], PlaneErrors[PlaneCount];
groupshared uint Membership[MembershipWords];
void BuildPlane(uint plane, uint axis, float boundary, float sign)
{
    float4 term = boundary * CameraRows[3];
    ClusterPlanes[plane] = sign * (CameraRows[axis] - term);
    PlaneErrors[plane] = PlaneRoundoff * (abs(CameraRows[axis]) + abs(term) + abs(CameraRows[3]));
}
bool TouchesCluster(LightSupport light)
{
    if (light.Flags.x != 0)
    {
        return true;
    }
    float4 center = float4(light.CenterRadius.xyz, 1);
    [unroll] for (uint plane = 0; plane < PlaneCount; ++plane)
    {
        float4 equation = ClusterPlanes[plane], error = PlaneErrors[plane];
        float radius = light.CenterRadius.w * length(equation.xyz);
        float uncertainty = dot(error, abs(center)) + light.CenterRadius.w * length(error.xyz);
        uncertainty += PlaneRoundoff * (dot(abs(equation * center), 1) + radius);
        if (dot(equation, center) + radius < -uncertainty)
        {
            return false;
        }
    }
    return true;
}
[numthreads(GroupWidth, 1, 1)] void CSAssign(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    for (uint word = lane; word < MembershipWords; word += GroupWidth)
    {
        Membership[word] = 0;
    }
    float2 lower = float2(group.xy) * GridLayout.x;
    float2 upper = min(lower + GridLayout.x, float2(ExtentAndLights.xy));
    if (lane == 0)
    {
        BuildPlane(0, 0, lower.x * 2 / ExtentAndLights.x - 1, 1);
    }
    if (lane == 1)
    {
        BuildPlane(1, 0, upper.x * 2 / ExtentAndLights.x - 1, -1);
    }
    if (lane == 2)
    {
        BuildPlane(2, 1, 1 - lower.y * 2 / ExtentAndLights.y, -1);
    }
    if (lane == 3)
    {
        BuildPlane(3, 1, 1 - upper.y * 2 / ExtentAndLights.y, 1);
    }
    if (lane == 4)
    {
        BuildPlane(4, 2, DepthBoundaries[group.z].x, 1);
    }
    if (lane == 5)
    {
        BuildPlane(5, 2, DepthBoundaries[group.z + 1].x, -1);
    }
    if (all(group == 0))
    {
        for (uint boundary = lane; boundary < DepthBoundarySlots; boundary += GroupWidth)
        {
            ClusterHeaders[boundary] = uint4(asuint(DepthBoundaries[boundary].x), 0, 0, 0);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint light = lane; light < ExtentAndLights.z; light += GroupWidth)
    {
        if (TouchesCluster(Supports[light]))
        {
            InterlockedOr(Membership[light / BitsPerWord], 1u << (light % BitsPerWord));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        uint cluster = (group.z * GridLayout.z + group.y) * GridLayout.y + group.x;
        uint offset = cluster * GridLayout.w, accepted = 0;
        // Ordered bit visitation preserves scene-light summation order. The
        // header retains the total count, so overflow never silently drops light.
        for (uint word = 0; word < MembershipWords; ++word)
        {
            uint bits = Membership[word];
            while (bits != 0)
            {
                uint bit = firstbitlow(bits);
                if (accepted < GridLayout.w)
                {
                    LightIndices[offset + accepted] = word * BitsPerWord + bit;
                }
                ++accepted;
                bits &= bits - 1;
            }
        }
        ClusterHeaders[DepthBoundarySlots + cluster] = uint4(offset, accepted, 0, 0);
    }
}
#endif // EVANS_CLUSTERED_FORWARD_SURFACE
