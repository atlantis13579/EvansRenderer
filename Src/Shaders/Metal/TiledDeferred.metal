#include <metal_stdlib>
using namespace metal;
bool EVRateLeader(uint2 pixel, texture2d<float> image)
{
    uint2 cell = min(pixel / 4u, max(uint2(image.get_width(), image.get_height()), 1u) - 1u);
    uint rate = uint(clamp(round(image.read(cell).x), 1.0, 4.0));
    return all(pixel % rate == uint2(0));
}

#include "TextureSampling.metal"

#include "ShadowAtlasReceiver.metal"

#include "MaterialTangent.metal"

#include "MaterialRoughness.metal"

#include "LayeredMaterial.metal"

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

// Anime environment material palette and diffuse ramp. Native MSL evaluation
// keeps radiance, visibility and alpha separate. Cai, GDC 2021,
// "Genshin Impact: Crafting an Anime Style Open World" motivates the art target.
constant float ToonShadingModel = 4.0;
constant float ToonAlbedoExponent = 0.8;
constant float ToonPaletteSteps = 16.0;
constant float ToonColorSaturation = 1.12;
constant float ToonNormalStrength = 0.12;
constant float ToonLightScale = 0.45;
constant float ToonBandSoftness = 0.4;
constant float ToonShadowFloor = 0.18;
constant float ToonHighlightThreshold = 0.8;
constant float ToonHighlightStrength = 0.18;
constant float3 ToonLuma = float3(0.2126, 0.7152, 0.0722);
constant float3 ToonCoolShadow = float3(0.56, 0.68, 1.0);
constant float3 ToonWarmLight = float3(1.0, 0.94, 0.82);
constant float3 ToonSkyFill = float3(0.24, 0.29, 0.4);
float3 ToonAlbedo(float3 value, float model)
{
    if (model != ToonShadingModel)
    {
        return value;
    }
    float3 paint = pow(saturate(value), float3(ToonAlbedoExponent));
    paint = floor(paint * ToonPaletteSteps + 0.5) / ToonPaletteSteps;
    return saturate(mix(float3(dot(paint, ToonLuma)), paint, ToonColorSaturation));
}
float3 ToonAmbient(float3 albedo, float3 ambient, float model)
{
    return model == ToonShadingModel ? max(ambient, albedo * ToonSkyFill) : ambient;
}
float3 ToonResponse(float cosine, float bands)
{
    float angularBand = saturate(cosine) * bands;
    float transition = smoothstep(1.0 - ToonBandSoftness, 1.0, fract(angularBand));
    float level = min(floor(angularBand) + transition, bands - 1.0) / (bands - 1.0);
    return mix(ToonCoolShadow, ToonWarmLight, level) * mix(ToonShadowFloor, 1.0, level) * ToonLightScale;
}
float ToonHighlight(float value)
{
    return step(ToonHighlightThreshold, value) * ToonHighlightStrength;
}

// Smooth only the texture color. Explicit gradients and the center alpha
// preserve the original material's mip selection and silhouette coverage.
constant float ToonTextureRadius = 1.25;
constant int ToonTextureKernelRadius = 1;
constant int ToonTextureKernelWidth = ToonTextureKernelRadius * 2 + 1;
constant float ToonTextureSampleWeight = 1.0 / (ToonTextureKernelWidth * ToonTextureKernelWidth);
float3 ToonTextureColor(texture2d<float> image, sampler surfaceSampler, float2 uv, float2 uvDx, float2 uvDy,
                        float virtualFlags)
{
    float3 color = float3(0.0);
    for (int row = -ToonTextureKernelRadius; row <= ToonTextureKernelRadius; ++row)
    {
        for (int column = -ToonTextureKernelRadius; column <= ToonTextureKernelRadius; ++column)
        {
            color += EVSampleGrad(image, surfaceSampler, uv + ToonTextureRadius * (column * uvDx + row * uvDy), uvDx,
                                  uvDy, virtualFlags)
                         .rgb;
        }
    }
    return color * ToonTextureSampleWeight;
}

// Tiled deferred shading: G-buffer depth -> per-tile lists -> reconstructed lighting.
// Captures and transparent geometry retain independent complete-light paths.
// Lauritzen, "Deferred Rendering for Current and Future Rendering Pipelines" (SIGGRAPH 2010).
// https://www.intel.com/content/www/us/en/developer/articles/technical/deferred-rendering-for-current-and-future-rendering-pipelines.html
#include "ShadowRayQuery.metal"

#include "LumenTranslucentReceiver.metal"

// Metal 2.1 adds the attribute; guaranteed cross-pass invariance also needs
// the runtime preserveInvariance option (macOS 11 / iOS 14 or newer).
#if __METAL_VERSION__ >= 210
#define EVANS_POSITION [[position, invariant]]
#else
#define EVANS_POSITION [[position]]
#endif

// Native Metal Tiled Deferred surfaces and alpha-tested depth. Device buffers retain
// full scene order; a constant selection block chooses opaque, transparent or
// complete-scene traversal. Overflow restores the complete loop.
#if defined(EVANS_TILED_DEFERRED_SURFACE)
#ifndef EVANS_TILED_DEFERRED_FILTER
#define EVANS_TILED_DEFERRED_FILTER 0
#endif
// Karis' smooth inverse-square window; Filament, Punctual lights.
// The host canonicalizes range: zero is unbounded, positive is finite support.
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

float LightRangeWindow(float3 offset, float radius)
{
    if (radius <= 0.0f)
    {
        return 1.0f;
    }
    if (any(abs(offset) >= float3(radius)))
    {
        return 0.0f;
    }
    float3 normalizedOffset = offset / radius;
    float squaredFraction = dot(normalizedOffset, normalizedOffset);
    float window = max(1.0f - squaredFraction * squaredFraction, 0.0f);
    return window * window;
}

// Contact variants read the matching opaque sample; inactive draws retain their
// ordinary entry points. MSL keeps material varyings at pixel-centre interpolation.
#ifndef EVANS_CONTACT_SHADOWS
#define EVANS_CONTACT_SHADOWS 0
#endif
#ifndef EVANS_CONTACT_MULTISAMPLE
#define EVANS_CONTACT_MULTISAMPLE 0
#endif

#if EVANS_TILED_DEFERRED_FILTER == 3
constant uint MomentProjectionCount = 5;
struct VSMConstants
{
    float4 DepthEncoding[MomentProjectionCount];
    float4 Parameters; // variance floor, bleeding reduction, derivative cap, sigma
    uint4 Control;     // valid projection mask, radius, reserved, filter axis
};
static_assert(sizeof(VSMConstants) == 112, "VSM upload layout mismatch");

float4 ReadMoment(texture2d<float, access::read> image, int2 pixel)
{
    if (any(pixel < int2(0)) || any(pixel >= int2(image.get_width(), image.get_height())))
    {
        return float4(1.0);
    }
    return image.read(uint2(pixel)).rgba;
}
float4 BilinearMoments(texture2d<float, access::read> image, float2 uv)
{
    const float TexelCenter = 0.5;
    float2 center = uv * float2(image.get_width(), image.get_height()) - TexelCenter;
    int2 corner = int2(floor(center));
    float2 weight = fract(center);
    float4 upper = mix(ReadMoment(image, corner), ReadMoment(image, corner + int2(1, 0)), weight.x);
    float4 lower = mix(ReadMoment(image, corner + int2(0, 1)), ReadMoment(image, corner + int2(1)), weight.x);
    return mix(upper, lower, weight.y);
}
float PcssMap(texture2d<float, access::read> image, uint projectionIndex, float4 clip, float comparisonBias,
              constant VSMConstants& vsm)
{
    const float ProjectionTolerance = 1.0e-7;
    if ((vsm.Control.x & (1u << projectionIndex)) == 0u || clip.w <= ProjectionTolerance)
    {
        return 1.0;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 || any(uv < 0.0) || any(uv > 1.0))
    {
        return 1.0;
    }
    float depth = dot(vsm.DepthEncoding[projectionIndex].xyz, float3(clip.zw, 1.0));
    float4 moments = BilinearMoments(image, uv);
    return MomentShadowVisibility(moments, depth - comparisonBias, vsm.Parameters.x, vsm.Parameters.y,
                                  vsm.DepthEncoding[projectionIndex].w);
}

using ForwardFilterConstants = VSMConstants;
using ForwardShadowImage = texture2d<float, access::read>;
#else
constant uint PCSSProjectionCount = 5;
constant float PCSSPi = 3.14159265358979323846;
constant float PCSSProjectionTolerance = 1.0e-7;
constant float PCSSMapFractionLimit = 0.25;
struct PCSSConstants
{
    float4 ProjectionMetrics[PCSSProjectionCount]; // near, far, width, height
    float4 EmitterAndLimits;                       // finite radius, tan(angular radius), search/filter caps
    uint4 SamplesAndMaps;                          // blocker count, filter count, valid projection mask
};
static_assert(sizeof(PCSSConstants) == 112, "PCSS upload layout mismatch");

#if EVANS_TILED_DEFERRED_FILTER == 2
float2 SearchDiskPoint(uint sampleIndex, uint count)
{
    const float GoldenAngle = PCSSPi * (3.0 - sqrt(5.0));
    float angle = GoldenAngle * float(sampleIndex);
    float radialDistance = sqrt((float(sampleIndex) + 0.5) / float(count));
    return float2(cos(angle), sin(angle)) * radialDistance;
}
float ProjectorDistance(float normalizedDepth, float4 metric)
{
    if (metric.x == 0.0)
    {
        return normalizedDepth * metric.y;
    }
    return metric.x * metric.y / (metric.y - normalizedDepth * (metric.y - metric.x));
}
float2 CapShadowFootprint(float2 uvRadius, uint2 dimensions, float requestedTexels)
{
    float longestAxis = max(uvRadius.x * dimensions.x, uvRadius.y * dimensions.y);
    float texelLimit = min(requestedTexels, float(min(dimensions.x, dimensions.y)) * PCSSMapFractionLimit);
    return longestAxis > texelLimit ? uvRadius * (texelLimit / longestAxis) : uvRadius;
}
float ReadComparison(depth2d<float, access::read> image, int2 pixel, float receiver)
{
    if (any(pixel < int2(0)) || any(pixel >= int2(image.get_width(), image.get_height())))
    {
        return 1.0;
    }
    return receiver <= image.read(uint2(pixel)) ? 1.0 : 0.0;
}
float FilterComparison(depth2d<float, access::read> image, float2 uv, float receiver)
{
    float2 center = uv * float2(image.get_width(), image.get_height()) - 0.5;
    int2 corner = int2(floor(center));
    float2 weight = fract(center);
    float firstRow =
        mix(ReadComparison(image, corner, receiver), ReadComparison(image, corner + int2(1, 0), receiver), weight.x);
    float secondRow = mix(ReadComparison(image, corner + int2(0, 1), receiver),
                          ReadComparison(image, corner + int2(1, 1), receiver), weight.x);
    return mix(firstRow, secondRow, weight.y);
}
float PcssMap(depth2d<float, access::read> image, uint projectionIndex, float4 clip, float comparisonBias,
              constant PCSSConstants& pcss)
{
    if ((pcss.SamplesAndMaps.z & (1u << projectionIndex)) == 0u || clip.w <= PCSSProjectionTolerance)
    {
        return 1.0;
    }
    float3 projected = clip.xyz / clip.w;
    float2 coordinate = projected.xy * float2(0.5, -0.5) + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 || any(coordinate < 0.0) || any(coordinate > 1.0))
    {
        return 1.0;
    }
    uint2 dimensions(image.get_width(), image.get_height());
    float4 metric = pcss.ProjectionMetrics[projectionIndex];
    bool finiteProjector = metric.x > 0.0;
    float emitter = finiteProjector ? pcss.EmitterAndLimits.x : pcss.EmitterAndLimits.y;
    float comparisonDepth = projected.z - comparisonBias;
    if (emitter == 0.0)
    {
        return ReadComparison(image, min(int2(coordinate * float2(dimensions)), int2(dimensions) - 1), comparisonDepth);
    }
    // Only the classifier uses bias. Unbiased linear distances determine the
    // search footprint and contact-hardening geometry, even near the emitter.
    float receiverDistance = ProjectorDistance(projected.z, metric);
    if (receiverDistance <= 0.0)
    {
        return 1.0;
    }
    float searchWidth = finiteProjector ? emitter * max(receiverDistance - metric.x, 0.0) / receiverDistance
                                        : emitter * receiverDistance;
    float2 searchRadius = CapShadowFootprint(searchWidth / metric.zw, dimensions, pcss.EmitterAndLimits.z);
    float distanceSum = 0.0;
    uint blockerCount = 0;
    for (uint sampleIndex = 0; sampleIndex < pcss.SamplesAndMaps.x; ++sampleIndex)
    {
        float2 uv = coordinate + SearchDiskPoint(sampleIndex, pcss.SamplesAndMaps.x) * searchRadius;
        int2 pixel = int2(floor(uv * float2(dimensions)));
        if (any(pixel < int2(0)) || any(pixel >= int2(dimensions)))
        {
            continue;
        }
        float blockerDepth = image.read(uint2(pixel));
        if (blockerDepth < comparisonDepth)
        {
            distanceSum += ProjectorDistance(blockerDepth, metric);
            ++blockerCount;
        }
    }
    if (blockerCount == 0)
    {
        return 1.0;
    }
    float blockerDistance = distanceSum / float(blockerCount);
    float width = emitter * max(receiverDistance - blockerDistance, 0.0);
    if (finiteProjector)
    {
        width *= metric.x / (blockerDistance * receiverDistance);
    }
    // Uniform scaling preserves the ellipse of asymmetric projector dimensions.
    float2 filterRadius = CapShadowFootprint(width / metric.zw, dimensions, pcss.EmitterAndLimits.w);
    float sum = 0.0;
    for (uint sampleIndex = 0; sampleIndex < pcss.SamplesAndMaps.y; ++sampleIndex)
    {
        sum += FilterComparison(image, coordinate + SearchDiskPoint(sampleIndex, pcss.SamplesAndMaps.y) * filterRadius,
                                comparisonDepth);
    }
    return sum / float(pcss.SamplesAndMaps.y);
}

#else
// Fixed filters encode radius/count in EmitterAndLimits.xy in this variant.
float FixedComparison(depth2d<float, access::read> image, int2 pixel, float receiver)
{
    int2 last = int2(image.get_width(), image.get_height()) - 1;
    return receiver <= image.read(uint2(clamp(pixel, int2(0), last))) ? 1.0 : 0.0;
}
float PcssMap(depth2d<float, access::read> image, uint projectionIndex, float4 clip, float bias,
              constant PCSSConstants& filtering)
{
    const float PixelCenter = 0.5;
    if (clip.w <= PCSSProjectionTolerance)
    {
        return 1.0;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 || any(uv < 0.0) || any(uv > 1.0))
    {
        return 1.0;
    }
    float2 extent = float2(image.get_width(), image.get_height());
    float receiver = projected.z - bias;
    int radius = int(filtering.EmitterAndLimits.x);
    if (radius == 0)
    {
        return FixedComparison(image, int2(uv * extent), receiver);
    }
    float2 texel = uv * extent - PixelCenter, fraction = fract(texel);
    int2 cell = int2(floor(texel));
    float visible = 0.0;
    for (int row = -radius; row <= radius; ++row)
    {
        for (int column = -radius; column <= radius; ++column)
        {
            int2 p = cell + int2(column, row);
            float top =
                mix(FixedComparison(image, p, receiver), FixedComparison(image, p + int2(1, 0), receiver), fraction.x);
            float bottom = mix(FixedComparison(image, p + int2(0, 1), receiver),
                               FixedComparison(image, p + 1, receiver), fraction.x);
            visible += mix(top, bottom, fraction.y);
        }
    }
    return visible / filtering.EmitterAndLimits.y;
}
#endif
using ForwardFilterConstants = PCSSConstants;
using ForwardShadowImage = depth2d<float, access::read>;
#endif
constant uint MaximumLights = 4;

constant float ShadowStrength = 0.55;
constant float Pi = 3.141592653589793;
constant float MinimumRoughness = 0.045;
constant float MinimumCosine = 0.0001;
constant float DielectricReflectance = 0.04;
constant float SrgbLinearScale = 12.92;
constant float SrgbPowerOffset = 0.055;
constant float SrgbPowerScale = 1.055;
constant float SrgbExponent = 2.4;
constant float SrgbLinearThreshold = 0.04045;
constant float NormalizeEpsilon = 1.0e-12;
constant float HomogeneousEpsilon = 1.0e-7;
constant float UvDeterminantEpsilon = 1.0e-10;
constant float DistanceEpsilon = 1.0e-6;
constant float ParallelAxisThreshold = 0.999;
constant float OutlineWorldScale = 0.01;
constant float MinimumShadowCosine = 0.15;
constant float MaximumReceiverBias = 0.0045;
constant float ReceiverBias = 0.00035;
constant float ReceiverSlopeBias = 0.00060;
constant float AreaSampleWeight = 0.25;
constant float OutlineMode = 1.5;
constant int DirectionalLight = 0;
constant int PointLight = 1;
constant int RectangularLight = 2;
constant int AreaGridSize = 2;

constant float DistributionEpsilon = 1.0e-12;
constant float BrdfEpsilon = 1.0e-6;
struct LightConstants
{
    float4 PositionType;
    float4 DirectionIntensity;
    float4 ColorCastShadows;
    float4 AreaSizePadding;
};

struct DrawConstants
{
    float4 World[4];
    float4 NormalWorld[4];
    float4 ViewProjection[4];
    float4 LightViewProjection[4];
    float4 PipelineColor;
    float4 MaterialDiffuseColor;
    float4 MaterialAmbientColor;
    float4 MaterialSpecularColor;
    float4 MaterialEmissiveColor;
    float4 MaterialParameters;
    float4 AmbientColorStrength;
    float4 CameraLightCount;
    float4 RenderParameters;
    uint4 TextureFlags;
    LightConstants Lights[MaximumLights];
    float4 ShadingParameters;
    float4 CoatSheen, Anisotropy;
};

struct VertexOutput
{
    float4 Position EVANS_POSITION;
    float3 WorldPosition, Normal;
    float4 Color, LightPosition;
    float2 TexCoord;
};
struct ForwardLightControl
{
    uint4 LightLayout;  // complete count, complete shadow index, mode, tile capacity
    uint4 SurfaceTiles; // tile side, columns, viewport dimensions
};
static_assert(sizeof(ForwardLightControl) == 32, "Tiled Deferred material selection ABI changed");
float4 TransformRows(constant float4* rows, float4 value)
{
    return float4(dot(rows[0], value), dot(rows[1], value), dot(rows[2], value), dot(rows[3], value));
}

float3 SRGBToLinear(float3 color)
{
    float3 low = color / SrgbLinearScale;
    float3 high = pow((color + SrgbPowerOffset) / SrgbPowerScale, SrgbExponent);
    return float3(color.r <= SrgbLinearThreshold ? low.r : high.r, color.g <= SrgbLinearThreshold ? low.g : high.g,
                  color.b <= SrgbLinearThreshold ? low.b : high.b);
}

float3 PrepareDisplayLinear(float3 color)
{
    color = max(color, 0.0);
    color /= max(1.0, max(color.r, max(color.g, color.b)));
    return saturate(color);
}

float3 NormalizeSafe(float3 value, float3 fallbackValue)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > NormalizeEpsilon ? value * rsqrt(lengthSquared) : fallbackValue;
}

struct MeshVertex
{
    packed_float3 Position, Normal;
    packed_float4 Color;
    packed_float2 UV;
};
static_assert(sizeof(MeshVertex) == 48, "Tiled Deferred mesh vertex ABI changed");
vertex VertexOutput EvansVertexMain(device const MeshVertex* vertices [[buffer(0)]],
                                    constant DrawConstants& constants [[buffer(1)]], uint index [[vertex_id]])
{
    const device MeshVertex& meshVertex = vertices[index];
    float4 world = TransformRows(constants.World, float4(float3(meshVertex.Position), 1.0));
    VertexOutput result;
    result.Position = TransformRows(constants.ViewProjection, world);
    result.WorldPosition = world.xyz / max(abs(world.w), HomogeneousEpsilon);
    result.Normal = NormalizeSafe(TransformRows(constants.NormalWorld, float4(float3(meshVertex.Normal), 0.0)).xyz,
                                  float3(0.0, 1.0, 0.0));
    result.Color = float4(SRGBToLinear(saturate(float3(meshVertex.Color.xyz))), meshVertex.Color.w);
    result.LightPosition = TransformRows(constants.LightViewProjection, world);
    result.TexCoord = float2(meshVertex.UV.x, 1.0 - meshVertex.UV.y);
    return result;
}
#include "MaterialCoverage.metal"

// Each light matrix is four CPU row vectors; the full block matches the
// renderer's 336-byte shadow receiver contract. Depth textures use top-left coordinates.
constant uint CsmCascadeLimit = 4;
struct CascadeConstants
{
    float4 LightRows[CsmCascadeLimit][4];
    float4 FarDepths;
    float4 BlendDepths;
    float4 EyeDepthPlane;
    float4 Parameters;
    float4 Filtering; // Preserves the shared cascade ABI; PCSS owns its sampling controls.
};
float SurfaceComparisonBias(float3 normal, float3 towardLight)
{
    float squaredLength = dot(towardLight, towardLight);
    float3 direction = squaredLength > NormalizeEpsilon ? towardLight * rsqrt(squaredLength) : normal;
    float cosine = saturate(dot(normal, direction));
    float slope = sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, MinimumShadowCosine);
    return min(ReceiverBias + ReceiverSlopeBias * slope, MaximumReceiverBias);
}
float CsmSample(uint index, float3 position, float bias, constant CascadeConstants& cascades, ForwardShadowImage first,
                ForwardShadowImage second, ForwardShadowImage third, ForwardShadowImage fourth,
                constant ForwardFilterConstants& pcss)
{
    float4 clip = TransformRows(cascades.LightRows[index], float4(position, 1.0));
    if (index == 0)
    {
        return PcssMap(first, 1, clip, bias, pcss);
    }
    if (index == 1)
    {
        return PcssMap(second, 2, clip, bias, pcss);
    }
    if (index == 2)
    {
        return PcssMap(third, 3, clip, bias, pcss);
    }
    return PcssMap(fourth, 4, clip, bias, pcss);
}
#if EVANS_TILED_DEFERRED_FILTER != 3
// The cascade argument block also describes the exclusive virtual hierarchy.
// FarDepths = logical extent; BlendDepths = atlas extent and directory scale.
// Both images are point-read D32 resources, including the normalized directory.
#include "VirtualShadowReceiver.metal"

#endif

float CsmVisibility(float3 position, float3 normal, float3 directionToLight, constant CascadeConstants& cascades,
                    ForwardShadowImage first, ForwardShadowImage second, ForwardShadowImage third,
                    ForwardShadowImage fourth, constant ForwardFilterConstants& pcss)
{
#if EVANS_TILED_DEFERRED_FILTER != 3
    if (cascades.Filtering.z != 0)
    {
        return 1.0 -
               ShadowStrength * (1.0 - VirtualVisibility(position, SurfaceComparisonBias(normal, directionToLight),
                                                         cascades, first, second));
    }
#endif
    float eyeDepth = dot(cascades.EyeDepthPlane, float4(position, 1.0));
    uint count = uint(cascades.Parameters.z);
    if (count == 0 || eyeDepth < cascades.Parameters.x || eyeDepth > cascades.Parameters.y)
    {
        return 1.0;
    }
    uint interval = 0;
    while (interval + 1 < count && eyeDepth > cascades.FarDepths[interval])
    {
        ++interval;
    }
    float bias = SurfaceComparisonBias(normal, directionToLight);
    float visibility = CsmSample(interval, position, bias, cascades, first, second, third, fourth, pcss);
    float overlap = cascades.FarDepths[interval] - cascades.BlendDepths[interval];
    if (overlap > DistanceEpsilon && eyeDepth > cascades.BlendDepths[interval])
    {
        float neighbor = interval + 1 < count
                             ? CsmSample(interval + 1, position, bias, cascades, first, second, third, fourth, pcss)
                             : 1.0;
        visibility = mix(visibility, neighbor, saturate((eyeDepth - cascades.BlendDepths[interval]) / overlap));
    }
    return 1.0 - ShadowStrength * (1.0 - visibility);
}
float SampleShadow(VertexOutput input, constant DrawConstants& constants, ForwardShadowImage shadowMap, float3 normal,
                   float3 directionToLight, constant ForwardFilterConstants& pcss,
                   texture2d<uint, access::read> shadowRayImage)
{
    if (constants.RenderParameters.x >= 0.5 && ShadowRayEnabled(shadowRayImage))
    {
        return 1.0 - ShadowStrength *
                         (1.0 - ShadowRayVisibility(input.WorldPosition, normal, directionToLight, shadowRayImage));
    }
    if (constants.RenderParameters.x < 0.5)
    {
        return 1.0;
    }
    float visible = PcssMap(shadowMap, 0, input.LightPosition, SurfaceComparisonBias(normal, directionToLight), pcss);
    return 1.0 - ShadowStrength * (1.0 - visible);
}
float3 ResolveSurfaceNormal(VertexOutput input, constant DrawConstants& constants, texture2d<float> normalMap,
                            sampler surfaceSampler, bool frontFacing)
{
    float3 normal = NormalizeSafe(input.Normal, float3(0.0, 1.0, 0.0));
    const uint FlatModel = 1;
    if (constants.TextureFlags.w == FlatModel)
    {
        float3 plane = NormalizeSafe(cross(dfdx(input.WorldPosition), dfdy(input.WorldPosition)), normal);
        if (dot(plane, normal) < 0.0)
        {
            plane = -plane;
        }
        return frontFacing ? plane : -plane;
    }
    if (!frontFacing)
    {
        normal = -normal;
    }
    if (constants.TextureFlags.y == 0)
    {
        return normal;
    }
    float3 positionDx = dfdx(input.WorldPosition);
    float3 positionDy = dfdy(input.WorldPosition);
    float2 texCoordDx = dfdx(input.TexCoord);
    float2 texCoordDy = dfdy(input.TexCoord);
    float determinant = texCoordDx.x * texCoordDy.y - texCoordDx.y * texCoordDy.x;
    if (abs(determinant) < UvDeterminantEpsilon)
    {
        return normal;
    }
    float inverseDeterminant = 1.0 / determinant;
    float3 tangent = (positionDx * texCoordDy.y - positionDy * texCoordDx.y) * inverseDeterminant;
    float3 sourceBitangent = (-positionDx * texCoordDy.x + positionDy * texCoordDx.x) * inverseDeterminant;
    tangent -= normal * dot(normal, tangent);
    float3 helper = abs(normal.y) < ParallelAxisThreshold ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    tangent = NormalizeSafe(tangent, NormalizeSafe(cross(helper, normal), float3(1.0, 0.0, 0.0)));
    float handedness = dot(cross(normal, tangent), sourceBitangent) < 0.0 ? -1.0 : 1.0;
    float3 bitangent = NormalizeSafe(cross(normal, tangent) * handedness, float3(0.0, 0.0, 1.0));
    float3 tangentNormal =
        EVSample(normalMap, surfaceSampler, input.TexCoord, constants.TextureFlags.y).xyz * 2.0 - 1.0;
    if (constants.TextureFlags.w == ToonShadingModel)
    {
        tangentNormal = mix(float3(0.0, 0.0, 1.0), tangentNormal, ToonNormalStrength);
    }
    return NormalizeSafe(tangent * tangentNormal.x + bitangent * tangentNormal.y + normal * tangentNormal.z, normal);
}

struct MaterialResponse
{
    float4 Parameters; // roughness, metallic, toon bands, shininess
    uint Model;
};
void AccumulatePhysicalSample(constant LTCTable& ltc, LobeMaterial lobes, float3 lightDirection, float3 radiance,
                              float visibility, float3 normal, float3 viewDirection, float3 albedo,
                              MaterialResponse material, thread float3& diffuseLight, thread float3& specularLight)
{
    if (UsesSurfaceLobes(lobes))
    {
        float3 direction = LobeUnit(lightDirection, normal);
        LobeResponse layers =
            EvaluateSurfaceLobes(ltc, normal, viewDirection, direction, albedo,
                                 mix(float3(0.04), saturate(albedo), saturate(material.Parameters.y)),
                                 material.Parameters.x, material.Parameters.y, lobes.CoatSheen, lobes.Anisotropy);
        float3 incident = radiance * visibility * max(dot(normal, direction), 0.0);
        diffuseLight += incident * layers.Diffuse;
        specularLight += incident * layers.Specular;
        return;
    }
    float lengthSquared = dot(lightDirection, lightDirection);
    if (lengthSquared <= NormalizeEpsilon)
    {
        return;
    }
    float3 direction = lightDirection * rsqrt(lengthSquared);
    float normalToLight = saturate(dot(normal, direction));
    if (normalToLight <= 0.0)
    {
        return;
    }
    float3 visibleRadiance = radiance * visibility;
    float3 halfway = NormalizeSafe(direction + viewDirection, normal);
    float nDotV = saturate(dot(normal, viewDirection));
    if (nDotV <= 0.0)
    {
        return;
    }
    float nDotH = saturate(dot(normal, halfway));
    float vDotH = saturate(dot(viewDirection, halfway));
    float roughness = clamp(material.Parameters.x, MinimumRoughness, 1.0);
    float metallic = saturate(material.Parameters.y);
    float alpha = roughness * roughness;
    float alphaSquared = alpha * alpha;
    float ggxDenominator = nDotH * nDotH * (alphaSquared - 1.0) + 1.0;
    float distribution = alphaSquared / max(Pi * ggxDenominator * ggxDenominator, DistributionEpsilon);
    float masking = 2.0 * nDotV / (nDotV + sqrt(alphaSquared + (1.0 - alphaSquared) * nDotV * nDotV));
    float shadowing = 2.0 * normalToLight /
                      (normalToLight + sqrt(alphaSquared + (1.0 - alphaSquared) * normalToLight * normalToLight));
    float3 baseReflectance = mix(float3(DielectricReflectance), saturate(albedo), metallic);
    const float SchlickExponent = 5.0;
    float3 fresnel = baseReflectance + (1.0 - baseReflectance) * pow(1.0 - vDotH, SchlickExponent);
    const float MicrofacetNormalization = 4.0;
    float3 specular = (fresnel * MicrofacetEnergyCompensation(baseReflectance, nDotV, roughness)) * distribution *
                      masking * shadowing / max(MicrofacetNormalization * nDotV * normalToLight, BrdfEpsilon);
    diffuseLight += visibleRadiance * (1.0 - fresnel) * (1.0 - metallic) * normalToLight / Pi;
    specularLight += visibleRadiance * specular * normalToLight;
}

void AccumulateToonSample(constant LTCTable& ltc, LobeMaterial lobes, float3 lightDirection, float3 radiance,
                          float visibility, float3 normal, float3 viewDirection, float3 albedo,
                          MaterialResponse material, thread float3& diffuseLight, thread float3& specularLight)
{
    float lengthSquared = dot(lightDirection, lightDirection);
    if (lengthSquared <= NormalizeEpsilon)
    {
        return;
    }
    float3 direction = lightDirection * rsqrt(lengthSquared);
    float normalToLight = max(dot(normal, direction), 0.0);
    float3 visibleRadiance = radiance * visibility;
    float bands = max(material.Parameters.z, 2.0);
    float3 toonResponse = ToonResponse(normalToLight, bands);
    diffuseLight += visibleRadiance * toonResponse;
    float3 halfVector = NormalizeSafe(direction + viewDirection, normal);
    float specularAmount = pow(max(dot(normal, halfVector), 0.0), max(material.Parameters.w, 1.0));

    specularLight += visibleRadiance * ToonHighlight(specularAmount);
}
void AccumulatePhongSample(constant LTCTable& ltc, LobeMaterial lobes, float3 lightDirection, float3 radiance,
                           float visibility, float3 normal, float3 viewDirection, float3 albedo,
                           MaterialResponse material, thread float3& diffuseLight, thread float3& specularLight)
{
    float lengthSquared = dot(lightDirection, lightDirection);
    if (lengthSquared <= NormalizeEpsilon)
    {
        return;
    }
    float3 direction = lightDirection * rsqrt(lengthSquared);
    float normalToLight = max(dot(normal, direction), 0.0);
    if (normalToLight <= 0.0)
    {
        return;
    }
    float3 visibleRadiance = radiance * visibility;
    diffuseLight += visibleRadiance * normalToLight;
    float3 halfVector = NormalizeSafe(direction + viewDirection, normal);
    float specularAmount = pow(max(dot(normal, halfVector), 0.0), max(material.Parameters.w, 1.0));
    specularLight += visibleRadiance * specularAmount;
}
void AccumulateLightSample(constant LTCTable& ltc, LobeMaterial lobes, float3 lightDirection, float3 radiance,
                           float visibility, float3 normal, float3 viewDirection, float3 albedo,
                           MaterialResponse material, thread float3& diffuseLight, thread float3& specularLight)
{
    const uint PhysicalModel = 3, ToonModel = 4;
    if (material.Model == PhysicalModel)
    {
        AccumulatePhysicalSample(ltc, lobes, lightDirection, radiance, visibility, normal, viewDirection, albedo,
                                 material, diffuseLight, specularLight);
    }
    else if (material.Model == ToonModel)
    {
        AccumulateToonSample(ltc, lobes, lightDirection, radiance, visibility, normal, viewDirection, albedo, material,
                             diffuseLight, specularLight);
    }
    else
    {
        AccumulatePhongSample(ltc, lobes, lightDirection, radiance, visibility, normal, viewDirection, albedo, material,
                              diffuseLight, specularLight);
    }
}
#include "LTCAreaLight.metal"

void AccumulateSceneLight(constant ShadowAtlasBlock& atlas, constant LTCTable& ltc, LobeMaterial lobes, uint lightIndex,
                          device const LightConstants* sceneLights, constant ForwardLightControl& selection,
                          VertexOutput input, float3 normal, float3 viewDirection, float3 albedo,
                          constant DrawConstants& constants, MaterialResponse material, ForwardShadowImage shadowMap,
                          bool useCascades, float cascadeVisibility, float contactVisibility,
                          constant ForwardFilterConstants& pcss, thread float3& diffuseLight,
                          thread float3& specularLight, texture2d<uint, access::read> shadowRayImage)
{
    LightConstants light = sceneLights[lightIndex];
    uint type = uint(light.PositionType.w + 0.5);
    float3 shadowDirection =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - input.WorldPosition;
    bool isShadowLight = int(lightIndex) == int(selection.LightLayout.y) && light.ColorCastShadows.w > 0.5;
    float visibility =
        isShadowLight
            ? (useCascades ? cascadeVisibility
                           : SampleShadow(input, constants, shadowMap, normal, shadowDirection, pcss, shadowRayImage))
            : 1.0;
    if (light.ColorCastShadows.w > 1.5)
    {
        visibility = AtlasSurfaceVisibility(atlas, shadowMap, light.ColorCastShadows.w, input.WorldPosition, normal,
                                            shadowDirection, constants.RenderParameters.x > 0.5);
    }
    if (isShadowLight && contactVisibility < 1.0)
    {
        visibility = mix(1.0 - ShadowStrength, visibility, contactVisibility);
    }
    float3 radiance = max(light.ColorCastShadows.rgb, 0.0) * max(light.DirectionIntensity.w, 0.0);
    if (type == DirectionalLight)
    {
        AccumulateLightSample(ltc, lobes, light.DirectionIntensity.xyz, radiance, visibility, normal, viewDirection,
                              albedo, material, diffuseLight, specularLight);
        return;
    }
    if ((type == PointLight || int(type) == 3))
    {
        float3 toLight = light.PositionType.xyz - input.WorldPosition;
        float distanceSquared = max(dot(toLight, toLight), DistanceEpsilon);
        AccumulateLightSample(ltc, lobes, toLight,
                              radiance *
                                  (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                   SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, toLight,
                                                  light.AreaSizePadding.xy)) /
                                  distanceSquared,
                              visibility, normal, viewDirection, albedo, material, diffuseLight, specularLight);
        return;
    }
    float3 emissionDirection = NormalizeSafe(light.DirectionIntensity.xyz, float3(0.0, -1.0, 0.0));
    float3 helper = abs(emissionDirection.y) < ParallelAxisThreshold ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = NormalizeSafe(cross(helper, emissionDirection), float3(1.0, 0.0, 0.0));
    float3 bitangent = NormalizeSafe(cross(emissionDirection, tangent), float3(0.0, 0.0, 1.0));
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    if (material.Model == PhysicalModel && light.AreaSizePadding.w > 0.0 && !UsesSurfaceLobes(lobes) &&
        fract(light.AreaSizePadding.w) > 0.25)
    {
        float3 ltcDiffuse, ltcSpecular;
        LTCEvaluate(light.PositionType.xyz - input.WorldPosition, emissionDirection,
                    tangent * (0.5 * light.AreaSizePadding.x), bitangent * (0.5 * light.AreaSizePadding.y), normal,
                    viewDirection, material.Parameters.x, material.Parameters.y,
                    mix(float3(0.04, 0.04, 0.04), clamp(albedo, 0.0, 1.0), clamp(material.Parameters.y, 0.0, 1.0)),
                    ltcDiffuse, ltcSpecular, ltc);
        float3 ltcRadiance = radiance * visibility *
                             LightRangeWindow(light.PositionType.xyz - input.WorldPosition, light.AreaSizePadding.z);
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
            float3 samplePosition = light.PositionType.xyz + tangent * (offsetX * light.AreaSizePadding.x) +
                                    bitangent * (offsetY * light.AreaSizePadding.y);
            float3 toLight = samplePosition - input.WorldPosition;
            float distanceSquared = max(dot(toLight, toLight), DistanceEpsilon);
            float3 direction = toLight * rsqrt(distanceSquared);
            float emitterCosine = max(dot(emissionDirection, -direction), 0.0);
            AccumulateLightSample(ltc, lobes, direction,
                                  radiance * (emitterSampleWeight * emitterCosine *
                                              (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                               SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                                              toLight, light.AreaSizePadding.xy)) /
                                              distanceSquared),
                                  visibility, normal, viewDirection, albedo, material, diffuseLight, specularLight);
        }
    }
}

// Transparent fragments use their own depth, then ordinary source-over blends
// the fogged radiance. The standalone VolumetricFog source produces the atlas.
#include "SurfaceFog.metal"
uint2 SelectSurfaceLights(float2 position, constant ForwardLightControl& selection, device const uint4* headers,
                          thread bool& indexed)
{
    indexed = false;
    uint2 span(0, selection.LightLayout.x);
    if (selection.LightLayout.z != 0)
    {
        uint2 pixel = min(uint2(position), selection.SurfaceTiles.zw - 1);
        uint2 tile = pixel / selection.SurfaceTiles.x;
        uint4 record = headers[tile.y * selection.SurfaceTiles.y + tile.x];
        uint2 candidate = selection.LightLayout.z == 1 ? record.xy : record.zw;
        if (candidate.y <= selection.LightLayout.w)
        {
            span = candidate;
            indexed = true;
        }
    }
    return span;
}
float4 EvaluateMaterialSurface(constant ShadowAtlasBlock& atlas, constant LTCTable& ltc, VertexOutput input,
                               device const LightConstants* sceneLights, constant ForwardLightControl& selection,
                               device const uint4* tileHeaders, device const uint* tileIndices,
                               constant DrawConstants& constants, constant ForwardFilterConstants& pcss,
                               constant CascadeConstants& cascades, constant SurfaceFogParameters& fog,
                               texture2d<float> fogAtlas, constant LumenVolumeParameters& lumenVolume,
                               texture2d<float> lumenAtlas, ForwardShadowImage cascade0, ForwardShadowImage cascade1,
                               ForwardShadowImage cascade2, ForwardShadowImage cascade3, ForwardShadowImage shadowMap,
                               texture2d<float> diffuseMap, texture2d<float> normalMap, texture2d<float> opacityMap,
                               sampler surfaceSampler, bool frontFacing, texture2d<uint, access::read> shadowRayImage,
                               float contactVisibility = 1.0)
{
    float2 roughnessMetallic = constants.ShadingParameters.xy;
    if ((uint(constants.TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= EVSample(opacityMap, surfaceSampler, input.TexCoord, constants.TextureFlags.z).gb;
    }
    if (float(constants.TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x,
            EVSample(normalMap, surfaceSampler, input.TexCoord, constants.TextureFlags.y).xyz * 2.0 - 1.0);
    }
    float4 diffuseSample = SampleDiffuse(input, constants, diffuseMap, surfaceSampler);
    if (constants.TextureFlags.w == ToonShadingModel && constants.TextureFlags.x != 0u)
    {
        diffuseSample.rgb = ToonTextureColor(diffuseMap, surfaceSampler, input.TexCoord, dfdx(input.TexCoord),
                                             dfdy(input.TexCoord), constants.TextureFlags.x);
    }
    float alpha = SurfaceAlpha(input, constants, diffuseSample, opacityMap, surfaceSampler);
    ApplyAlphaClip(alpha, constants);
    // Rasterize the same triangle depth as the fill; keep a pixel-width edge.
    if (constants.RenderParameters.y > 1.0 && constants.RenderParameters.y < 1.5)
    {
        float3 wireBary = input.Color.rgb;
        float3 wireDx = dfdx(wireBary), wireDy = dfdy(wireBary);
        float3 wireDistance = wireBary / max(sqrt(wireDx * wireDx + wireDy * wireDy), 1.0e-8);
        if (min(wireDistance.x, min(wireDistance.y, wireDistance.z)) > 0.75)
        {
            discard_fragment();
        }
    }
    if (constants.RenderParameters.y > 0.5)
    {
        return float4(
            ApplySurfaceFog(SRGBToLinear(saturate(constants.PipelineColor.rgb)), input.Position.xyz, fog, fogAtlas),
            alpha);
    }
    float3 surfaceBase =
        ToonAlbedo(input.Color.rgb * max(constants.PipelineColor.rgb, 0.0) * max(diffuseSample.rgb, 0.0),
                   constants.TextureFlags.w);
    float3 normal = ResolveSurfaceNormal(input, constants, normalMap, surfaceSampler, frontFacing);
    LobeMaterial lobes{constants.CoatSheen,
                       PackSurfaceAnisotropy(normal, dfdx(input.WorldPosition), dfdy(input.WorldPosition),
                                             dfdx(input.TexCoord), dfdy(input.TexCoord), constants.Anisotropy)};
    float3 viewDirection = NormalizeSafe(constants.CameraLightCount.xyz - input.WorldPosition, normal);
    float3 diffuseLight = 0.0, specularLight = 0.0;
    bool useCascades = cascades.Parameters.z > 0.0 && constants.RenderParameters.x >= 0.5;
    float cascadeVisibility = 1.0;
    uint shadowIndex = selection.LightLayout.y;
    if (useCascades && shadowIndex < selection.LightLayout.x)
    {
        cascadeVisibility = CsmVisibility(input.WorldPosition, normal, sceneLights[shadowIndex].DirectionIntensity.xyz,
                                          cascades, cascade0, cascade1, cascade2, cascade3, pcss);
    }
    MaterialResponse response{
        float4(float3(roughnessMetallic, constants.ShadingParameters.z), constants.MaterialParameters.x),
        constants.TextureFlags.w};
    bool indexed;
    uint2 span = SelectSurfaceLights(input.Position.xy, selection, tileHeaders, indexed);
    for (uint entry = 0; entry < span.y; ++entry)
    {
        uint lightIndex = indexed ? tileIndices[span.x + entry] : entry;
        AccumulateSceneLight(atlas, ltc, lobes, lightIndex, sceneLights, selection, input, normal, viewDirection,
                             surfaceBase * max(constants.MaterialDiffuseColor.rgb, 0.0), constants, response, shadowMap,
                             useCascades, cascadeVisibility, contactVisibility, pcss, diffuseLight, specularLight,
                             shadowRayImage);
    }
    const uint PhysicalModel = 3;
    float3 ambient =
        ToonAmbient(surfaceBase * max(constants.MaterialDiffuseColor.rgb, float3(0.0)),
                    surfaceBase * max(constants.MaterialAmbientColor.rgb, 0.0) *
                        max(constants.AmbientColorStrength.rgb, 0.0) * max(constants.AmbientColorStrength.w, 0.0),
                    constants.TextureFlags.w);
    if (constants.TextureFlags.w == PhysicalModel)
    {
        ambient *= 1.0 - saturate(roughnessMetallic.y);
    }
    else
    {
        specularLight *= max(constants.MaterialSpecularColor.rgb, 0.0);
    }
    float3 color = ambient + surfaceBase * max(constants.MaterialDiffuseColor.rgb, 0.0) * diffuseLight + specularLight +
                   max(constants.MaterialEmissiveColor.rgb, 0.0);
    color += surfaceBase * max(constants.MaterialDiffuseColor.rgb, 0.0) *
             (constants.TextureFlags.w == PhysicalModel
                  ? (1 - LumenDielectricReflectance) * (1.0 - saturate(roughnessMetallic.y))
                  : 1.0) *
             LumenTranslucentIrradiance(input.WorldPosition, normal, lumenVolume, lumenAtlas);
    color = ApplySurfaceFog(color, input.Position.xyz, fog, fogAtlas);
    // Floating-point targets preserve radiance until display tone mapping.
    const float MaximumHalfFloatRadiance = 65504.0;
    return float4(constants.ShadingParameters.w > 0.5 ? clamp(color, 0.0, MaximumHalfFloatRadiance)
                                                      : PrepareDisplayLinear(color),
                  alpha);
}

fragment float4 EvansFragmentMain(
    constant ShadowAtlasBlock& atlas [[buffer(13)]], constant LTCTable& ltc [[buffer(12)]],
    VertexOutput input [[stage_in]],
#if EVANS_CONTACT_SHADOWS
    texture2d_array<float, access::read> contactMask [[texture(15)]],
#if EVANS_CONTACT_MULTISAMPLE
    uint contactSample [[sample_id]],
#endif
#endif
    constant DrawConstants& constants [[buffer(1)]], constant ForwardLightControl& selection [[buffer(7)]],
    device const LightConstants* sceneLights [[buffer(8)]], device const uint4* tileHeaders [[buffer(9)]],
    device const uint* tileIndices [[buffer(10)]], constant ForwardFilterConstants& pcss [[buffer(6)]],
    constant CascadeConstants& cascades [[buffer(2)]], constant SurfaceFogParameters& fog [[buffer(4)]],
    texture2d<float> fogAtlas [[texture(14)]], constant LumenVolumeParameters& lumenVolume [[buffer(11)]],
    texture2d<float> lumenAtlas [[texture(19)]], ForwardShadowImage cascade0 [[texture(10)]],
    ForwardShadowImage cascade1 [[texture(11)]], ForwardShadowImage cascade2 [[texture(12)]],
    ForwardShadowImage cascade3 [[texture(13)]], ForwardShadowImage shadowMap [[texture(0)]],
    texture2d<float> diffuseMap [[texture(1)]], texture2d<float> normalMap [[texture(2)]],
    texture2d<float> opacityMap [[texture(3)]], sampler surfaceSampler [[sampler(0)]],
    bool frontFacing [[front_facing]], texture2d<uint, access::read> shadowRayImage [[texture(20)]])
{
    float contactVisibility = 1.0;
#if EVANS_CONTACT_SHADOWS
#if EVANS_CONTACT_MULTISAMPLE
    contactVisibility = contactMask.read(uint2(input.Position.xy), contactSample).x;
#else
    contactVisibility = contactMask.read(uint2(input.Position.xy), 0).x;
#endif
#endif
    return EvaluateMaterialSurface(atlas, ltc, input, sceneLights, selection, tileHeaders, tileIndices, constants, pcss,
                                   cascades, fog, fogAtlas, lumenVolume, lumenAtlas, cascade0, cascade1, cascade2,
                                   cascade3, shadowMap, diffuseMap, normalMap, opacityMap, surfaceSampler, frontFacing,
                                   shadowRayImage, contactVisibility);
}

struct WeightedCoverageParameters
{
    float4 Weights; // Opacity/depth exponents, depth scale, positive weight floor.
    uint4 Options;
};
struct WeightedSurfaceOutput
{
    float4 RadianceSum [[color(0)]];
    float Opacity [[color(1)]];
};
fragment WeightedSurfaceOutput EvansWeightedFragment(
    constant ShadowAtlasBlock& atlas [[buffer(13)]], constant LTCTable& ltc [[buffer(12)]],
    VertexOutput input [[stage_in]], constant DrawConstants& constants [[buffer(1)]],
    constant ForwardLightControl& selection [[buffer(7)]], device const LightConstants* sceneLights [[buffer(8)]],
    device const uint4* tileHeaders [[buffer(9)]], device const uint* tileIndices [[buffer(10)]],
    constant ForwardFilterConstants& pcss [[buffer(6)]], constant CascadeConstants& cascades [[buffer(2)]],
    constant SurfaceFogParameters& fog [[buffer(4)]], texture2d<float> fogAtlas [[texture(14)]],
    constant LumenVolumeParameters& lumenVolume [[buffer(11)]], texture2d<float> lumenAtlas [[texture(19)]],
    ForwardShadowImage cascade0 [[texture(10)]], ForwardShadowImage cascade1 [[texture(11)]],
    ForwardShadowImage cascade2 [[texture(12)]], ForwardShadowImage cascade3 [[texture(13)]],
    ForwardShadowImage shadowMap [[texture(0)]], texture2d<float> diffuseMap [[texture(1)]],
    texture2d<float> normalMap [[texture(2)]], texture2d<float> opacityMap [[texture(3)]],
    sampler surfaceSampler [[sampler(0)]], constant WeightedCoverageParameters& transparency [[buffer(5)]],
    bool frontFacing [[front_facing]], texture2d<uint, access::read> shadowRayImage [[texture(20)]])
{
    // Preserve this model's lighting and fragment-depth fog before accumulation.
    float4 surface = EvaluateMaterialSurface(atlas, ltc, input, sceneLights, selection, tileHeaders, tileIndices,
                                             constants, pcss, cascades, fog, fogAtlas, lumenVolume, lumenAtlas,
                                             cascade0, cascade1, cascade2, cascade3, shadowMap, diffuseMap, normalMap,
                                             opacityMap, surfaceSampler, frontFacing, shadowRayImage);
    float coverage = clamp(surface.a, 0.0, 1.0);
    WeightedSurfaceOutput output{float4(0.0), coverage};
    if (coverage == 0.0)
    {
        return output;
    }
    float depthFactor = 1.0 - clamp(input.Position.z, 0.0, 1.0) * transparency.Weights.z;
    float contribution =
        coverage *
        max(pow(coverage, transparency.Weights.x) * pow(depthFactor, transparency.Weights.y), transparency.Weights.w);
    output.RadianceSum = float4(surface.rgb * contribution, contribution);
    return output;
}

fragment void ForwardDepthFragment(VertexOutput input [[stage_in]], constant DrawConstants& constants [[buffer(1)]],
                                   texture2d<float> diffuseMap [[texture(1)]],
                                   texture2d<float> opacityMap [[texture(3)]], sampler surfaceSampler [[sampler(0)]])
{
    float4 diffuse = SampleDiffuse(input, constants, diffuseMap, surfaceSampler);
    if (constants.TextureFlags.w == ToonShadingModel && constants.TextureFlags.x != 0u)
    {
        diffuse.rgb = ToonTextureColor(diffuseMap, surfaceSampler, input.TexCoord, dfdx(input.TexCoord),
                                       dfdy(input.TexCoord), constants.TextureFlags.x);
    }
    ApplyAlphaClip(SurfaceAlpha(input, constants, diffuse, opacityMap, surfaceSampler), constants);
}
#if defined(EVANS_TILED_DEFERRED_LIGHTING)
struct TiledReconstruction
{
    float4 InverseViewProjection[4];
    float4 BackgroundColor;
};
static_assert(sizeof(TiledReconstruction) == 80, "Tiled reconstruction ABI changed");
struct TiledLightingRaster
{
    float4 Position [[position]];
};
vertex TiledLightingRaster TiledLightingVertex(uint vertexIndex [[vertex_id]])
{
    float2 corner = float2((vertexIndex << 1u) & 2u, vertexIndex & 2u);
    return {float4(corner * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0)};
}
float4 ShadeTiledReceiver(constant ShadowAtlasBlock& atlas, constant LTCTable& ltc, LobeMaterial lobes, float2 raster,
                          float2 extent, float depth, float4 diffuse, float4 normal, float4 specular, float4 ambient,
                          float3 emission, constant TiledReconstruction& camera, constant DrawConstants& constants,
                          constant ForwardLightControl& selection, device const LightConstants* lights,
                          device const uint4* headers, device const uint* indices,
                          constant ForwardFilterConstants& filter, constant CascadeConstants& cascades,
                          ForwardShadowImage shadowMap, ForwardShadowImage cascade0, ForwardShadowImage cascade1,
                          ForwardShadowImage cascade2, ForwardShadowImage cascade3, float contact,
                          texture2d<uint, access::read> shadowRayImage)
{
    const float ClearDepth = 1.0, HalfFloatRadiance = 65504.0;
    if (normal.w < 0.0)
    {
        return float4(emission, diffuse.a);
    }
    if (depth >= ClearDepth)
    {
        return camera.BackgroundColor;
    }
    float2 uv = raster / extent;
    float4 homogeneous =
        TransformRows(camera.InverseViewProjection, float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), depth, 1.0));
    VertexOutput receiver = {};
    receiver.Position = float4(raster, depth, 1.0);
    receiver.WorldPosition = homogeneous.xyz / homogeneous.w;
    receiver.Normal = NormalizeSafe(normal.xyz, float3(0.0, 1.0, 0.0));
    receiver.LightPosition = TransformRows(constants.LightViewProjection, float4(receiver.WorldPosition, 1.0));
    float3 view = NormalizeSafe(constants.CameraLightCount.xyz - receiver.WorldPosition, receiver.Normal);
    MaterialResponse material{float4(normal.w, saturate(ambient.w), constants.ShadingParameters.z, specular.w),
                              constants.TextureFlags.w};
    bool useCascades = cascades.Parameters.z > 0.0 && constants.RenderParameters.x >= 0.5;
    float cascadeVisibility = 1.0;
    uint shadow = selection.LightLayout.y;
    if (useCascades && shadow < selection.LightLayout.x)
    {
        cascadeVisibility =
            CsmVisibility(receiver.WorldPosition, receiver.Normal, lights[shadow].DirectionIntensity.xyz, cascades,
                          cascade0, cascade1, cascade2, cascade3, filter);
    }
    bool indexed;
    uint2 span = SelectSurfaceLights(raster, selection, headers, indexed);
    float3 diffuseLight = 0.0, specularLight = 0.0;
    for (uint ordinal = 0; ordinal < span.y; ++ordinal)
    {
        uint index = indexed ? indices[span.x + ordinal] : ordinal;
        AccumulateSceneLight(atlas, ltc, lobes, index, lights, selection, receiver, receiver.Normal, view, diffuse.rgb,
                             constants, material, shadowMap, useCascades, cascadeVisibility, contact, filter,
                             diffuseLight, specularLight, shadowRayImage);
    }
    const uint PhysicalModel = 3;
    if (material.Model != PhysicalModel)
    {
        specularLight *= max(specular.rgb, 0.0);
    }
    float3 radiance = ambient.rgb + emission + diffuse.rgb * diffuseLight + specularLight;
    return float4(clamp(radiance, 0.0, HalfFloatRadiance), diffuse.a);
}
fragment float4 TiledLightingFragment(
    constant ShadowAtlasBlock& atlas [[buffer(13)]], constant LTCTable& ltc [[buffer(12)]],
    TiledLightingRaster raster [[stage_in]], constant TiledReconstruction& camera [[buffer(0)]],
    constant DrawConstants& constants [[buffer(1)]], constant CascadeConstants& cascades [[buffer(2)]],
    constant ForwardFilterConstants& filter [[buffer(6)]], constant ForwardLightControl& selection [[buffer(7)]],
    device const LightConstants* lights [[buffer(8)]], device const uint4* headers [[buffer(9)]],
    device const uint* indices [[buffer(10)]], texture2d<float, access::read> diffuse [[texture(0)]],
    texture2d<float, access::read> normal [[texture(1)]], texture2d<float, access::read> specular [[texture(2)]],
    texture2d<float, access::read> ambient [[texture(3)]], texture2d<float, access::read> emission [[texture(4)]],
    texture2d<float, access::read> coatSheenImage [[texture(7)]],
    texture2d<float, access::read> anisotropyImage [[texture(8)]], depth2d<float, access::read> depth [[texture(5)]],
    ForwardShadowImage shadow [[texture(6)]], ForwardShadowImage cascade0 [[texture(10)]],
    ForwardShadowImage cascade1 [[texture(11)]], ForwardShadowImage cascade2 [[texture(12)]],
    ForwardShadowImage cascade3 [[texture(13)]]
#if EVANS_CONTACT_SHADOWS
    ,
    texture2d_array<float, access::read> contactMask [[texture(15)]]
#endif
    ,
    texture2d<uint, access::read> shadowRayImage [[texture(20)]], texture2d<float> shadingRate [[texture(25)]])
{
    if (!EVRateLeader(uint2(raster.Position.xy), shadingRate))
    {
        discard_fragment();
    }

    uint2 pixel = uint2(raster.Position.xy);
    LobeMaterial lobes{coatSheenImage.read(pixel), anisotropyImage.read(pixel)};
    float contact = 1.0;
#if EVANS_CONTACT_SHADOWS
    contact = contactMask.read(pixel, 0).x;
#endif
    return ShadeTiledReceiver(atlas, ltc, lobes, raster.Position.xy, float2(depth.get_width(), depth.get_height()),
                              depth.read(pixel), diffuse.read(pixel), normal.read(pixel), specular.read(pixel),
                              ambient.read(pixel), emission.read(pixel).rgb, camera, constants, selection, lights,
                              headers, indices, filter, cascades, shadow, cascade0, cascade1, cascade2, cascade3,
                              contact, shadowRayImage);
}
fragment float4 TiledLightingSampleFragment(
    constant ShadowAtlasBlock& atlas [[buffer(13)]], constant LTCTable& ltc [[buffer(12)]],
    TiledLightingRaster raster [[stage_in]], uint sample [[sample_id]],
    constant TiledReconstruction& camera [[buffer(0)]], constant DrawConstants& constants [[buffer(1)]],
    constant CascadeConstants& cascades [[buffer(2)]], constant ForwardFilterConstants& filter [[buffer(6)]],
    constant ForwardLightControl& selection [[buffer(7)]], device const LightConstants* lights [[buffer(8)]],
    device const uint4* headers [[buffer(9)]], device const uint* indices [[buffer(10)]],
    texture2d_ms<float, access::read> diffuse [[texture(0)]], texture2d_ms<float, access::read> normal [[texture(1)]],
    texture2d_ms<float, access::read> specular [[texture(2)]], texture2d_ms<float, access::read> ambient [[texture(3)]],
    texture2d_ms<float, access::read> emission [[texture(4)]],
    texture2d_ms<float, access::read> coatSheenImage [[texture(7)]],
    texture2d_ms<float, access::read> anisotropyImage [[texture(8)]],
    depth2d_ms<float, access::read> depth [[texture(5)]], ForwardShadowImage shadow [[texture(6)]],
    ForwardShadowImage cascade0 [[texture(10)]], ForwardShadowImage cascade1 [[texture(11)]],
    ForwardShadowImage cascade2 [[texture(12)]], ForwardShadowImage cascade3 [[texture(13)]]
#if EVANS_CONTACT_SHADOWS
                                                 ,
    texture2d_array<float, access::read> contactMask [[texture(15)]]
#endif
    ,
    texture2d<uint, access::read> shadowRayImage [[texture(20)]])
{
    uint2 pixel = uint2(raster.Position.xy);
    LobeMaterial lobes{coatSheenImage.read(pixel, sample), anisotropyImage.read(pixel, sample)};
    float2 position = float2(pixel) + get_sample_position(sample);
    float contact = 1.0;
#if EVANS_CONTACT_SHADOWS
    contact = contactMask.read(pixel, sample).x;
#endif
    return ShadeTiledReceiver(
        atlas, ltc, lobes, position, float2(depth.get_width(), depth.get_height()), depth.read(pixel, sample),
        diffuse.read(pixel, sample), normal.read(pixel, sample), specular.read(pixel, sample),
        ambient.read(pixel, sample), emission.read(pixel, sample).rgb, camera, constants, selection, lights, headers,
        indices, filter, cascades, shadow, cascade0, cascade1, cascade2, cascade3, contact, shadowRayImage);
}
#endif
#else
// Independent Metal Tiled Deferred assignment. Harada, McKee and Yang,
// "Forward+: Bringing Deferred Lighting to the Next Level" (2012):
// https://takahiroharada.github.io/forward%2B/
// A Brent-Kung inclusive scan compacts membership in ascending light order.
// Brent and Kung, "A Regular Layout for Parallel Adders" (1982), describes
// the reduction/distribution prefix tree. No SIMD-group width is assumed.
// https://maths-people.anu.edu.au/~brent/pub/pub060.html
// Compile without fast math; conservative plane tolerances include cancellation
// and flushed subnormals. Depth samples and list tiles both have top-left origin.
constexpr constant uint ThreadsPerTile = 64;
constexpr constant uint BitsPerMask = 32;
constexpr constant uint MaximumLights = 4096;
constexpr constant uint MaskCount = MaximumLights / BitsPerMask;
constexpr constant uint LateralPlanes = 4;
constexpr constant uint OpaqueNear = LateralPlanes, OpaqueFar = OpaqueNear + 1;
constexpr constant uint TransparentNear = OpaqueFar + 1, TransparentFar = TransparentNear + 1;
constexpr constant uint PlaneCount = TransparentFar + 1;
constexpr constant uint NegativeZero = 0x80000000u;
constant float Binary32Epsilon = 1.1920928955078125e-7;
constant float RelativeErrorOperations = 16.0;
constant float RelativeTolerance = RelativeErrorOperations * Binary32Epsilon;
constant float MinimumNormal = 1.1754943508222875e-38;
constant float UnderflowOperations = 64.0;
constant float AbsoluteTolerance = UnderflowOperations * MinimumNormal;

struct CameraGrid
{
    float4 CameraRows[4];
    uint4 ExtentAndLights; // width, height, original sample count, light count
    uint4 TileLayout;      // tile side, list capacity, columns, rows
};
struct SupportBound
{
    float4 CenterRadius;
    uint4 Flags;
};
static_assert(sizeof(CameraGrid) == 96 && sizeof(SupportBound) == 32, "Tiled Deferred Metal buffer ABI changed");
struct TileScratch
{
    atomic_uint MinimumDepth, MaximumDepth;
    float4 Planes[PlaneCount], Errors[PlaneCount];
    atomic_uint OpaqueMasks[MaskCount], TransparentMasks[MaskCount];
    uint2 Prefix[MaskCount];
};
float MaximumComponent(float4 value)
{
    return max(max(value.x, value.y), max(value.z, value.w));
}
void MakePlane(uint slot, float4 row, float edge, float orientation, constant CameraGrid& camera,
               threadgroup TileScratch& tile)
{
    float scale = max(MinimumNormal, max(MaximumComponent(abs(row)), MaximumComponent(abs(camera.CameraRows[3]))));
    float4 axis = row / scale, clipW = camera.CameraRows[3] / scale, edgeW = edge * clipW;
    tile.Planes[slot] = orientation * (axis - edgeW);
    // Bound both terms BEFORE subtraction: the resulting plane may cancel.
    tile.Errors[slot] = RelativeTolerance * (abs(axis) + abs(edgeW) + abs(clipW));
}
bool Intersects(uint plane, float4 center, float radius, threadgroup TileScratch& tile)
{
    float4 products = tile.Planes[plane] * center;
    float signedDistance = (products.x + products.y) + (products.z + products.w);
    float support = radius * length(tile.Planes[plane].xyz);
    float tolerance = dot(tile.Errors[plane], abs(center)) + radius * length(tile.Errors[plane].xyz);
    tolerance += RelativeTolerance * (dot(abs(products), float4(1.0)) + support) + AbsoluteTolerance;
    return signedDistance + support >= -tolerance;
}
bool2 Membership(device const SupportBound& light, threadgroup TileScratch& tile)
{
    if (light.Flags.x != 0)
    {
        return bool2(true);
    }
    float scale = max(1.0, MaximumComponent(abs(light.CenterRadius)));
    float4 center = float4(light.CenterRadius.xyz, 1.0) / scale;
    float radius = light.CenterRadius.w / scale;
    for (uint side = 0; side < LateralPlanes; ++side)
    {
        if (!Intersects(side, center, radius, tile))
        {
            return bool2(false);
        }
    }
    return bool2(Intersects(OpaqueNear, center, radius, tile) && Intersects(OpaqueFar, center, radius, tile),
                 Intersects(TransparentNear, center, radius, tile) && Intersects(TransparentFar, center, radius, tile));
}
float FetchDepth(depth2d<float, access::read> depth, uint2 pixel, uint sampleIndex)
{
    (void)sampleIndex;
    return depth.read(pixel);
}
float FetchDepth(depth2d_ms<float, access::read> depth, uint2 pixel, uint sampleIndex)
{
    return depth.read(pixel, sampleIndex);
}
void StoreIndices(uint mask, uint word, uint firstOrdinal, uint destination, uint capacity, device uint* indices)
{
    uint ordinal = firstOrdinal;
    while (mask != 0)
    {
        if (ordinal < capacity)
        {
            indices[destination + ordinal] = word * BitsPerMask + ctz(mask);
        }
        mask &= mask - 1;
        ++ordinal;
    }
}
template <typename DepthTexture>
void AssignTile(DepthTexture depth, constant CameraGrid& camera, device const SupportBound* lights,
                device uint4* headers, device uint* indices, uint lane, uint2 coordinate, threadgroup TileScratch& tile)
{
    if (lane == 0)
    {
        atomic_store_explicit(&tile.MinimumDepth, as_type<uint>(1.0f), memory_order_relaxed);
        atomic_store_explicit(&tile.MaximumDepth, 0u, memory_order_relaxed);
    }
    for (uint word = lane; word < MaskCount; word += ThreadsPerTile)
    {
        atomic_store_explicit(&tile.OpaqueMasks[word], 0u, memory_order_relaxed);
        atomic_store_explicit(&tile.TransparentMasks[word], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pixelIndex = lane; pixelIndex < camera.TileLayout.x * camera.TileLayout.x; pixelIndex += ThreadsPerTile)
    {
        uint2 pixel = coordinate * camera.TileLayout.x +
                      uint2(pixelIndex % camera.TileLayout.x, pixelIndex / camera.TileLayout.x);
        if (any(pixel >= camera.ExtentAndLights.xy))
        {
            continue;
        }
        for (uint sampleIndex = 0; sampleIndex < camera.ExtentAndLights.z; ++sampleIndex)
        {
            uint bits = as_type<uint>(FetchDepth(depth, pixel, sampleIndex));
            if (bits == NegativeZero)
            {
                bits = 0;
            }
            // [0,1] float encodings preserve integer order. Clear remains a
            // possible far-plane receiver; invalid values widen the interval.
            bool valid = bits <= as_type<uint>(1.0f);
            atomic_fetch_min_explicit(&tile.MinimumDepth, valid ? bits : 0u, memory_order_relaxed);
            atomic_fetch_max_explicit(&tile.MaximumDepth, valid ? bits : as_type<uint>(1.0f), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 low = float2(coordinate * camera.TileLayout.x) * 2.0 / float2(camera.ExtentAndLights.xy) - 1.0;
    float2 high = float2(min((coordinate + 1u) * camera.TileLayout.x, camera.ExtentAndLights.xy)) * 2.0 /
                      float2(camera.ExtentAndLights.xy) -
                  1.0;
    if (lane == 0)
    {
        MakePlane(lane, camera.CameraRows[0], low.x, 1.0, camera, tile);
    }
    if (lane == 1)
    {
        MakePlane(lane, camera.CameraRows[0], high.x, -1.0, camera, tile);
    }
    if (lane == 2)
    {
        MakePlane(lane, camera.CameraRows[1], -low.y, -1.0, camera, tile);
    }
    if (lane == 3)
    {
        MakePlane(lane, camera.CameraRows[1], -high.y, 1.0, camera, tile);
    }
    if (lane == OpaqueNear)
    {
        MakePlane(lane, camera.CameraRows[2],
                  as_type<float>(atomic_load_explicit(&tile.MinimumDepth, memory_order_relaxed)), 1.0, camera, tile);
    }
    if (lane == OpaqueFar)
    {
        MakePlane(lane, camera.CameraRows[2],
                  as_type<float>(atomic_load_explicit(&tile.MaximumDepth, memory_order_relaxed)), -1.0, camera, tile);
    }
    if (lane == TransparentNear)
    {
        MakePlane(lane, camera.CameraRows[2], 0.0, 1.0, camera, tile);
    }
    if (lane == TransparentFar)
    {
        MakePlane(lane, camera.CameraRows[2], 1.0, -1.0, camera, tile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint light = lane; light < camera.ExtentAndLights.w; light += ThreadsPerTile)
    {
        bool2 accepted = Membership(lights[light], tile);
        uint word = light / BitsPerMask, bit = 1u << (light % BitsPerMask);
        if (accepted.x)
        {
            atomic_fetch_or_explicit(&tile.OpaqueMasks[word], bit, memory_order_relaxed);
        }
        if (accepted.y)
        {
            atomic_fetch_or_explicit(&tile.TransparentMasks[word], bit, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint word = lane; word < MaskCount; word += ThreadsPerTile)
    {
        tile.Prefix[word] = popcount(uint2(atomic_load_explicit(&tile.OpaqueMasks[word], memory_order_relaxed),
                                           atomic_load_explicit(&tile.TransparentMasks[word], memory_order_relaxed)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Reduction computes prefixes at the right edge of each binary subtree.
    for (uint stride = 1; stride < MaskCount; stride *= 2)
    {
        uint right = (lane + 1) * stride * 2 - 1;
        if (right < MaskCount)
        {
            tile.Prefix[right] += tile.Prefix[right - stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Distribution fills the intervening prefixes, keeping the inclusive root.
    for (uint stride = MaskCount / 4; stride > 0; stride /= 2)
    {
        uint right = (lane + 1) * stride * 2 - 1;
        if (right + stride < MaskCount)
        {
            tile.Prefix[right + stride] += tile.Prefix[right];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint tileIndex = coordinate.y * camera.TileLayout.z + coordinate.x;
    uint opaqueStart = tileIndex * 2 * camera.TileLayout.y, transparentStart = opaqueStart + camera.TileLayout.y;
    for (uint word = lane; word < MaskCount; word += ThreadsPerTile)
    {
        uint2 masks(atomic_load_explicit(&tile.OpaqueMasks[word], memory_order_relaxed),
                    atomic_load_explicit(&tile.TransparentMasks[word], memory_order_relaxed));
        uint2 start = tile.Prefix[word] - popcount(masks);
        StoreIndices(masks.x, word, start.x, opaqueStart, camera.TileLayout.y, indices);
        StoreIndices(masks.y, word, start.y, transparentStart, camera.TileLayout.y, indices);
    }
    // Store TOTAL candidates, not just the stored prefix. Overflow requires a
    // full scene-light loop in the consumer; truncation would lose illumination.
    if (lane == 0)
    {
        headers[tileIndex] =
            uint4(opaqueStart, tile.Prefix[MaskCount - 1].x, transparentStart, tile.Prefix[MaskCount - 1].y);
    }
}
kernel void ForwardPlusSingle(depth2d<float, access::read> depth [[texture(0)]],
                              constant CameraGrid& camera [[buffer(0)]],
                              device const SupportBound* lights [[buffer(1)]], device uint4* headers [[buffer(2)]],
                              device uint* indices [[buffer(3)]], uint lane [[thread_index_in_threadgroup]],
                              uint3 coordinate [[threadgroup_position_in_grid]])
{
    threadgroup TileScratch scratch;
    AssignTile(depth, camera, lights, headers, indices, lane, coordinate.xy, scratch);
}
kernel void ForwardPlusMultisample(depth2d_ms<float, access::read> depth [[texture(0)]],
                                   constant CameraGrid& camera [[buffer(0)]],
                                   device const SupportBound* lights [[buffer(1)]], device uint4* headers [[buffer(2)]],
                                   device uint* indices [[buffer(3)]], uint lane [[thread_index_in_threadgroup]],
                                   uint3 coordinate [[threadgroup_position_in_grid]])
{
    threadgroup TileScratch scratch;
    AssignTile(depth, camera, lights, headers, indices, lane, coordinate.xy, scratch);
}

#endif
