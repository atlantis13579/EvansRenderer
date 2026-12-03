// Independent Metal procedural cloud transport and opaque composition.
// Pharr, Jakob and Humphreys, PBRT v4, Volume Scattering and Equation of Transfer.
// https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance
// EVANS_CLOUD_COMPOSITE selects the resolved-scene consumer of paired S.rgb/T.rgb planes.
// Shared preamble so the world-space shadow query block compiles in both variants.
#include <metal_stdlib>
using namespace metal;
#include "ShadowAtlasReceiver.metal"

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

#include "ShadowRayQuery.metal"

#if defined(EVANS_CLOUD_COMPOSITE)
#include <metal_stdlib>
using namespace metal;

// Opaque endpoints interpolate the independently integrated RGB transport.
struct FogParameters
{
    float4 CameraInverseRows[4];
    float4 ExtinctionHeightFalloffRange;
    float4 SourceRadiance;
    float4 ViewportCellCount;
    uint4 PassSlicesSamplesEnabled;
    float4 WaterBounds, WaterSun, WaterIrradiance, WaterWaveA, WaterWaveB;
};
struct FogVertex
{
    float4 Position [[position]];
};
constant float FogMidpoint = 0.5;
constant float FogMinimumRayExtent = 1.0e-6;
constant float FogRadianceCeiling = 65504.0;

vertex FogVertex FogVertexMain(uint vertexIndex [[vertex_id]])
{
    const float FullscreenExtent = 3.0;
    float2 p = vertexIndex == 0   ? float2(-1.0)
               : vertexIndex == 1 ? float2(FullscreenExtent, -1.0)
                                  : float2(-1.0, FullscreenExtent);
    return {float4(p, 0.0, 1.0)};
}
float3 FogUnproject(float2 pixelUV, float deviceDepth, constant FogParameters& parameters)
{
    // Metal fragment positions and texture rows start at the top-left. Explicit
    // rows consume the host's row-major camera without a matrix transpose.
    float4 clip = float4(pixelUV * float2(2.0, -2.0) + float2(-1.0, 1.0), deviceDepth, 1.0);
    float4 world = float4(dot(parameters.CameraInverseRows[0], clip), dot(parameters.CameraInverseRows[1], clip),
                          dot(parameters.CameraInverseRows[2], clip), dot(parameters.CameraInverseRows[3], clip));
    return world.xyz / world.w;
}

float4 FogBoundaryTransmission(float2 pixelUV, uint boundary, constant FogParameters& parameters,
                               texture2d<float> atlas)
{
    if (boundary == 0)
    {
        return float4(1, 1, 1, 1);
    }
    float2 halfCell = FogMidpoint / parameters.ViewportCellCount.zw;
    float2 packedUV = clamp(pixelUV, halfCell, 1.0 - halfCell);
    packedUV.x = (float(boundary - 1) + packedUV.x) / float(parameters.PassSlicesSamplesEnabled.y);
    constexpr sampler PrefixSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    packedUV.y = (packedUV.y + 1.0) * 0.5;
    return atlas.sample(PrefixSampler, packedUV, level(0.0));
}
float4 FogBoundary(float2 pixelUV, uint boundary, constant FogParameters& parameters, texture2d<float> atlas)
{
    if (boundary == 0)
    {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float2 halfCell = FogMidpoint / parameters.ViewportCellCount.zw;
    float2 packedUV = clamp(pixelUV, halfCell, 1.0 - halfCell);
    packedUV.x = (float(boundary - 1) + packedUV.x) / float(parameters.PassSlicesSamplesEnabled.y);
    constexpr sampler PrefixSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    packedUV.y *= 0.5;
    return atlas.sample(PrefixSampler, packedUV, level(0.0));
}
float3 IntegrateLake(float3 start, float3 surface, float3 background, constant FogParameters& p)
{
    const float4 bounds = p.WaterBounds;
    if (bounds.w <= 0.0)
    {
        return background;
    }
    float distance = length(surface - start);
    float3 direction = (surface - start) / max(distance, 1e-6f);
    if (abs(direction.y) > 1e-5f)
    {
        distance = min(distance, ((direction.y > 0 ? bounds.x : bounds.y) - start.y) / direction.y);
    }
    float a = dot(direction.xz, direction.xz), b = dot(start.xz, direction.xz);
    if (a > 1e-5f)
    {
        distance =
            min(distance, (sqrt(max(0.0f, b * b + a * (bounds.z * bounds.z - dot(start.xz, start.xz)))) - b) / a);
    }
    distance = min(distance, 8.0f / bounds.w);
    if (distance <= 0)
    {
        return background;
    }
    float3 extinction = bounds.w * float3(2.5, 0.83, 0.64);
    float3 light = p.WaterIrradiance.rgb * float3(0.015, 0.075, 0.10);
    float phase = 0.84f * pow(max(0.36f, 1.16f - 0.8f * dot(direction, p.WaterSun.xyz)), -1.5f);
    float3 attenuation = 1, scattering = 0;
    float t = 0, stride = 0.55f;
    while (t < distance)
    {
        float nextT = min(t + stride, distance);
        float3 segmentT = exp(-extinction * (nextT - t));
        float3 point = start + direction * (0.5f * (t + nextT));
        float depth = max(0.0f, bounds.x - point.y), sunDistance = depth / max(p.WaterSun.y, 0.05f);
        float2 footprint = point.xz + sunDistance * p.WaterSun.xz;
        float u = dot(footprint, p.WaterWaveA.xy), v = dot(footprint, p.WaterWaveB.xy);
        float warp = sin(0.43f * u - 0.63f * v + p.WaterWaveA.z - p.WaterWaveB.z);
        float2 pattern = float2(u + p.WaterWaveA.z + 2.1f * sin(v + p.WaterWaveB.z + 0.65f * warp),
                                v + p.WaterWaveB.z - 1.2f * sin(0.63f * u + p.WaterWaveA.z));
        float2 crests = pow(saturate(0.5f + 0.5f * cos(pattern)), float2(16, 12));
        float total = p.WaterWaveA.w + p.WaterWaveB.w;
        float focus =
            mix(1.0f, 0.07f + dot(float2(8.2f * p.WaterWaveA.w, 5.8f * p.WaterWaveB.w), crests) / max(total, 0.01f),
                saturate(1.35f * total) * (1 - exp(-0.65f * depth)));
        scattering +=
            attenuation * (1 - segmentT) * light * (0.045f + phase * focus * exp(-0.85f * bounds.w * sunDistance));
        attenuation *= segmentT;
        t = nextT;
        stride *= 1.06f;
    }
    return attenuation * background + scattering;
}
fragment float4 FogFragmentMain(FogVertex input [[stage_in]], constant FogParameters& parameters [[buffer(0)]],
                                texture2d<float, access::read> scene [[texture(0)]],
                                depth2d<float, access::read> sceneDepth [[texture(1)]],
                                texture2d<float> atlas [[texture(2)]])
{
    uint2 pixel = uint2(input.Position.xy);
    float2 pixelUV = input.Position.xy / parameters.ViewportCellCount.xy;
    float3 start = FogUnproject(pixelUV, 0.0, parameters);
    float rayExtent =
        min(length(FogUnproject(pixelUV, 1.0, parameters) - start), parameters.ExtinctionHeightFalloffRange.w);
    float3 hit = FogUnproject(pixelUV, sceneDepth.read(pixel), parameters);
    float surfaceDistance = length(hit - start);
    float endpoint = clamp(surfaceDistance / max(rayExtent, FogMinimumRayExtent), 0.0, 1.0) *
                     float(parameters.PassSlicesSamplesEnabled.y);
    uint first = uint(endpoint), second = min(first + 1, parameters.PassSlicesSamplesEnabled.y);
    float4 medium = mix(FogBoundary(pixelUV, first, parameters, atlas), FogBoundary(pixelUV, second, parameters, atlas),
                        endpoint - float(first));
    float3 transmittance = (mix(FogBoundaryTransmission(pixelUV, first, parameters, atlas),
                                FogBoundaryTransmission(pixelUV, second, parameters, atlas), endpoint - float(first)))
                               .rgb;
    float4 surface = scene.read(pixel);
    float3 lit = IntegrateLake(start, hit, surface.rgb * transmittance + medium.rgb, parameters);
    return float4(clamp(lit, 0.0, FogRadianceCeiling), surface.a);
}

#else
#include <metal_stdlib>
using namespace metal;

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

// Native Metal direct single scattering and associative transport prefix scan.
// Hillis and Steele, "Data Parallel Algorithms" (1986).
// HG phase convention: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Camera and incident-light paths share RGB extinction. This single-scattering
// estimator includes primary opaque shadows and rectangle emitter quadrature.
constant uint VolumeMaximumLights = 4;
constant uint VolumeMaximumCascades = 4;
struct VolumeMatrix
{
    float4 Rows[4];
};
struct VolumeMedium
{
    VolumeMatrix InverseCamera;
    float4 ExtinctionHeightFalloffRange;
    float4 AmbientSource;
    float4 ViewportGrid;
    uint4 StageSlicesSamplesEnabled;
};
struct VolumeLight
{
    float4 PositionType;
    float4 DirectionIntensity;
    float4 ColorShadow;
    float4 AreaSize;
};
struct VolumeLighting
{
    float4 AlbedoAsymmetry;
    float4 IntensityShadowBias;
    uint4 CountShadowModeIndexStride;
    VolumeMatrix PrimaryCamera;
    VolumeLight Lights[VolumeMaximumLights];
    VolumeMatrix CascadeCameras[VolumeMaximumCascades];
    float4 CascadeEnds;
    float4 CascadeBlendStarts;
    float4 EyeDepthPlane;
    float4 CascadeRangeCount;
    float4 ShadowFilter;
    float4 ShadowEncoding[VolumeMaximumCascades + 1];
    float4 ShadowParameters;
    uint4 ShadowOptions;
    float4 AbsorptionDensity;
    float4 ScatteringModulation;
    float4 EmissionFrequency;
    float4 BoundsMinimum;
    float4 BoundsMaximum;
    uint4 MaterialOptions;
    float4 DensityGrid;
    float4 CloudCoverageWeather; // coverage, weather variation, weather frequency, shape frequency
    float4 CloudDetailProfile;   // erosion frequency/strength, bottom fade end, top fade start
    float4 CloudOffsetSeed;      // world-space field offset XYZ, integer seed
    float4 CloudShape;           // horizontal edge fade, density contrast, reserved
};
static_assert(sizeof(VolumeMedium) == 128, "Medium upload layout mismatch");
static_assert(sizeof(VolumeLighting) == 992, "Lighting upload layout mismatch");
struct VolumeVertex
{
    float4 Position [[position]];
};

constant float VolumePi = 3.14159265358979323846;
constant float VolumeOpticalDepthCeiling = 80.0;
constant float VolumeRayEpsilon = 1.0e-6;
constant float VolumeSquaredLightEpsilon = 1.0e-4;
constant float VolumeProjectionEpsilon = 1.0e-7;
constant float VolumeHalfMaximum = 65504.0;
constant float VolumeParallelThreshold = 0.99;
constant uint VolumeDirectionalType = 0, VolumePointType = 1;
constant uint VolumeSingleShadow = 1, VolumeCascadedShadow = 2;
constant uint VolumeAreaSteps = 2;
constant float VolumeAreaWeight = 1.0 / float(VolumeAreaSteps * VolumeAreaSteps);

vertex VolumeVertex VolumeVertexMain(uint vertexIndex [[vertex_id]])
{
    const float FullscreenEdge = 3.0;
    float2 corner = vertexIndex == 1   ? float2(FullscreenEdge, -1.0)
                    : vertexIndex == 2 ? float2(-1.0, FullscreenEdge)
                                       : float2(-1.0);
    return {float4(corner, 0.0, 1.0)};
}
float4 VolumeTransform(constant VolumeMatrix& matrix, float4 value)
{
    return float4(dot(matrix.Rows[0], value), dot(matrix.Rows[1], value), dot(matrix.Rows[2], value),
                  dot(matrix.Rows[3], value));
}
float3 VolumeDirection(float3 value, float3 fallback)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > VolumeSquaredLightEpsilon ? value * rsqrt(lengthSquared) : fallback;
}
float3 VolumeWorld(float2 uv, float depth, constant VolumeMedium& medium)
{
    // Fragment positions and texture rows have a top-left origin. Explicit row
    // vectors preserve the host matrix layout and canonical [0,1] clip depth.
    float4 clip = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), depth, 1.0);
    float4 world = VolumeTransform(medium.InverseCamera, clip);
    return world.xyz / world.w;
}
float VolumePhase(float3 towardLight, float3 awayFromEye, float asymmetry)
{
    // Physical incoming and outgoing travel are the negatives of both inputs.
    // Their cosine thus peaks at +1 for forward scattering with positive g.
    float cosine = clamp(dot(towardLight, awayFromEye), -1.0, 1.0);
    float denominator = 1.0 + asymmetry * asymmetry - 2.0 * asymmetry * cosine;
    return (1.0 - asymmetry * asymmetry) / (4.0 * VolumePi * denominator * sqrt(denominator));
}
#if defined(EVANS_CLOUD_MOMENTS)
#define MediumShadowTexture texture2d<float, access::read>
float ReadMediumDepth(MediumShadowTexture image, uint2 pixel)
{
    return image.read(pixel).r;
}
#else
#define MediumShadowTexture depth2d<float, access::read>
float ReadMediumDepth(MediumShadowTexture image, uint2 pixel)
{
    return image.read(pixel);
}
#endif

#if defined(EVANS_CLOUD_MOMENTS)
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
float VarianceMap(texture2d<float, access::read> image, uint projectionIndex, float4 clip, float comparisonBias,
                  constant VolumeLighting& lighting)
{
    const float ProjectionTolerance = 1.0e-7;
    if ((lighting.ShadowOptions.x & (1u << projectionIndex)) == 0u || clip.w <= ProjectionTolerance)
    {
        return 1.0;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 || any(uv < 0.0) || any(uv > 1.0))
    {
        return 1.0;
    }
    float depth = dot(lighting.ShadowEncoding[projectionIndex].xyz, float3(clip.zw, 1.0));
    float4 moments = BilinearMoments(image, uv);
    return MomentShadowVisibility(moments, depth - comparisonBias, lighting.ShadowParameters.x,
                                  lighting.ShadowParameters.y, lighting.ShadowEncoding[projectionIndex].w);
}

#else
constant float PCSSPi = 3.14159265358979323846;
constant float PCSSProjectionTolerance = 1.0e-7;
constant float PCSSMapFractionLimit = 0.25;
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
float ReadComparison(MediumShadowTexture image, int2 pixel, float receiver)
{
    if (any(pixel < int2(0)) || any(pixel >= int2(image.get_width(), image.get_height())))
    {
        return 1.0;
    }
    return receiver <= ReadMediumDepth(image, uint2(pixel)) ? 1.0 : 0.0;
}
float FilterComparison(MediumShadowTexture image, float2 uv, float receiver)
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
float PcssMap(MediumShadowTexture image, uint projectionIndex, float4 clip, float comparisonBias,
              constant VolumeLighting& lighting)
{
    if ((lighting.ShadowOptions.z & (1u << projectionIndex)) == 0u || clip.w <= PCSSProjectionTolerance)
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
    float4 metric = lighting.ShadowEncoding[projectionIndex];
    bool finiteProjector = metric.x > 0.0;
    float emitter = finiteProjector ? lighting.ShadowParameters.x : lighting.ShadowParameters.y;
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
    float2 searchRadius = CapShadowFootprint(searchWidth / metric.zw, dimensions, lighting.ShadowParameters.z);
    float distanceSum = 0.0;
    uint blockerCount = 0;
    for (uint sampleIndex = 0; sampleIndex < lighting.ShadowOptions.x; ++sampleIndex)
    {
        float2 uv = coordinate + SearchDiskPoint(sampleIndex, lighting.ShadowOptions.x) * searchRadius;
        int2 pixel = int2(floor(uv * float2(dimensions)));
        if (any(pixel < int2(0)) || any(pixel >= int2(dimensions)))
        {
            continue;
        }
        float blockerDepth = ReadMediumDepth(image, uint2(pixel));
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
    float2 filterRadius = CapShadowFootprint(width / metric.zw, dimensions, lighting.ShadowParameters.w);
    float sum = 0.0;
    for (uint sampleIndex = 0; sampleIndex < lighting.ShadowOptions.y; ++sampleIndex)
    {
        sum += FilterComparison(
            image, coordinate + SearchDiskPoint(sampleIndex, lighting.ShadowOptions.y) * filterRadius, comparisonDepth);
    }
    return sum / float(lighting.ShadowOptions.y);
}

#endif
float VolumeCompare(MediumShadowTexture image, int2 pixel, float receiver)
{
    int2 extent = int2(image.get_width(), image.get_height());
    if (any(pixel < int2(0)) || any(pixel >= extent))
    {
        return 1.0;
    }
    return receiver <= ReadMediumDepth(image, uint2(pixel)) ? 1.0 : 0.0;
}
float VolumeBilinearComparison(MediumShadowTexture image, float2 uv, float receiver)
{
    float2 location = uv * float2(image.get_width(), image.get_height()) - 0.5;
    int2 corner = int2(floor(location));
    float2 weight = fract(location);
    float firstRow =
        mix(VolumeCompare(image, corner, receiver), VolumeCompare(image, corner + int2(1, 0), receiver), weight.x);
    float secondRow = mix(VolumeCompare(image, corner + int2(0, 1), receiver),
                          VolumeCompare(image, corner + int2(1, 1), receiver), weight.x);
    return mix(firstRow, secondRow, weight.y);
}
float VolumeShadowMap(MediumShadowTexture image, float4 clip, uint projection, constant VolumeLighting& lighting)
{
#if defined(EVANS_CLOUD_MOMENTS)
    return VarianceMap(image, projection, clip, lighting.IntensityShadowBias.y, lighting);
#else
    const uint SoftShadowMode = 2;
    if (lighting.MaterialOptions.y == SoftShadowMode)
    {
        return PcssMap(image, projection, clip, lighting.IntensityShadowBias.y, lighting);
    }
    if (clip.w <= VolumeProjectionEpsilon)
    {
        return 1.0;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 || any(uv < float2(0.0)) || any(uv > float2(1.0)))
    {
        return 1.0;
    }
    int2 extent = int2(image.get_width(), image.get_height());
    float receiver = projected.z - lighting.IntensityShadowBias.y;
    int radius = int(lighting.ShadowFilter.x);
    if (radius == 0)
    {
        return VolumeCompare(image, min(int2(uv * float2(extent)), extent - 1), receiver);
    }
    float visibility = 0.0;
    for (int row = -radius; row <= radius; ++row)
    {
        for (int column = -radius; column <= radius; ++column)
        {
            visibility += VolumeBilinearComparison(image, uv + float2(column, row) / float2(extent), receiver);
        }
    }
    return visibility / lighting.ShadowFilter.y;
#endif
}
float VolumeCascade(uint index, float3 world, constant VolumeLighting& lighting, MediumShadowTexture first,
                    MediumShadowTexture second, MediumShadowTexture third, MediumShadowTexture fourth)
{
    float4 clip = VolumeTransform(lighting.CascadeCameras[index], float4(world, 1.0));
    if (index == 0)
    {
        return VolumeShadowMap(first, clip, index + 1, lighting);
    }
    if (index == 1)
    {
        return VolumeShadowMap(second, clip, index + 1, lighting);
    }
    if (index == 2)
    {
        return VolumeShadowMap(third, clip, index + 1, lighting);
    }
    return VolumeShadowMap(fourth, clip, index + 1, lighting);
}
// Virtual depth and page directory share the exclusive cascade slots.
// Each PCF corner resolves its own page or pinned coarse ancestor.
#include "VirtualShadowVolume.metal"

float VolumeVisibility(float3 world, constant VolumeLighting& lighting, constant VolumeMedium& medium,
                       MediumShadowTexture primary, MediumShadowTexture first, MediumShadowTexture second,
                       MediumShadowTexture third, MediumShadowTexture fourth,
                       texture2d<uint, access::read> shadowRayImage)
{
    if (ShadowRayEnabled(shadowRayImage))
    {
        return 1.0;
    }
    if (lighting.ShadowFilter.z != 0 && lighting.CountShadowModeIndexStride.y != 0)
    {
        return VirtualVisibility(world, lighting.IntensityShadowBias.y, lighting, medium, first, second);
    }
    uint mode = lighting.CountShadowModeIndexStride.y;
    if (mode == VolumeSingleShadow)
    {
        return VolumeShadowMap(primary, VolumeTransform(lighting.PrimaryCamera, float4(world, 1.0)), 0, lighting);
    }
    if (mode != VolumeCascadedShadow)
    {
        return 1.0;
    }
    float eyeDepth = dot(lighting.EyeDepthPlane, float4(world, 1.0));
    if (eyeDepth < lighting.CascadeRangeCount.x || eyeDepth > lighting.CascadeRangeCount.y)
    {
        return 1.0;
    }
    uint cascade = 0, count = uint(lighting.CascadeRangeCount.z);
    while (cascade + 1 < count && eyeDepth > lighting.CascadeEnds[cascade])
    {
        ++cascade;
    }
    float visibility = VolumeCascade(cascade, world, lighting, first, second, third, fourth);
    if (cascade + 1 < count && eyeDepth > lighting.CascadeBlendStarts[cascade])
    {
        float overlap = max(lighting.CascadeEnds[cascade] - lighting.CascadeBlendStarts[cascade], VolumeRayEpsilon);
        float blend = saturate((eyeDepth - lighting.CascadeBlendStarts[cascade]) / overlap);
        visibility = mix(visibility, VolumeCascade(cascade + 1, world, lighting, first, second, third, fourth), blend);
    }
    return visibility;
}
float2 VolumeBounds(float3 origin, float3 direction, float limit, constant VolumeLighting& lighting)
{
    const float ParallelTolerance = 1.0e-8;
    float enter = 0.0, leave = limit;
    for (uint axis = 0; axis < 3; ++axis)
    {
        if (abs(direction[axis]) < ParallelTolerance)
        {
            if (origin[axis] < lighting.BoundsMinimum[axis] || origin[axis] > lighting.BoundsMaximum[axis])
            {
                return float2(0.0);
            }
        }
        else
        {
            float first = (lighting.BoundsMinimum[axis] - origin[axis]) / direction[axis];
            float last = (lighting.BoundsMaximum[axis] - origin[axis]) / direction[axis];
            enter = max(enter, min(first, last));
            leave = min(leave, max(first, last));
        }
    }
    return leave > enter ? float2(enter, leave) : float2(0.0);
}
// Procedural weather, vertical shaping and cellular erosion create a cloud layer.
// Schneider/Vos, The Real-Time Volumetric Cloudscapes of Horizon Zero Dawn (2015).
// Independent Metal value-noise octaves replace authored noise/weather textures.
// PCG3D permutation: Jarzynski/Olano, Hash Functions for GPU Rendering (2020).
// https://jcgt.org/published/0009/03/02/
float3 CloudFeaturePoint(int3 cell, uint seed)
{
    constexpr uint LcgScale = 1664525u, LcgOffset = 1013904223u;
    constexpr uint MixingShift = 16u, FloatFractionMask = 0x00ffffffu;
    constexpr float UnitFraction = 1.0f / 16777216.0f;
    uint3 bits = as_type<uint3>(cell) + seed;
    bits = bits * LcgScale + LcgOffset;
    bits.x += bits.y * bits.z;
    bits.y += bits.z * bits.x;
    bits.z += bits.x * bits.y;
    bits ^= bits >> MixingShift;
    bits.x += bits.y * bits.z;
    bits.y += bits.z * bits.x;
    bits.z += bits.x * bits.y;
    return float3(bits & FloatFractionMask) * UnitFraction;
}
float CloudInterpolatedValue(float3 position, uint seed)
{
    constexpr float CubicWeight = 3.0f;
    constexpr uint CornersPerCube = 8;
    int3 base = int3(floor(position));
    float3 f = fract(position), weight = f * f * (CubicWeight - 2.0f * f);
    float result = 0.0f;
    for (uint corner = 0; corner < CornersPerCube; ++corner)
    {
        uint3 offset = uint3(corner & 1u, (corner >> 1u) & 1u, (corner >> 2u) & 1u);
        float3 blend = mix(1.0f - weight, weight, float3(offset));
        result += blend.x * blend.y * blend.z * CloudFeaturePoint(base + int3(offset), seed).x;
    }
    return result;
}
float CloudFractalValue(float3 position, uint seed)
{
    constexpr uint LayerCount = 3;
    constexpr float FrequencyMultiplier = 2.0f, AmplitudeMultiplier = 0.5f;
    float amplitude = 1.0f, total = 0.0f, normalization = 0.0f;
    for (uint layer = 0; layer < LayerCount; ++layer)
    {
        total += amplitude * CloudInterpolatedValue(position, seed);
        normalization += amplitude;
        amplitude *= AmplitudeMultiplier;
        position *= FrequencyMultiplier;
    }
    return total / normalization;
}
float CloudNearestFeature(float3 position, uint seed)
{
    constexpr float CubeDiagonalSquared = 3.0f;
    int3 center = int3(floor(position));
    float3 local = fract(position);
    float nearest = CubeDiagonalSquared;
    for (int row = -1; row <= 1; ++row)
    {
        for (int depth = -1; depth <= 1; ++depth)
        {
            for (int column = -1; column <= 1; ++column)
            {
                int3 neighbor = int3(column, row, depth);
                float3 delta = float3(neighbor) + CloudFeaturePoint(center + neighbor, seed) - local;
                nearest = min(nearest, dot(delta, delta));
            }
        }
    }
    return saturate(sqrt(nearest));
}
float ReadDensityVoxel(int3 cell, constant VolumeLighting& lighting, texture2d<float, access::read> densityImage)
{
    int3 dimensions = int3(lighting.DensityGrid.xyz);
    if (any(cell < int3(0)) || any(cell >= dimensions))
    {
        return 0.0;
    }
    int columns = int(lighting.DensityGrid.w);
    uint2 address = uint2(int2(cell.z % columns, cell.z / columns) * dimensions.xy + cell.xy);
    constexpr float ByteMaximum = 255.0;
    constexpr uint BitsPerByte = 8;
    uint4 bytes = uint4(round(densityImage.read(address) * ByteMaximum));
    uint bits = bytes.x | (bytes.y << BitsPerByte) | (bytes.z << (2 * BitsPerByte)) | (bytes.w << (3 * BitsPerByte));
    return as_type<float>(bits);
}
float ReadDensityGrid(float3 world, constant VolumeLighting& lighting, texture2d<float, access::read> densityImage)
{
    // Filtering RGBA bytes would corrupt the float. Decode each corner first.
    float3 position = (world - lighting.BoundsMinimum.xyz) / (lighting.BoundsMaximum.xyz - lighting.BoundsMinimum.xyz) *
                          lighting.DensityGrid.xyz -
                      0.5;
    int3 base = int3(floor(position));
    float3 blend = position - float3(base);
    float density = 0.0;
    for (uint corner = 0; corner < 8; ++corner)
    {
        int3 offset = int3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
        float3 weight = mix(1.0 - blend, blend, float3(offset));
        density += ReadDensityVoxel(base + offset, lighting, densityImage) * weight.x * weight.y * weight.z;
    }
    return density * lighting.AbsorptionDensity.w;
}
float VolumeDensity(float3 world, constant VolumeLighting& lighting, texture2d<float, access::read> densityImage)
{
    if (lighting.DensityGrid.x > 0.0)
    {
        return ReadDensityGrid(world + lighting.CloudOffsetSeed.xyz, lighting, densityImage);
    }
    constexpr float MinimumCoverage = 1.0e-4f;
    float3 box = (world - lighting.BoundsMinimum.xyz) / (lighting.BoundsMaximum.xyz - lighting.BoundsMinimum.xyz);
    float profile = smoothstep(0.0f, lighting.CloudDetailProfile.z, box.y) *
                    (1.0f - smoothstep(lighting.CloudDetailProfile.w, 1.0f, box.y));
    float edge = min(min(box.x, 1.0f - box.x), min(box.z, 1.0f - box.z));
    profile *= smoothstep(0.0f, lighting.CloudShape.x, edge);
    float result = 0.0f;
    if (profile > 0.0f && lighting.CloudCoverageWeather.x > 0.0f)
    {
        float3 p = world - lighting.BoundsMinimum.xyz + lighting.CloudOffsetSeed.xyz;
        uint seed = uint(lighting.CloudOffsetSeed.w);
        float weather = CloudFractalValue(float3(p.x, 0.0f, p.z) * lighting.CloudCoverageWeather.z, seed);
        float coverage =
            saturate(lighting.CloudCoverageWeather.x + lighting.CloudCoverageWeather.y * (weather * 2.0f - 1.0f));
        float shape = saturate((CloudFractalValue(p * lighting.CloudCoverageWeather.w, seed) - (1.0f - coverage)) /
                               max(coverage, MinimumCoverage));
        if (shape > 0.0f && lighting.CloudDetailProfile.y > 0.0f)
        {
            shape = saturate(shape - (1.0f - shape) * lighting.CloudDetailProfile.y *
                                         CloudNearestFeature(p * lighting.CloudDetailProfile.x, seed));
        }
        result = lighting.AbsorptionDensity.w * pow(saturate(shape * profile), lighting.CloudShape.y);
    }
    return result;
}
float3 VolumeIncidentTransmission(float3 world, float3 towardLight, float distance, constant VolumeLighting& lighting,
                                  texture2d<float, access::read> densityImage)
{
    float2 segment = VolumeBounds(world, towardLight, distance, lighting);
    float integratedDensity = 0.0;
    if (segment.y > segment.x && lighting.AbsorptionDensity.w > 0.0)
    {
        integratedDensity = 0.0;
        float spacing = (segment.y - segment.x) / float(lighting.MaterialOptions.x);
        for (uint index = 0; index < lighting.MaterialOptions.x; ++index)
        {
            integratedDensity +=
                spacing * VolumeDensity(world + towardLight * (segment.x + (float(index) + 0.5) * spacing), lighting,
                                        densityImage);
        }
    }
    float3 extinction = lighting.AbsorptionDensity.rgb + lighting.ScatteringModulation.rgb;
    return exp(-min(extinction * integratedDensity, float3(VolumeOpticalDepthCeiling)));
}
float3 VolumeEmitter(VolumeLight light, float3 world, float3 cameraRay, constant VolumeLighting& lighting,
                     texture2d<float, access::read> densityImage)
{
    uint type = uint(light.PositionType.w);
    bool directional = type == VolumeDirectionalType,
         rectangle = type != VolumeDirectionalType && (type != VolumePointType && int(type) != 3);
    float3 normal = VolumeDirection(light.DirectionIntensity.xyz, float3(0.0, 1.0, 0.0));
    float3 tangent = float3(0.0), bitangent = float3(0.0);
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0, StratumCenter = 0.5;
    uint grid = 1;
    if (rectangle)
    {
        float3 helper = abs(normal.y) < VolumeParallelThreshold ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        tangent = normalize(cross(helper, normal));
        bitangent = cross(normal, tangent);
        grid = light.AreaSize.w > 0.0 ? uint(clamp(light.AreaSize.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                      : VolumeAreaSteps;
    }
    float3 integral = float3(0.0);
    // All light kinds use one density transport call with explicit MSL texture
    // arguments, avoiding three copies of the nested march after inlining.
    for (uint sampleIndex = 0; sampleIndex < grid * grid; ++sampleIndex)
    {
        float3 towardLight = normal;
        float distance = length(lighting.BoundsMaximum.xyz - lighting.BoundsMinimum.xyz), weight = 1.0;
        if (!directional)
        {
            float2 offset =
                ((float2(sampleIndex % grid, sampleIndex / grid) + StratumCenter) / float(grid) - StratumCenter) *
                light.AreaSize.xy;
            float3 delta = light.PositionType.xyz + tangent * offset.x + bitangent * offset.y - world;
            towardLight = VolumeDirection(delta, rectangle ? -normal : normal);
            distance = length(delta);
            weight = (LightRangeWindow(delta, light.AreaSize.z) *
                      SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                     max(dot(delta, delta), VolumeSquaredLightEpsilon);
            if (rectangle)
            {
                weight *=
                    light.AreaSize.x * light.AreaSize.y * saturate(dot(normal, -towardLight)) / float(grid * grid);
            }
        }
        integral += weight * VolumePhase(towardLight, cameraRay, lighting.AlbedoAsymmetry.w) *
                    VolumeIncidentTransmission(world, towardLight, distance, lighting, densityImage);
    }
    return integral;
}
float3 VolumeSource(constant ShadowAtlasBlock& atlas, float3 world, float3 cameraRay, constant VolumeMedium& medium,
                    constant VolumeLighting& lighting, device const VolumeLight* sceneLights,
                    MediumShadowTexture primary, MediumShadowTexture first, MediumShadowTexture second,
                    MediumShadowTexture third, MediumShadowTexture fourth, texture2d<uint, access::read> shadowRayImage,
                    texture2d<float, access::read> densityImage)
{
    float3 irradiance = medium.AmbientSource.rgb;
    if (lighting.IntensityShadowBias.x > 0.0)
    {
        float visibility =
            VolumeVisibility(world, lighting, medium, primary, first, second, third, fourth, shadowRayImage);
        for (uint index = 0; index < lighting.CountShadowModeIndexStride.x; ++index)
        {
            VolumeLight light;
            if (lighting.IntensityShadowBias.z != 0.0)
            {
                light = sceneLights[index];
            }
            else
            {
                light = lighting.Lights[index];
            }
            float3 radiance = min(light.ColorShadow.rgb, float3(VolumeHalfMaximum)) *
                              min(light.DirectionIntensity.w, VolumeHalfMaximum);
            if (!any(radiance > 0.0f))
            {
                continue;
            }
            float3 rayToward =
                uint(light.PositionType.w) == 0u ? light.DirectionIntensity.xyz : light.PositionType.xyz - world;
            float shadow = lighting.CountShadowModeIndexStride.y != 0 && index == lighting.CountShadowModeIndexStride.z
                               ? (ShadowRayEnabled(shadowRayImage)
                                      ? ShadowRayVisibility(world, float3(0), rayToward, shadowRayImage)
                                      : visibility)
                               : 1.0;
            if (light.ColorShadow.w > 1.5)
            {
                shadow = AtlasVisibility(atlas, primary, light.ColorShadow.w, world, 0.0001);
            }
            if (shadow <= 0.0f)
            {
                continue;
            }
            irradiance += lighting.IntensityShadowBias.x * radiance *
                          VolumeEmitter(light, world, cameraRay, lighting, densityImage) * shadow;
        }
    }
    return lighting.EmissionFrequency.rgb + lighting.ScatteringModulation.rgb * irradiance;
}
float3 VolumeSourceIntegral(float3 extinction, float distance)
{
    const float SeriesLimit = 1.0e-3, DivisionFloor = 1.0e-20, QuadraticDenominator = 6.0;
    float3 tau = extinction * distance;
    float3 series = distance * (1.0 - tau * 0.5 + tau * tau / QuadraticDenominator);
    float3 analytic =
        (1.0 - exp(-min(tau, float3(VolumeOpticalDepthCeiling)))) / max(extinction, float3(DivisionFloor));
    return select(analytic, series, tau < SeriesLimit);
}
float4 VolumeSegment(constant ShadowAtlasBlock& atlas, uint2 pixel, constant VolumeMedium& medium,
                     constant VolumeLighting& lighting, device const VolumeLight* sceneLights,
                     MediumShadowTexture primary, MediumShadowTexture first, MediumShadowTexture second,
                     MediumShadowTexture third, MediumShadowTexture fourth,
                     texture2d<uint, access::read> shadowRayImage, texture2d<float, access::read> densityImage)
{
    uint columns = uint(medium.ViewportGrid.z), rows = uint(medium.ViewportGrid.w), slice = pixel.x / columns;
    bool transmissionPlane = pixel.y >= rows;
    float2 uv = (float2(pixel.x % columns, pixel.y % rows) + 0.5) / medium.ViewportGrid.zw;
    float3 origin = VolumeWorld(uv, 0.0, medium), ray = VolumeWorld(uv, 1.0, medium) - origin;
    float lengthToFar = max(length(ray), VolumeRayEpsilon),
          extent = min(lengthToFar, medium.ExtinctionHeightFalloffRange.w);
    float3 direction = ray / lengthToFar;
    float2 segment = VolumeBounds(origin, direction, extent, lighting);
    if (medium.AmbientSource.w > 0.0)
    {
        segment = float2(0.0, extent);
    }
    float sliceLength = extent / float(medium.StageSlicesSamplesEnabled.y);
    segment.x = max(segment.x, float(slice) * sliceLength);
    segment.y = min(segment.y, float(slice + 1) * sliceLength);
    float3 radiance = float3(0.0), transmission = float3(1.0);
    if (segment.y > segment.x)
    {
        float spacing = (segment.y - segment.x) / float(medium.StageSlicesSamplesEnabled.z);
        for (uint index = 0; index < medium.StageSlicesSamplesEnabled.z; ++index)
        {
            float3 world = origin + direction * (segment.x + (float(index) + 0.5) * spacing);
            float density = VolumeDensity(world, lighting, densityImage);
            float atmosphere = 0.0;
            if (medium.AmbientSource.w > 0.0 && medium.ExtinctionHeightFalloffRange.x > 0.0)
            {
                atmosphere = medium.ExtinctionHeightFalloffRange.x;
                if (medium.AmbientSource.w > 1.5 && medium.AmbientSource.w < 2.5)
                {
                    atmosphere *= exp(-min(medium.ExtinctionHeightFalloffRange.z *
                                               max(world.y - medium.ExtinctionHeightFalloffRange.y, 0.0),
                                           80.0));
                }
                if (medium.AmbientSource.w > 2.5)
                {
                    float midpoint = segment.x + (float(index) + 0.5) * spacing;
                    float firstT =
                        max(1.0 - (midpoint - spacing * 0.5) / medium.ExtinctionHeightFalloffRange.w, 0.00001);
                    float lastT =
                        max(1.0 - (midpoint + spacing * 0.5) / medium.ExtinctionHeightFalloffRange.w, 0.00001);
                    atmosphere = log(firstT / lastT) / max(spacing, 0.00001);
                }
            }
            density += atmosphere;
            float3 sigmaT = density * (lighting.AbsorptionDensity.rgb + lighting.ScatteringModulation.rgb);
            if (!transmissionPlane && density > 0.0)
            {
                radiance += transmission * density *
                            VolumeSource(atlas, world, direction, medium, lighting, sceneLights, primary, first, second,
                                         third, fourth, shadowRayImage, densityImage) *
                            VolumeSourceIntegral(sigmaT, spacing);
            }
            transmission *= exp(-min(sigmaT * spacing, float3(VolumeOpticalDepthCeiling)));
        }
    }
    return float4(transmissionPlane ? transmission : radiance, 1.0);
}
float4 VolumePrefix(uint2 pixel, constant VolumeMedium& medium, constant VolumeLighting& lighting,
                    texture2d<float, access::read> previous)
{
    uint columns = uint(medium.ViewportGrid.z), rows = uint(medium.ViewportGrid.w), slice = pixel.x / columns;
    uint stride = lighting.CountShadowModeIndexStride.w;
    float3 result = previous.read(pixel).rgb;
    if (slice >= stride)
    {
        uint2 leftPixel = pixel - uint2(stride * columns, 0);
        float3 left = previous.read(leftPixel).rgb;
        if (pixel.y >= rows)
        {
            result *= left;
        }
        else
        {
            result = left + previous.read(leftPixel + uint2(0, rows)).rgb * result;
        }
    }
    if (stride * 2 >= medium.StageSlicesSamplesEnabled.y)
    {
        result = min(result, float3(VolumeHalfMaximum));
    }
    return float4(result, 1.0);
}
fragment float4 VolumeFragmentMain(constant ShadowAtlasBlock& atlas [[buffer(13)]], VolumeVertex input [[stage_in]],
                                   constant VolumeMedium& medium [[buffer(0)]],
                                   constant VolumeLighting& lighting [[buffer(1)]],
                                   device const VolumeLight* sceneLights
                                   [[buffer(8)]], // Complete scene; no opaque-depth list.
                                   texture2d<float, access::read> previous [[texture(0)]],
                                   MediumShadowTexture primary [[texture(1)]], MediumShadowTexture first [[texture(2)]],
                                   MediumShadowTexture second [[texture(3)]], MediumShadowTexture third [[texture(4)]],
                                   MediumShadowTexture fourth [[texture(5)]],
                                   texture2d<uint, access::read> shadowRayImage [[texture(20)]],
                                   texture2d<float, access::read> densityImage [[texture(6)]])
{
    uint2 pixel = uint2(input.Position.xy);
    if (lighting.CountShadowModeIndexStride.w == 0)
    {
        return VolumeSegment(atlas, pixel, medium, lighting, sceneLights, primary, first, second, third, fourth,
                             shadowRayImage, densityImage);
    }
    return VolumePrefix(pixel, medium, lighting, previous);
}

#endif
