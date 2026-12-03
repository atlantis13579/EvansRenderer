
#include "ShadowAtlasReceiver.hlsli"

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

#include "ShadowRayQuery.hlsli"

// Independent DX12 procedural cloud transport and opaque composition.
// Pharr, Jakob and Humphreys, PBRT v4, Volume Scattering and Equation of Transfer.
// https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance
// EVANS_CLOUD_COMPOSITE selects the resolved-scene consumer of paired S.rgb/T.rgb planes.
#if defined(EVANS_CLOUD_COMPOSITE)
cbuffer VolumeParameters : register(b4)
{
    row_major float4x4 InverseRasterCamera;
    float4 HeightMedium; // base extinction, base height, falloff, ray-distance cap
    float4 AmbientSource;
    float4 ViewAndGridSize;
    uint4 VolumeControl; // phase, endpoint count, samples per interval, enabled
    float4 WaterBounds, WaterSun, WaterIrradiance, WaterWaveA, WaterWaveB;
};
Texture2D<float4> OpaqueRadiance : register(t0);
Texture2D<float> OpaqueDepth : register(t1);
Texture2D<float4> IntegratedVolume : register(t14);
SamplerState VolumeClampSampler : register(s1);

static const uint VolumeIntegrationPhase = 0;
static const float RayLengthFloor = 1.0e-6f;
static const float HalfFloatRadianceLimit = 65504.0f;

float4 VSMain(uint vertexId : SV_VertexID) : SV_POSITION
{
    const float2 corners[3] = {float2(-1, 1), float2(3, 1), float2(-1, -3)};
    return float4(corners[vertexId], 0, 1);
}
float3 UnprojectPoint(float2 screenUV, float depth)
{
    float2 ndc = float2(screenUV.x * 2 - 1, 1 - screenUV.y * 2);
    float4 homogeneousPoint = mul(InverseRasterCamera, float4(ndc, depth, 1));
    return homogeneousPoint.xyz / homogeneousPoint.w;
}
struct VolumeRay
{
    float3 Origin;
    float3 Direction;
    float Distance;
};
VolumeRay CameraRay(float2 uv)
{
    VolumeRay ray;
    ray.Origin = UnprojectPoint(uv, 0);
    float3 delta = UnprojectPoint(uv, 1) - ray.Origin;
    float lengthToFar = max(length(delta), RayLengthFloor);
    ray.Direction = delta / lengthToFar;
    ray.Distance = min(lengthToFar, HeightMedium.w);
    return ray;
}

float4 ReadPrefixTransmission(float2 uv, uint boundary)
{
    if (boundary == 0)
    {
        return float4(1, 1, 1, 1);
    }
    float2 gridPosition = clamp(uv * ViewAndGridSize.zw, 0.5f, ViewAndGridSize.zw - 0.5f);
    gridPosition.x += float(boundary - 1) * ViewAndGridSize.z;
    float2 atlasSize = ViewAndGridSize.zw * float2(VolumeControl.y, 1);
    gridPosition.y = (gridPosition.y + atlasSize.y) * 0.5;
    return IntegratedVolume.SampleLevel(VolumeClampSampler, gridPosition / atlasSize, 0);
}
float4 ReadPrefix(float2 uv, uint boundary)
{
    if (boundary == 0)
    {
        return float4(0, 0, 0, 1);
    }
    float2 gridPosition = clamp(uv * ViewAndGridSize.zw, 0.5f, ViewAndGridSize.zw - 0.5f);
    gridPosition.x += float(boundary - 1) * ViewAndGridSize.z;
    float2 atlasSize = ViewAndGridSize.zw * float2(VolumeControl.y, 1);
    gridPosition.y *= 0.5;
    return IntegratedVolume.SampleLevel(VolumeClampSampler, gridPosition / atlasSize, 0);
}
float3 SubmergedRadiance(VolumeRay view, float distance, float3 incident)
{
    if (WaterBounds.w <= 0)
    {
        return incident;
    }
    const float3 d = view.Direction, start = view.Origin;
    if (abs(d.y) > 1e-5)
    {
        distance = min(distance, ((d.y > 0 ? WaterBounds.x : WaterBounds.y) - start.y) / d.y);
    }
    float a = dot(d.xz, d.xz), b = dot(start.xz, d.xz);
    if (a > 1e-5)
    {
        distance = min(distance,
                       (sqrt(max(0, b * b + a * (WaterBounds.z * WaterBounds.z - dot(start.xz, start.xz)))) - b) / a);
    }
    distance = min(distance, 8 / WaterBounds.w);
    if (distance <= 0)
    {
        return incident;
    }
    float3 extinction = WaterBounds.w * float3(2.5, 0.83, 0.64);
    float phase = 0.84 * pow(max(0.36, 1.16 - 0.8 * dot(d, WaterSun.xyz)), -1.5);
    float3 energy = WaterIrradiance.rgb * float3(0.015, 0.075, 0.10);
    float3 scattered = 0, throughput = 1;
    float t = 0, stride = 0.55;
    [loop] while (t < distance)
    {
        float endT = min(distance, t + stride);
        float3 attenuation = exp(-extinction * (endT - t));
        float3 samplePosition = start + d * (0.5 * (t + endT));
        float depth = max(0, WaterBounds.x - samplePosition.y), sunPath = depth / max(0.05, WaterSun.y);
        float2 footprint = samplePosition.xz + WaterSun.xz * sunPath;
        float u = dot(WaterWaveA.xy, footprint), v = dot(WaterWaveB.xy, footprint);
        float warp = sin(0.43 * u - 0.63 * v + WaterWaveA.z - WaterWaveB.z);
        float crest = pow(saturate(0.5 + 0.5 * cos(u + WaterWaveA.z + 2.1 * sin(v + WaterWaveB.z + 0.65 * warp))), 16);
        float crossCrest = pow(saturate(0.5 + 0.5 * cos(v + WaterWaveB.z - 1.2 * sin(0.63 * u + WaterWaveA.z))), 12);
        float total = WaterWaveA.w + WaterWaveB.w;
        float focus = lerp(1, 0.07 + (8.2 * WaterWaveA.w * crest + 5.8 * WaterWaveB.w * crossCrest) / max(total, 0.01),
                           saturate(1.35 * total) * (1 - exp(-0.65 * depth)));
        float3 source = energy * (0.045 + phase * focus * exp(-0.85 * WaterBounds.w * sunPath));
        scattered += throughput * (1 - attenuation) * source;
        throughput *= attenuation;
        t = endT;
        stride *= 1.06;
    }
    return scattered + throughput * incident;
}
float4 ResolveOpaque(uint2 pixel, float2 uv)
{
    VolumeRay ray = CameraRay(uv);
    float3 surfacePoint = UnprojectPoint(uv, OpaqueDepth.Load(int3(pixel, 0)));
    float distanceFraction = saturate(length(surfacePoint - ray.Origin) / max(ray.Distance, RayLengthFloor));
    float slicePosition = distanceFraction * VolumeControl.y;
    uint first = (uint)slicePosition;
    uint second = min(first + 1, VolumeControl.y);
    float4 transport = lerp(ReadPrefix(uv, first), ReadPrefix(uv, second), slicePosition - first);
    float3 transmittance =
        (lerp(ReadPrefixTransmission(uv, first), ReadPrefixTransmission(uv, second), slicePosition - first)).rgb;
    float4 surface = OpaqueRadiance.Load(int3(pixel, 0));
    float3 lit = SubmergedRadiance(ray, length(surfacePoint - ray.Origin), surface.rgb * transmittance + transport.rgb);
    return float4(clamp(lit, 0, HalfFloatRadianceLimit), surface.a);
}
float4 PSMain(float4 rasterPosition : SV_POSITION) : SV_TARGET
{
    uint2 pixel = (uint2)rasterPosition.xy;
    return ResolveOpaque(pixel, rasterPosition.xy / ViewAndGridSize.xy);
}

#else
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

// Native DX12 RGB procedural cloud transport in a finite density field;
// an ordered inclusive scan composes affine radiance/transmittance operators.
// Hillis and Steele, "Data Parallel Algorithms" (1986).
// HG phase conventions: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Primary opaque shadows and incident-light extinction are included.
// Multiple scattering is omitted. Rectangle emitters use finite quadrature.
cbuffer MediumRoot : register(b0)
{
    row_major float4x4 InverseCamera;
    float4 Density; // Extinction, base height, height falloff, maximum distance.
    float4 AmbientRadiance;
    float4 ViewAndGrid; // Viewport width/height, grid width/height.
    uint4 Integration;  // Consumer pass, depth slices, samples per slice, enabled.
};
struct SceneLight
{
    float4 PositionKind;
    float4 DirectionPower;
    float4 ColorShadow;
    float4 RectangleSize;
};
// Full scene lights include emitters affecting points before the opaque surface.
StructuredBuffer<SceneLight> VolumeSceneLights : register(t16);
static const uint LightLimit = 4;
static const uint CascadeLimit = 4;
cbuffer LightUpload : register(b1)
{
    float4 AlbedoAsymmetry;
    float4 LightScaleBias;
    uint4 Dispatch; // Light count, shadow mode, shadow light index, scan stride.
    row_major float4x4 ShadowCamera;
    SceneLight SceneLights[LightLimit];
    row_major float4x4 CascadeCameras[CascadeLimit];
    float4 CascadeEnds;
    float4 CascadeBlendBegin;
    float4 CameraDepthPlane;
    float4 CascadeRangeCount;
    float4 Filter; // Radius, tap count, receiver bias, normal bias.
    float4 MediumShadowEncoding[CascadeLimit + 1];
    float4 MediumShadowParameters;
    uint4 MediumShadowOptions;
    float4 AbsorptionScale;
    float4 ScatteringVariation;
    float4 EmissiveFrequency;
    float4 MediumLow;
    float4 MediumHigh;
    uint4 MediumControl;
    float4 DensityLayout;
    float4 CloudCoverageWeather; // coverage, weather variation, weather frequency, shape frequency
    float4 CloudDetailProfile;   // erosion frequency/strength, bottom fade end, top fade start
    float4 CloudOffsetSeed;      // world-space field offset XYZ, integer seed
    float4 CloudShape;           // horizontal edge fade, density contrast, reserved
};
Texture2D<float4> ScanInput : register(t0);
Texture2D<float4> ShadowDepth : register(t1);
Texture2D<float4> CascadeDepth0 : register(t2);
Texture2D<float4> CascadeDepth1 : register(t3);
Texture2D<float4> CascadeDepth2 : register(t4);
Texture2D<float4> CascadeDepth3 : register(t5);
Texture2D<float4> DensityImage : register(t6);

static const float Pi = 3.14159265358979323846;
static const float OpticalDepthLimit = 80.0;
static const float RayEpsilon = 1.0e-6;
static const float SquaredDistanceFloor = 1.0e-4;
static const float ClipEpsilon = 1.0e-7;
static const float HalfFloatMaximum = 65504.0;
static const float ParallelAxisThreshold = 0.99;
static const uint DirectionalKind = 0, PointKind = 1;
static const uint ShadowSingle = 1, ShadowCascaded = 2;
static const uint RectangleAxisSamples = 2;
static const float RectangleSampleWeight = 1.0 / (RectangleAxisSamples * RectangleAxisSamples);

float4 VSMain(uint vertex : SV_VertexID) : SV_POSITION
{
    const float TriangleExtent = 3.0;
    return float4(vertex == 1 ? TriangleExtent : -1, vertex == 2 ? TriangleExtent : -1, 0, 1);
}
float3 UnitDirection(float3 value, float3 fallback)
{
    float magnitudeSquared = dot(value, value);
    return magnitudeSquared > SquaredDistanceFloor ? value * rsqrt(magnitudeSquared) : fallback;
}
float3 Unproject(float2 uv, float depth)
{
    float4 homogeneous = mul(InverseCamera, float4(2 * uv.x - 1, 1 - 2 * uv.y, depth, 1));
    return homogeneous.xyz / homogeneous.w;
}
float AngularScattering(float3 towardLight, float3 awayFromEye)
{
    // Both physical travel directions are negatives of these vectors. Positive
    // asymmetry therefore peaks when their dot product approaches one.
    float cosine = clamp(dot(towardLight, awayFromEye), -1.0, 1.0);
    float g = AlbedoAsymmetry.w;
    float denominator = 1 + g * g - 2 * g * cosine;
    return (1 - g * g) / (4 * Pi * denominator * sqrt(denominator));
}
float CompareDepth(Texture2D<float4> image, int2 coordinate, int2 extent, float receiver)
{
    if (any(coordinate < 0) || any(coordinate >= extent))
    {
        return 1;
    }
    return receiver <= image.Load(int3(coordinate, 0)).r ? 1.0 : 0.0;
}
float FilteredDepth(Texture2D<float4> image, float2 uv, int2 extent, float receiver)
{
    float2 location = uv * extent - 0.5;
    int2 base = int2(floor(location));
    float2 weight = frac(location);
    float top = lerp(CompareDepth(image, base, extent, receiver),
                     CompareDepth(image, base + int2(1, 0), extent, receiver), weight.x);
    float bottom = lerp(CompareDepth(image, base + int2(0, 1), extent, receiver),
                        CompareDepth(image, base + int2(1, 1), extent, receiver), weight.x);
    return lerp(top, bottom, weight.y);
}
static const float PixelCenterOffset = 0.5, ClipWMinimum = 1.0e-7, MapRadiusFraction = 0.25;
static const uint MediumSoftFilter = 2, MediumMomentFilter = 3;
float ReadShadowDepth(Texture2D<float4> depth, int2 location, int2 extent)
{
    float result = 1;
    if (all(location >= 0) && all(location < extent))
    {
        result = depth.Load(int3(location, 0)).r;
    }
    return result;
}
float CompareBilinear(Texture2D<float4> depth, float2 uv, int2 extent, float receiver)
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
    float sine = 0, cosine = 1;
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
float SoftVisibility(Texture2D<float4> depth, uint mapIndex, float4 clip, float bias)
{
    float result = 1;
    if (clip.w > ClipWMinimum && (MediumShadowOptions.z & (1u << mapIndex)) != 0)
    {
        float3 projected = clip.xyz / clip.w;
        float2 uv = float2(projected.x + 1, 1 - projected.y) / 2;
        if (all(uv >= 0) && all(uv <= 1) && projected.z >= 0 && projected.z <= 1)
        {
            uint width = 0, height = 0;
            depth.GetDimensions(width, height);
            int2 extent = int2(width, height);
            float4 projection = MediumShadowEncoding[mapIndex];
            bool finiteLight = projection.x > 0;
            float emitterSize = finiteLight ? MediumShadowParameters.x : MediumShadowParameters.y;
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
                float2 search = ProjectRadius(searchSize, projection.zw, extent, MediumShadowParameters.z);
                float linearBlockerSum = 0;
                uint blockerCount = 0;
                [loop] for (uint blockerIndex = 0; blockerIndex < MediumShadowOptions.x; ++blockerIndex)
                {
                    int2 location = int2(floor((uv + search * UnitDisk(blockerIndex, MediumShadowOptions.x)) * extent));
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
                    float2 penumbra = ProjectRadius(penumbraSize, projection.zw, extent, MediumShadowParameters.w);
                    float comparisonSum = 0;
                    [loop] for (uint tapIndex = 0; tapIndex < MediumShadowOptions.y; ++tapIndex) comparisonSum +=
                        CompareBilinear(depth, uv + penumbra * UnitDisk(tapIndex, MediumShadowOptions.y), extent,
                                        comparisonDepth);
                    result = comparisonSum / MediumShadowOptions.y;
                }
            }
        }
    }
    return result;
}
float4 ReadMoments(Texture2D<float4> image, int2 pixel, int2 extent)
{
    // The far clear plane also represents samples outside a map.
    if (any(pixel < 0) || any(pixel >= extent))
    {
        return float4(1, 1, 1, 1);
    }
    return image.Load(int3(pixel, 0)).rgba;
}
float4 FilteredMoments(Texture2D<float4> image, float2 uv)
{
    uint width = 0, height = 0;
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
    if (clip.w <= ClipWMinimum || (MediumShadowOptions.x & (1u << projection)) == 0)
    {
        return 1;
    }
    float3 device = clip.xyz / clip.w;
    float2 uv = float2(device.x + 1, 1 - device.y) / 2;
    if (any(uv < 0) || any(uv > 1) || device.z < 0 || device.z > 1)
    {
        return 1;
    }
    float receiver = dot(MediumShadowEncoding[projection].xyz, float3(clip.zw, 1));
    float4 moments = FilteredMoments(image, uv);
    return MomentShadowVisibility(moments, receiver - linearBias, MediumShadowParameters.x, MediumShadowParameters.y,
                                  MediumShadowEncoding[projection].w);
}

// Keep a single result path around nested sampling loops. This also makes
// the SM5 compiler's definite-assignment analysis explicit after inlining.
float ShadowAt(Texture2D<float4> image, float4 clip, uint projection)
{
    float visibility = 1;
    if (MediumControl.y == MediumSoftFilter)
    {
        visibility = SoftVisibility(image, projection, clip, LightScaleBias.y);
    }
    else if (MediumControl.y == MediumMomentFilter)
    {
        visibility = MomentVisibility(image, projection, clip, LightScaleBias.y);
    }
    else if (clip.w > ClipEpsilon)
    {
        float3 ndc = clip.xyz / clip.w;
        float2 uv = float2(ndc.x, -ndc.y) * 0.5 + 0.5;
        if (ndc.z >= 0 && ndc.z <= 1 && all(uv >= 0) && all(uv <= 1))
        {
            uint width = 0, height = 0;
            image.GetDimensions(width, height);
            int2 extent = int2(width, height);
            float receiver = ndc.z - LightScaleBias.y;
            int radius = int(Filter.x);
            if (radius == 0)
            {
                visibility = CompareDepth(image, min(int2(uv * extent), extent - 1), extent, receiver);
            }
            else
            {
                float total = 0;
                [loop] for (int row = -radius; row <= radius; ++row)[loop] for (int column = -radius; column <= radius;
                                                                                ++column) total +=
                    FilteredDepth(image, uv + float2(column, row) / extent, extent, receiver);
                visibility = total / Filter.y;
            }
        }
    }
    return visibility;
}
float CascadeAt(uint cascade, float3 world)
{
    float4 clip = mul(CascadeCameras[cascade], float4(world, 1));
    float visibility = 1;
    if (cascade == 0)
    {
        visibility = ShadowAt(CascadeDepth0, clip, 1);
    }
    else if (cascade == 1)
    {
        visibility = ShadowAt(CascadeDepth1, clip, 2);
    }
    else if (cascade == 2)
    {
        visibility = ShadowAt(CascadeDepth2, clip, 3);
    }
    else
    {
        visibility = ShadowAt(CascadeDepth3, clip, 4);
    }
    return visibility;
}
// Virtual depth and page directory share the exclusive cascade slots.
// Each PCF corner resolves its own page or pinned coarse ancestor.
#include "VirtualShadowVolume.hlsli"

float PrimaryShadow(float3 world)
{
    if (ShadowRayEnabled())
    {
        return 1.0;
    }
    float visibility = 1;
    if (Filter.z != 0 && Dispatch.y != 0)
    {
        visibility = VirtualVisibility(world, LightScaleBias.y);
    }
    else if (Dispatch.y == ShadowSingle)
    {
        visibility = ShadowAt(ShadowDepth, mul(ShadowCamera, float4(world, 1)), 0);
    }
    else if (Dispatch.y == ShadowCascaded)
    {
        float depth = dot(CameraDepthPlane, float4(world, 1));
        if (depth >= CascadeRangeCount.x && depth <= CascadeRangeCount.y)
        {
            uint cascade = 0, count = uint(CascadeRangeCount.z);
            [loop] while (cascade + 1 < count && depth > CascadeEnds[cascade])++ cascade;
            visibility = CascadeAt(cascade, world);
            if (cascade + 1 < count && depth > CascadeBlendBegin[cascade])
            {
                float overlap = max(CascadeEnds[cascade] - CascadeBlendBegin[cascade], RayEpsilon);
                float blend = saturate((depth - CascadeBlendBegin[cascade]) / overlap);
                visibility = lerp(visibility, CascadeAt(cascade + 1, world), blend);
            }
        }
    }
    return visibility;
}
// Finite slabs bound the density field on both visibility and incident rays.
float2 ClipMedium(float3 start, float3 direction, float maximumLength)
{
    float2 range = float2(0, maximumLength);
    bool intersects = true;
    [unroll] for (uint axis = 0; axis < 3; ++axis)
    {
        if (abs(direction[axis]) <= RayEpsilon)
        {
            intersects = intersects && start[axis] >= MediumLow[axis] && start[axis] <= MediumHigh[axis];
        }
        else
        {
            float2 intersections = (float2(MediumLow[axis], MediumHigh[axis]) - start[axis]) / direction[axis];
            range.x = max(range.x, min(intersections.x, intersections.y));
            range.y = min(range.y, max(intersections.x, intersections.y));
        }
    }
    return intersects && range.y > range.x ? range : float2(0, 0);
}
// Procedural weather and height envelope shape the layer before cellular erosion.
// Schneider and Vos, The Real-Time Volumetric Cloudscapes of Horizon Zero Dawn (2015).
// Value-noise fBm supplies this reference's shape field; no noise texture is loaded.
// PCG3D constants define the integer permutation, not visual tuning parameters.
// Jarzynski and Olano, Hash Functions for GPU Rendering (2020):
// https://jcgt.org/published/0009/03/02/
float3 CellFeature(int3 lattice)
{
    const uint LcgMultiplier = 1664525u, LcgIncrement = 1013904223u;
    const uint XorShift = 16u, FloatBitsMask = 0x00ffffffu;
    const float IntegerToUnit = 1.0 / 16777216.0;
    uint3 state = asuint(lattice) + uint(CloudOffsetSeed.w);
    state = LcgMultiplier * state + LcgIncrement;
    state.x += state.y * state.z;
    state.y += state.z * state.x;
    state.z += state.x * state.y;
    state = state ^ (state >> XorShift);
    state.x += state.y * state.z;
    state.y += state.z * state.x;
    state.z += state.x * state.y;
    return float3(state & FloatBitsMask) * IntegerToUnit;
}
float LatticeValue(float3 position)
{
    const float CubicCoefficient = 3.0;
    const uint CubeCornerCount = 8;
    int3 origin = int3(floor(position));
    float3 f = position - floor(position);
    float3 t = f * f * (CubicCoefficient - 2 * f);
    float value = 0;
    [loop] for (uint corner = 0; corner < CubeCornerCount; ++corner)
    {
        uint3 side = uint3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
        float3 weight = lerp(1 - t, t, float3(side));
        value += weight.x * weight.y * weight.z * CellFeature(origin + int3(side)).x;
    }
    return value;
}
float LayeredValue(float3 position)
{
    const uint ShapeOctaves = 3;
    const float Lacunarity = 2.0, Persistence = 0.5;
    float value = 0, weight = 1, totalWeight = 0;
    [loop] for (uint layer = 0; layer < ShapeOctaves; ++layer)
    {
        value += weight * LatticeValue(position);
        totalWeight += weight;
        weight *= Persistence;
        position *= Lacunarity;
    }
    return value / totalWeight;
}
float CellularDistance(float3 position)
{
    const float MaximumCellDistanceSquared = 3.0;
    int3 origin = int3(floor(position));
    float3 local = frac(position);
    float closest = MaximumCellDistanceSquared;
    [loop] for (int row = -1; row <= 1; ++row)[loop] for (int column = -1; column <= 1;
                                                          ++column)[loop] for (int depth = -1; depth <= 1; ++depth)
    {
        int3 offset = int3(column, row, depth);
        float3 toFeature = float3(offset) + CellFeature(origin + offset) - local;
        closest = min(closest, dot(toFeature, toFeature));
    }
    return saturate(sqrt(closest));
}
float ReadVolumeCell(int3 coordinate)
{
    int3 dimensions = int3(DensityLayout.xyz);
    if (any(coordinate < 0) || any(coordinate >= dimensions))
    {
        return 0;
    }
    int tileColumns = int(DensityLayout.w);
    int2 address = int2(coordinate.z % tileColumns, coordinate.z / tileColumns) * dimensions.xy + coordinate.xy;
    const float NormalizedByteRange = 255.0;
    const uint BitsPerByte = 8u;
    uint4 encoded = uint4(round(DensityImage.Load(int3(address, 0)) * NormalizedByteRange));
    uint word =
        encoded.x | (encoded.y << BitsPerByte) | (encoded.z << (2u * BitsPerByte)) | (encoded.w << (3u * BitsPerByte));
    return asfloat(word);
}
float GridDensity(float3 position)
{
    // Linear RGBA8 stores float bytes; interpolation must follow decoding.
    float3 coordinate = (position - MediumLow.xyz) / (MediumHigh.xyz - MediumLow.xyz) * DensityLayout.xyz - 0.5;
    int3 lower = int3(floor(coordinate));
    float3 fraction = coordinate - float3(lower);
    float density = 0;
    [loop] for (int corner = 0; corner < 8; ++corner)
    {
        int3 offset = int3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
        float3 weight = lerp(1 - fraction, fraction, float3(offset));
        density += ReadVolumeCell(lower + offset) * weight.x * weight.y * weight.z;
    }
    return density * AbsorptionScale.w;
}
float LocalDensity(float3 world)
{
    if (DensityLayout.x > 0)
    {
        return GridDensity(world + CloudOffsetSeed.xyz);
    }
    const float MinimumCoverageDenominator = 1.0e-4;
    float3 normalized = (world - MediumLow.xyz) / (MediumHigh.xyz - MediumLow.xyz);
    float vertical =
        smoothstep(0, CloudDetailProfile.z, normalized.y) * (1 - smoothstep(CloudDetailProfile.w, 1, normalized.y));
    float horizontal = min(min(normalized.x, 1 - normalized.x), min(normalized.z, 1 - normalized.z));
    float profile = vertical * smoothstep(0, CloudShape.x, horizontal);
    float result = 0;
    if (profile > 0 && CloudCoverageWeather.x > 0)
    {
        float3 position = world - MediumLow.xyz + CloudOffsetSeed.xyz;
        float regional = LayeredValue(float3(position.x, 0, position.z) * CloudCoverageWeather.z);
        float cover = saturate(CloudCoverageWeather.x + (2 * regional - 1) * CloudCoverageWeather.y);
        float shape = saturate((LayeredValue(position * CloudCoverageWeather.w) + cover - 1) /
                               max(cover, MinimumCoverageDenominator));
        if (CloudDetailProfile.y > 0 && shape > 0)
        {
            shape = saturate(shape -
                             (1 - shape) * CloudDetailProfile.y * CellularDistance(position * CloudDetailProfile.x));
        }
        result = AbsorptionScale.w * pow(saturate(profile * shape), CloudShape.y);
    }
    return result;
}
float3 LightTransmission(float3 world, float3 direction, float distance)
{
    float2 clipped = ClipMedium(world, direction, distance);
    if (clipped.y <= clipped.x || AbsorptionScale.w <= 0)
    {
        return 1;
    }
    float stepLength = (clipped.y - clipped.x) / MediumControl.x;
    float opticalLength = 0;
    [loop] for (uint index = 0; index < MediumControl.x; ++index) opticalLength +=
        stepLength * LocalDensity(world + direction * (clipped.x + (index + 0.5) * stepLength));
    return exp(-min((AbsorptionScale.rgb + ScatteringVariation.rgb) * opticalLength, OpticalDepthLimit));
}
float3 LightIntegral(SceneLight light, float3 world, float3 cameraRay)
{
    uint kind = uint(light.PositionKind.w);
    bool sun = kind == DirectionalKind, area = kind != DirectionalKind && (kind != PointKind && int(kind) != 3);
    float3 normal = UnitDirection(light.DirectionPower.xyz, float3(0, 1, 0));
    float3 axisX = 0, axisY = 0;
    const float MinimumEmitterGrid = 2, MaximumEmitterGrid = 16, StratumCenter = 0.5;
    uint axisSamples = 1;
    if (area)
    {
        float3 helper = abs(normal.y) < ParallelAxisThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
        axisX = normalize(cross(helper, normal));
        axisY = cross(normal, axisX);
        axisSamples = light.RectangleSize.w > 0
                          ? uint(clamp(light.RectangleSize.w, MinimumEmitterGrid, MaximumEmitterGrid))
                          : RectangleAxisSamples;
    }
    float3 integral = 0;
    // One transport call prevents FXC from expanding the nested density march
    // separately for directional, point and rectangle emitter branches.
    [loop] for (uint sampleId = 0; sampleId < axisSamples * axisSamples; ++sampleId)
    {
        float3 ray = normal;
        float rayLength = length(MediumHigh.xyz - MediumLow.xyz), factor = 1;
        if (!sun)
        {
            float2 local = ((float2(sampleId % axisSamples, sampleId / axisSamples) + StratumCenter) / axisSamples -
                            StratumCenter) *
                           light.RectangleSize.xy;
            float3 delta = light.PositionKind.xyz + axisX * local.x + axisY * local.y - world;
            ray = UnitDirection(delta, area ? -normal : normal);
            rayLength = length(delta);
            factor = (LightRangeWindow(delta, light.RectangleSize.z) *
                      SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.RectangleSize.xy)) /
                     max(dot(delta, delta), SquaredDistanceFloor);
            if (area)
            {
                factor *= light.RectangleSize.x * light.RectangleSize.y * saturate(dot(normal, -ray)) /
                          float(axisSamples * axisSamples);
            }
        }
        integral += factor * AngularScattering(ray, cameraRay) * LightTransmission(world, ray, rayLength);
    }
    return integral;
}
float3 SourceRadiance(float3 world, float3 cameraRay)
{
    float3 direct = 0;
    if (LightScaleBias.x > 0)
    {
        float primaryVisibility = Dispatch.y == 0 ? 1 : PrimaryShadow(world);
        [loop] for (uint index = 0; index < Dispatch.x; ++index)
        {
            SceneLight light;
            if (LightScaleBias.z != 0)
            {
                light = VolumeSceneLights[index];
            }
            else
            {
                light = SceneLights[index];
            }
            float3 power = min(light.ColorShadow.rgb, HalfFloatMaximum) * min(light.DirectionPower.w, HalfFloatMaximum);
            if (!any(power > 0))
            {
                continue;
            }
            float3 rayToward =
                uint(light.PositionKind.w) == 0u ? light.DirectionPower.xyz : light.PositionKind.xyz - world;
            float visibility =
                Dispatch.y != 0 && index == Dispatch.z
                    ? (ShadowRayEnabled() ? ShadowRayVisibility(world, float3(0, 0, 0), rayToward) : primaryVisibility)
                    : 1.0;
            if (light.ColorShadow.w > 1.5)
            {
                visibility = AtlasVisibility(ShadowDepth, light.ColorShadow.w, world, 0.0001);
            }
            if (visibility <= 0)
            {
                continue;
            }
            direct += power * visibility * LightIntegral(light, world, cameraRay);
        }
    }
    return EmissiveFrequency.rgb + ScatteringVariation.rgb * (AmbientRadiance.rgb + LightScaleBias.x * direct);
}
float3 IntegratedLength(float3 sigma, float distance)
{
    const float SmallTau = 0.001, DenominatorFloor = 1.0e-20;
    const float QuadraticDenominator = 6.0;
    float3 tau = min(sigma * distance, OpticalDepthLimit);
    float3 weightedLength = (1 - exp(-tau)) / max(sigma, DenominatorFloor);
    [unroll] for (uint channel = 0; channel < 3; ++channel) if (tau[channel] < SmallTau) weightedLength[channel] =
        distance * (1 - tau[channel] / 2 + tau[channel] * tau[channel] / QuadraticDenominator);
    return weightedLength;
}
float4 PSInject(float4 pixel : SV_POSITION) : SV_TARGET
{
    uint2 coordinate = uint2(pixel.xy);
    uint columns = uint(ViewAndGrid.z), rows = uint(ViewAndGrid.w);
    uint slice = coordinate.x / columns;
    bool attenuationOutput = coordinate.y >= rows;
    float2 uv = (float2(coordinate.x % columns, coordinate.y % rows) + 0.5) / ViewAndGrid.zw;
    float3 origin = Unproject(uv, 0), ray = Unproject(uv, 1) - origin;
    float lengthToFar = max(length(ray), RayEpsilon), range = min(lengthToFar, Density.w);
    float3 direction = ray / lengthToFar;
    float2 bounds = ClipMedium(origin, direction, range);
    if (AmbientRadiance.w > 0.0)
    {
        bounds = float2(0.0, range);
    }
    float sliceLength = range / Integration.y;
    bounds.x = max(bounds.x, sliceLength * slice);
    bounds.y = min(bounds.y, sliceLength * (slice + 1));
    float stepDistance = max(bounds.y - bounds.x, 0) / Integration.z;
    float3 scattered = 0, transmission = 1;
    if (stepDistance > 0)
    {
        [loop] for (uint index = 0; index < Integration.z; ++index)
        {
            float3 world = origin + direction * (bounds.x + (index + 0.5) * stepDistance);
            float density = LocalDensity(world);
            float atmosphere = 0.0;
            if (AmbientRadiance.w > 0.0 && Density.x > 0.0)
            {
                atmosphere = Density.x;
                if (AmbientRadiance.w > 1.5 && AmbientRadiance.w < 2.5)
                {
                    atmosphere *= exp(-min(Density.z * max(world.y - Density.y, 0.0), 80.0));
                }
                if (AmbientRadiance.w > 2.5)
                {
                    float midpoint = bounds.x + (index + 0.5) * stepDistance;
                    float firstT = max(1.0 - (midpoint - stepDistance * 0.5) / Density.w, 0.00001);
                    float lastT = max(1.0 - (midpoint + stepDistance * 0.5) / Density.w, 0.00001);
                    atmosphere = log(firstT / lastT) / max(stepDistance, 0.00001);
                }
            }
            density += atmosphere;
            float3 extinction = density * (AbsorptionScale.rgb + ScatteringVariation.rgb);
            if (!attenuationOutput && density > 0)
            {
                scattered += transmission * density * SourceRadiance(world, direction) *
                             IntegratedLength(extinction, stepDistance);
            }
            transmission *= exp(-min(extinction * stepDistance, OpticalDepthLimit));
        }
    }
    return float4(attenuationOutput ? transmission : scattered, 1);
}
float4 PSPrefix(float4 pixel : SV_POSITION) : SV_TARGET
{
    uint2 coordinate = uint2(pixel.xy);
    uint columns = uint(ViewAndGrid.z), rows = uint(ViewAndGrid.w);
    uint slice = coordinate.x / columns;
    bool attenuationOutput = coordinate.y >= rows;
    float3 result = ScanInput.Load(int3(coordinate, 0)).rgb;
    if (slice >= Dispatch.w)
    {
        uint2 left = coordinate - uint2(Dispatch.w * columns, 0);
        float3 leftT = ScanInput.Load(int3(left.x, left.y % rows + rows, 0)).rgb;
        result *= leftT;
        if (!attenuationOutput)
        {
            result += ScanInput.Load(int3(left, 0)).rgb;
        }
    }
    if (Dispatch.w * 2 >= Integration.y)
    {
        result = min(result, HalfFloatMaximum);
    }
    return float4(result, 1);
}

#endif
