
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

// Independent DX11 procedural cloud transport and opaque composition.
// Pharr, Jakob and Humphreys, PBRT v4, Volume Scattering and Equation of Transfer.
// https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance
// EVANS_CLOUD_COMPOSITE selects the resolved-scene consumer of paired S.rgb/T.rgb planes.
#if defined(EVANS_CLOUD_COMPOSITE)
cbuffer FogConstants : register(b3)
{
    row_major float4x4 FogInverseViewProjection;
    float4 FogMedium;
    float4 FogSourceRadiance;
    float4 FogViewportGrid;
    uint4 FogOptions;
    float4 WaterBounds, WaterSun, WaterIrradiance, WaterWaveA, WaterWaveB;
};
Texture2D<float4> SceneColor : register(t0);
Texture2D<float> SceneDepth : register(t1);
Texture2D<float4> FogAtlas : register(t14);
SamplerState FogLinearClamp : register(s3);

static const float MinimumRayLength = 1.0e-6f;
static const float MaximumHalfRadiance = 65504.0f;
static const float4 IdentityTransport = float4(0, 0, 0, 1);

float4 VSMain(uint index : SV_VertexID) : SV_POSITION
{
    float2 uv = float2((index << 1) & 2, index & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
float3 WorldPosition(float2 uv, float depth)
{
    float4 world = mul(FogInverseViewProjection, float4(uv * float2(2, -2) + float2(-1, 1), depth, 1));
    return world.xyz / world.w;
}
float4 EndpointTransportTransmission(float2 uv, uint endpoint)
{
    if (endpoint == 0)
    {
        return float4(1, 1, 1, 1);
    }
    float2 halfCell = 0.5f / FogViewportGrid.zw;
    float2 cellUV = clamp(uv, halfCell, 1 - halfCell);
    cellUV.x = (cellUV.x + endpoint - 1) / FogOptions.y;
    cellUV.y = (cellUV.y + 1.0) * 0.5;
    return FogAtlas.SampleLevel(FogLinearClamp, cellUV, 0);
}
float4 EndpointTransport(float2 uv, uint endpoint)
{
    if (endpoint == 0)
    {
        return IdentityTransport;
    }
    float2 halfCell = 0.5f / FogViewportGrid.zw;
    float2 cellUV = clamp(uv, halfCell, 1 - halfCell);
    cellUV.x = (cellUV.x + endpoint - 1) / FogOptions.y;
    cellUV.y *= 0.5;
    return FogAtlas.SampleLevel(FogLinearClamp, cellUV, 0);
}
float4 IntegratedTransmission(float2 uv, float depth)
{
    float3 start = WorldPosition(uv, 0);
    float rayExtent = min(length(WorldPosition(uv, 1) - start), FogMedium.w);
    float endpoint =
        saturate(length(WorldPosition(uv, depth) - start) / max(rayExtent, MinimumRayLength)) * FogOptions.y;
    uint lower = (uint)floor(endpoint);
    uint upper = min(lower + 1, FogOptions.y);
    return lerp(EndpointTransportTransmission(uv, lower), EndpointTransportTransmission(uv, upper), frac(endpoint));
}
float4 IntegratedTransport(float2 uv, float depth)
{
    float3 start = WorldPosition(uv, 0);
    float rayExtent = min(length(WorldPosition(uv, 1) - start), FogMedium.w);
    float endpoint =
        saturate(length(WorldPosition(uv, depth) - start) / max(rayExtent, MinimumRayLength)) * FogOptions.y;
    uint lower = (uint)floor(endpoint);
    uint upper = min(lower + 1, FogOptions.y);
    return lerp(EndpointTransport(uv, lower), EndpointTransport(uv, upper), frac(endpoint));
}

// A submerged view can traverse the whole lake inside the first atmospheric
// froxel. Integrate to the actual opaque endpoint at pixel resolution.
float3 ResolveWater(float3 background, float3 origin, float3 end)
{
    if (WaterBounds.w <= 0)
    {
        return background;
    }
    float3 ray = end - origin;
    float distance = length(ray);
    ray /= max(distance, MinimumRayLength);
    if (ray.y > 0.00001)
    {
        distance = min(distance, (WaterBounds.x - origin.y) / ray.y);
    }
    if (ray.y < -0.00001)
    {
        distance = min(distance, (WaterBounds.y - origin.y) / ray.y);
    }
    float horizontal = dot(ray.xz, ray.xz), along = dot(origin.xz, ray.xz);
    float radial = WaterBounds.z * WaterBounds.z - dot(origin.xz, origin.xz);
    if (horizontal > 0.00001)
    {
        distance = min(distance, (sqrt(max(0, along * along + horizontal * radial)) - along) / horizontal);
    }
    distance = min(distance, 8 / WaterBounds.w);
    if (distance <= 0)
    {
        return background;
    }

    float3 sigma = WaterBounds.w * float3(2.5, 0.83, 0.64);
    float3 transmission = 1, scatter = 0;
    float phase = 0.84 * pow(max(0.36, 1.16 - 0.8 * dot(ray, WaterSun.xyz)), -1.5);
    float3 albedo = WaterIrradiance.rgb * float3(0.015, 0.075, 0.10);
    float t = 0, stride = 0.55;
    [loop] while (t < distance)
    {
        float nextT = min(t + stride, distance);
        float3 p = origin + ray * (0.5 * (t + nextT));
        float3 stepT = exp(-sigma * (nextT - t));
        float depth = max(0, WaterBounds.x - p.y), lightPath = depth / max(WaterSun.y, 0.05);
        float2 entry = p.xz + WaterSun.xz * lightPath;
        float a = dot(entry, WaterWaveA.xy), b = dot(entry, WaterWaveB.xy);
        float warp = sin(0.43 * a - 0.63 * b + WaterWaveA.z - WaterWaveB.z);
        float2 crests = float2(a + WaterWaveA.z + 2.1 * sin(b + WaterWaveB.z + 0.65 * warp),
                               b + WaterWaveB.z - 1.2 * sin(0.63 * a + WaterWaveA.z));
        float2 bands = pow(saturate(0.5 + 0.5 * cos(crests)), float2(16, 12));
        float total = WaterWaveA.w + WaterWaveB.w;
        float focus = lerp(1, 0.07 + dot(float2(8.2 * WaterWaveA.w, 5.8 * WaterWaveB.w), bands) / max(total, 0.01),
                           saturate(1.35 * total) * (1 - exp(-0.65 * depth)));
        scatter +=
            transmission * (1 - stepT) * albedo * (0.045 + phase * focus * exp(-0.85 * WaterBounds.w * lightPath));
        transmission *= stepT;
        t = nextT;
        stride *= 1.06;
    }
    return background * transmission + scatter;
}

float4 PSMain(float4 position : SV_POSITION) : SV_TARGET
{
    int2 pixel = int2(position.xy);
    float4 color = SceneColor.Load(int3(pixel, 0));
    float2 uv = position.xy / FogViewportGrid.xy;
    float depth = SceneDepth.Load(int3(pixel, 0));
    float4 transport = IntegratedTransport(uv, depth);
    float3 transmittance = IntegratedTransmission(uv, depth).rgb;
    float3 radiance =
        ResolveWater(color.rgb * transmittance + transport.rgb, WorldPosition(uv, 0), WorldPosition(uv, depth));
    return float4(clamp(radiance, 0, MaximumHalfRadiance), color.a);
}

#else
// Smooth finite support for inverse-square samplePosition and rectangle samples.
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

// RGB single scattering in a bounded homogeneous or smoothly varying medium, native DX11.
// Henyey-Greenstein: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Each invocation injects one depth segment. An inclusive transport scan then
// composes (S,T) operators; light evaluation is not repeated for every endpoint.
// Primary shadow-map/CSM visibility and incident-light extinction are included.
// Multiple scattering is omitted; rectangle emitters retain finite quadrature.
cbuffer MediumConstants : register(b3)
{
    row_major float4x4 InverseViewProjection;
    float4 Medium;
    float4 AmbientSource;
    float4 ViewportGrid;
    uint4 GridOptions;
};
struct VolumeLight
{
    float4 PositionType;
    float4 DirectionIntensity;
    float4 ColorCastShadows;
    float4 AreaSize;
};
// Full scene lights include emitters affecting points before the opaque surface.
StructuredBuffer<VolumeLight> VolumeSceneLights : register(t16);
static const uint MaximumLights = 4;
static const uint MaximumCascades = 4;
cbuffer LightingConstants : register(b4)
{
    float4 Scattering;
    float4 LightParameters;
    uint4 Control;
    row_major float4x4 SingleLightViewProjection;
    VolumeLight Lights[MaximumLights];
    row_major float4x4 CascadeLightViewProjection[MaximumCascades];
    float4 CascadeFarDistances;
    float4 CascadeBlendStarts;
    float4 EyeDepthPlane;
    float4 CascadeParameters;
    float4 ShadowFiltering;
    float4 ShadowEncoding[MaximumCascades + 1];
    float4 ShadowParameters;
    uint4 ShadowOptions;
    float4 AbsorptionDensity;
    float4 ScatteringModulation;
    float4 EmissionFrequency;
    float4 BoundsMinimum;
    float4 BoundsMaximum;
    uint4 MediumOptions;
    float4 DensityGrid;
    float4 CloudCoverageWeather; // coverage, weather variation, weather frequency, shape frequency
    float4 CloudDetailProfile;   // erosion frequency/strength, bottom fade end, top fade start
    float4 CloudOffsetSeed;      // world-space field offset XYZ, integer seed
    float4 CloudShape;           // horizontal edge fade, density contrast, reserved
};
Texture2D<float4> PreviousTransport : register(t0);
Texture2D<float4> SingleShadow : register(t1);
Texture2D<float4> Cascade0 : register(t2);
Texture2D<float4> Cascade1 : register(t3);
Texture2D<float4> Cascade2 : register(t4);
Texture2D<float4> Cascade3 : register(t5);
Texture2D<float4> DensityAtlas : register(t6);

static const float Pi = 3.14159265358979323846;
static const float MaximumOpticalDepth = 80.0;
static const float MinimumRayLength = 1.0e-6;
static const float MinimumSquaredLightDistance = 1.0e-4;
static const float ProjectionEpsilon = 1.0e-7;
static const float MaximumHalfRadiance = 65504.0;
static const uint DirectionalLight = 0, PointLight = 1;
static const uint SingleShadowMode = 1, CascadedShadowMode = 2;
static const uint AreaSamplesPerAxis = 2;
static const float AreaSampleWeight = 0.25;
static const float BasisParallelThreshold = 0.99;
static const float4 IdentityTransport = float4(0, 0, 0, 1);

float4 VSMain(uint vertexIndex : SV_VertexID) : SV_POSITION
{
    const float FullscreenCorner = 3.0;
    return float4(vertexIndex == 1 ? FullscreenCorner : -1.0, vertexIndex == 2 ? FullscreenCorner : -1.0, 0, 1);
}
float3 SafeDirection(float3 direction, float3 fallback)
{
    float squaredLength = dot(direction, direction);
    return squaredLength > MinimumSquaredLightDistance ? direction * rsqrt(squaredLength) : fallback;
}
float3 WorldPosition(float2 uv, float depth)
{
    float4 world = mul(InverseViewProjection, float4(uv * float2(2, -2) + float2(-1, 1), depth, 1));
    return world.xyz / world.w;
}
float Phase(float3 toLight, float3 cameraRay)
{
    // Incoming travel is -toLight; outgoing travel to the eye is -cameraRay.
    // This convention uses a minus sign in HG, unlike PBRT's two-away vectors.
    float cosine = clamp(dot(toLight, cameraRay), -1.0, 1.0);
    float g = Scattering.w;
    float denominator = 1 + g * g - 2 * g * cosine;
    return (1 - g * g) / (4 * Pi * denominator * sqrt(denominator));
}
float DepthCompare(Texture2D<float4> map, int2 pixel, uint2 size, float receiver)
{
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return 1;
    }
    return receiver <= map.Load(int3(pixel, 0)).r ? 1.0 : 0.0;
}
float BilinearComparison(Texture2D<float4> map, float2 uv, uint2 size, float receiver)
{
    float2 texel = uv * size - 0.5;
    int2 corner = int2(floor(texel));
    float2 fraction = frac(texel);
    return lerp(lerp(DepthCompare(map, corner, size, receiver), DepthCompare(map, corner + int2(1, 0), size, receiver),
                     fraction.x),
                lerp(DepthCompare(map, corner + int2(0, 1), size, receiver),
                     DepthCompare(map, corner + 1, size, receiver), fraction.x),
                fraction.y);
}
static const float ShadowPixelCenter = 0.5;
static const float MaximumMapFraction = 0.25;
static const uint SoftFilterMode = 2, MomentFilterMode = 3;
uint2 MapSize(uint map)
{
    uint width = 1, height = 1;
    if (map == 0)
    {
        SingleShadow.GetDimensions(width, height);
    }
    else
    {
        Cascade0.GetDimensions(width, height);
    }
    return uint2(width, height);
}
float DepthAt(uint map, int2 pixel, uint2 size)
{
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return 1;
    }
    // SM5 resource arrays require literal indices. Map zero is the single map.
    if (map == 0)
    {
        return SingleShadow.Load(int3(pixel, 0)).r;
    }
    if (map == 1)
    {
        return Cascade0.Load(int3(pixel, 0)).r;
    }
    if (map == 2)
    {
        return Cascade1.Load(int3(pixel, 0)).r;
    }
    if (map == 3)
    {
        return Cascade2.Load(int3(pixel, 0)).r;
    }
    return Cascade3.Load(int3(pixel, 0)).r;
}
float LinearDistance(float depth, float4 metric)
{
    return metric.x > 0 ? rcp((1 - depth) / metric.x + depth / metric.y) : depth * metric.y;
}
float2 DiskPoint(uint index, uint count)
{
    const float GoldenAngle = Pi * (3 - sqrt(5.0));
    float angle = index * GoldenAngle;
    return sqrt((index + ShadowPixelCenter) / count) * float2(cos(angle), sin(angle));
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
    float2 texel = uv * size - ShadowPixelCenter;
    int2 base = int2(floor(texel));
    float2 weight = frac(texel);
    float a = DepthAt(map, base, size) >= receiver;
    float b = DepthAt(map, base + int2(1, 0), size) >= receiver;
    float c = DepthAt(map, base + int2(0, 1), size) >= receiver;
    float d = DepthAt(map, base + int2(1, 1), size) >= receiver;
    return lerp(lerp(a, b, weight.x), lerp(c, d, weight.x), weight.y);
}
float SoftMapVisibility(uint map, float4 clip, float bias)
{
    if ((ShadowOptions.z & (1u << map)) == 0 || clip.w <= ProjectionEpsilon)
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
    float4 metric = ShadowEncoding[map];
    float comparison = projected.z - bias;
    float emitter = metric.x > 0 ? ShadowParameters.x : ShadowParameters.y;
    if (emitter == 0)
    {
        return DepthAt(map, int2(floor(uv * size)), size) >= comparison;
    }
    float receiver = LinearDistance(projected.z, metric);
    float searchWorld = metric.x > 0 ? emitter * (receiver - metric.x) / receiver : emitter * receiver;
    float2 search = BoundedRadius(searchWorld, metric, size, ShadowParameters.z);
    float blockerSum = 0;
    uint blockers = 0;
    [loop] for (uint sampleIndex = 0; sampleIndex < ShadowOptions.x; ++sampleIndex)
    {
        float2 sampleUV = uv + DiskPoint(sampleIndex, ShadowOptions.x) * search;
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
    float2 radius = BoundedRadius(penumbra, metric, size, ShadowParameters.w);
    float visibility = 0;
    [loop] for (uint filterIndex = 0; filterIndex < ShadowOptions.y; ++filterIndex) visibility +=
        FilterComparison(map, uv + DiskPoint(filterIndex, ShadowOptions.y) * radius, size, comparison);
    return visibility / ShadowOptions.y;
}
float4 MomentsAt(uint map, int2 pixel, uint2 size)
{
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return float4(1, 1, 1, 1);
    }
    // Literal resource indices preserve the SM5 texture-array contract.
    if (map == 0)
    {
        return SingleShadow.Load(int3(pixel, 0)).rgba;
    }
    if (map == 1)
    {
        return Cascade0.Load(int3(pixel, 0)).rgba;
    }
    if (map == 2)
    {
        return Cascade1.Load(int3(pixel, 0)).rgba;
    }
    if (map == 3)
    {
        return Cascade2.Load(int3(pixel, 0)).rgba;
    }
    return Cascade3.Load(int3(pixel, 0)).rgba;
}
float4 BilinearMoments(uint map, float2 uv)
{
    uint2 size = MapSize(map);
    float2 texel = uv * size - ShadowPixelCenter;
    int2 base = int2(floor(texel));
    float2 weight = frac(texel);
    float4 top = lerp(MomentsAt(map, base, size), MomentsAt(map, base + int2(1, 0), size), weight.x);
    float4 bottom = lerp(MomentsAt(map, base + int2(0, 1), size), MomentsAt(map, base + int2(1, 1), size), weight.x);
    return lerp(top, bottom, weight.y);
}
float MomentMapVisibility(uint map, float4 clip, float bias)
{
    if ((ShadowOptions.x & (1u << map)) == 0 || clip.w <= ProjectionEpsilon)
    {
        return 1;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0) || any(uv > 1) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    float linearDepth = dot(float3(clip.zw, 1), ShadowEncoding[map].xyz);
    float4 moments = BilinearMoments(map, uv);
    return MomentShadowVisibility(moments, linearDepth - bias, ShadowParameters.x, ShadowParameters.y,
                                  ShadowEncoding[map].w);
}

float MapVisibility(Texture2D<float4> map, float4 clip, uint mapIndex)
{
    // An explicit result keeps assignment visible to FXC after nested loops are inlined.
    float visibility = 1;
    if (MediumOptions.y == SoftFilterMode)
    {
        visibility = SoftMapVisibility(mapIndex, clip, LightParameters.y);
    }
    else if (MediumOptions.y == MomentFilterMode)
    {
        visibility = MomentMapVisibility(mapIndex, clip, LightParameters.y);
    }
    else if (clip.w > ProjectionEpsilon)
    {
        float3 projected = clip.xyz / clip.w;
        float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
        if (all(uv >= 0) && all(uv <= 1) && projected.z >= 0 && projected.z <= 1)
        {
            uint width = 0, height = 0;
            map.GetDimensions(width, height);
            uint2 size = uint2(width, height);
            float receiver = projected.z - LightParameters.y;
            int radius = int(ShadowFiltering.x);
            if (radius == 0)
            {
                visibility = DepthCompare(map, min(int2(uv * size), int2(size) - 1), size, receiver);
            }
            else
            {
                float sum = 0;
                [loop] for (int y = -radius; y <= radius; ++y)[loop] for (int x = -radius; x <= radius; ++x) sum +=
                    BilinearComparison(map, uv + float2(x, y) / size, size, receiver);
                visibility = sum / ShadowFiltering.y;
            }
        }
    }
    return visibility;
}
float CascadeVisibility(uint index, float3 position)
{
    float4 clip = mul(CascadeLightViewProjection[index], float4(position, 1));
    float visibility = 1;
    if (index == 0)
    {
        visibility = MapVisibility(Cascade0, clip, 1);
    }
    else if (index == 1)
    {
        visibility = MapVisibility(Cascade1, clip, 2);
    }
    else if (index == 2)
    {
        visibility = MapVisibility(Cascade2, clip, 3);
    }
    else
    {
        visibility = MapVisibility(Cascade3, clip, 4);
    }
    return visibility;
}
// Virtual depth and page directory share the exclusive cascade slots.
// Each PCF corner resolves its own page or pinned coarse ancestor.
#include "VirtualShadowVolume.hlsli"

float PrimaryVisibility(float3 position)
{
    if (ShadowRayEnabled())
    {
        return 1.0;
    }
    float visibility = 1;
    if (ShadowFiltering.z != 0 && Control.y != 0)
    {
        visibility = VirtualVisibility(position, LightParameters.y);
    }
    else if (Control.y == SingleShadowMode)
    {
        visibility = MapVisibility(SingleShadow, mul(SingleLightViewProjection, float4(position, 1)), 0);
    }
    else if (Control.y == CascadedShadowMode)
    {
        float eyeDepth = dot(EyeDepthPlane, float4(position, 1));
        if (eyeDepth >= CascadeParameters.x && eyeDepth <= CascadeParameters.y)
        {
            uint count = uint(CascadeParameters.z), index = 0;
            while (index + 1 < count && eyeDepth > CascadeFarDistances[index])
            {
                ++index;
            }
            visibility = CascadeVisibility(index, position);
            if (index + 1 < count && eyeDepth > CascadeBlendStarts[index])
            {
                float span = max(CascadeFarDistances[index] - CascadeBlendStarts[index], MinimumRayLength);
                visibility = lerp(visibility, CascadeVisibility(index + 1, position),
                                  saturate((eyeDepth - CascadeBlendStarts[index]) / span));
            }
        }
    }
    return visibility;
}
// Slab clipping prevents thin volumes from falling between integration samples.
float2 MediumInterval(float3 origin, float3 direction, float limit)
{
    float enter = 0, leave = limit;
    [unroll] for (uint axis = 0; axis < 3; ++axis)
    {
        if (abs(direction[axis]) <= MinimumRayLength)
        {
            if (origin[axis] < BoundsMinimum[axis] || origin[axis] > BoundsMaximum[axis])
            {
                return float2(0, 0);
            }
        }
        else
        {
            float a = (BoundsMinimum[axis] - origin[axis]) / direction[axis];
            float b = (BoundsMaximum[axis] - origin[axis]) / direction[axis];
            enter = max(enter, min(a, b));
            leave = min(leave, max(a, b));
        }
    }
    return float2(enter, max(enter, leave));
}
// Weather, height profile and cellular erosion are separate authoring controls.
// Schneider/Vos, The Real-Time Volumetric Cloudscapes of Horizon Zero Dawn (2015).
// This reference uses value-noise fBm, not precomputed Perlin-Worley textures.
// PCG3D: Jarzynski/Olano, Hash Functions for GPU Rendering, JCGT 9(3), 2020.
// https://jcgt.org/published/0009/03/02/
float3 CloudRandom(int3 cell)
{
    const uint CongruentialMultiplier = 1664525u, CongruentialIncrement = 1013904223u;
    const uint PermutationShift = 16u, MantissaMask = 0x00ffffffu;
    const float MantissaScale = 1.0 / 16777216.0;
    uint3 value = asuint(cell) + uint(CloudOffsetSeed.w);
    value = value * CongruentialMultiplier + CongruentialIncrement;
    value.x += value.y * value.z;
    value.y += value.z * value.x;
    value.z += value.x * value.y;
    value ^= value >> PermutationShift;
    value.x += value.y * value.z;
    value.y += value.z * value.x;
    value.z += value.x * value.y;
    return float3(value & MantissaMask) * MantissaScale;
}
float CloudValueNoise(float3 samplePosition)
{
    const float HermiteCubic = 3.0;
    int3 cell = int3(floor(samplePosition));
    float3 fraction = frac(samplePosition), blend = fraction * fraction * (HermiteCubic - 2 * fraction);
    float result = 0;
    [loop] for (uint z = 0; z < 2; ++z)[loop] for (uint y = 0; y < 2; ++y)[loop] for (uint x = 0; x < 2; ++x)
    {
        float3 weight = lerp(1 - blend, blend, float3(x, y, z));
        result += CloudRandom(cell + int3(x, y, z)).x * weight.x * weight.y * weight.z;
    }
    return result;
}
float CloudFractal(float3 samplePosition)
{
    const uint OctaveCount = 3;
    const float FrequencyStep = 2.0, AmplitudeStep = 0.5;
    float sum = 0, amplitude = 1, normalization = 0;
    [loop] for (uint octave = 0; octave < OctaveCount; ++octave)
    {
        sum += amplitude * CloudValueNoise(samplePosition);
        normalization += amplitude;
        samplePosition *= FrequencyStep;
        amplitude *= AmplitudeStep;
    }
    return sum / normalization;
}
float CloudCellular(float3 samplePosition)
{
    const float UnitCubeSquaredDiagonal = 3.0;
    int3 cell = int3(floor(samplePosition));
    float3 fraction = frac(samplePosition);
    float nearestSquared = UnitCubeSquaredDiagonal;
    [loop] for (int z = -1; z <= 1; ++z)[loop] for (int y = -1; y <= 1; ++y)[loop] for (int x = -1; x <= 1; ++x)
    {
        int3 neighbor = int3(x, y, z);
        float3 delta = float3(neighbor) + CloudRandom(cell + neighbor) - fraction;
        nearestSquared = min(nearestSquared, dot(delta, delta));
    }
    return saturate(sqrt(nearestSquared));
}
// Decode point-fetched IEEE 754 bytes before trilinear density filtering.
float DensityVoxel(int3 cell)
{
    int3 size = int3(DensityGrid.xyz);
    if (any(cell < 0) || any(cell >= size))
    {
        return 0;
    }
    int columns = int(DensityGrid.w);
    int2 texel = int2(cell.z % columns, cell.z / columns) * size.xy + cell.xy;
    const float ByteMaximum = 255.0;
    const uint ByteBits = 8u;
    uint4 bytes = uint4(round(DensityAtlas.Load(int3(texel, 0)) * ByteMaximum));
    return asfloat(bytes.x | (bytes.y << ByteBits) | (bytes.z << (2u * ByteBits)) | (bytes.w << (3u * ByteBits)));
}
float SampleDensityGrid(float3 world)
{
    float3 samplePoint = (world - BoundsMinimum.xyz) / (BoundsMaximum.xyz - BoundsMinimum.xyz) * DensityGrid.xyz - 0.5;
    int3 base = int3(floor(samplePoint));
    float3 blend = samplePoint - float3(base);
    float result = 0;
    [loop] for (int corner = 0; corner < 8; ++corner)
    {
        int x = corner & 1, y = (corner >> 1) & 1, z = (corner >> 2) & 1;
        float3 weight = float3(x ? blend.x : 1 - blend.x, y ? blend.y : 1 - blend.y, z ? blend.z : 1 - blend.z);
        result += DensityVoxel(base + int3(x, y, z)) * weight.x * weight.y * weight.z;
    }
    return AbsorptionDensity.w * result;
}
float MediumDensity(float3 position)
{
    if (DensityGrid.x > 0)
    {
        return SampleDensityGrid(position + CloudOffsetSeed.xyz);
    }
    const float CoverageFloor = 1.0e-4;
    float3 box = (position - BoundsMinimum.xyz) / (BoundsMaximum.xyz - BoundsMinimum.xyz);
    float height = smoothstep(0, CloudDetailProfile.z, box.y) * (1 - smoothstep(CloudDetailProfile.w, 1, box.y));
    float edge = min(min(box.x, 1 - box.x), min(box.z, 1 - box.z));
    float envelope = height * smoothstep(0, CloudShape.x, edge);
    float density = 0;
    if (envelope > 0 && CloudCoverageWeather.x > 0)
    {
        float3 samplePosition = position - BoundsMinimum.xyz + CloudOffsetSeed.xyz;
        float weather = CloudFractal(float3(samplePosition.x, 0, samplePosition.z) * CloudCoverageWeather.z);
        float coverage = saturate(CloudCoverageWeather.x + CloudCoverageWeather.y * (weather * 2 - 1));
        float shape = saturate((CloudFractal(samplePosition * CloudCoverageWeather.w) - (1 - coverage)) /
                               max(coverage, CoverageFloor));
        if (shape > 0 && CloudDetailProfile.y > 0)
        {
            shape = saturate(shape -
                             CloudDetailProfile.y * CloudCellular(samplePosition * CloudDetailProfile.x) * (1 - shape));
        }
        density = AbsorptionDensity.w * pow(saturate(shape * envelope), CloudShape.y);
    }
    return density;
}
float3 IncidentTransmittance(float3 position, float3 direction, float distance)
{
    float2 interval = MediumInterval(position, direction, distance);
    if (interval.y <= interval.x || AbsorptionDensity.w <= 0)
    {
        return 1;
    }
    float spacing = (interval.y - interval.x) / MediumOptions.x;
    float densityIntegral = 0;
    [loop] for (uint sampleIndex = 0; sampleIndex < MediumOptions.x; ++sampleIndex) densityIntegral +=
        MediumDensity(position + direction * (interval.x + (sampleIndex + 0.5) * spacing)) * spacing;
    return exp(-min((AbsorptionDensity.rgb + ScatteringModulation.rgb) * densityIntegral, MaximumOpticalDepth));
}
float3 DirectSource(float3 position, float3 cameraRay)
{
    if (LightParameters.x == 0)
    {
        return 0;
    }
    float3 source = 0;
    float visibility = Control.y != 0 ? PrimaryVisibility(position) : 1;
    float directionalExtent = length(BoundsMaximum.xyz - BoundsMinimum.xyz);
    [loop] for (uint index = 0; index < Control.x; ++index)
    {
        VolumeLight light;
        if (LightParameters.z != 0)
        {
            light = VolumeSceneLights[index];
        }
        else
        {
            light = Lights[index];
        }
        uint type = uint(light.PositionType.w);
        bool directional = type == DirectionalLight,
             rectangle = type != DirectionalLight && (type != PointLight && int(type) != 3);
        float3 power =
            min(light.ColorCastShadows.rgb, MaximumHalfRadiance) * min(light.DirectionIntensity.w, MaximumHalfRadiance);
        if (!any(power > 0))
        {
            continue;
        }
        float3 rayToward = directional ? light.DirectionIntensity.xyz : light.PositionType.xyz - position;
        float shadow =
            index == Control.z && Control.y != 0
                ? (ShadowRayEnabled() ? ShadowRayVisibility(position, float3(0, 0, 0), rayToward) : visibility)
                : 1;
        if (light.ColorCastShadows.w > 1.5)
        {
            shadow = AtlasVisibility(SingleShadow, light.ColorCastShadows.w, position, 0.0001);
        }
        if (shadow <= 0)
        {
            continue;
        }
        float3 direction = SafeDirection(light.DirectionIntensity.xyz, float3(0, 1, 0));
        float3 tangent = 0, bitangent = 0;
        const float MinimumEmitterGrid = 2, MaximumEmitterGrid = 16, EmitterStratumCenter = 0.5;
        uint grid = 1;
        if (rectangle)
        {
            float3 helper = abs(direction.y) < BasisParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
            tangent = normalize(cross(helper, direction));
            bitangent = cross(direction, tangent);
            grid = light.AreaSize.w > 0 ? uint(clamp(light.AreaSize.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                        : AreaSamplesPerAxis;
        }
        float3 contribution = 0;
        // Share one density march across emitter types. Duplicating this call
        // in each branch multiplies the inlined density/noise and BVH program.
        [loop] for (uint sampleIndex = 0; sampleIndex < grid * grid; ++sampleIndex)
        {
            float3 towardLight = direction;
            float distance = directionalExtent, weight = 1;
            if (!directional)
            {
                float2 offset = (float2(sampleIndex % grid, sampleIndex / grid) + EmitterStratumCenter) / grid -
                                EmitterStratumCenter;
                float3 emitter = light.PositionType.xyz + tangent * offset.x * light.AreaSize.x +
                                 bitangent * offset.y * light.AreaSize.y;
                float3 delta = emitter - position;
                towardLight = SafeDirection(delta, rectangle ? -direction : direction);
                distance = length(delta);
                weight =
                    (LightRangeWindow(delta, light.AreaSize.z) *
                     SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                    max(dot(delta, delta), MinimumSquaredLightDistance);
                if (rectangle)
                {
                    weight *= light.AreaSize.x * light.AreaSize.y * saturate(dot(direction, -towardLight)) /
                              float(grid * grid);
                }
            }
            contribution +=
                weight * Phase(towardLight, cameraRay) * IncidentTransmittance(position, towardLight, distance);
        }
        source += power * shadow * contribution;
    }
    return LightParameters.x * source;
}
float3 SegmentIntegral(float3 extinction, float distance)
{
    const float SmallOpticalDepth = 0.001, DivisionFloor = 1.0e-20;
    const float QuadraticDenominator = 6.0;
    float3 opticalDepth = min(extinction * distance, MaximumOpticalDepth);
    float3 integral = (1 - exp(-opticalDepth)) / max(extinction, DivisionFloor);
    [unroll] for (uint channel = 0; channel < 3; ++channel) if (opticalDepth[channel] < SmallOpticalDepth)
        integral[channel] = distance * (1 - opticalDepth[channel] * 0.5 +
                                        opticalDepth[channel] * opticalDepth[channel] / QuadraticDenominator);
    return integral;
}
float4 PSInject(float4 position : SV_POSITION) : SV_TARGET
{
    uint2 pixel = uint2(position.xy);
    uint gridWidth = uint(ViewportGrid.z), gridHeight = uint(ViewportGrid.w);
    uint slice = pixel.x / gridWidth;
    bool transmissionPlane = pixel.y >= gridHeight;
    float2 uv = (float2(pixel.x % gridWidth, pixel.y % gridHeight) + 0.5) / ViewportGrid.zw;
    float3 origin = WorldPosition(uv, 0), ray = WorldPosition(uv, 1) - origin;
    float rayLength = max(length(ray), MinimumRayLength), extent = min(rayLength, Medium.w);
    float3 direction = ray / rayLength;
    float2 interval = MediumInterval(origin, direction, extent);
    if (AmbientSource.w > 0.0)
    {
        interval = float2(0.0, extent);
    }
    float sliceLength = extent / GridOptions.y;
    interval = float2(max(interval.x, slice * sliceLength), min(interval.y, (slice + 1) * sliceLength));
    float stepLength = max(interval.y - interval.x, 0) / GridOptions.z;
    float3 radiance = 0, transmittance = 1;
    if (stepLength > 0)
    {
        [loop] for (uint index = 0; index < GridOptions.z; ++index)
        {
            float3 world = origin + direction * (interval.x + (index + 0.5) * stepLength);
            float density = MediumDensity(world);
            float atmosphere = 0.0;
            if (AmbientSource.w > 0.0 && Medium.x > 0.0)
            {
                atmosphere = Medium.x;
                if (AmbientSource.w > 1.5 && AmbientSource.w < 2.5)
                {
                    atmosphere *= exp(-min(Medium.z * max(world.y - Medium.y, 0.0), 80.0));
                }
                if (AmbientSource.w > 2.5)
                {
                    float midpoint = interval.x + (index + 0.5) * stepLength;
                    float firstT = max(1.0 - (midpoint - stepLength * 0.5) / Medium.w, 0.00001);
                    float lastT = max(1.0 - (midpoint + stepLength * 0.5) / Medium.w, 0.00001);
                    atmosphere = log(firstT / lastT) / max(stepLength, 0.00001);
                }
            }
            density += atmosphere;
            float3 sigmaT = density * (AbsorptionDensity.rgb + ScatteringModulation.rgb);
            if (!transmissionPlane && density > 0)
            {
                float3 source =
                    density * (EmissionFrequency.rgb +
                               ScatteringModulation.rgb * (AmbientSource.rgb + DirectSource(world, direction)));
                radiance += transmittance * source * SegmentIntegral(sigmaT, stepLength);
            }
            transmittance *= exp(-min(sigmaT * stepLength, MaximumOpticalDepth));
        }
    }
    return float4(transmissionPlane ? transmittance : radiance, 1);
}
float4 PSPrefix(float4 position : SV_POSITION) : SV_TARGET
{
    uint2 pixel = uint2(position.xy);
    uint gridWidth = uint(ViewportGrid.z), gridHeight = uint(ViewportGrid.w);
    uint slice = pixel.x / gridWidth;
    bool transmissionPlane = pixel.y >= gridHeight;
    float3 result = PreviousTransport.Load(int3(pixel, 0)).rgb;
    if (slice >= Control.w)
    {
        uint2 left = pixel - uint2(Control.w * gridWidth, 0);
        uint2 leftTransmission = uint2(left.x, left.y % gridHeight + gridHeight);
        float3 transmission = PreviousTransport.Load(int3(leftTransmission, 0)).rgb;
        result *= transmission;
        if (!transmissionPlane)
        {
            result += PreviousTransport.Load(int3(left, 0)).rgb;
        }
    }
    if (Control.w * 2 >= GridOptions.y)
    {
        result = min(result, MaximumHalfRadiance);
    }
    return float4(result, 1);
}

#endif
