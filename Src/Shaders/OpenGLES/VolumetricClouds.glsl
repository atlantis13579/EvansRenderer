#version 300 es
precision highp float;
precision highp int;

precision highp float;
precision highp int;
#include "ShadowAtlasReceiver.glsl"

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

#include "ShadowRayQuery.glsl"

// Independent OpenGLES procedural cloud transport and opaque composition.
// Pharr, Jakob and Humphreys, PBRT v4, Volume Scattering and Equation of Transfer.
// https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance
// EVANS_CLOUD_COMPOSITE selects the resolved-scene consumer of paired S.rgb/T.rgb planes.
#if defined(EVANS_CLOUD_COMPOSITE)
// Paired-plane opaque composition uses the native GL bottom-left image origin.
// Geometry converts canonical clip Z to GL clip Z; sampled hardware depth is
// already the canonical [0,1] value.
precision highp float;
precision highp int;
#ifdef EVANS_VERTEX_STAGE
void main()
{
    const float FullscreenReach = 3.0;
    vec2 location = gl_VertexID == 0   ? vec2(-1.0, -1.0)
                    : gl_VertexID == 1 ? vec2(FullscreenReach, -1.0)
                                       : vec2(-1.0, FullscreenReach);
    gl_Position = vec4(location, 0.0, 1.0);
}
#else
uniform mat4 FogInverseCamera;
uniform vec4 FogMedium; // extinction, base height, height falloff, distance limit
uniform vec4 FogRadiance;
uniform vec4 FogViewGrid; // viewport XY and logical cell grid XY
uniform uvec4 FogControl; // integration/composition, depth slices, samples, enabled
uniform vec4 WaterBounds, WaterSun, WaterIrradiance, WaterWaveA, WaterWaveB;
uniform highp sampler2D FogSceneColor;
uniform highp sampler2D FogSceneDepth;
uniform highp sampler2D FogTexture;
layout(location = 0) out vec4 OutTransport;

const float MidpointOffset = 0.5;
const float MinimumSegmentExtent = 1.0e-6;
const float HalfFloatCeiling = 65504.0;
const vec4 VacuumTransport = vec4(0.0, 0.0, 0.0, 1.0);

vec3 ReconstructMediumPoint(vec2 imageUV, float hardwareDepth)
{
    vec4 position = FogInverseCamera * vec4(imageUV * 2.0 - 1.0, hardwareDepth, 1.0);
    return position.xyz / position.w;
}

vec4 SampleBoundaryTransmission(vec2 imageUV, uint endpoint)
{
    if (endpoint == 0u)
    {
        return vec4(1, 1, 1, 1);
    }
    vec2 inset = MidpointOffset / FogViewGrid.zw;
    vec2 boundedUV = clamp(imageUV, inset, 1.0 - inset);
    vec2 atlasUV = vec2((float(endpoint - 1u) + boundedUV.x) / float(FogControl.y), boundedUV.y);
    atlasUV.y = (atlasUV.y + 1.0) * 0.5;
    return textureLod(FogTexture, atlasUV, 0.0);
}
vec4 SampleBoundary(vec2 imageUV, uint endpoint)
{
    if (endpoint == 0u)
    {
        return VacuumTransport;
    }
    vec2 inset = MidpointOffset / FogViewGrid.zw;
    vec2 boundedUV = clamp(imageUV, inset, 1.0 - inset);
    vec2 atlasUV = vec2((float(endpoint - 1u) + boundedUV.x) / float(FogControl.y), boundedUV.y);
    atlasUV.y *= 0.5;
    return textureLod(FogTexture, atlasUV, 0.0);
}
float WaterFocus(vec2 entry, float depth)
{
    float a = dot(WaterWaveA.xy, entry), b = dot(WaterWaveB.xy, entry);
    float warp = sin(0.43 * a - 0.63 * b + WaterWaveA.z - WaterWaveB.z);
    float ridge =
        pow(clamp(0.5 + 0.5 * cos(a + WaterWaveA.z + 2.1 * sin(b + WaterWaveB.z + 0.65 * warp)), 0.0, 1.0), 16.0);
    float crossRidge =
        pow(clamp(0.5 + 0.5 * cos(b + WaterWaveB.z - 1.2 * sin(0.63 * a + WaterWaveA.z)), 0.0, 1.0), 12.0);
    float weight = WaterWaveA.w + WaterWaveB.w;
    return mix(1.0, 0.07 + (8.2 * WaterWaveA.w * ridge + 5.8 * WaterWaveB.w * crossRidge) / max(weight, 0.01),
               min(1.0, 1.35 * weight) * (1.0 - exp(-0.65 * depth)));
}
vec3 WaterColumn(vec3 start, vec3 endPoint, vec3 color)
{
    if (WaterBounds.w <= 0.0)
    {
        return color;
    }
    float distanceToHit = length(endPoint - start);
    vec3 d = (endPoint - start) / max(distanceToHit, 1e-6);
    float span = min(distanceToHit, 8.0 / WaterBounds.w);
    if (abs(d.y) > 1e-5)
    {
        span = min(span, ((d.y > 0.0 ? WaterBounds.x : WaterBounds.y) - start.y) / d.y);
    }
    float h = dot(d.xz, d.xz), b = dot(d.xz, start.xz);
    if (h > 1e-5)
    {
        span =
            min(span, (sqrt(max(0.0, b * b + h * (WaterBounds.z * WaterBounds.z - dot(start.xz, start.xz)))) - b) / h);
    }
    if (span <= 0.0)
    {
        return color;
    }
    vec3 extinction = WaterBounds.w * vec3(2.5, 0.83, 0.64);
    vec3 light = WaterIrradiance.rgb * vec3(0.015, 0.075, 0.10);
    float phase = 0.84 * pow(max(0.36, 1.16 - 0.8 * dot(d, WaterSun.xyz)), -1.5);
    float t = 0.0, stride = 0.55;
    vec3 integrated = vec3(0.0), transmission = vec3(1.0);
    while (t < span)
    {
        float endT = min(t + stride, span);
        vec3 segmentT = exp(-extinction * (endT - t));
        vec3 p = start + d * (0.5 * (t + endT));
        float depth = max(0.0, WaterBounds.x - p.y), sunDistance = depth / max(0.05, WaterSun.y);
        float focus = WaterFocus(p.xz + WaterSun.xz * sunDistance, depth);
        vec3 source = light * (0.045 + phase * focus * exp(-0.85 * WaterBounds.w * sunDistance));
        integrated += transmission * (1.0 - segmentT) * source;
        transmission *= segmentT;
        t = endT;
        stride *= 1.06;
    }
    return integrated + transmission * color;
}
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec2 imageUV = gl_FragCoord.xy / FogViewGrid.xy;
    vec3 nearPosition = ReconstructMediumPoint(imageUV, 0.0);
    float extent = min(length(ReconstructMediumPoint(imageUV, 1.0) - nearPosition), FogMedium.w);
    float depth = texelFetch(FogSceneDepth, pixel, 0).r;
    vec3 surfacePoint = ReconstructMediumPoint(imageUV, depth);
    float distanceToSurface = length(surfacePoint - nearPosition);
    float endpoint = clamp(distanceToSurface / max(extent, MinimumSegmentExtent), 0.0, 1.0) * float(FogControl.y);
    uint before = uint(endpoint);
    uint after = min(before + 1u, FogControl.y);
    vec4 medium = mix(SampleBoundary(imageUV, before), SampleBoundary(imageUV, after), endpoint - float(before));
    vec3 transmittance = (mix(SampleBoundaryTransmission(imageUV, before), SampleBoundaryTransmission(imageUV, after),
                              endpoint - float(before)))
                             .rgb;
    vec4 surface = texelFetch(FogSceneColor, pixel, 0);
    vec3 lit = WaterColumn(nearPosition, surfacePoint, surface.rgb * transmittance + medium.rgb);
    OutTransport = vec4(clamp(lit, 0.0, HalfFloatCeiling), surface.a);
}
#endif

#else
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

// Native ES 3.0 bounded RGB single scattering and ordered transport scan.
// GLSL uses bottom-left texture coordinates. Geometry remaps canonical clip Z
// into GL clip space, so sampled depth already lies in canonical [0,1].
// HG: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Hillis and Steele, "Data Parallel Algorithms" (1986): associative prefix scan.
// Camera and incident-light paths share RGB extinction. Multiple scattering
// is omitted; area lights use four-point rectangular quadrature.
precision highp float;
precision highp int;
#ifdef EVANS_VERTEX_STAGE
void main()
{
    const float TriangleReach = 3.0;
    vec2 corner = gl_VertexID == 1   ? vec2(TriangleReach, -1.0)
                  : gl_VertexID == 2 ? vec2(-1.0, TriangleReach)
                                     : vec2(-1.0);
    gl_Position = vec4(corner, 0.0, 1.0);
}
#else
const int LightCountLimit = 4;
const int CascadeCountLimit = 4;
uniform mat4 FogInverseCamera;
uniform vec4 FogMedium;
uniform vec4 FogRadiance;
uniform vec4 FogViewGrid;
uniform uvec4 FogControl;
uniform vec4 VolumeScattering; // RGB scattering albedo, HG asymmetry.
uniform vec4 VolumeParameters; // Direct-light scale, normalized shadow bias.
uniform uvec4 VolumeControl;   // Light count, shadow mode, primary index, scan stride.
uniform mat4 VolumeShadowMatrix;
uniform vec4 VolumeLightPosition[LightCountLimit];
uniform vec4 VolumeLightDirection[LightCountLimit];
uniform vec4 VolumeLightColor[LightCountLimit];
uniform vec4 VolumeLightArea[LightCountLimit];
struct VolumeEmitter
{
    vec4 PositionKind, DirectionPower, ColorShadow, AreaExtent;
};
#ifdef EVANS_VOLUME_FULL_LIGHTS
// ES 3.1 variant: scattering positions are not bounded by opaque tile depths.
layout(std430, binding = 0) readonly buffer VolumeSceneStorage
{
    vec4 VolumeSceneWords[];
};
#endif
VolumeEmitter ReadVolumeEmitter(int index)
{
#ifdef EVANS_VOLUME_FULL_LIGHTS
    // Scalar-vector loads avoid aggregate SSBO-return bugs in ANGLE's HLSL path.
    const int WordsPerEmitter = 4;
    const int PositionWord = 0, DirectionWord = 1, ColorWord = 2, AreaWord = 3;
    int first = index * WordsPerEmitter;
    return VolumeEmitter(VolumeSceneWords[first + PositionWord], VolumeSceneWords[first + DirectionWord],
                         VolumeSceneWords[first + ColorWord], VolumeSceneWords[first + AreaWord]);
#else
    return VolumeEmitter(VolumeLightPosition[index], VolumeLightDirection[index], VolumeLightColor[index],
                         VolumeLightArea[index]);
#endif
}

uniform mat4 VolumeCascadeMatrix[CascadeCountLimit];
uniform vec4 VolumeCascadeEnds;
uniform vec4 VolumeBlendBegin;
uniform vec4 VolumeEyeDepth;
uniform vec4 VolumeCascadeRange;
uniform vec4 VolumeFilter;
uniform vec4 MediaShadowEncoding[CascadeCountLimit + 1];
uniform vec4 MediaShadowParameters;
uniform uvec4 MediaShadowOptions;
uniform vec4 MediaAbsorptionDensity;
uniform vec4 MediaScatteringModulation;
uniform vec4 MediaEmissionFrequency;
uniform vec4 MediaBoundsMinimum;
uniform vec4 MediaBoundsMaximum;
uniform uvec4 MediaOptions;
uniform vec4 MediaDensityGrid;
uniform highp sampler2D DensityImage;
uniform vec4 CloudCoverageWeather; // coverage, weather variation, weather frequency, shape frequency
uniform vec4 CloudDetailProfile;   // erosion frequency/strength, bottom fade end, top fade start
uniform vec4 CloudOffsetSeed;      // world-space field offset XYZ, integer seed
uniform vec4 CloudShape;           // horizontal edge fade, density contrast, reserved
uniform highp sampler2D PreviousSegments;
uniform highp sampler2D PrimaryDepth;
uniform highp sampler2D CascadeDepth0;
uniform highp sampler2D CascadeDepth1;
uniform highp sampler2D CascadeDepth2;
uniform highp sampler2D CascadeDepth3;
layout(location = 0) out vec4 OutTransport;

const float Pi = 3.14159265358979323846;
const float MaximumOpticalDepth = 80.0;
const float RayLengthFloor = 1.0e-6;
const float LightDistanceSquaredFloor = 1.0e-4;
const float ProjectionFloor = 1.0e-7;
const float HalfRadianceLimit = 65504.0;
const float BasisParallelThreshold = 0.99;
const uint DirectionalLight = 0u, PointLight = 1u;
const uint SingleShadow = 1u, CascadedShadow = 2u;
const int RectangleAxisSteps = 2;
const float RectangleWeight = 1.0 / float(RectangleAxisSteps * RectangleAxisSteps);

vec3 NormalizeOr(vec3 value, vec3 fallback)
{
    float squareLength = dot(value, value);
    return squareLength > LightDistanceSquaredFloor ? value * inversesqrt(squareLength) : fallback;
}
vec3 WorldFromImage(vec2 uv, float depth)
{
    vec4 homogeneous = FogInverseCamera * vec4(uv * 2.0 - 1.0, depth, 1.0);
    return homogeneous.xyz / homogeneous.w;
}
float PhaseDensity(vec3 towardLight, vec3 awayFromCamera)
{
    // Incoming light travel and outgoing eye travel are both negatives of these
    // vectors. Their cosine gives forward scattering for positive g near +1.
    float cosine = clamp(dot(towardLight, awayFromCamera), -1.0, 1.0);
    float g = VolumeScattering.w;
    float denominator = 1.0 + g * g - 2.0 * g * cosine;
    return (1.0 - g * g) / (4.0 * Pi * denominator * sqrt(denominator));
}
float CompareShadow(highp sampler2D image, ivec2 pixel, float receiver)
{
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, textureSize(image, 0))))
    {
        return 1.0;
    }
    return receiver <= texelFetch(image, pixel, 0).r ? 1.0 : 0.0;
}
float LinearComparison(highp sampler2D image, vec2 uv, float receiver)
{
    vec2 location = uv * vec2(textureSize(image, 0)) - 0.5;
    ivec2 origin = ivec2(floor(location));
    vec2 weight = fract(location);
    vec2 rows = vec2(
        mix(CompareShadow(image, origin, receiver), CompareShadow(image, origin + ivec2(1, 0), receiver), weight.x),
        mix(CompareShadow(image, origin + ivec2(0, 1), receiver), CompareShadow(image, origin + ivec2(1, 1), receiver),
            weight.x));
    return mix(rows.x, rows.y, weight.y);
}
const float TexelCenter = 0.5, HomogeneousEpsilon = 1.0e-7, MaximumMapFraction = 0.25;
const uint MediaSoftFilter = 2u, MediaMomentFilter = 3u;
float TopLeftDepth(highp sampler2D image, ivec2 location)
{
    ivec2 extent = textureSize(image, 0);
    if (any(lessThan(location, ivec2(0))) || any(greaterThanEqual(location, extent)))
    {
        return 1.0;
    }
    return texelFetch(image, ivec2(location.x, extent.y - 1 - location.y), 0).r;
}
float Comparison(highp sampler2D image, ivec2 location, float receiver)
{
    return receiver <= TopLeftDepth(image, location) ? 1.0 : 0.0;
}
float BilinearVisibility(highp sampler2D image, vec2 uv, float receiver)
{
    vec2 footprint = uv * vec2(textureSize(image, 0)) - TexelCenter;
    ivec2 first = ivec2(floor(footprint));
    vec2 weight = fract(footprint);
    float upper = mix(Comparison(image, first, receiver), Comparison(image, first + ivec2(1, 0), receiver), weight.x);
    float lower =
        mix(Comparison(image, first + ivec2(0, 1), receiver), Comparison(image, first + ivec2(1), receiver), weight.x);
    return mix(upper, lower, weight.y);
}
float LightAxisDistance(float depth, vec4 metric)
{
    if (metric.x == 0.0)
    {
        return depth * metric.y;
    }
    return 1.0 / mix(1.0 / metric.x, 1.0 / metric.y, depth);
}
vec2 DiskLocation(uint index, uint count)
{
    const float GoldenAngle = Pi * (3.0 - sqrt(5.0));
    float angle = GoldenAngle * float(index);
    float radius = sqrt((float(index) + TexelCenter) / float(count));
    return radius * vec2(cos(angle), sin(angle));
}
vec2 ShadowFootprint(float radius, vec2 plane, vec2 resolution, float requestedLimit)
{
    vec2 projected = radius / plane;
    float span = max(projected.x * resolution.x, projected.y * resolution.y);
    float limit = min(requestedLimit, min(resolution.x, resolution.y) * MaximumMapFraction);
    return span > limit ? projected * (limit / span) : projected;
}
float EvaluatePCSS(highp sampler2D image, int projectionIndex, vec4 clip, float bias)
{
    if (clip.w <= HomogeneousEpsilon || (MediaShadowOptions.z & (1u << uint(projectionIndex))) == 0u)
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
    vec4 metric = MediaShadowEncoding[projectionIndex];
    vec2 resolution = vec2(textureSize(image, 0));
    bool perspective = metric.x > 0.0;
    float lightSize = perspective ? MediaShadowParameters.x : MediaShadowParameters.y;
    float comparisonDepth = projected.z - bias;
    if (lightSize == 0.0)
    {
        return Comparison(image, ivec2(floor(center * resolution)), comparisonDepth);
    }
    float receiverDistance = LightAxisDistance(projected.z, metric);
    float searchRadius =
        perspective ? lightSize * (receiverDistance - metric.x) / receiverDistance : lightSize * receiverDistance;
    vec2 searchFootprint = ShadowFootprint(searchRadius, metric.zw, resolution, MediaShadowParameters.z);
    float distanceSum = 0.0;
    uint blockerCount = 0u;
    for (uint index = 0u; index < MediaShadowOptions.x; ++index)
    {
        vec2 uv = center + DiskLocation(index, MediaShadowOptions.x) * searchFootprint;
        float blocker = TopLeftDepth(image, ivec2(floor(uv * resolution)));
        if (blocker < comparisonDepth)
        {
            distanceSum += LightAxisDistance(blocker, metric);
            ++blockerCount;
        }
    }
    if (blockerCount == 0u)
    {
        return 1.0;
    }
    float blockerDistance = distanceSum / float(blockerCount);
    float separation = max(receiverDistance - blockerDistance, 0.0);
    float filterRadius = lightSize * separation;
    if (perspective)
    {
        filterRadius *= metric.x / (blockerDistance * receiverDistance);
    }
    vec2 filterFootprint = ShadowFootprint(filterRadius, metric.zw, resolution, MediaShadowParameters.w);
    float visibility = 0.0;
    for (uint index = 0u; index < MediaShadowOptions.y; ++index)
    {
        visibility += BilinearVisibility(image, center + DiskLocation(index, MediaShadowOptions.y) * filterFootprint,
                                         comparisonDepth);
    }
    return visibility / float(MediaShadowOptions.y);
}
vec4 MomentTexel(highp sampler2D image, ivec2 pixel)
{
    ivec2 size = textureSize(image, 0);
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, size)))
    {
        return vec4(1.0);
    }
    return texelFetch(image, ivec2(pixel.x, size.y - 1 - pixel.y), 0).rgba;
}
vec4 FilteredMoment(highp sampler2D image, vec2 uv)
{
    vec2 pixel = uv * vec2(textureSize(image, 0)) - TexelCenter;
    ivec2 lower = ivec2(floor(pixel));
    vec2 weight = fract(pixel);
    vec4 top = mix(MomentTexel(image, lower), MomentTexel(image, lower + ivec2(1, 0)), weight.x);
    vec4 bottom = mix(MomentTexel(image, lower + ivec2(0, 1)), MomentTexel(image, lower + ivec2(1)), weight.x);
    return mix(top, bottom, weight.y);
}
float EvaluateMoments(highp sampler2D image, int projectionIndex, vec4 clip, float bias)
{
    if (clip.w <= HomogeneousEpsilon || (MediaShadowOptions.x & (1u << uint(projectionIndex))) == 0u)
    {
        return 1.0;
    }
    vec3 projected = clip.xyz / clip.w;
    vec2 uv = vec2(projected.x + 1.0, 1.0 - projected.y) * 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }
    float receiver = dot(MediaShadowEncoding[projectionIndex].xyz, vec3(clip.zw, 1.0));
    vec4 moments = FilteredMoment(image, uv);
    return MomentShadowVisibility(moments, receiver - bias, MediaShadowParameters.x, MediaShadowParameters.y,
                                  MediaShadowEncoding[projectionIndex].w);
}

float VisibilityInMap(highp sampler2D image, vec4 clip, int projection)
{
    if (MediaOptions.y == MediaSoftFilter)
    {
        return EvaluatePCSS(image, projection, clip, VolumeParameters.y);
    }
    if (MediaOptions.y == MediaMomentFilter)
    {
        return EvaluateMoments(image, projection, clip, VolumeParameters.y);
    }
    if (clip.w <= ProjectionFloor)
    {
        return 1.0;
    }
    vec3 projected = clip.xyz / clip.w;
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    {
        return 1.0;
    }
    ivec2 extent = textureSize(image, 0);
    float receiver = projected.z - VolumeParameters.y;
    int radius = int(VolumeFilter.x);
    if (radius == 0)
    {
        return CompareShadow(image, min(ivec2(uv * vec2(extent)), extent - 1), receiver);
    }
    float visibility = 0.0;
    for (int row = -radius; row <= radius; ++row)
    {
        for (int column = -radius; column <= radius; ++column)
        {
            visibility += LinearComparison(image, uv + vec2(column, row) / vec2(extent), receiver);
        }
    }
    return visibility / VolumeFilter.y;
}
float VisibilityInCascade(int cascade, vec3 world)
{
    vec4 clip = VolumeCascadeMatrix[cascade] * vec4(world, 1.0);
    // ES 3.0 sampler arrays require constant indices. Named samplers keep each
    // cascade independently bound without relying on a newer language version.
    if (cascade == 0)
    {
        return VisibilityInMap(CascadeDepth0, clip, 1);
    }
    if (cascade == 1)
    {
        return VisibilityInMap(CascadeDepth1, clip, 2);
    }
    if (cascade == 2)
    {
        return VisibilityInMap(CascadeDepth2, clip, 3);
    }
    return VisibilityInMap(CascadeDepth3, clip, 4);
}
// Virtual depth and page directory share the exclusive cascade slots.
// Each PCF corner resolves its own page or pinned coarse ancestor.
#include "VirtualShadowVolume.glsl"

float PrimaryVisibility(vec3 world)
{
    if (ShadowRayEnabled())
    {
        return 1.0;
    }
    if (VolumeFilter.z != 0.0 && VolumeControl.y != 0u)
    {
        return VirtualVisibility(world, VolumeParameters.y);
    }
    if (VolumeControl.y == SingleShadow)
    {
        return VisibilityInMap(PrimaryDepth, VolumeShadowMatrix * vec4(world, 1.0), 0);
    }
    if (VolumeControl.y != CascadedShadow)
    {
        return 1.0;
    }
    float depth = dot(VolumeEyeDepth, vec4(world, 1.0));
    if (depth < VolumeCascadeRange.x || depth > VolumeCascadeRange.y)
    {
        return 1.0;
    }
    int cascade = 0, count = int(VolumeCascadeRange.z);
    while (cascade + 1 < count && depth > VolumeCascadeEnds[cascade])
    {
        ++cascade;
    }
    float visibility = VisibilityInCascade(cascade, world);
    if (cascade + 1 < count && depth > VolumeBlendBegin[cascade])
    {
        float span = max(VolumeCascadeEnds[cascade] - VolumeBlendBegin[cascade], RayLengthFloor);
        float blend = clamp((depth - VolumeBlendBegin[cascade]) / span, 0.0, 1.0);
        visibility = mix(visibility, VisibilityInCascade(cascade + 1, world), blend);
    }
    return visibility;
}
vec2 mediumRange(vec3 origin, vec3 direction, float maximumDistance)
{
    vec2 range = vec2(0.0, maximumDistance);
    for (int axis = 0; axis < 3; ++axis)
    {
        if (abs(direction[axis]) <= RayLengthFloor)
        {
            if (origin[axis] < MediaBoundsMinimum[axis] || origin[axis] > MediaBoundsMaximum[axis])
            {
                return vec2(0.0);
            }
        }
        else
        {
            vec2 intersections =
                (vec2(MediaBoundsMinimum[axis], MediaBoundsMaximum[axis]) - origin[axis]) / direction[axis];
            range.x = max(range.x, min(intersections.x, intersections.y));
            range.y = min(range.y, max(intersections.x, intersections.y));
        }
    }
    range.y = max(range.y, range.x);
    return range;
}
// Coverage weather, height profiles and cellular erosion follow the separation
// described by Schneider/Vos, The Real-Time Volumetric Cloudscapes (2015).
// Value-noise octaves are evaluated directly: no authored weather/noise textures.
// PCG3D is the multidimensional hash from Jarzynski/Olano, JCGT (2020).
// https://jcgt.org/published/0009/03/02/
vec3 cloudFeature(ivec3 cell)
{
    const uint LcgMultiplier = 1664525u, LcgIncrement = 1013904223u;
    const uint PermuteShift = 16u, MantissaMask = 0x00ffffffu;
    const float MantissaReciprocal = 1.0 / 16777216.0;
    uvec3 bits = uvec3(cell) + uint(CloudOffsetSeed.w);
    bits = bits * LcgMultiplier + LcgIncrement;
    bits.x += bits.y * bits.z;
    bits.y += bits.z * bits.x;
    bits.z += bits.x * bits.y;
    bits ^= bits >> PermuteShift;
    bits.x += bits.y * bits.z;
    bits.y += bits.z * bits.x;
    bits.z += bits.x * bits.y;
    return vec3(bits & MantissaMask) * MantissaReciprocal;
}
float cloudValue(vec3 coordinate)
{
    const float HermiteCoefficient = 3.0;
    const uint CubeCorners = 8u;
    ivec3 lower = ivec3(floor(coordinate));
    vec3 f = fract(coordinate);
    vec3 blend = f * f * (HermiteCoefficient - 2.0 * f);
    float sum = 0.0;
    for (uint index = 0u; index < CubeCorners; ++index)
    {
        uvec3 side = uvec3(index & 1u, (index >> 1u) & 1u, (index >> 2u) & 1u);
        vec3 weight = mix(vec3(1.0) - blend, blend, vec3(side));
        sum += cloudFeature(lower + ivec3(side)).x * weight.x * weight.y * weight.z;
    }
    return sum;
}
float cloudOctaves(vec3 point)
{
    const int Octaves = 3;
    const float FrequencyGrowth = 2.0, AmplitudeDecay = 0.5;
    float numerator = 0.0, denominator = 0.0, amplitude = 1.0;
    for (int octave = 0; octave < Octaves; ++octave)
    {
        numerator += amplitude * cloudValue(point);
        denominator += amplitude;
        point *= FrequencyGrowth;
        amplitude *= AmplitudeDecay;
    }
    return numerator / denominator;
}
float cloudWorley(vec3 point)
{
    const float CubeDiagonalSquared = 3.0;
    ivec3 base = ivec3(floor(point));
    vec3 fraction = fract(point);
    float distanceSquared = CubeDiagonalSquared;
    for (int z = -1; z <= 1; ++z)
    {
        for (int x = -1; x <= 1; ++x)
        {
            for (int y = -1; y <= 1; ++y)
            {
                ivec3 adjacent = ivec3(x, y, z);
                vec3 offset = vec3(adjacent) + cloudFeature(base + adjacent) - fraction;
                distanceSquared = min(distanceSquared, dot(offset, offset));
            }
        }
    }
    return clamp(sqrt(distanceSquared), 0.0, 1.0);
}
float densityCell(ivec3 cell)
{
    ivec3 size = ivec3(MediaDensityGrid.xyz);
    if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, size)))
    {
        return 0.0;
    }
    int columns = int(MediaDensityGrid.w);
    ivec2 tile = ivec2(cell.z % columns, cell.z / columns);
    const float UnormByteMaximum = 255.0;
    const uint ByteBitCount = 8u;
    uvec4 bytes = uvec4(round(texelFetch(DensityImage, tile * size.xy + cell.xy, 0) * UnormByteMaximum));
    uint bits =
        bytes.x | (bytes.y << ByteBitCount) | (bytes.z << (2u * ByteBitCount)) | (bytes.w << (3u * ByteBitCount));
    return uintBitsToFloat(bits);
}
float densityFromGrid(vec3 position)
{
    // Point sampling avoids filtering the RGBA8 representation of a float.
    vec3 gridPoint =
        (position - MediaBoundsMinimum.xyz) / (MediaBoundsMaximum.xyz - MediaBoundsMinimum.xyz) * MediaDensityGrid.xyz -
        0.5;
    ivec3 lower = ivec3(floor(gridPoint));
    vec3 blend = gridPoint - vec3(lower);
    float result = 0.0;
    for (int corner = 0; corner < 8; ++corner)
    {
        int x = corner & 1, y = (corner >> 1) & 1, z = (corner >> 2) & 1;
        vec3 weight =
            vec3(x == 0 ? 1.0 - blend.x : blend.x, y == 0 ? 1.0 - blend.y : blend.y, z == 0 ? 1.0 - blend.z : blend.z);
        result += densityCell(lower + ivec3(x, y, z)) * weight.x * weight.y * weight.z;
    }
    return MediaAbsorptionDensity.w * result;
}
float densityAt(vec3 world)
{
    if (MediaDensityGrid.x > 0.0)
    {
        return densityFromGrid(world + CloudOffsetSeed.xyz);
    }
    const float CoverageEpsilon = 1.0e-4;
    vec3 box = (world - MediaBoundsMinimum.xyz) / (MediaBoundsMaximum.xyz - MediaBoundsMinimum.xyz);
    float layer = smoothstep(0.0, CloudDetailProfile.z, box.y) * (1.0 - smoothstep(CloudDetailProfile.w, 1.0, box.y));
    float edge = min(min(box.x, 1.0 - box.x), min(box.z, 1.0 - box.z));
    float profile = layer * smoothstep(0.0, CloudShape.x, edge);
    float result = 0.0;
    if (profile > 0.0 && CloudCoverageWeather.x > 0.0)
    {
        vec3 samplePoint = world - MediaBoundsMinimum.xyz + CloudOffsetSeed.xyz;
        float weather = cloudOctaves(vec3(samplePoint.x, 0.0, samplePoint.z) * CloudCoverageWeather.z);
        float coverage = clamp(CloudCoverageWeather.x + CloudCoverageWeather.y * (weather * 2.0 - 1.0), 0.0, 1.0);
        float shape = clamp((cloudOctaves(samplePoint * CloudCoverageWeather.w) - (1.0 - coverage)) /
                                max(coverage, CoverageEpsilon),
                            0.0, 1.0);
        if (shape > 0.0 && CloudDetailProfile.y > 0.0)
        {
            shape =
                clamp(shape - CloudDetailProfile.y * cloudWorley(samplePoint * CloudDetailProfile.x) * (1.0 - shape),
                      0.0, 1.0);
        }
        result = MediaAbsorptionDensity.w * pow(clamp(profile * shape, 0.0, 1.0), CloudShape.y);
    }
    return result;
}
vec3 transmittanceToEmitter(vec3 world, vec3 towardLight, float lightDistance)
{
    vec2 bounds = mediumRange(world, towardLight, lightDistance);
    float densityIntegral = 0.0;
    if (bounds.y > bounds.x && MediaAbsorptionDensity.w > 0.0)
    {
        densityIntegral = 0.0;
        float interval = (bounds.y - bounds.x) / float(MediaOptions.x);
        for (uint index = 0u; index < MediaOptions.x; ++index)
        {
            densityIntegral += interval * densityAt(world + towardLight * (bounds.x + (float(index) + 0.5) * interval));
        }
    }
    return exp(-min((MediaAbsorptionDensity.rgb + MediaScatteringModulation.rgb) * densityIntegral,
                    vec3(MaximumOpticalDepth)));
}
vec3 LightGeometry(VolumeEmitter light, vec3 world, vec3 cameraRay)
{
    uint type = uint(light.PositionKind.w);
    bool directional = type == DirectionalLight,
         rectangle = type != DirectionalLight && (type != PointLight && int(type) != 3);
    vec3 normal = NormalizeOr(light.DirectionPower.xyz, vec3(0.0, 1.0, 0.0));
    vec3 tangent = vec3(0.0), bitangent = vec3(0.0);
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0, StratumCenter = 0.5;
    int steps = 1;
    if (rectangle)
    {
        vec3 helper = abs(normal.y) < BasisParallelThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        tangent = normalize(cross(helper, normal));
        bitangent = cross(normal, tangent);
        steps = light.AreaExtent.w > 0.0 ? int(clamp(light.AreaExtent.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                         : RectangleAxisSteps;
    }
    vec3 integral = vec3(0.0);
    // Keep one native density march instead of one per light branch.
    // Point/directional lights have a single quadrature sample.
    for (int sampleIndex = 0; sampleIndex < steps * steps; ++sampleIndex)
    {
        vec3 direction = normal;
        float distanceToLight = length(MediaBoundsMaximum.xyz - MediaBoundsMinimum.xyz), weight = 1.0;
        if (!directional)
        {
            vec2 offset =
                ((vec2(sampleIndex % steps, sampleIndex / steps) + StratumCenter) / float(steps) - StratumCenter) *
                light.AreaExtent.xy;
            vec3 delta = light.PositionKind.xyz + tangent * offset.x + bitangent * offset.y - world;
            direction = NormalizeOr(delta, rectangle ? -normal : normal);
            distanceToLight = length(delta);
            weight = (LightRangeWindow(delta, light.AreaExtent.z) *
                      SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.AreaExtent.xy)) /
                     max(dot(delta, delta), LightDistanceSquaredFloor);
            if (rectangle)
            {
                weight *=
                    light.AreaExtent.x * light.AreaExtent.y * max(dot(normal, -direction), 0.0) / float(steps * steps);
            }
        }
        integral +=
            weight * PhaseDensity(direction, cameraRay) * transmittanceToEmitter(world, direction, distanceToLight);
    }
    return integral;
}
vec3 MediumSource(vec3 world, vec3 cameraRay)
{
    vec3 direct = vec3(0.0);
    if (VolumeParameters.x > 0.0)
    {
        float primaryVisibility = VolumeControl.y == 0u ? 1.0 : PrimaryVisibility(world);
        for (int index = 0; index < int(VolumeControl.x); ++index)
        {
            VolumeEmitter light = ReadVolumeEmitter(index);
            vec3 radiance =
                min(light.ColorShadow.rgb, vec3(HalfRadianceLimit)) * min(light.DirectionPower.w, HalfRadianceLimit);
            if (!any(greaterThan(radiance, vec3(0.0))))
            {
                continue;
            }
            vec3 rayToward =
                uint(light.PositionKind.w) == 0u ? light.DirectionPower.xyz : light.PositionKind.xyz - world;
            float visibility =
                VolumeControl.y != 0u && uint(index) == VolumeControl.z
                    ? (ShadowRayEnabled() ? ShadowRayVisibility(world, vec3(0.0), rayToward) : primaryVisibility)
                    : 1.0;
            if (light.ColorShadow.w > 1.5)
            {
                visibility = AtlasVisibility(PrimaryDepth, light.ColorShadow.w, world, 0.0001);
            }
            if (visibility <= 0.0)
            {
                continue;
            }
            direct += radiance * visibility * LightGeometry(light, world, cameraRay);
        }
    }
    return MediaEmissionFrequency.rgb + MediaScatteringModulation.rgb * (FogRadiance.rgb + VolumeParameters.x * direct);
}
vec3 integratedDistance(vec3 extinction, float distance)
{
    const float SmallOpticalDepth = 0.001, DivisionFloor = 1.0e-20;
    const float QuadraticDenominator = 6.0;
    vec3 opticalDepth = min(extinction * distance, vec3(MaximumOpticalDepth));
    vec3 weight = (1.0 - exp(-opticalDepth)) / max(extinction, vec3(DivisionFloor));
    for (int channel = 0; channel < 3; ++channel)
    {
        if (opticalDepth[channel] < SmallOpticalDepth)
        {
            weight[channel] = distance * (1.0 - opticalDepth[channel] * 0.5 +
                                          opticalDepth[channel] * opticalDepth[channel] / QuadraticDenominator);
        }
    }
    return weight;
}
vec4 IntegrateLocalSegment(ivec2 pixel)
{
    ivec2 dimensions = ivec2(FogViewGrid.zw);
    int slice = pixel.x / dimensions.x;
    bool transmissionPlane = pixel.y >= dimensions.y;
    vec2 uv = (vec2(pixel.x % dimensions.x, pixel.y % dimensions.y) + 0.5) / FogViewGrid.zw;
    vec3 origin = WorldFromImage(uv, 0.0), ray = WorldFromImage(uv, 1.0) - origin;
    float rayLength = max(length(ray), RayLengthFloor), extent = min(rayLength, FogMedium.w);
    vec3 direction = ray / rayLength;
    vec2 interval = mediumRange(origin, direction, extent);
    if (FogRadiance.w > 0.0)
    {
        interval = vec2(0.0, extent);
    }
    float sliceLength = extent / float(FogControl.y);
    interval.x = max(interval.x, float(slice) * sliceLength);
    interval.y = min(interval.y, float(slice + 1) * sliceLength);
    float stepLength = max(interval.y - interval.x, 0.0) / float(FogControl.z);
    vec3 source = vec3(0.0), transmission = vec3(1.0);
    if (stepLength > 0.0)
    {
        for (uint index = 0u; index < FogControl.z; ++index)
        {
            vec3 world = origin + direction * (interval.x + (float(index) + 0.5) * stepLength);
            float density = densityAt(world);
            float atmosphere = 0.0;
            if (FogRadiance.w > 0.0 && FogMedium.x > 0.0)
            {
                atmosphere = FogMedium.x;
                if (FogRadiance.w > 1.5 && FogRadiance.w < 2.5)
                {
                    atmosphere *= exp(-min(FogMedium.z * max(world.y - FogMedium.y, 0.0), 80.0));
                }
                if (FogRadiance.w > 2.5)
                {
                    float midpoint = interval.x + (float(index) + 0.5) * stepLength;
                    float firstT = max(1.0 - (midpoint - stepLength * 0.5) / FogMedium.w, 0.00001);
                    float lastT = max(1.0 - (midpoint + stepLength * 0.5) / FogMedium.w, 0.00001);
                    atmosphere = log(firstT / lastT) / max(stepLength, 0.00001);
                }
            }
            density += atmosphere;
            vec3 sigma = density * (MediaAbsorptionDensity.rgb + MediaScatteringModulation.rgb);
            if (!transmissionPlane && density > 0.0)
            {
                source +=
                    transmission * density * MediumSource(world, direction) * integratedDistance(sigma, stepLength);
            }
            transmission *= exp(-min(sigma * stepLength, vec3(MaximumOpticalDepth)));
        }
    }
    return vec4(transmissionPlane ? transmission : source, 1.0);
}
vec4 ScanSegmentPrefix(ivec2 pixel)
{
    ivec2 dimensions = ivec2(FogViewGrid.zw);
    uint slice = uint(pixel.x / dimensions.x);
    bool transmissionPlane = pixel.y >= dimensions.y;
    vec3 result = texelFetch(PreviousSegments, pixel, 0).rgb;
    if (slice >= VolumeControl.w)
    {
        ivec2 left = pixel - ivec2(int(VolumeControl.w) * dimensions.x, 0);
        ivec2 leftT = ivec2(left.x, left.y % dimensions.y + dimensions.y);
        result *= texelFetch(PreviousSegments, leftT, 0).rgb;
        if (!transmissionPlane)
        {
            result += texelFetch(PreviousSegments, left, 0).rgb;
        }
    }
    if (VolumeControl.w * 2u >= FogControl.y)
    {
        result = min(result, vec3(HalfRadianceLimit));
    }
    return vec4(result, 1.0);
}
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    OutTransport = VolumeControl.w == 0u ? IntegrateLocalSegment(pixel) : ScanSegmentPrefix(pixel);
}
#endif

#endif
