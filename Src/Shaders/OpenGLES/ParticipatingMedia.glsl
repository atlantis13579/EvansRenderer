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

// Independent OpenGLES participating-medium transport and opaque composition.
// Pharr, Jakob and Humphreys, PBRT v4, Volume Scattering and Equation of Transfer.
// https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance
// EVANS_MEDIA_COMPOSITE selects the resolved-scene consumer of paired S.rgb/T.rgb planes.
#if defined(EVANS_MEDIA_COMPOSITE)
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
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec2 imageUV = gl_FragCoord.xy / FogViewGrid.xy;
    vec3 nearPosition = ReconstructMediumPoint(imageUV, 0.0);
    float extent = min(length(ReconstructMediumPoint(imageUV, 1.0) - nearPosition), FogMedium.w);
    float depth = texelFetch(FogSceneDepth, pixel, 0).r;
    float distanceToSurface = length(ReconstructMediumPoint(imageUV, depth) - nearPosition);
    float endpoint = clamp(distanceToSurface / max(extent, MinimumSegmentExtent), 0.0, 1.0) * float(FogControl.y);
    uint before = uint(endpoint);
    uint after = min(before + 1u, FogControl.y);
    vec4 medium = mix(SampleBoundary(imageUV, before), SampleBoundary(imageUV, after), endpoint - float(before));
    vec3 transmittance = (mix(SampleBoundaryTransmission(imageUV, before), SampleBoundaryTransmission(imageUV, after),
                              endpoint - float(before)))
                             .rgb;
    vec4 surface = texelFetch(FogSceneColor, pixel, 0);
    OutTransport = vec4(clamp(surface.rgb * transmittance + medium.rgb, 0.0, HalfFloatCeiling), surface.a);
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
        return densityFromGrid(world);
    }
    vec3 phase = (world - MediaBoundsMinimum.xyz) * MediaEmissionFrequency.w;
    float wave = sin(phase.x) * sin(phase.y) * sin(phase.z);
    return MediaAbsorptionDensity.w * max(0.0, 1.0 + MediaScatteringModulation.w * wave);
}
vec3 transmittanceToEmitter(vec3 world, vec3 towardLight, float lightDistance)
{
    vec2 bounds = mediumRange(world, towardLight, lightDistance);
    float densityIntegral = MediaAbsorptionDensity.w * (bounds.y - bounds.x);
    if (MediaDensityGrid.x > 0.0 || (MediaScatteringModulation.w > 0.0 && MediaEmissionFrequency.w > 0.0))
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
            vec3 sigma = density * (MediaAbsorptionDensity.rgb + MediaScatteringModulation.rgb);
            if (!transmissionPlane)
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
