#version 300 es

precision highp float;
precision highp int;
#include "ShadowAtlasReceiver.glsl"
#include "ShadowRayQuery.glsl"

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

// Native ES 3.0 height-medium single scattering and ordered transport scan.
// GLSL uses bottom-left texture coordinates. Geometry remaps canonical clip Z
// into GL clip space, so sampled depth already lies in canonical [0,1].
// HG: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Hillis and Steele, "Data Parallel Algorithms" (1986): associative prefix scan.
// Primary opaque shadows are included; light-path extinction and multiple
// scattering are omitted. Area lights use four-point rectangular quadrature.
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
float VisibilityInMap(highp sampler2D image, vec4 clip)
{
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
        return VisibilityInMap(CascadeDepth0, clip);
    }
    if (cascade == 1)
    {
        return VisibilityInMap(CascadeDepth1, clip);
    }
    if (cascade == 2)
    {
        return VisibilityInMap(CascadeDepth2, clip);
    }
    return VisibilityInMap(CascadeDepth3, clip);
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
        return VisibilityInMap(PrimaryDepth, VolumeShadowMatrix * vec4(world, 1.0));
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
float LightGeometry(VolumeEmitter light, vec3 world, vec3 cameraRay)
{
    uint kind = uint(light.PositionKind.w);
    vec3 normal = NormalizeOr(light.DirectionPower.xyz, vec3(0.0, 1.0, 0.0));
    if (kind == DirectionalLight)
    {
        return PhaseDensity(normal, cameraRay);
    }
    if ((kind == PointLight || int(kind) == 3))
    {
        vec3 delta = light.PositionKind.xyz - world;
        return PhaseDensity(NormalizeOr(delta, normal), cameraRay) *
               (LightRangeWindow(delta, light.AreaExtent.z) *
                SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.AreaExtent.xy)) /
               max(dot(delta, delta), LightDistanceSquaredFloor);
    }
    vec3 helper = abs(normal.y) < BasisParallelThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(helper, normal)), bitangent = cross(normal, tangent);
    float integral = 0.0;
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    bool physicalEmitter = light.AreaExtent.w > 0.0;
    int emitterGrid =
        physicalEmitter ? int(clamp(light.AreaExtent.w, MinimumEmitterGrid, MaximumEmitterGrid)) : RectangleAxisSteps;
    float emitterSampleWeight = 1.0 / float(emitterGrid * emitterGrid);
    for (int row = 0; row < emitterGrid; ++row)
    {
        for (int column = 0; column < emitterGrid; ++column)
        {
            vec2 offset = ((vec2(column, row) + 0.5) / float(emitterGrid) - 0.5) * light.AreaExtent.xy;
            vec3 delta = light.PositionKind.xyz + tangent * offset.x + bitangent * offset.y - world;
            vec3 towardLight = NormalizeOr(delta, -normal);
            integral += emitterSampleWeight * max(dot(normal, -towardLight), 0.0) *
                        PhaseDensity(towardLight, cameraRay) *
                        (LightRangeWindow(delta, light.AreaExtent.z) *
                         SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.AreaExtent.xy)) /
                        max(dot(delta, delta), LightDistanceSquaredFloor);
        }
    }
    return integral * light.AreaExtent.x * light.AreaExtent.y;
}
vec3 MediumSource(vec3 world, vec3 cameraRay)
{
    vec3 direct = vec3(0.0);
    float primaryVisibility = VolumeControl.y == 0u ? 1.0 : PrimaryVisibility(world);
    for (int index = 0; index < int(VolumeControl.x); ++index)
    {
        VolumeEmitter light = ReadVolumeEmitter(index);
        vec3 radiance =
            min(light.ColorShadow.rgb, vec3(HalfRadianceLimit)) * min(light.DirectionPower.w, HalfRadianceLimit);
        vec3 rayToward = uint(light.PositionKind.w) == 0u ? light.DirectionPower.xyz : light.PositionKind.xyz - world;
        float visibility =
            VolumeControl.y != 0u && uint(index) == VolumeControl.z
                ? (ShadowRayEnabled() ? ShadowRayVisibility(world, vec3(0.0), rayToward) : primaryVisibility)
                : 1.0;
        if (light.ColorShadow.w > 1.5)
        {
            visibility = AtlasVisibility(PrimaryDepth, light.ColorShadow.w, world, 0.0001);
        }
        direct += radiance * (LightGeometry(light, world, cameraRay) * visibility);
    }
    return FogRadiance.rgb + VolumeScattering.rgb * VolumeParameters.x * direct;
}
vec4 IntegrateLocalSegment(ivec2 pixel)
{
    int width = int(FogViewGrid.z), slice = pixel.x / width;
    vec2 uv = (vec2(pixel.x % width, pixel.y) + 0.5) / FogViewGrid.zw;
    vec3 origin = WorldFromImage(uv, 0.0), ray = WorldFromImage(uv, 1.0) - origin;
    float lengthToFar = max(length(ray), RayLengthFloor);
    vec3 direction = ray / lengthToFar;
    float stepLength = min(lengthToFar, FogMedium.w) / float(FogControl.y * FogControl.z);
    vec4 segment = vec4(0.0, 0.0, 0.0, 1.0);
    for (uint sampleIndex = 0u; sampleIndex < FogControl.z; ++sampleIndex)
    {
        float distance = (float(uint(slice) * FogControl.z + sampleIndex) + 0.5) * stepLength;
        vec3 world = origin + direction * distance;
        float sigmaT = FogMedium.x * exp(-min(FogMedium.z * max(world.y - FogMedium.y, 0.0), MaximumOpticalDepth));
        float transmission = exp(-min(sigmaT * stepLength, MaximumOpticalDepth));
        segment.rgb += segment.a * (1.0 - transmission) * MediumSource(world, direction);
        segment.a *= transmission;
    }
    return segment;
}
vec4 ScanSegmentPrefix(ivec2 pixel)
{
    uint width = uint(FogViewGrid.z), slice = uint(pixel.x) / width;
    vec4 current = texelFetch(PreviousSegments, pixel, 0);
    if (slice >= VolumeControl.w)
    {
        vec4 left = texelFetch(PreviousSegments, pixel - ivec2(VolumeControl.w * width, 0u), 0);
        current = vec4(left.rgb + left.a * current.rgb, left.a * current.a);
    }
    // FP32 intermediates preserve small extinction. Clamp all terminal slices
    // only at the final FP16 atlas store, after nearer transport attenuates them.
    if (VolumeControl.w * 2u >= FogControl.y)
    {
        current.rgb = min(current.rgb, vec3(HalfRadianceLimit));
    }
    return current;
}
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    OutTransport = VolumeControl.w == 0u ? IntegrateLocalSegment(pixel) : ScanSegmentPrefix(pixel);
}
#endif
