#version 450

#include "ShadowAtlasReceiver.glsl"
#include "ShadowRayQuery.glsl"

// Karis' smooth inverse-square window (Filament, Punctual lights).
// Range is measured at each emitter sample; zero keeps infinite support.
#ifndef EVANS_SPOT_CONE_WINDOW
#define EVANS_SPOT_CONE_WINDOW
// Smooth punctual cone attenuation; directions point from the emitter outward.
float SpotConeWindow(float kind, vec3 emission, vec3 toLight, vec2 cone)
{
    if (kind < 2.5 || kind > 3.5)
    {
        return 1.0;
    }
    float cosine = -dot(emission, toLight) * inversesqrt(max(dot(emission, emission) * dot(toLight, toLight), 1.0e-20));
    if (cone.x == cone.y)
    {
        return cosine >= cone.y ? 1.0 : 0.0;
    }
    float weight = clamp((cosine - cone.y) / (cone.x - cone.y), 0.0, 1.0);
    return weight * weight;
}
#endif

float LightRangeWindow(vec3 delta, float range)
{
    if (range <= 0.0)
    {
        return 1.0;
    }
    if (any(greaterThanEqual(abs(delta), vec3(range))))
    {
        return 0.0;
    }
    vec3 ratio = delta / range;
    float radiusFractionSquared = dot(ratio, ratio);
    float window = clamp(1.0 - radiusFractionSquared * radiusFractionSquared, 0.0, 1.0);
    return window * window;
}

// Independent Vulkan single-scattering producer. Each invocation integrates a
// local depth segment; ordered prefix composition produces the cumulative atlas.
// Hillis and Steele, "Data Parallel Algorithms" (1986).
// Phase convention: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Scene light visibility uses primary opaque shadow maps. Light-path medium
// extinction and multiple scattering are not modeled; rectangles use quadrature.
#ifdef EVANS_VERTEX_STAGE
void main()
{
    const float TriangleEdge = 3.0;
    vec2 corner = gl_VertexIndex == 1   ? vec2(TriangleEdge, -1.0)
                  : gl_VertexIndex == 2 ? vec2(-1.0, TriangleEdge)
                                        : vec2(-1.0);
    gl_Position = vec4(corner, 0.0, 1.0);
}
#else
const uint SceneLightLimit = 4u;
const uint ShadowCascadeLimit = 4u;
struct LightRecord
{
    vec4 PositionKind;
    vec4 DirectionStrength;
    vec4 ColorCastsShadow;
    vec4 RectangleExtent;
};
// The host packs the 128-byte medium followed by the 704-byte lighting block.
// Each pass owns a distinct dynamic UBO range and immutable descriptor set.
layout(set = 0, binding = 0, std140, row_major) uniform TransportParameters
{
    mat4 InverseCamera;
    vec4 DensityHeightRange;
    vec4 AmbientRadiance;
    vec4 ViewportCells;
    uvec4 MediumControl;
    vec4 AlbedoPhase;
    vec4 IntensityBias;
    uvec4 LightControl;
    mat4 PrimaryShadowMatrix;
    LightRecord SceneLights[SceneLightLimit];
    mat4 CascadeMatrices[ShadowCascadeLimit];
    vec4 CascadeFarPlanes;
    vec4 CascadeBlendPlanes;
    vec4 EyeDepthPlane;
    vec4 CascadeParameters;
    vec4 ShadowFilter;
    vec4 ShadowEncoding[ShadowCascadeLimit + 1u];
}
Parameters;
// Full-scene storage preserves lights before the opaque depth interval.
layout(set = 0, binding = 7, std430) readonly buffer VolumeSceneStorage
{
    LightRecord VolumeSceneLights[];
};
layout(set = 0, binding = 1) uniform sampler2D PreviousTransport;
layout(set = 0, binding = 2) uniform sampler2D PrimaryShadowDepth;
layout(set = 0, binding = 3) uniform sampler2D FirstCascadeDepth;
layout(set = 0, binding = 4) uniform sampler2D SecondCascadeDepth;
layout(set = 0, binding = 5) uniform sampler2D ThirdCascadeDepth;
layout(set = 0, binding = 6) uniform sampler2D FourthCascadeDepth;
layout(location = 0) out vec4 IntegratedTransport;

const float Pi = 3.14159265358979323846;
const float OpticalDepthCeiling = 80.0;
const float SmallRayDistance = 1.0e-6;
const float SmallSquaredLightDistance = 1.0e-4;
const float SmallProjectiveW = 1.0e-7;
const float HalfFloatCeiling = 65504.0;
const float ParallelNormalThreshold = 0.99;
const uint DirectionalKind = 0u, PointKind = 1u;
const uint PrimaryShadowMode = 1u, CascadeShadowMode = 2u;
const int RectangleSamplesPerAxis = 2;
const float RectangleSampleWeight = 1.0 / float(RectangleSamplesPerAxis * RectangleSamplesPerAxis);

vec3 DirectionOr(vec3 value, vec3 fallback)
{
    float squaredLength = dot(value, value);
    return squaredLength > SmallSquaredLightDistance ? value * inversesqrt(squaredLength) : fallback;
}
vec3 CameraRayPosition(vec2 uv, float depth)
{
    // Positive-height viewports address images from the top left. Undo the
    // surface vertex shader's clip-Y flip before applying the canonical inverse.
    vec2 clipXY = vec2(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
    vec4 homogeneous = Parameters.InverseCamera * vec4(clipXY, depth, 1.0);
    return homogeneous.xyz / homogeneous.w;
}
float PhaseProbability(vec3 towardEmitter, vec3 outwardCameraRay)
{
    float cosine = clamp(dot(towardEmitter, outwardCameraRay), -1.0, 1.0);
    float g = Parameters.AlbedoPhase.w;
    // Actual incoming and outgoing travel vectors are both negated here.
    // Positive g peaks at equal travel directions (cosine = +1).
    float denominator = 1.0 + g * g - 2.0 * g * cosine;
    return (1.0 - g * g) / (4.0 * Pi * denominator * sqrt(denominator));
}
float CompareDepth(sampler2D image, ivec2 location, float receiver)
{
    if (any(lessThan(location, ivec2(0))) || any(greaterThanEqual(location, textureSize(image, 0))))
    {
        return 1.0;
    }
    return receiver <= texelFetch(image, location, 0).r ? 1.0 : 0.0;
}
float BilinearVisibility(sampler2D image, vec2 uv, float receiver)
{
    vec2 pixel = uv * vec2(textureSize(image, 0)) - 0.5;
    ivec2 corner = ivec2(floor(pixel));
    vec2 fraction = fract(pixel);
    float top =
        mix(CompareDepth(image, corner, receiver), CompareDepth(image, corner + ivec2(1, 0), receiver), fraction.x);
    float bottom = mix(CompareDepth(image, corner + ivec2(0, 1), receiver),
                       CompareDepth(image, corner + ivec2(1, 1), receiver), fraction.x);
    return mix(top, bottom, fraction.y);
}
float MapVisibility(sampler2D image, vec4 clip)
{
    if (clip.w <= SmallProjectiveW)
    {
        return 1.0;
    }
    vec3 projected = clip.xyz / clip.w;
    vec2 uv = projected.xy * vec2(0.5, -0.5) + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    {
        return 1.0;
    }
    float receiver = projected.z - Parameters.IntensityBias.y;
    ivec2 extent = textureSize(image, 0);
    int radius = int(Parameters.ShadowFilter.x);
    if (radius == 0)
    {
        return CompareDepth(image, min(ivec2(uv * vec2(extent)), extent - 1), receiver);
    }
    float sum = 0.0;
    for (int y = -radius; y <= radius; ++y)
    {
        for (int x = -radius; x <= radius; ++x)
        {
            sum += BilinearVisibility(image, uv + vec2(x, y) / vec2(extent), receiver);
        }
    }
    return sum / Parameters.ShadowFilter.y;
}
float CascadeVisibility(uint cascade, vec3 world)
{
    vec4 clip = Parameters.CascadeMatrices[cascade] * vec4(world, 1.0);
    if (cascade == 0u)
    {
        return MapVisibility(FirstCascadeDepth, clip);
    }
    if (cascade == 1u)
    {
        return MapVisibility(SecondCascadeDepth, clip);
    }
    if (cascade == 2u)
    {
        return MapVisibility(ThirdCascadeDepth, clip);
    }
    return MapVisibility(FourthCascadeDepth, clip);
}
// Virtual depth and page directory share the exclusive cascade slots.
// Each PCF corner resolves its own page or pinned coarse ancestor.
#include "VirtualShadowVolume.glsl"

float OpaqueVisibility(vec3 world)
{
    if (ShadowRayEnabled())
    {
        return 1.0;
    }
    if (Parameters.ShadowFilter.z != 0.0 && Parameters.LightControl.y != 0u)
    {
        return VirtualVisibility(world, Parameters.IntensityBias.y);
    }
    if (Parameters.LightControl.y == PrimaryShadowMode)
    {
        return MapVisibility(PrimaryShadowDepth, Parameters.PrimaryShadowMatrix * vec4(world, 1.0));
    }
    if (Parameters.LightControl.y != CascadeShadowMode)
    {
        return 1.0;
    }
    float eyeDepth = dot(Parameters.EyeDepthPlane, vec4(world, 1.0));
    if (eyeDepth < Parameters.CascadeParameters.x || eyeDepth > Parameters.CascadeParameters.y)
    {
        return 1.0;
    }
    uint count = uint(Parameters.CascadeParameters.z), cascade = 0u;
    while (cascade + 1u < count && eyeDepth > Parameters.CascadeFarPlanes[cascade])
    {
        ++cascade;
    }
    float visibility = CascadeVisibility(cascade, world);
    if (cascade + 1u < count && eyeDepth > Parameters.CascadeBlendPlanes[cascade])
    {
        float span =
            max(Parameters.CascadeFarPlanes[cascade] - Parameters.CascadeBlendPlanes[cascade], SmallRayDistance);
        float blend = clamp((eyeDepth - Parameters.CascadeBlendPlanes[cascade]) / span, 0.0, 1.0);
        visibility = mix(visibility, CascadeVisibility(cascade + 1u, world), blend);
    }
    return visibility;
}
float EmitterIntegral(LightRecord light, vec3 world, vec3 cameraRay)
{
    vec3 normal = DirectionOr(light.DirectionStrength.xyz, vec3(0.0, 1.0, 0.0));
    uint kind = uint(light.PositionKind.w);
    if (kind == DirectionalKind)
    {
        return PhaseProbability(normal, cameraRay);
    }
    if ((kind == PointKind || int(kind) == 3))
    {
        vec3 delta = light.PositionKind.xyz - world;
        return PhaseProbability(DirectionOr(delta, normal), cameraRay) *
               (LightRangeWindow(delta, light.RectangleExtent.z) *
                SpotConeWindow(light.PositionKind.w, light.DirectionStrength.xyz, delta, light.RectangleExtent.xy)) /
               max(dot(delta, delta), SmallSquaredLightDistance);
    }
    vec3 helper = abs(normal.y) < ParallelNormalThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(helper, normal)), bitangent = cross(normal, tangent);
    float integral = 0.0;
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    bool physicalEmitter = light.RectangleExtent.w > 0.0;
    int emitterGrid = physicalEmitter ? int(clamp(light.RectangleExtent.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                      : RectangleSamplesPerAxis;
    float emitterSampleWeight = 1.0 / float(emitterGrid * emitterGrid);
    for (int y = 0; y < emitterGrid; ++y)
    {
        for (int x = 0; x < emitterGrid; ++x)
        {
            vec2 offset = ((vec2(x, y) + 0.5) / float(emitterGrid) - 0.5) * light.RectangleExtent.xy;
            vec3 delta = light.PositionKind.xyz + tangent * offset.x + bitangent * offset.y - world;
            vec3 towardEmitter = DirectionOr(delta, -normal);
            integral +=
                emitterSampleWeight * clamp(dot(normal, -towardEmitter), 0.0, 1.0) *
                PhaseProbability(towardEmitter, cameraRay) *
                (LightRangeWindow(delta, light.RectangleExtent.z) *
                 SpotConeWindow(light.PositionKind.w, light.DirectionStrength.xyz, delta, light.RectangleExtent.xy)) /
                max(dot(delta, delta), SmallSquaredLightDistance);
        }
    }
    return integral * light.RectangleExtent.x * light.RectangleExtent.y;
}
vec3 ScatteringSource(vec3 world, vec3 cameraRay)
{
    float primaryVisibility = Parameters.LightControl.y == 0u ? 1.0 : OpaqueVisibility(world);
    vec3 irradiance = vec3(0.0);
    for (uint index = 0u; index < Parameters.LightControl.x; ++index)
    {
        LightRecord light;
        if (Parameters.IntensityBias.z != 0.0)
        {
            light = VolumeSceneLights[index];
        }
        else
        {
            light = Parameters.SceneLights[index];
        }
        vec3 radiance =
            min(light.ColorCastsShadow.rgb, vec3(HalfFloatCeiling)) * min(light.DirectionStrength.w, HalfFloatCeiling);
        vec3 rayToward =
            uint(light.PositionKind.w) == 0u ? light.DirectionStrength.xyz : light.PositionKind.xyz - world;
        float visibility =
            Parameters.LightControl.y != 0u && index == Parameters.LightControl.z
                ? (ShadowRayEnabled() ? ShadowRayVisibility(world, vec3(0.0), rayToward) : primaryVisibility)
                : 1.0;
        if (light.ColorCastsShadow.w > 1.5)
        {
            visibility = AtlasVisibility(PrimaryShadowDepth, light.ColorCastsShadow.w, world, 0.0001);
        }
        irradiance += radiance * (EmitterIntegral(light, world, cameraRay) * visibility);
    }
    return Parameters.AmbientRadiance.rgb + Parameters.AlbedoPhase.rgb * Parameters.IntensityBias.x * irradiance;
}
vec4 LocalSegment(ivec2 pixel)
{
    int columns = int(Parameters.ViewportCells.z), slice = pixel.x / columns;
    vec2 uv = (vec2(pixel.x % columns, pixel.y) + 0.5) / Parameters.ViewportCells.zw;
    vec3 nearPosition = CameraRayPosition(uv, 0.0);
    vec3 ray = CameraRayPosition(uv, 1.0) - nearPosition;
    float rayLength = max(length(ray), SmallRayDistance);
    vec3 direction = ray / rayLength;
    float interval = min(rayLength, Parameters.DensityHeightRange.w) /
                     float(Parameters.MediumControl.y * Parameters.MediumControl.z);
    vec4 segment = vec4(0.0, 0.0, 0.0, 1.0);
    for (uint stepIndex = 0u; stepIndex < Parameters.MediumControl.z; ++stepIndex)
    {
        float distance = (float(uint(slice) * Parameters.MediumControl.z + stepIndex) + 0.5) * interval;
        vec3 world = nearPosition + direction * distance;
        float heightExponent = min(
            Parameters.DensityHeightRange.z * max(world.y - Parameters.DensityHeightRange.y, 0.0), OpticalDepthCeiling);
        float sigmaT = Parameters.DensityHeightRange.x * exp(-heightExponent);
        float transmission = exp(-min(sigmaT * interval, OpticalDepthCeiling));
        segment.rgb += segment.a * (1.0 - transmission) * ScatteringSource(world, direction);
        segment.a *= transmission;
    }
    return segment;
}
vec4 PrefixTransport(ivec2 pixel)
{
    uint columns = uint(Parameters.ViewportCells.z), slice = uint(pixel.x) / columns;
    vec4 result = texelFetch(PreviousTransport, pixel, 0);
    if (slice >= Parameters.LightControl.w)
    {
        vec4 left = texelFetch(PreviousTransport, pixel - ivec2(Parameters.LightControl.w * columns, 0u), 0);
        result = vec4(left.rgb + left.a * result.rgb, left.a * result.a);
    }
    // Only the terminal scan stores FP16. Earlier stages retain FP32 radiance
    // and near-unit transmission, including low-density and bright intervals.
    if (Parameters.LightControl.w * 2u >= Parameters.MediumControl.y)
    {
        result.rgb = min(result.rgb, vec3(HalfFloatCeiling));
    }
    return result;
}
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    IntegratedTransport = Parameters.LightControl.w == 0u ? LocalSegment(pixel) : PrefixTransport(pixel);
}
#endif
