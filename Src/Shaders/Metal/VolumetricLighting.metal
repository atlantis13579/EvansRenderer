#include <metal_stdlib>
using namespace metal;
#include "ShadowAtlasReceiver.metal"

#include "ShadowRayQuery.metal"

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
// Primary opaque shadows are included. Light-path medium attenuation and
// multiple scattering are omitted; rectangle emitters use four-point quadrature.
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
};
static_assert(sizeof(VolumeMedium) == 128, "Medium upload layout mismatch");
static_assert(sizeof(VolumeLighting) == 784, "Lighting upload layout mismatch");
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
#define MediumShadowTexture depth2d<float, access::read>
float ReadMediumDepth(MediumShadowTexture image, uint2 pixel)
{
    return image.read(pixel);
}
float VolumeCompare(depth2d<float, access::read> image, int2 pixel, float receiver)
{
    int2 extent = int2(image.get_width(), image.get_height());
    if (any(pixel < int2(0)) || any(pixel >= extent))
    {
        return 1.0;
    }
    return receiver <= image.read(uint2(pixel)) ? 1.0 : 0.0;
}
float VolumeBilinearComparison(depth2d<float, access::read> image, float2 uv, float receiver)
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
float VolumeShadowMap(depth2d<float, access::read> image, float4 clip, constant VolumeLighting& lighting)
{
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
}
float VolumeCascade(uint index, float3 world, constant VolumeLighting& lighting, depth2d<float, access::read> first,
                    depth2d<float, access::read> second, depth2d<float, access::read> third,
                    depth2d<float, access::read> fourth)
{
    float4 clip = VolumeTransform(lighting.CascadeCameras[index], float4(world, 1.0));
    if (index == 0)
    {
        return VolumeShadowMap(first, clip, lighting);
    }
    if (index == 1)
    {
        return VolumeShadowMap(second, clip, lighting);
    }
    if (index == 2)
    {
        return VolumeShadowMap(third, clip, lighting);
    }
    return VolumeShadowMap(fourth, clip, lighting);
}
// Virtual depth and page directory share the exclusive cascade slots.
// Each PCF corner resolves its own page or pinned coarse ancestor.
#include "VirtualShadowVolume.metal"

float VolumeVisibility(float3 world, constant VolumeLighting& lighting, constant VolumeMedium& medium,
                       depth2d<float, access::read> primary, depth2d<float, access::read> first,
                       depth2d<float, access::read> second, depth2d<float, access::read> third,
                       depth2d<float, access::read> fourth, texture2d<uint, access::read> shadowRayImage)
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
        return VolumeShadowMap(primary, VolumeTransform(lighting.PrimaryCamera, float4(world, 1.0)), lighting);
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
float VolumeEmitter(VolumeLight light, float3 world, float3 cameraRay, float asymmetry)
{
    uint type = uint(light.PositionType.w);
    float3 normal = VolumeDirection(light.DirectionIntensity.xyz, float3(0.0, 1.0, 0.0));
    if (type == VolumeDirectionalType)
    {
        return VolumePhase(normal, cameraRay, asymmetry);
    }
    if ((type == VolumePointType || int(type) == 3))
    {
        float3 delta = light.PositionType.xyz - world;
        return VolumePhase(VolumeDirection(delta, normal), cameraRay, asymmetry) *
               (LightRangeWindow(delta, light.AreaSize.z) *
                SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
               max(dot(delta, delta), VolumeSquaredLightEpsilon);
    }
    float3 helper = abs(normal.y) < VolumeParallelThreshold ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(helper, normal)), bitangent = cross(normal, tangent);
    float integral = 0.0;
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    bool physicalEmitter = light.AreaSize.w > 0.0;
    uint emitterGrid =
        physicalEmitter ? uint(clamp(light.AreaSize.w, MinimumEmitterGrid, MaximumEmitterGrid)) : VolumeAreaSteps;
    float emitterSampleWeight = 1.0 / float(emitterGrid * emitterGrid);
    for (uint row = 0; row < emitterGrid; ++row)
    {
        for (uint column = 0; column < emitterGrid; ++column)
        {
            float2 offset = ((float2(column, row) + 0.5) / float(emitterGrid) - 0.5) * light.AreaSize.xy;
            float3 delta = light.PositionType.xyz + tangent * offset.x + bitangent * offset.y - world;
            float3 towardLight = VolumeDirection(delta, -normal);
            integral += emitterSampleWeight * saturate(dot(normal, -towardLight)) *
                        VolumePhase(towardLight, cameraRay, asymmetry) *
                        (LightRangeWindow(delta, light.AreaSize.z) *
                         SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                        max(dot(delta, delta), VolumeSquaredLightEpsilon);
        }
    }
    return integral * light.AreaSize.x * light.AreaSize.y;
}
float3 VolumeSource(constant ShadowAtlasBlock& atlas, float3 world, float3 cameraRay, constant VolumeMedium& medium,
                    constant VolumeLighting& lighting, device const VolumeLight* sceneLights,
                    depth2d<float, access::read> primary, depth2d<float, access::read> first,
                    depth2d<float, access::read> second, depth2d<float, access::read> third,
                    depth2d<float, access::read> fourth, texture2d<uint, access::read> shadowRayImage)
{
    float visibility = VolumeVisibility(world, lighting, medium, primary, first, second, third, fourth, shadowRayImage);
    float3 direct = float3(0.0);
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
        float3 radiance =
            min(light.ColorShadow.rgb, float3(VolumeHalfMaximum)) * min(light.DirectionIntensity.w, VolumeHalfMaximum);
        float3 rayToward =
            uint(light.PositionType.w) == 0u ? light.DirectionIntensity.xyz : light.PositionType.xyz - world;
        float shadow =
            lighting.CountShadowModeIndexStride.y != 0 && index == lighting.CountShadowModeIndexStride.z
                ? (ShadowRayEnabled(shadowRayImage) ? ShadowRayVisibility(world, float3(0), rayToward, shadowRayImage)
                                                    : visibility)
                : 1.0;
        if (light.ColorShadow.w > 1.5)
        {
            shadow = AtlasVisibility(atlas, primary, light.ColorShadow.w, world, 0.0001);
        }
        direct += radiance * (VolumeEmitter(light, world, cameraRay, lighting.AlbedoAsymmetry.w) * shadow);
    }
    return medium.AmbientSource.rgb + lighting.AlbedoAsymmetry.rgb * lighting.IntensityShadowBias.x * direct;
}
float4 VolumeSegment(constant ShadowAtlasBlock& atlas, uint2 pixel, constant VolumeMedium& medium,
                     constant VolumeLighting& lighting, device const VolumeLight* sceneLights,
                     depth2d<float, access::read> primary, depth2d<float, access::read> first,
                     depth2d<float, access::read> second, depth2d<float, access::read> third,
                     depth2d<float, access::read> fourth, texture2d<uint, access::read> shadowRayImage)
{
    uint columns = uint(medium.ViewportGrid.z), slice = pixel.x / columns;
    float2 uv = (float2(pixel.x % columns, pixel.y) + 0.5) / medium.ViewportGrid.zw;
    float3 origin = VolumeWorld(uv, 0.0, medium), ray = VolumeWorld(uv, 1.0, medium) - origin;
    float lengthToFar = max(length(ray), VolumeRayEpsilon);
    float3 direction = ray / lengthToFar;
    float stepLength = min(lengthToFar, medium.ExtinctionHeightFalloffRange.w) /
                       float(medium.StageSlicesSamplesEnabled.y * medium.StageSlicesSamplesEnabled.z);
    float4 segment = float4(0.0, 0.0, 0.0, 1.0);
    for (uint stepIndex = 0; stepIndex < medium.StageSlicesSamplesEnabled.z; ++stepIndex)
    {
        float distance = (float(slice * medium.StageSlicesSamplesEnabled.z + stepIndex) + 0.5) * stepLength;
        float3 world = origin + direction * distance;
        float heightExponent =
            min(medium.ExtinctionHeightFalloffRange.z * max(world.y - medium.ExtinctionHeightFalloffRange.y, 0.0),
                VolumeOpticalDepthCeiling);
        float sigmaT = medium.ExtinctionHeightFalloffRange.x * exp(-heightExponent);
        float transmission = exp(-min(sigmaT * stepLength, VolumeOpticalDepthCeiling));
        segment.rgb += segment.a * (1.0 - transmission) *
                       VolumeSource(atlas, world, direction, medium, lighting, sceneLights, primary, first, second,
                                    third, fourth, shadowRayImage);
        segment.a *= transmission;
    }
    return segment;
}
float4 VolumePrefix(uint2 pixel, constant VolumeMedium& medium, constant VolumeLighting& lighting,
                    texture2d<float, access::read> previous)
{
    uint columns = uint(medium.ViewportGrid.z), slice = pixel.x / columns;
    float4 prefix = previous.read(pixel);
    uint stride = lighting.CountShadowModeIndexStride.w;
    if (slice >= stride)
    {
        float4 left = previous.read(pixel - uint2(stride * columns, 0));
        prefix = float4(left.rgb + left.a * prefix.rgb, left.a * prefix.a);
    }
    // Intermediate attachments preserve FP32 transport. Clamp all slices only
    // when the terminal scan stores the shared cumulative RGBA16F atlas.
    if (stride * 2 >= medium.StageSlicesSamplesEnabled.y)
    {
        prefix.rgb = min(prefix.rgb, float3(VolumeHalfMaximum));
    }
    return prefix;
}
fragment float4 VolumeFragmentMain(
    constant ShadowAtlasBlock& atlas [[buffer(13)]], VolumeVertex input [[stage_in]],
    constant VolumeMedium& medium [[buffer(0)]], constant VolumeLighting& lighting [[buffer(1)]],
    device const VolumeLight* sceneLights [[buffer(8)]], // Complete scene; no opaque-depth list.
    texture2d<float, access::read> previous [[texture(0)]], depth2d<float, access::read> primary [[texture(1)]],
    depth2d<float, access::read> first [[texture(2)]], depth2d<float, access::read> second [[texture(3)]],
    depth2d<float, access::read> third [[texture(4)]], depth2d<float, access::read> fourth [[texture(5)]],
    texture2d<uint, access::read> shadowRayImage [[texture(20)]])
{
    uint2 pixel = uint2(input.Position.xy);
    if (lighting.CountShadowModeIndexStride.w == 0)
    {
        return VolumeSegment(atlas, pixel, medium, lighting, sceneLights, primary, first, second, third, fourth,
                             shadowRayImage);
    }
    return VolumePrefix(pixel, medium, lighting, previous);
}
