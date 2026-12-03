
#include "ShadowAtlasReceiver.hlsli"
#include "ShadowRayQuery.hlsli"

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

// Native DX12 single scattering. Injection integrates one local depth interval;
// an ordered inclusive scan composes affine radiance/transmittance operators.
// Hillis and Steele, "Data Parallel Algorithms" (1986).
// HG phase conventions: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Primary opaque shadows are sampled explicitly; light-path extinction and
// multiple scattering are omitted. Rectangle visibility uses its primary map.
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
    float4 Filter; // Radius, tap count, hierarchy tag, reserved.
    float4 MediumShadowEncoding[CascadeLimit + 1];
};
Texture2D<float4> ScanInput : register(t0);
Texture2D<float> ShadowDepth : register(t1);
Texture2D<float> CascadeDepth0 : register(t2);
Texture2D<float> CascadeDepth1 : register(t3);
Texture2D<float> CascadeDepth2 : register(t4);
Texture2D<float> CascadeDepth3 : register(t5);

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
float CompareDepth(Texture2D<float> image, int2 coordinate, int2 extent, float receiver)
{
    if (any(coordinate < 0) || any(coordinate >= extent))
    {
        return 1;
    }
    return receiver <= image.Load(int3(coordinate, 0)) ? 1.0 : 0.0;
}
float FilteredDepth(Texture2D<float> image, float2 uv, int2 extent, float receiver)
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
float ShadowAt(Texture2D<float> image, float4 clip)
{
    if (clip.w <= ClipEpsilon)
    {
        return 1;
    }
    float3 ndc = clip.xyz / clip.w;
    float2 uv = float2(ndc.x, -ndc.y) * 0.5 + 0.5;
    if (ndc.z < 0 || ndc.z > 1 || any(uv < 0) || any(uv > 1))
    {
        return 1;
    }
    uint width, height;
    image.GetDimensions(width, height);
    int2 extent = int2(width, height);
    float receiver = ndc.z - LightScaleBias.y;
    int radius = int(Filter.x);
    if (radius == 0)
    {
        return CompareDepth(image, min(int2(uv * extent), extent - 1), extent, receiver);
    }
    float total = 0;
    [loop] for (int row = -radius; row <= radius; ++row)[loop] for (int column = -radius; column <= radius; ++column)
        total += FilteredDepth(image, uv + float2(column, row) / extent, extent, receiver);
    return total / Filter.y;
}
float CascadeAt(uint cascade, float3 world)
{
    float4 clip = mul(CascadeCameras[cascade], float4(world, 1));
    if (cascade == 0)
    {
        return ShadowAt(CascadeDepth0, clip);
    }
    if (cascade == 1)
    {
        return ShadowAt(CascadeDepth1, clip);
    }
    if (cascade == 2)
    {
        return ShadowAt(CascadeDepth2, clip);
    }
    return ShadowAt(CascadeDepth3, clip);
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
    if (Filter.z != 0 && Dispatch.y != 0)
    {
        return VirtualVisibility(world, LightScaleBias.y);
    }
    if (Dispatch.y == ShadowSingle)
    {
        return ShadowAt(ShadowDepth, mul(ShadowCamera, float4(world, 1)));
    }
    if (Dispatch.y != ShadowCascaded)
    {
        return 1;
    }
    float depth = dot(CameraDepthPlane, float4(world, 1));
    if (depth < CascadeRangeCount.x || depth > CascadeRangeCount.y)
    {
        return 1;
    }
    uint cascade = 0, count = uint(CascadeRangeCount.z);
    while (cascade + 1 < count && depth > CascadeEnds[cascade])
    {
        ++cascade;
    }
    float visibility = CascadeAt(cascade, world);
    if (cascade + 1 < count && depth > CascadeBlendBegin[cascade])
    {
        float overlap = max(CascadeEnds[cascade] - CascadeBlendBegin[cascade], RayEpsilon);
        float blend = saturate((depth - CascadeBlendBegin[cascade]) / overlap);
        visibility = lerp(visibility, CascadeAt(cascade + 1, world), blend);
    }
    return visibility;
}
float LightIntegral(SceneLight light, float3 world, float3 cameraRay)
{
    uint kind = uint(light.PositionKind.w);
    float3 normal = UnitDirection(light.DirectionPower.xyz, float3(0, 1, 0));
    if (kind == DirectionalKind)
    {
        return AngularScattering(normal, cameraRay);
    }
    if ((kind == PointKind || int(kind) == 3))
    {
        float3 delta = light.PositionKind.xyz - world;
        return AngularScattering(UnitDirection(delta, normal), cameraRay) *
               (LightRangeWindow(delta, light.RectangleSize.z) *
                SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.RectangleSize.xy)) /
               max(dot(delta, delta), SquaredDistanceFloor);
    }
    float3 helper = abs(normal.y) < ParallelAxisThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 axisX = normalize(cross(helper, normal)), axisY = cross(normal, axisX);
    float integral = 0;
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    bool physicalEmitter = light.RectangleSize.w > 0.0;
    uint emitterGrid = physicalEmitter ? uint(clamp(light.RectangleSize.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                       : RectangleAxisSamples;
    float emitterSampleWeight = 1.0 / float(emitterGrid * emitterGrid);
    [loop] for (uint row = 0; row < emitterGrid; ++row)[loop] for (uint column = 0; column < emitterGrid; ++column)
    {
        float2 location = ((float2(column, row) + 0.5) / emitterGrid - 0.5) * light.RectangleSize.xy;
        float3 delta = light.PositionKind.xyz + axisX * location.x + axisY * location.y - world;
        float3 towardLight = UnitDirection(delta, -normal);
        integral += emitterSampleWeight * saturate(dot(normal, -towardLight)) *
                    AngularScattering(towardLight, cameraRay) *
                    (LightRangeWindow(delta, light.RectangleSize.z) *
                     SpotConeWindow(light.PositionKind.w, light.DirectionPower.xyz, delta, light.RectangleSize.xy)) /
                    max(dot(delta, delta), SquaredDistanceFloor);
    }
    return integral * light.RectangleSize.x * light.RectangleSize.y;
}
float3 SourceRadiance(float3 world, float3 cameraRay)
{
    float primaryVisibility = Dispatch.y == 0 ? 1 : PrimaryShadow(world);
    float3 direct = 0;
    [loop] for (uint index = 0; index < Dispatch.x; ++index)
    {
        SceneLight light;
        if (LightScaleBias.z != 0.0)
        {
            light = VolumeSceneLights[index];
        }
        else
        {
            light = SceneLights[index];
        }
        float3 radiance = min(light.ColorShadow.rgb, HalfFloatMaximum) * min(light.DirectionPower.w, HalfFloatMaximum);
        float3 rayToward = uint(light.PositionKind.w) == 0u ? light.DirectionPower.xyz : light.PositionKind.xyz - world;
        float visibility =
            Dispatch.y != 0 && index == Dispatch.z
                ? (ShadowRayEnabled() ? ShadowRayVisibility(world, float3(0, 0, 0), rayToward) : primaryVisibility)
                : 1.0;
        if (light.ColorShadow.w > 1.5)
        {
            visibility = AtlasVisibility(ShadowDepth, light.ColorShadow.w, world, 0.0001);
        }
        direct += radiance * (LightIntegral(light, world, cameraRay) * visibility);
    }
    return AmbientRadiance.rgb + AlbedoAsymmetry.rgb * LightScaleBias.x * direct;
}
float4 PSInject(float4 pixel : SV_POSITION) : SV_TARGET
{
    uint2 coordinate = uint2(pixel.xy);
    uint tileWidth = uint(ViewAndGrid.z), slice = coordinate.x / tileWidth;
    float2 uv = (float2(coordinate.x % tileWidth, coordinate.y) + 0.5) / ViewAndGrid.zw;
    float3 origin = Unproject(uv, 0), ray = Unproject(uv, 1) - origin;
    float lengthToFar = max(length(ray), RayEpsilon);
    float3 direction = ray / lengthToFar;
    float stepSize = min(lengthToFar, Density.w) / (Integration.y * Integration.z);
    float4 segment = float4(0, 0, 0, 1);
    [loop] for (uint stepIndex = 0; stepIndex < Integration.z; ++stepIndex)
    {
        float distance = (slice * Integration.z + stepIndex + 0.5) * stepSize;
        float3 world = origin + direction * distance;
        float heightExponent = min(Density.z * max(world.y - Density.y, 0), OpticalDepthLimit);
        float sigmaT = Density.x * exp(-heightExponent);
        float transmission = exp(-min(sigmaT * stepSize, OpticalDepthLimit));
        segment.rgb += segment.a * (1 - transmission) * SourceRadiance(world, direction);
        segment.a *= transmission;
    }
    return segment;
}
float4 PSPrefix(float4 pixel : SV_POSITION) : SV_TARGET
{
    int2 coordinate = int2(pixel.xy);
    uint tileWidth = uint(ViewAndGrid.z), slice = uint(coordinate.x) / tileWidth;
    float4 result = ScanInput.Load(int3(coordinate, 0));
    if (slice >= Dispatch.w)
    {
        float4 preceding = ScanInput.Load(int3(coordinate - int2(Dispatch.w * tileWidth, 0), 0));
        result = float4(preceding.rgb + preceding.a * result.rgb, preceding.a * result.a);
    }
    // FP32 ping-pong stages retain bright scattering and near-unit transmission.
    // Clamp every slice only when storing the final shared FP16 atlas.
    if (Dispatch.w * 2 >= Integration.y)
    {
        result.rgb = min(result.rgb, HalfFloatMaximum);
    }
    return result;
}
