
#include "ShadowAtlasReceiver.hlsli"
#include "ShadowRayQuery.hlsli"

// Smooth finite support for inverse-square point and rectangle samples.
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

// Direct single scattering in an exponential height medium, native DirectX 11.
// Henyey-Greenstein: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Each invocation injects one depth segment. An inclusive transport scan then
// composes (S,T) operators; light evaluation is not repeated for every endpoint.
// Opaque visibility uses the primary shadow map or CSM. Light-path medium
// extinction and multiple scattering are not modeled. Rectangles use quadrature.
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
};
Texture2D<float4> PreviousTransport : register(t0);
Texture2D<float> SingleShadow : register(t1);
Texture2D<float> Cascade0 : register(t2);
Texture2D<float> Cascade1 : register(t3);
Texture2D<float> Cascade2 : register(t4);
Texture2D<float> Cascade3 : register(t5);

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
float DepthCompare(Texture2D<float> map, int2 pixel, uint2 size, float receiver)
{
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return 1;
    }
    return receiver <= map.Load(int3(pixel, 0)) ? 1.0 : 0.0;
}
float BilinearComparison(Texture2D<float> map, float2 uv, uint2 size, float receiver)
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
float MapVisibility(Texture2D<float> map, float4 clip)
{
    if (clip.w <= ProjectionEpsilon)
    {
        return 1;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0) || any(uv > 1) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    uint width, height;
    map.GetDimensions(width, height);
    uint2 size = uint2(width, height);
    float receiver = projected.z - LightParameters.y;
    int radius = int(ShadowFiltering.x);
    if (radius == 0)
    {
        return DepthCompare(map, min(int2(uv * size), int2(size) - 1), size, receiver);
    }
    float sum = 0;
    [loop] for (int y = -radius; y <= radius; ++y)[loop] for (int x = -radius; x <= radius; ++x) sum +=
        BilinearComparison(map, uv + float2(x, y) / size, size, receiver);
    return sum / ShadowFiltering.y;
}
float CascadeVisibility(uint index, float3 position)
{
    float4 clip = mul(CascadeLightViewProjection[index], float4(position, 1));
    if (index == 0)
    {
        return MapVisibility(Cascade0, clip);
    }
    if (index == 1)
    {
        return MapVisibility(Cascade1, clip);
    }
    if (index == 2)
    {
        return MapVisibility(Cascade2, clip);
    }
    return MapVisibility(Cascade3, clip);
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
    if (ShadowFiltering.z != 0 && Control.y != 0)
    {
        return VirtualVisibility(position, LightParameters.y);
    }
    if (Control.y == SingleShadowMode)
    {
        return MapVisibility(SingleShadow, mul(SingleLightViewProjection, float4(position, 1)));
    }
    if (Control.y != CascadedShadowMode)
    {
        return 1;
    }
    float eyeDepth = dot(EyeDepthPlane, float4(position, 1));
    if (eyeDepth < CascadeParameters.x || eyeDepth > CascadeParameters.y)
    {
        return 1;
    }
    uint count = uint(CascadeParameters.z), index = 0;
    while (index + 1 < count && eyeDepth > CascadeFarDistances[index])
    {
        ++index;
    }
    float visibility = CascadeVisibility(index, position);
    if (index + 1 < count && eyeDepth > CascadeBlendStarts[index])
    {
        float span = max(CascadeFarDistances[index] - CascadeBlendStarts[index], MinimumRayLength);
        visibility = lerp(visibility, CascadeVisibility(index + 1, position),
                          saturate((eyeDepth - CascadeBlendStarts[index]) / span));
    }
    return visibility;
}
float3 DirectSource(float3 position, float3 cameraRay)
{
    float3 source = 0;
    float visibility = Control.y != 0 ? PrimaryVisibility(position) : 1;
    [loop] for (uint index = 0; index < Control.x; ++index)
    {
        VolumeLight light;
        if (LightParameters.z != 0.0)
        {
            light = VolumeSceneLights[index];
        }
        else
        {
            light = Lights[index];
        }
        uint type = uint(light.PositionType.w);
        float3 radiance =
            min(light.ColorCastShadows.rgb, MaximumHalfRadiance) * min(light.DirectionIntensity.w, MaximumHalfRadiance);
        float3 rayToward =
            uint(light.PositionType.w) == 0u ? light.DirectionIntensity.xyz : light.PositionType.xyz - position;
        float shadow =
            index == Control.z && Control.y != 0
                ? (ShadowRayEnabled() ? ShadowRayVisibility(position, float3(0, 0, 0), rayToward) : visibility)
                : 1.0;
        if (light.ColorCastShadows.w > 1.5)
        {
            shadow = AtlasVisibility(SingleShadow, light.ColorCastShadows.w, position, 0.0001);
        }
        float3 direction = SafeDirection(light.DirectionIntensity.xyz, float3(0, 1, 0));
        float contribution = 0;
        if (type == DirectionalLight)
        {
            contribution = Phase(direction, cameraRay);
        }
        else if ((type == PointLight || int(type) == 3))
        {
            float3 delta = light.PositionType.xyz - position;
            contribution =
                Phase(SafeDirection(delta, direction), cameraRay) *
                (LightRangeWindow(delta, light.AreaSize.z) *
                 SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                max(dot(delta, delta), MinimumSquaredLightDistance);
        }
        else
        {
            float3 helper = abs(direction.y) < BasisParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
            float3 tangent = normalize(cross(helper, direction));
            float3 bitangent = cross(direction, tangent);
            // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
            const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
            const float EmitterStratumCenter = 0.5;
            bool physicalEmitter = light.AreaSize.w > 0.0;
            uint emitterGrid = physicalEmitter ? uint(clamp(light.AreaSize.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                               : AreaSamplesPerAxis;
            float emitterSampleWeight = 1.0 / float(emitterGrid * emitterGrid);
            [loop] for (uint y = 0; y < emitterGrid; ++y)[loop] for (uint x = 0; x < emitterGrid; ++x)
            {
                float2 offset = (float2(x, y) + 0.5) / emitterGrid - 0.5;
                float3 emitter = light.PositionType.xyz + tangent * offset.x * light.AreaSize.x +
                                 bitangent * offset.y * light.AreaSize.y;
                float3 delta = emitter - position;
                float3 toLight = SafeDirection(delta, -direction);
                contribution +=
                    emitterSampleWeight * saturate(dot(direction, -toLight)) * Phase(toLight, cameraRay) *
                    (LightRangeWindow(delta, light.AreaSize.z) *
                     SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                    max(dot(delta, delta), MinimumSquaredLightDistance);
            }
            contribution *= light.AreaSize.x * light.AreaSize.y;
        }
        source += radiance * (shadow * contribution);
    }
    return Scattering.rgb * LightParameters.x * source;
}
float4 PSInject(float4 position : SV_POSITION) : SV_TARGET
{
    uint2 pixel = uint2(position.xy);
    uint gridWidth = uint(ViewportGrid.z), slice = pixel.x / gridWidth;
    float2 uv = (float2(pixel.x % gridWidth, pixel.y) + 0.5) / ViewportGrid.zw;
    float3 start = WorldPosition(uv, 0);
    float3 ray = WorldPosition(uv, 1) - start;
    float rayLength = max(length(ray), MinimumRayLength);
    float3 direction = ray / rayLength;
    float stepLength = min(rayLength, Medium.w) / (GridOptions.y * GridOptions.z);
    float4 transport = IdentityTransport;
    [loop] for (uint sampleIndex = 0; sampleIndex < GridOptions.z; ++sampleIndex)
    {
        float distance = (slice * GridOptions.z + sampleIndex + 0.5) * stepLength;
        float3 samplePosition = start + direction * distance;
        float extinction = Medium.x * exp(-min(Medium.z * max(samplePosition.y - Medium.y, 0), MaximumOpticalDepth));
        float segmentT = exp(-min(extinction * stepLength, MaximumOpticalDepth));
        float3 source = AmbientSource.rgb + DirectSource(samplePosition, direction);
        transport.rgb += transport.a * source * (1 - segmentT);
        transport.a *= segmentT;
    }
    return transport;
}
float4 PSPrefix(float4 position : SV_POSITION) : SV_TARGET
{
    int2 pixel = int2(position.xy);
    uint gridWidth = uint(ViewportGrid.z), slice = uint(pixel.x) / gridWidth;
    float4 right = PreviousTransport.Load(int3(pixel, 0));
    float4 combined = right;
    if (slice >= Control.w)
    {
        float4 left = PreviousTransport.Load(int3(pixel - int2(Control.w * gridWidth, 0), 0));
        combined = float4(left.rgb + left.a * right.rgb, left.a * right.a);
    }
    // Only the final prefix writes the shared half-float atlas. Earlier clamping
    // would lose bright distant scattering before nearer extinction attenuates it.
    if (Control.w * 2 >= GridOptions.y)
    {
        combined.rgb = min(combined.rgb, MaximumHalfRadiance);
    }
    return combined;
}
