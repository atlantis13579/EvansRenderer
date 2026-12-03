// Latitude-longitude lookup of a GGX-prefiltered environment. Each image
// level converts the corresponding roughness from the filtered cube, avoiding
// ordinary image-space blur and unequal angular footprints at the poles.
// Original HDR radiance or scene captures supply all data at runtime.
cbuffer EnvironmentParameters : register(b0)
{
    row_major float4x4 ClipToWorld;
    float4 RasterExtent;         // destination width/height and reciprocals
    float4 ReflectionParameters; // intensity, highest image mip, reserved
    uint4 PhaseAndModel;         // lookup/composite operation, surface model, reserved
    float4 ReceiverPlane, ReceiverMinimum, ReceiverMaximum;
    uint4 ProbeControl;
    float4 ProbeMinimum[4], ProbeMaximum[4], ProbePosition[4];
};
Texture2D<float4> SceneRadiance : register(t0);
Texture2D<float> SceneDepth : register(t1);
Texture2D<float4> NormalAndRoughness : register(t2);
Texture2D<float4> SpecularAndShininess : register(t3);
Texture2D<float4> DiffuseAndOpacity : register(t4);
Texture2D<float4> AmbientAndMetallic : register(t5);
Texture2D<float4> ReflectionImage : register(t6);
TextureCube<float4> CapturedFaces : register(t7);
Texture2D<float4> EnvironmentImage : register(t9);
Texture2D<float4> ReductionSource : register(t10); // Persistent SRV of one parent mip.
SamplerState CubeSampling : register(s0);
SamplerState SphericalSampling : register(s1); // Repeat U, clamp V/W, trilinear.

static const float Pi = 3.14159265358979323846f;
static const float FullTurn = 2 * Pi;
static const float LongitudeCenter = 0.5f;
static const uint FilterSpan = 2u;
static const float BoxWeight = 1.0f / (FilterSpan * FilterSpan);
static const uint CompositePhase = 1u;
static const uint PbrModel = 3u;
static const float DepthClearValue = 1.0f;
static const float FiniteRayDepth = 0.5f;
static const float HomogeneousEpsilon = 1e-7f;
static const float DirectionSquaredEpsilon = 1e-12f;
static const float DielectricF0 = 0.04f;
static const float FresnelPower = 5.0f;
static const float HalfRadianceLimit = 65504.0f;
static const float HalfRoundingGuard = 32.0f;

struct TriangleOutput
{
    float4 PixelPosition : SV_POSITION;
};
TriangleOutput VSMain(uint index : SV_VertexID)
{
    float2 corner = float2(index & 2u, (index << 1u) & 2u);
    TriangleOutput output;
    output.PixelPosition = float4(corner * 2 - 1, 0, 1);
    return output;
}

float4 PSConvert(TriangleOutput input) : SV_TARGET
{
    float2 address = input.PixelPosition.xy * RasterExtent.zw;
    float longitude = (address.x - LongitudeCenter) * FullTurn;
    float colatitude = address.y * Pi;
    float longitudeSin, longitudeCos, latitudeSin, latitudeCos;
    sincos(longitude, longitudeSin, longitudeCos);
    sincos(colatitude, latitudeSin, latitudeCos);
    // Convert Y-up world directions to native cube axes only at this boundary.
    float3 nativeDirection = float3(latitudeSin * longitudeCos, latitudeCos, -latitudeSin * longitudeSin);
    return float4(max(CapturedFaces.SampleLevel(CubeSampling, nativeDirection, ReflectionParameters.y).rgb, 0), 1);
}

float4 PSMip(TriangleOutput input) : SV_TARGET
{
    return PSConvert(input);
}

bool NormalizeFinite(inout float3 direction)
{
    float squaredLength = dot(direction, direction);
    if (!all(isfinite(direction)) || squaredLength <= DirectionSquaredEpsilon)
    {
        return false;
    }
    direction *= rsqrt(squaredLength);
    return true;
}
bool CameraPosition(float2 pixel, float depth, out float3 world)
{
    float2 uv = pixel * RasterExtent.zw;
    float4 h = mul(ClipToWorld, float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1));
    world = 0;
    if (abs(h.w) < HomogeneousEpsilon)
    {
        return false;
    }
    world = h.xyz / h.w;
    return all(isfinite(world));
}

// Smooth box influence is normalized across overlaps; the global environment
// receives the unoccupied fraction. Box projection intersects the reflection ray
// with the probe's capture volume before changing its lookup origin.
Texture2D<float4> CoatSheenImage : register(t11);
Texture2D<float4> AnisotropyImage : register(t12);
#include "MaterialTangent.hlsli"

cbuffer LTCLookup : register(b10)
{
    float4 LTCValues[864];
};
#include "LayeredMaterial.hlsli"
// Balance-heuristic mixture of cosine, anisotropic GGX and coat GGX proposals.
// Sampling the original radiance avoids filtering the BRDF twice.
#include "MaterialEnvironmentSampling.hlsli"

float LocalProbeWeight(float3 world)
{
    float sum = 0.0, coverage = 0.0, selected = 0.0;
    for (uint i = 0u; i < min(ProbeControl.y, 4u); ++i)
    {
        float3 edge = min(world - ProbeMinimum[i].xyz, ProbeMaximum[i].xyz - world);
        float w = clamp(min(edge.x, min(edge.y, edge.z)) / max(ProbeMinimum[i].w, 0.001), 0.0, 1.0);
        w = w * w * (3.0 - 2.0 * w);
        sum += w;
        coverage = max(coverage, w);
        if (ProbeControl.x == i + 1u)
        {
            selected = w * ProbePosition[i].w;
        }
    }
    return ProbeControl.x == 0u ? 1.0 - coverage : selected * coverage / max(sum, 1.0e-6);
}
float3 LocalProbeDirection(float3 world, float3 direction)
{
    if (ProbeControl.x == 0u)
    {
        return direction;
    }
    uint index = min(ProbeControl.x - 1u, 3u);
    if (ProbeMaximum[index].w < 0.5)
    {
        return direction;
    }
    float distance = 1.0e20;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (abs(direction[axis]) < 1.0e-8)
        {
            continue;
        }
        float boundary = direction[axis] > 0.0 ? ProbeMaximum[index][axis] : ProbeMinimum[index][axis];
        distance = min(distance, (boundary - world[axis]) / direction[axis]);
    }
    return world + direction * max(distance, 0.0) - ProbePosition[index].xyz;
}

float4 PSMain(TriangleOutput input) : SV_TARGET
{
    int3 pixel = int3(int2(input.PixelPosition.xy), 0);
    if (PhaseAndModel.x == CompositePhase)
    {
        return float4(ReflectionImage.Load(pixel).rgb, 0);
    }
    float probeDepth = SceneDepth.Load(pixel);
    float3 probeWorld = float3(0, 0, 0);
    if (probeDepth < 1.0 && !CameraPosition(input.PixelPosition.xy, probeDepth, probeWorld))
    {
        return float4(0, 0, 0, 0);
    }
    if (ProbeControl.x > 0u && probeDepth >= 1.0)
    {
        return float4(0, 0, 0, 0);
    }
    float probeWeight = LocalProbeWeight(probeWorld);
    float4 receiverCoat = CoatSheenImage.Load(pixel), receiverAnisotropy = AnisotropyImage.Load(pixel);
    bool layeredEnvironment = (PhaseAndModel.y == PbrModel) &&
                              (receiverCoat.x > 0.0 || receiverCoat.z > 0.0 || abs(receiverAnisotropy.x) > 0.0001);
    float4 surface = NormalAndRoughness.Load(pixel);
    float3 normal = surface.xyz;
    if (ReflectionParameters.x <= 0 || SceneDepth.Load(pixel) >= DepthClearValue || surface.a < 0 ||
        !NormalizeFinite(normal))
    {
        return 0;
    }
    float3 nearWorld, interiorWorld;
    if (PhaseAndModel.w != 0u)
    {
        float3 receiver;
        bool onPlane = CameraPosition(input.PixelPosition.xy, SceneDepth.Load(pixel), receiver) &&
                       abs(dot(ReceiverPlane.xyz, receiver) + ReceiverPlane.w) <= ReceiverMinimum.w &&
                       abs(dot(ReceiverPlane.xyz, normal)) >= ReceiverMaximum.w;
        const uint FiniteMirror = 2u;
        if (onPlane && (PhaseAndModel.w != FiniteMirror ||
                        (all(receiver >= ReceiverMinimum.xyz) && all(receiver <= ReceiverMaximum.xyz))))
        {
            return 0;
        }
    }
    if (!CameraPosition(input.PixelPosition.xy, 0, nearWorld) ||
        !CameraPosition(input.PixelPosition.xy, FiniteRayDepth, interiorWorld))
    {
        return 0;
    }
    // Two finite depth positions also define rays for orthographic/infinite-far views.
    float3 viewRay = interiorWorld - nearWorld;
    if (!NormalizeFinite(viewRay))
    {
        return 0;
    }
    float3 ray = viewRay - 2 * dot(viewRay, normal) * normal;
    float longitude = dot(ray.xz, ray.xz) > DirectionSquaredEpsilon ? atan2(ray.z, ray.x) : 0;
    float2 environmentUV = float2(longitude / FullTurn + LongitudeCenter, acos(clamp(ray.y, -1, 1)) / Pi);
    float selectedMip = saturate(surface.a) * ReflectionParameters.y;
    float3 incoming = max(EnvironmentImage.SampleLevel(SphericalSampling, environmentUV, selectedMip).rgb, 0);
    incoming *= probeWeight;

    float3 reflectance = saturate(SpecularAndShininess.Load(pixel).rgb);
    if (PhaseAndModel.y == PbrModel)
    {
        reflectance =
            lerp(reflectance, saturate(DiffuseAndOpacity.Load(pixel).rgb), saturate(AmbientAndMetallic.Load(pixel).a));
    }
    float cosine = saturate(dot(normal, -viewRay));
    // Analytic split-sum BRDF fit: Karis, Physically Based Shading on Mobile (2014).
    // https://www.unrealengine.com/blog/physically-based-shading-on-mobile
    // Rough diffuse surfaces must not become mirrors at grazing incidence.
    float4 brdfFit =
        clamp(surface.a, 0.0, 1.0) * float4(-1.0, -0.0275, -0.572, 0.022) + float4(1.0, 0.0425, 1.04, -0.04);
    float grazing = min(brdfFit.x * brdfFit.x, exp2(-9.28 * cosine)) * brdfFit.x + brdfFit.y;
    float2 integrated = float2(-1.04, 1.04) * grazing + brdfFit.zw;
    float3 fresnel = PhaseAndModel.y == PbrModel
                         ? clamp(reflectance * integrated.x + integrated.y, 0.0, 1.0) *
                               (1.0 + reflectance * (1.0 / clamp(integrated.x + integrated.y, 0.05, 1.0) - 1.0))
                         : reflectance + (1 - reflectance) * pow(1 - cosine, FresnelPower);
    if (layeredEnvironment)
    {
        float3 lobeView = -viewRay, lobeAlbedo = DiffuseAndOpacity.Load(pixel).rgb, lobeF0 = reflectance,
               lobeSum = float3(0, 0, 0);
        float lobeMetal = clamp(AmbientAndMetallic.Load(pixel).a, 0.0, 1.0);
        for (int lobeSample = 0; lobeSample < 48; ++lobeSample)
        {
            float3 lobeDirection = LobeEnvironmentDirection(lobeSample, false, normal, lobeView, surface.a,
                                                            receiverCoat, receiverAnisotropy);
            float lobeCosine = max(dot(normal, lobeDirection), 0.0);
            if (lobeCosine <= 0.0)
            {
                continue;
            }
            float2 lobeUV = float2(atan2(lobeDirection.z, lobeDirection.x) * 0.159154943091895 + 0.5,
                                   acos(clamp(lobeDirection.y, -1.0, 1.0)) * 0.318309886183791);
            LobeResponse layers = EvaluateSurfaceLobes(normal, lobeView, lobeDirection, lobeAlbedo, lobeF0, surface.a,
                                                       lobeMetal, receiverCoat, receiverAnisotropy);
            lobeSum +=
                max(EnvironmentImage.SampleLevel(SphericalSampling, lobeUV, 0).rgb, float3(0, 0, 0)) *
                (layers.Specular * lobeCosine /
                 max(LobeEnvironmentPdf(normal, lobeView, lobeDirection, surface.a, receiverCoat, receiverAnisotropy),
                     1.0e-12) /
                 48.0);
        }
        incoming = lobeSum * probeWeight;
        fresnel = float3(1, 1, 1);
    }

    float3 remaining = max(HalfRadianceLimit - HalfRoundingGuard - SceneRadiance.Load(pixel).rgb, 0);
    return float4(min(ReflectionParameters.x * incoming * fresnel, remaining), 0);
}
