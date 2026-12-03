// Latitude-longitude lookup of a GGX-prefiltered environment. Each image
// level converts the corresponding roughness from the filtered cube, avoiding
// ordinary image-space blur and unequal angular footprints at the poles.
// Original HDR radiance or scene captures supply all data at runtime.
cbuffer EnvironmentMapSettings : register(b0)
{
    row_major float4x4 WorldFromClip;
    float4 TargetExtent;
    float4 ReflectionScale; // intensity, last image mip, reserved
    uint4 Operation;        // phase, material model, reserved
    float4 ReceiverPlane, ReceiverMinimum, ReceiverMaximum;
    uint4 ProbeControl;
    float4 ProbeMinimum[4], ProbeMaximum[4], ProbePosition[4];
};
Texture2D<float4> OpaqueRadiance : register(t0);
Texture2D<float> OpaqueDepth : register(t1);
Texture2D<float4> SurfaceNormal : register(t2);
Texture2D<float4> SurfaceSpecular : register(t3);
Texture2D<float4> SurfaceDiffuse : register(t4);
Texture2D<float4> SurfaceAmbient : register(t5);
Texture2D<float4> ReflectedRadiance : register(t6);
TextureCube<float4> CaptureCube : register(t7);
Texture2D<float4> LatitudeLongitude : register(t8);
SamplerState CaptureFilter : register(s0);
SamplerState LongitudeWrapLatitudeClamp : register(s1);

static const float Pi = 3.14159265358979323846f;
static const float TwoPi = 2 * Pi;
static const float HalfTurn = 0.5f;
static const float MinimumVectorSquared = 1e-12f;
static const float HomogeneousTolerance = 1e-7f;
static const float InteriorClipDepth = 0.5f;
static const float ClearDepth = 1.0f;
static const float DielectricReflectance = 0.04f;
static const float SchlickPower = 5.0f;
static const float MaximumHalfRadiance = 65504.0f;
static const float HalfRoundingMargin = 32.0f;
static const uint CompositeOperation = 1u;
static const uint MetallicRoughnessModel = 3u;

struct ImageVertex
{
    float4 Position : SV_POSITION;
};
ImageVertex VSMain(uint vertex : SV_VertexID)
{
    const float OversizedCorner = 3.0f;
    float2 xy = vertex == 0 ? float2(-1, -1) : vertex == 1 ? float2(-1, OversizedCorner) : float2(OversizedCorner, -1);
    ImageVertex output;
    output.Position = float4(xy, 0, 1);
    return output;
}

float4 PSConvert(ImageVertex input) : SV_TARGET
{
    float2 uv = input.Position.xy * TargetExtent.zw;
    float longitude = (uv.x - HalfTurn) * TwoPi;
    float colatitude = uv.y * Pi;
    float3 direction = float3(sin(colatitude) * cos(longitude), cos(colatitude), sin(colatitude) * sin(longitude));
    // Shared capture cameras are right-handed; native cube Z has the opposite sign.
    float3 nativeDirection = float3(direction.xy, -direction.z);
    return float4(max(CaptureCube.SampleLevel(CaptureFilter, nativeDirection, ReflectionScale.y).rgb, 0), 1);
}

bool UnitDirection(inout float3 direction)
{
    float squared = dot(direction, direction);
    if (!all(isfinite(direction)) || squared <= MinimumVectorSquared)
    {
        return false;
    }
    direction *= rsqrt(squared);
    return true;
}
bool Unproject(float2 screen, float depth, out float3 worldPosition)
{
    float2 uv = screen * TargetExtent.zw;
    float4 h = mul(WorldFromClip, float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1));
    worldPosition = 0;
    if (abs(h.w) <= HomogeneousTolerance)
    {
        return false;
    }
    worldPosition = h.xyz / h.w;
    return all(isfinite(worldPosition));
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

float4 PSMain(ImageVertex input) : SV_TARGET
{
    int2 pixel = int2(input.Position.xy);
    if (Operation.x == CompositeOperation)
    {
        return float4(ReflectedRadiance.Load(int3(pixel, 0)).rgb, 0);
    }
    float probeDepth = OpaqueDepth.Load(int3(pixel, 0));
    float3 probeWorld = float3(0, 0, 0);
    if (probeDepth < 1.0 && !Unproject(input.Position.xy, probeDepth, probeWorld))
    {
        return float4(0, 0, 0, 0);
    }
    if (ProbeControl.x > 0u && probeDepth >= 1.0)
    {
        return float4(0, 0, 0, 0);
    }
    float probeWeight = LocalProbeWeight(probeWorld);
    float4 receiverCoat = CoatSheenImage.Load(int3(pixel, 0)),
           receiverAnisotropy = AnisotropyImage.Load(int3(pixel, 0));
    bool layeredEnvironment = (Operation.y == MetallicRoughnessModel) &&
                              (receiverCoat.x > 0.0 || receiverCoat.z > 0.0 || abs(receiverAnisotropy.x) > 0.0001);
    float4 surface = SurfaceNormal.Load(int3(pixel, 0));
    float3 normal = surface.xyz;
    if (ReflectionScale.x <= 0 || OpaqueDepth.Load(int3(pixel, 0)) >= ClearDepth || surface.a < 0 ||
        !UnitDirection(normal))
    {
        return 0;
    }
    float3 nearPoint, interiorPoint;
    if (Operation.w != 0u)
    {
        float3 receiver;
        bool onMirror = Unproject(input.Position.xy, OpaqueDepth.Load(int3(pixel, 0)), receiver) &&
                        abs(dot(ReceiverPlane, float4(receiver, 1))) <= ReceiverMinimum.w &&
                        abs(dot(normal, ReceiverPlane.xyz)) >= ReceiverMaximum.w;
        const uint BoundedReceiver = 2u;
        bool inside = Operation.w != BoundedReceiver ||
                      (all(receiver >= ReceiverMinimum.xyz) && all(receiver <= ReceiverMaximum.xyz));
        if (onMirror && inside)
        {
            return 0;
        }
    }
    if (!Unproject(input.Position.xy, 0, nearPoint) || !Unproject(input.Position.xy, InteriorClipDepth, interiorPoint))
    {
        return 0;
    }
    float3 incident = interiorPoint - nearPoint;
    if (!UnitDirection(incident))
    {
        return 0;
    }
    float3 direction = reflect(incident, normal);
    // atan2(0,0) has no defined longitude. Every longitude meets at a pole.
    float longitude = dot(direction.xz, direction.xz) > MinimumVectorSquared ? atan2(direction.z, direction.x) : 0;
    float2 uv = float2(longitude / TwoPi + HalfTurn, acos(clamp(direction.y, -1, 1)) / Pi);
    float mip = saturate(surface.a) * ReflectionScale.y;
    float3 incoming = max(LatitudeLongitude.SampleLevel(LongitudeWrapLatitudeClamp, uv, mip).rgb, 0);
    incoming *= probeWeight;
    float3 f0 = saturate(SurfaceSpecular.Load(int3(pixel, 0)).rgb);
    if (Operation.y == MetallicRoughnessModel)
    {
        f0 = lerp(f0, saturate(SurfaceDiffuse.Load(int3(pixel, 0)).rgb),
                  saturate(SurfaceAmbient.Load(int3(pixel, 0)).a));
    }
    float cosine = saturate(dot(normal, -incident));
    // Analytic split-sum BRDF fit: Karis, Physically Based Shading on Mobile (2014).
    // https://www.unrealengine.com/blog/physically-based-shading-on-mobile
    // Rough diffuse surfaces must not become mirrors at grazing incidence.
    float4 brdfFit =
        clamp(surface.a, 0.0, 1.0) * float4(-1.0, -0.0275, -0.572, 0.022) + float4(1.0, 0.0425, 1.04, -0.04);
    float grazing = min(brdfFit.x * brdfFit.x, exp2(-9.28 * cosine)) * brdfFit.x + brdfFit.y;
    float2 integrated = float2(-1.04, 1.04) * grazing + brdfFit.zw;
    float3 fresnel = Operation.y == MetallicRoughnessModel
                         ? clamp(f0 * integrated.x + integrated.y, 0.0, 1.0) *
                               (1.0 + f0 * (1.0 / clamp(integrated.x + integrated.y, 0.05, 1.0) - 1.0))
                         : f0 + (1 - f0) * pow(1 - cosine, SchlickPower);
    if (layeredEnvironment)
    {
        float3 lobeView = -incident, lobeAlbedo = SurfaceDiffuse.Load(int3(pixel, 0)).rgb, lobeF0 = f0,
               lobeSum = float3(0, 0, 0);
        float lobeMetal = clamp(SurfaceAmbient.Load(int3(pixel, 0)).a, 0.0, 1.0);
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
                max(LatitudeLongitude.SampleLevel(LongitudeWrapLatitudeClamp, lobeUV, 0).rgb, float3(0, 0, 0)) *
                (layers.Specular * lobeCosine /
                 max(LobeEnvironmentPdf(normal, lobeView, lobeDirection, surface.a, receiverCoat, receiverAnisotropy),
                     1.0e-12) /
                 48.0);
        }
        incoming = lobeSum * probeWeight;
        fresnel = float3(1, 1, 1);
    }

    float3 headroom = max(MaximumHalfRadiance - HalfRoundingMargin - OpaqueRadiance.Load(int3(pixel, 0)).rgb, 0);
    return float4(min(incoming * fresnel * ReflectionScale.x, headroom), 0);
}
