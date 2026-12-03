// Native DXR camera transport, primary-neighbor-space reservoir reuse and DDGI.
// GGX visible-normal sampling and emitter/BSDF MIS match the independent raster-API integrators.
// Hardware any-hit handles cutouts; filtered history never replaces the raw radiance mean.
cbuffer PathFrame : register(b0)
{
    row_major float4x4 InverseViewProjection, ViewProjection;
    float4 Viewport, Trace, Background, Material;
    uint4 SceneCounts, ShadingCounts, Sampling, Options;
    uint4 Importance;
    float4 EmitterSampling;
    row_major float4x4 ReservoirPreviousViewProjection;
    uint4 ReservoirControl;
    float4 ReservoirSampling;
    float4 CameraPosition, CameraForward, CameraRight, CameraUp;
    uint4 Stage;
    float4 Denoising, Filtering;
    float4 DDGIOrigin, DDGISpacing, DDGIEnvironment, DDGIRelocation;
    uint4 DDGIGrid, DDGIUpdate, DDGIAtlas;
    float4 BackgroundBottom;
};
static const uint Lambertian = 1, FlatNormals = 1, ShadowCaster = 1, DirectionalLight = 0, PointLight = 1;
static const float Pi = 3.141592653589793, PixelCenter = 0.5, InteriorDepth = 0.5, EmptyDepth = 1;
static const float MinimumW = 1e-7, MinimumSquared = 1e-16, TangentEpsilon = 1e-8, ParallelAxis = 0.999;
static const float Binary32Epsilon = 1.1920928955078125e-7, EdgeError = 3 * Binary32Epsilon / (1 - 3 * Binary32Epsilon);
static const float MinimumAlpha = 0.0025, MinimumCosine = 1e-6, DielectricF0 = 0.04, SchlickPower = 5;
static const float LightDistanceFloor = 0.01, MinimumLobeProbability = 0.05;
static const float RouletteFloor = 0.05, RouletteCeiling = 0.95, HalfMaximum = 65504, HalfSpacing = 32;
static const uint RouletteStartDepth = 3;
// PCG RXS-M-XS permutation constants, not material tuning values.
// Jarzynski and Olano, Hash Functions for GPU Rendering (2020).
// https://jcgt.org/published/0009/03/02/
static const uint PcgMultiplier = 747796405u, PcgIncrement = 2891336453u, PcgOutputMultiplier = 277803737u;
static const uint PcgDynamicShift = 28, PcgMinimumShift = 4, PcgOutputShift = 22, FloatDiscardBits = 8;
static const float UnitIntervalScale = 1.0 / 16777216.0;
struct Node
{
    float4 Lower, Upper;
    uint4 Links;
};
struct Triangle
{
    float4 A, B, C, UVAB, UVC;
    uint4 Metadata;
};
struct CoverageMaterial
{
    uint4 Diffuse, Opacity;
    float4 Alpha;
};
struct Surface
{
    float4 NormalA, NormalB, NormalC, ColorA, ColorB, ColorC;
};
struct SurfaceMaterial
{
    float4 Base, AmbientColor, Specular, Emission;
    uint4 Diffuse, Normal;
    float4 CoatSheen, Anisotropy, Physical;
    uint4 MetallicRoughness;
};
#ifndef EVANS_SPOT_CONE_WINDOW
#define EVANS_SPOT_CONE_WINDOW
// Smooth punctual cone attenuation; directions worldPoint from the emitter outward.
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

struct Light
{
    float4 PositionType, DirectionIntensity, ColorShadow, Area;
};
// Root buffer descriptors keep the ray pipeline independent of raster bindings.
struct Pixel
{
    float4 Mean, NormalDepth, Position, History, Moments;
};
RaytracingAccelerationStructure SceneAcceleration : register(t0);
StructuredBuffer<Triangle> Triangles : register(t1);
StructuredBuffer<CoverageMaterial> CoverageMaterials : register(t2);
StructuredBuffer<float> AlphaTexels : register(t3);
StructuredBuffer<Surface> Surfaces : register(t4);
StructuredBuffer<SurfaceMaterial> SurfaceMaterials : register(t5);
StructuredBuffer<float4> ColorTexels : register(t6);
StructuredBuffer<Light> Lights : register(t7);
StructuredBuffer<Pixel> PreviousFrame : register(t8);
StructuredBuffer<Pixel> WorkInput : register(t9);
StructuredBuffer<float4> ReservoirInput : register(t10);
StructuredBuffer<float4> ProbeInput : register(t11);
StructuredBuffer<float4> ProbeRays : register(t12);
RWStructuredBuffer<uint> OutputPixels : register(u0);
RWStructuredBuffer<uint> Statistics : register(u1);
RWStructuredBuffer<Pixel> WorkOutput : register(u2);
RWStructuredBuffer<float4> ReservoirOutputBuffer : register(u3);
RWStructuredBuffer<float4> ProbeOutput : register(u4);
uint PixelIndex(int2 pixel)
{
    return uint(pixel.y) * uint(Viewport.x) + uint(pixel.x);
}
float3 Unit(float3 value, float3 fallback)
{
    float scale = max(abs(value.x), max(abs(value.y), abs(value.z)));
    if (!(scale > 0) || !isfinite(scale))
    {
        return fallback;
    }
    value /= scale;
    return value * rsqrt(dot(value, value));
}
void TexelCoordinates(uint4 image, float2 uv, out uint4 indices, out float2 blend)
{
    float2 p = frac(float2(uv.x, -uv.y)) * image.yz - PixelCenter;
    uint2 a = uint2(p.x < 0 ? image.y - 1 : uint(floor(p.x)), p.y < 0 ? image.z - 1 : uint(floor(p.y)));
    uint2 b = uint2(a.x + 1 == image.y ? 0 : a.x + 1, a.y + 1 == image.z ? 0 : a.y + 1);
    indices = image.x + uint4(a.y * image.y + a.x, a.y * image.y + b.x, b.y * image.y + a.x, b.y * image.y + b.x);
    blend = frac(p);
}
float Alpha(uint4 image, float2 uv)
{
    if (!image.w)
    {
        return 1;
    }
    uint4 p;
    float2 t;
    TexelCoordinates(image, uv, p, t);
    return lerp(lerp(AlphaTexels[p.x], AlphaTexels[p.y], t.x), lerp(AlphaTexels[p.z], AlphaTexels[p.w], t.x), t.y);
}
float3 TextureRGB(uint4 image, float2 uv)
{
    if (!image.w)
    {
        return 1;
    }
    uint4 p;
    float2 t;
    TexelCoordinates(image, uv, p, t);
    return lerp(lerp(ColorTexels[p.x].rgb, ColorTexels[p.y].rgb, t.x),
                lerp(ColorTexels[p.z].rgb, ColorTexels[p.w].rgb, t.x), t.y);
}
struct Hit
{
    uint Index;
    float Distance;
    float3 Weights;
};
struct Payload
{
    uint Index;
    float Distance;
    float2 Barycentric;
    uint Shadow;
};
[shader("miss")] void Miss(inout Payload payload)
{
    payload.Index = 0xffffffffu;
}[shader("closesthit")] void ClosestHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    payload.Index = PrimitiveIndex();
    payload.Distance = RayTCurrent();
    payload.Barycentric = attributes.barycentrics;
}
[shader("anyhit")] void AnyHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    Triangle primitive = Triangles[PrimitiveIndex()];
    if (payload.Shadow != 0u && !(primitive.Metadata.w & ShadowCaster))
    {
        IgnoreHit();
        return;
    }
    CoverageMaterial material = CoverageMaterials[primitive.Metadata.x];
    if (payload.Shadow != 0u || material.Alpha.y > 0.0)
    {
        float3 w = float3(1.0 - attributes.barycentrics.x - attributes.barycentrics.y, attributes.barycentrics);
        float2 uv = primitive.UVAB.xy * w.x + primitive.UVAB.zw * w.y + primitive.UVC.xy * w.z;
        float coverage = saturate(dot(w, float3(primitive.A.w, primitive.B.w, primitive.C.w)) * material.Alpha.x *
                                  Alpha(material.Diffuse, uv) * Alpha(material.Opacity, uv));
        if (coverage < material.Alpha.y || (payload.Shadow != 0u && coverage <= 0.0))
        {
            IgnoreHit();
        }
    }
} bool TraceScene(float3 origin, float3 direction, float limit, bool shadow, out Hit hit)
{
    hit.Index = 0;
    hit.Distance = limit;
    hit.Weights = 0;
    if (SceneCounts.y == 0u || limit <= 0.0)
    {
        return false;
    }
    Payload payload;
    payload.Index = 0xffffffffu;
    payload.Distance = limit;
    payload.Barycentric = 0;
    payload.Shadow = shadow ? 1u : 0u;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 1e-6;
    ray.TMax = max(limit, ray.TMin);
    InterlockedAdd(Statistics[shadow ? 1u : 2u], 1u);
    TraceRay(SceneAcceleration, shadow ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 0xff, 0, 1, 0, ray,
             payload);
    if (payload.Index == 0xffffffffu)
    {
        return false;
    }
    hit.Index = payload.Index;
    hit.Distance = payload.Distance;
    hit.Weights = float3(1.0 - payload.Barycentric.x - payload.Barycentric.y, payload.Barycentric);
    return true;
}
#include "MaterialTangent.hlsli"

#define EVANS_SHEEN_ATLAS ColorTexels
#include "LayeredMaterial.hlsli"
#undef EVANS_SHEEN_ATLAS

#include "MaterialSampling.hlsli"

struct HitSurface
{
    float3 Position, Normal, Geometric, Diffuse, Specular, Emission, AmbientColor;
    float Shininess, Opacity, IOR, Roughness, Metallic, Dielectric;
    float4 CoatSheen, Anisotropy;
};
HitSurface ReadHit(Hit hit, float3 origin, float3 ray)
{
    Triangle t = Triangles[hit.Index];
    Surface s = Surfaces[hit.Index];
    SurfaceMaterial m = SurfaceMaterials[t.Metadata.x];
    float3 w = hit.Weights;
    float2 uv = t.UVAB.xy * w.x + t.UVAB.zw * w.y + t.UVC.xy * w.z;
    float3 edgeB = t.B.xyz - t.A.xyz, edgeC = t.C.xyz - t.A.xyz;
    HitSurface result;
    result.Position = origin + ray * hit.Distance;
    result.Geometric = Unit(cross(Unit(edgeB, float3(1, 0, 0)), Unit(edgeC, float3(0, 1, 0))), float3(0, 0, 1));
    float3 normal = (Options.y & FlatNormals)
                        ? result.Geometric
                        : Unit(s.NormalA.xyz * w.x + s.NormalB.xyz * w.y + s.NormalC.xyz * w.z, result.Geometric);
    if (dot(result.Geometric, ray) > 0)
    {
        normal = -normal;
    }
    if (m.Normal.w)
    {
        float2 uvB = float2(t.UVAB.z - t.UVAB.x, t.UVAB.y - t.UVAB.w),
               uvC = float2(t.UVC.x - t.UVAB.x, t.UVAB.y - t.UVC.y);
        float determinant = uvB.x * uvC.y - uvB.y * uvC.x;
        if (abs(determinant) >= TangentEpsilon)
        {
            float3 tangent = (edgeB * uvC.y - edgeC * uvB.y) / determinant,
                   sourceBitangent = (edgeC * uvB.x - edgeB * uvC.x) / determinant;
            float3 helper = abs(normal.y) < ParallelAxis ? float3(0, 1, 0) : float3(1, 0, 0);
            tangent = Unit(tangent - normal * dot(normal, tangent), Unit(cross(helper, normal), float3(1, 0, 0)));
            float3 crossed = cross(normal, tangent), bitangent = crossed * (dot(crossed, sourceBitangent) < 0 ? -1 : 1);
            float3 mapped = TextureRGB(m.Normal, uv) * 2 - 1;
            normal = Unit(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
        }
    }
    result.Normal = normal;
    result.Diffuse =
        max((s.ColorA.rgb * w.x + s.ColorB.rgb * w.y + s.ColorC.rgb * w.z) * m.Base.rgb * TextureRGB(m.Diffuse, uv), 0);
    result.Specular = m.Specular.rgb;
    result.Shininess = m.Specular.w;
    result.Emission = m.Emission.rgb;
    result.AmbientColor = m.AmbientColor.rgb;
    CoverageMaterial coverage = CoverageMaterials[t.Metadata.x];
    result.Opacity = clamp(m.Base.w * (t.A.w * w.x + t.B.w * w.y + t.C.w * w.z) * Alpha(coverage.Diffuse, uv) *
                               Alpha(coverage.Opacity, uv),
                           0.0, 1.0);
    result.IOR = m.Emission.w;
    float3 packed = TextureRGB(m.MetallicRoughness, uv);
    result.Roughness = clamp(m.Physical.x * packed.y, 0.045, 1.0);
    result.Metallic = saturate(m.Physical.y * packed.z);
    result.Dielectric = m.Physical.z;
    result.CoatSheen = m.CoatSheen;
    result.Anisotropy =
        PackSurfaceAnisotropy(result.Normal, edgeB, edgeC, t.UVAB.zw - t.UVAB.xy, t.UVC.xy - t.UVAB.xy, m.Anisotropy);
    return result;
}

uint Permute(uint value)
{
    uint state = value * PcgMultiplier + PcgIncrement;
    uint word = ((state >> ((state >> PcgDynamicShift) + PcgMinimumShift)) ^ state) * PcgOutputMultiplier;
    return (word >> PcgOutputShift) ^ word;
}
float Random(inout uint state)
{
    state = state * PcgMultiplier + PcgIncrement;
    uint word = ((state >> ((state >> PcgDynamicShift) + PcgMinimumShift)) ^ state) * PcgOutputMultiplier;
    return float(((word >> PcgOutputShift) ^ word) >> FloatDiscardBits) * UnitIntervalScale;
}
float2 Random2(inout uint state)
{
    float a = Random(state), b = Random(state);
    return float2(a, b);
}
float3 Fresnel(float3 f0, float cosine)
{
    return f0 + (1 - f0) * pow(1 - saturate(cosine), SchlickPower);
}
float SmithG1(float cosine, float alpha)
{
    return 2 * cosine / max(cosine + sqrt(alpha * alpha + (1 - alpha * alpha) * cosine * cosine), MinimumCosine);
}
float Distribution(float cosine, float alpha)
{
    float a2 = alpha * alpha, d = cosine * cosine * (a2 - 1) + 1;
    return a2 / (Pi * d * d);
}
float SpecularProbability(float3 albedo, float metallic, float dielectric)
{
    if (Options.x == Lambertian)
    {
        return 0;
    }
    float3 f0 = lerp(dielectric.xxx, albedo, metallic);
    float specular = max(f0.x, max(f0.y, f0.z));
    float3 kd = (1 - f0) * (1 - metallic) * albedo;
    float diffuse = max(kd.x, max(kd.y, kd.z));
    if (diffuse <= 0)
    {
        return 1;
    }
    return clamp(specular / (specular + diffuse), MinimumLobeProbability, 1 - MinimumLobeProbability);
}
float3 EvaluateBSDF(HitSurface surface, float3 view, float3 incoming, out float pdf)
{
    float3 normal = surface.Normal, albedo = clamp(surface.Diffuse, 0.0, 1.0);
    pdf = 0.0;
    float nv = dot(normal, view), nl = dot(normal, incoming);
    if (nv <= 0.0 || nl <= 0.0)
    {
        return float3(0, 0, 0);
    }
    if (Options.x == Lambertian)
    {
        pdf = nl * 0.318309886183791;
        return albedo * pdf;
    }
    float3 probability =
        RayLobeProbabilities(SpecularProbability(albedo, surface.Metallic, surface.Dielectric), surface.CoatSheen);
    pdf = RayLobePdf(normal, view, incoming, surface.Roughness, surface.CoatSheen, surface.Anisotropy, probability);
    float3 f0 = lerp(surface.Dielectric.xxx, albedo, surface.Metallic);
    LobeResponse lobes = EvaluateSurfaceLobes(normal, view, incoming, albedo, f0, surface.Roughness, surface.Metallic,
                                              surface.CoatSheen, surface.Anisotropy);
    return (lobes.Diffuse * albedo + lobes.Specular) * nl;
}
void Basis(float3 normal, out float3 tangent, out float3 bitangent)
{
    float3 helper = abs(normal.x) < abs(normal.y) ? float3(1, 0, 0) : float3(0, 1, 0);
    tangent = Unit(cross(helper, normal), float3(1, 0, 0));
    bitangent = cross(normal, tangent);
}
float3 VisibleNormal(float3 view, float alpha, float2 xi)
{
    float3 stretched = Unit(float3(alpha * view.xy, view.z), float3(0, 0, 1));
    float lens = dot(stretched.xy, stretched.xy);
    float3 t = lens > 0 ? float3(-stretched.y, stretched.x, 0) / sqrt(lens) : float3(1, 0, 0);
    float3 b = cross(stretched, t);
    float radius = sqrt(xi.x), angle = 2 * Pi * xi.y;
    float x = radius * cos(angle), y = radius * sin(angle), blend = (1 + stretched.z) / 2;
    y = lerp(sqrt(max(0, 1 - x * x)), y, blend);
    float3 normal = t * x + b * y + stretched * sqrt(max(0, 1 - x * x - y * y));
    return Unit(float3(alpha * normal.xy, max(normal.z, 0)), float3(0, 0, 1));
}
bool Scatter(HitSurface surface, float3 view, inout uint randomState, out float3 incoming, out float3 weight)
{
    float3 albedo = clamp(surface.Diffuse, 0.0, 1.0);
    float3 probability = Options.x == Lambertian
                             ? float3(1, 0, 0)
                             : RayLobeProbabilities(SpecularProbability(albedo, surface.Metallic, surface.Dielectric),
                                                    surface.CoatSheen);
    float choice = Random(randomState);
    float2 xi = Random2(randomState);
    incoming = RayLobeSample(surface.Normal, view, surface.Roughness, surface.CoatSheen, surface.Anisotropy,
                             probability, choice, xi);
    float pdf;
    float3 value = EvaluateBSDF(surface, view, incoming, pdf);
    weight = 0;
    if (!(pdf > 0) || dot(surface.Geometric, incoming) * dot(surface.Geometric, view) <= 0)
    {
        return false;
    }
    weight = value / pdf;
    return all(isfinite(weight)) && any(weight > 0);
}
float3 OffsetOrigin(HitSurface surface, float3 direction)
{
    return surface.Position + surface.Geometric * (dot(surface.Geometric, direction) >= 0 ? Trace.y : -Trace.y);
}
float3 DirectLighting(HitSurface surface, float3 view, inout uint randomState)
{
    float3 sum = 0;
    if (ShadingCounts.w == 0u)
    {
        return float3(0, 0, 0);
    }
    bool oneLight = ReservoirControl.x != 0u;
    uint selected = oneLight ? min(uint(Random(randomState) * float(ShadingCounts.w)), ShadingCounts.w - 1u) : 0u;
    uint visits = oneLight ? 1u : ShadingCounts.w;
    for (uint visit = 0u; visit < visits; ++visit)
    {
        uint index = oneLight ? selected : visit;
        Light light = Lights[index];
        uint type = uint(light.PositionType.w);
        bool distant = type == DirectionalLight,
             rectangle = type != DirectionalLight && (type != PointLight && int(type) != 3);
        float3 source = light.PositionType.xyz, emitterNormal = Unit(light.DirectionIntensity.xyz, float3(0, -1, 0));
        float measure = 1;
        if (rectangle)
        {
            float3 helper = abs(emitterNormal.y) < ParallelAxis ? float3(0, 1, 0) : float3(1, 0, 0);
            float3 tangent = Unit(cross(helper, emitterNormal), float3(1, 0, 0)),
                   bitangent = cross(emitterNormal, tangent);
            float2 offset = Random2(randomState) - PixelCenter;
            source += tangent * (offset.x * light.Area.x) + bitangent * (offset.y * light.Area.y);
            // Legacy rectangles store normalized power; physical rectangles store radiance.
            measure = light.Area.w > 0 ? abs(light.Area.x * light.Area.y) : 1;
        }
        float3 displacement =
            distant ? Unit(light.DirectionIntensity.xyz, float3(0, 1, 0)) * Trace.z : source - surface.Position;
        float squared = dot(displacement, displacement);
        if (!(squared > MinimumSquared))
        {
            continue;
        }
        float distance = sqrt(squared);
        float3 incoming = displacement / distance;
        if (dot(surface.Geometric, incoming) * dot(surface.Geometric, view) <= 0)
        {
            continue;
        }
        float attenuation = 1;
        if (!distant)
        {
            float window = 1;
            if (light.Area.z > 0)
            {
                float ratio = distance / (light.Area.z > 0 ? light.Area.z : 1.0);
                window = saturate(1 - ratio * ratio * ratio * ratio);
                window *= window;
            }
            attenuation = window / max(squared, LightDistanceFloor);
            attenuation *= SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                          light.PositionType.xyz - surface.Position, light.Area.xy);
        }
        if (rectangle)
        {
            attenuation *= max(dot(emitterNormal, -incoming), 0) * measure;
        }
        if (!(attenuation > 0))
        {
            continue;
        }
        Hit blocker;
        if (Options.z != 0 && light.ColorShadow.w > 0 &&
            TraceScene(OffsetOrigin(surface, incoming), incoming, max(distance - Trace.y, 0), true, blocker))
        {
            attenuation *= 1.0 - Material.z;
        }
        float pdf;
        sum += EvaluateBSDF(surface, view, incoming, pdf) * max(light.ColorShadow.rgb, 0) *
               max(light.DirectionIntensity.w, 0) * attenuation;
    }
    return sum * (oneLight ? float(ShadingCounts.w) : 1.0);
}
bool Unproject(float2 uv, float depth, out float3 surfacePoint)
{
    float4 homogeneous = mul(InverseViewProjection, float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1));
    surfacePoint = 0;
    if (!(abs(homogeneous.w) > MinimumW))
    {
        return false;
    }
    surfacePoint = homogeneous.xyz / homogeneous.w;
    return all(isfinite(surfacePoint));
}
bool PrimaryRay(float2 pixel, out float3 origin, out float3 direction, out float maximum)
{
    float2 screen = pixel * Viewport.zw * 2.0 - 1.0;
    origin = CameraPosition.xyz;
    maximum = Trace.x;
    direction = Unit(CameraForward.xyz + CameraRight.xyz * (screen.x * CameraRight.w) -
                         CameraUp.xyz * (screen.y * CameraForward.w),
                     CameraForward.xyz);
    return maximum > 0.0;
}
#define LIGHT_CONTEXT
#define LIGHT_ARGS
#define LIGHT_IMPORTANCE Importance
#define LIGHT_WEIGHTS EmitterSampling
#define LIGHT_BACKGROUND Background
#define LIGHT_TRACE Trace
#define LIGHT_TRIANGLE_COUNT SceneCounts.y
#define LIGHT_RANDOM(s) Random(s)
#define LIGHT_RANDOM2(s) Random2(s)
#define LIGHT_SURFACE HitSurface
#define LIGHT_HIT Hit
#define LIGHT_ORIGIN(s, d) OffsetOrigin(s, d)
#define LIGHT_BSDF(s, v, d, p) EvaluateBSDF(s, v, d, p)
#define LIGHT_TRACE_SCENE(o, d, m, h) TraceScene(o, d, m, false, h)
float3 LightAtlas(uint index LIGHT_CONTEXT)
{
    return ColorTexels[index].rgb;
}
struct EmitterTriangle
{
    float3 A, B, C;
};
EmitterTriangle LightTriangle(uint index LIGHT_CONTEXT)
{
    Triangle t = Triangles[index];
    EmitterTriangle e;
    e.A = t.A.xyz;
    e.B = t.B.xyz;
    e.C = t.C.xyz;
    return e;
}
float3 LightEmission(uint index, float3 bary, float3 direction LIGHT_CONTEXT)
{
    Triangle t = Triangles[index];
    CoverageMaterial cutout = CoverageMaterials[t.Metadata.x];
    float vertexAlpha = dot(bary, float3(t.A.w, t.B.w, t.C.w));
    float2 uv = t.UVAB.xy * bary.x + t.UVAB.zw * bary.y + t.UVC.xy * bary.z;
    float coverage = vertexAlpha * cutout.Alpha.x * Alpha(cutout.Diffuse, uv) * Alpha(cutout.Opacity, uv);
    if (coverage < cutout.Alpha.y)
    {
        return (float3)0.0;
    }
    float3 emission = SurfaceMaterials[t.Metadata.x].Emission.rgb;
    float opacity = clamp(SurfaceMaterials[t.Metadata.x].Base.w * vertexAlpha, 0.0, 1.0);
    return emission * clamp(coverage, 0.0, 1.0);
}

// One neighbor from the environment/emissive mixture is paired with the BSDF
// continuation using the power heuristic. Analytic lights remain a disjoint set.
float LightMIS(float own, float other)
{
    if (own < 0.0)
    {
        return 1.0;
    }
    if (own <= 0.0)
    {
        return 0.0;
    }
    float ratio = other / own;
    return 1.0 / (1.0 + ratio * ratio);
}
uint ImportanceIndex(uint offset, uint count, float xi LIGHT_CONTEXT)
{
    uint low = 0u, high = count;
    while (low < high)
    {
        uint middle = low + (high - low) / 2u;
        if (LightAtlas(offset + middle LIGHT_ARGS).x <= xi)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    return min(low, count - 1u);
}
float3 EnvironmentDirection(uint face, float2 uv)
{
    float2 p = uv * 2.0 - 1.0;
    float3 d;
    if (face == 0u)
    {
        d = float3(1.0, -p.y, -p.x);
    }
    else if (face == 1u)
    {
        d = float3(-1.0, -p.y, p.x);
    }
    else if (face == 2u)
    {
        d = float3(p.x, 1.0, p.y);
    }
    else if (face == 3u)
    {
        d = float3(p.x, -1.0, -p.y);
    }
    else if (face == 4u)
    {
        d = float3(p.x, -p.y, 1.0);
    }
    else
    {
        d = float3(-p.x, -p.y, -1.0);
    }
    return normalize(float3(d.x, d.y, -d.z));
}
float3 EnvironmentCoordinate(float3 direction)
{
    float3 d = float3(direction.x, direction.y, -direction.z), a = abs(d);
    float face, major;
    float2 p;
    if (a.x >= a.y && a.x >= a.z)
    {
        major = a.x;
        face = d.x >= 0.0 ? 0.0 : 1.0;
        p = float2(d.x >= 0.0 ? -d.z : d.z, -d.y);
    }
    else if (a.y >= a.z)
    {
        major = a.y;
        face = d.y >= 0.0 ? 2.0 : 3.0;
        p = float2(d.x, d.y >= 0.0 ? d.z : -d.z);
    }
    else
    {
        major = a.z;
        face = d.z >= 0.0 ? 4.0 : 5.0;
        p = float2(d.z >= 0.0 ? d.x : -d.x, -d.y);
    }
    return float3(p / max(major, 1e-10) * 0.5 + 0.5, face);
}
uint EnvironmentIndex(float3 coordinate LIGHT_CONTEXT)
{
    uint side = LIGHT_IMPORTANCE.w;
    uint2 p = min(uint2(coordinate.xy * float(side)), (uint2)(side - 1u));
    return (uint(coordinate.z) * side + p.y) * side + p.x;
}
float EnvironmentPDF(float3 direction LIGHT_CONTEXT)
{
    if (LIGHT_IMPORTANCE.w == 0u)
    {
        return LIGHT_WEIGHTS.x / (4.0 * Pi);
    }
    float3 coordinate = EnvironmentCoordinate(direction);
    float2 p = coordinate.xy * 2.0 - 1.0;
    float pmf = LightAtlas(LIGHT_IMPORTANCE.y + EnvironmentIndex(coordinate LIGHT_ARGS) LIGHT_ARGS).y;
    float side = float(LIGHT_IMPORTANCE.w);
    return LIGHT_WEIGHTS.x * pmf * side * side * pow(1.0 + dot(p, p), 1.5) * 0.25;
}
float3 EnvironmentEmission(float3 direction LIGHT_CONTEXT)
{
    if (LIGHT_IMPORTANCE.w == 0u)
    {
        return lerp(BackgroundBottom.rgb, LIGHT_BACKGROUND.rgb, saturate(direction.y * 0.5 + 0.5));
    }
    return LightAtlas(LIGHT_IMPORTANCE.z + EnvironmentIndex(EnvironmentCoordinate(direction) LIGHT_ARGS) LIGHT_ARGS);
}
float EmissivePDF(uint index, float3 direction, float distance LIGHT_CONTEXT)
{
    if (LIGHT_WEIGHTS.y <= 0.0)
    {
        return 0.0;
    }
    float3 entry = LightAtlas(LIGHT_IMPORTANCE.x + index LIGHT_ARGS);
    if (LIGHT_WEIGHTS.y <= 0.0 || entry.y <= 0.0 || entry.z <= 0.0)
    {
        return 0.0;
    }
    EmitterTriangle t = LightTriangle(index LIGHT_ARGS);
    float3 n = normalize(cross(t.B - t.A, t.C - t.A));
    return LIGHT_WEIGHTS.y * entry.y * distance * distance / max(entry.z * abs(dot(n, -direction)), 1e-20);
}
float3 SamplePhysicalLights(LIGHT_SURFACE surface, float3 view, bool continuation, inout uint state LIGHT_CONTEXT)
{
    if (LIGHT_WEIGHTS.x + LIGHT_WEIGHTS.y <= 0.0)
    {
        return (float3)0.0;
    }
    float3 direction, radiance;
    float distance = LIGHT_TRACE.x;
    bool environment = LIGHT_RANDOM(state) < LIGHT_WEIGHTS.x;
    uint triangleIndex = 0u;
    float3 bary = (float3)0.0;
    if (environment)
    {
        float2 xi = LIGHT_RANDOM2(state);
        if (LIGHT_IMPORTANCE.w == 0u)
        {
            float z = 1.0 - 2.0 * xi.x, radius = sqrt(max(0.0, 1.0 - z * z)), angle = 2.0 * Pi * xi.y;
            direction = float3(radius * cos(angle), z, radius * sin(angle));
        }
        else
        {
            uint side = LIGHT_IMPORTANCE.w;
            uint texel = ImportanceIndex(LIGHT_IMPORTANCE.y, 6u * side * side, LIGHT_RANDOM(state) LIGHT_ARGS);
            uint face = texel / (side * side), local = texel % (side * side);
            direction = EnvironmentDirection(face, (float2(local % side, local / side) + xi) / float(side));
        }
        radiance = EnvironmentEmission(direction LIGHT_ARGS);
    }
    else
    {
        triangleIndex = ImportanceIndex(LIGHT_IMPORTANCE.x, LIGHT_TRIANGLE_COUNT, LIGHT_RANDOM(state) LIGHT_ARGS);
        EmitterTriangle t = LightTriangle(triangleIndex LIGHT_ARGS);
        float2 xi = LIGHT_RANDOM2(state);
        float root = sqrt(xi.x);
        bary = float3(1.0 - root, root * (1.0 - xi.y), root * xi.y);
        float3 delta = t.A * bary.x + t.B * bary.y + t.C * bary.z - surface.Position;
        distance = length(delta);
        if (distance <= LIGHT_TRACE.y * 2.0 || distance > LIGHT_TRACE.x)
        {
            return (float3)0.0;
        }
        direction = delta / distance;
        radiance = LightEmission(triangleIndex, bary, direction LIGHT_ARGS);
    }
    if (dot(surface.Geometric, direction) * dot(surface.Geometric, view) <= 0.0)
    {
        return (float3)0.0;
    }
    float pdf =
        environment ? EnvironmentPDF(direction LIGHT_ARGS) : EmissivePDF(triangleIndex, direction, distance LIGHT_ARGS);
    if (pdf <= 0.0)
    {
        return (float3)0.0;
    }
    LIGHT_HIT blocker;
    float3 origin = LIGHT_ORIGIN(surface, direction);
    if (LIGHT_TRACE_SCENE(origin, direction, max(0.0, distance - LIGHT_TRACE.y * 2.0), blocker))
    {
        return (float3)0.0;
    }
    float bsdfPDF;
    float3 response = LIGHT_BSDF(surface, view, direction, bsdfPDF);
    return response * radiance * ((continuation ? LightMIS(pdf, bsdfPDF) : 1.0) / pdf);
}

// Eight interior octahedral texels, a reflected border, and one metadata texel per probe.
int2 DDGIMetadata(uint probe)
{
    return int2(probe % DDGIAtlas.x, DDGIAtlas.y * 2u + probe / DDGIAtlas.x);
}
float4 DDGILoad(int2 pixel)
{
    return ProbeInput[uint(pixel.y) * DDGIAtlas.x + uint(pixel.x)];
}
float4 DDGIOld(int2 pixel)
{
    return DDGIRelocation.w > 0.5 ? DDGILoad(pixel) : float4(0, 0, 0, 0);
}
float4 DDGIMeta(uint probe)
{
    return (DDGIRelocation.w > 0.5 || Stage.x == 2u) ? DDGILoad(DDGIMetadata(probe)) : float4(0, 0, 0, 0);
}
float3 DDGIPosition(uint probe)
{
    uint3 cell = uint3(probe % DDGIGrid.x, (probe / DDGIGrid.x) % DDGIGrid.y, probe / (DDGIGrid.x * DDGIGrid.y));
    return DDGIOrigin.xyz + (float3(cell) + DDGIMeta(probe).xyz) * DDGISpacing.xyz;
}
float3 DDGIRay(uint probe, uint ray)
{
    bool fixedRay = ray < 32u;
    uint sampleIndex = fixedRay ? ray : ray - 32u;
    uint count = fixedRay ? 32u : DDGIUpdate.z - 32u;
    float z = 1.0 - 2.0 * (float(sampleIndex) + 0.5) / float(count);
    float phi = float(sampleIndex) * 2.399963229728653;
    float radius = sqrt(max(1.0 - z * z, 0.0));
    float3 direction = float3(radius * cos(phi), radius * sin(phi), z);
    if (!fixedRay)
    {
        float a = 6.28318530718 * frac(float(DDGIUpdate.w % 4096u) * 0.618033989 + float(probe) * 0.414213562);
        float b = 6.28318530718 * frac(float(DDGIUpdate.w % 4096u) * 0.754877666 + float(probe) * 0.569840291);
        direction = float3(direction.x * cos(a) - direction.z * sin(a), direction.y,
                           direction.x * sin(a) + direction.z * cos(a));
        direction = float3(direction.x, direction.y * cos(b) - direction.z * sin(b),
                           direction.y * sin(b) + direction.z * cos(b));
    }
    return direction;
}
float2 DDGIOct(float3 n)
{
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0)
    {
        n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return n.xy * 0.5 + 0.5;
}
float3 DDGIDecode(int2 texel)
{
    if (texel.x == 0 || texel.x == 9)
    {
        texel = int2(texel.x == 0 ? 1 : 8, 9 - texel.y);
    }
    if (texel.y == 0 || texel.y == 9)
    {
        texel = int2(9 - texel.x, texel.y == 0 ? 1 : 8);
    }
    float2 oct = (float2(texel) - 0.5) / 8.0 * 2.0 - 1.0;
    float3 n = float3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    if (n.z < 0.0)
    {
        n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return normalize(n);
}
float4 DDGISample(uint probe, float3 direction, bool moments)
{
    uint columns = DDGIAtlas.x / 10u;
    int2 tile = int2(probe % columns, probe / columns) * 10;
    if (moments)
    {
        tile.y += int(DDGIAtlas.y);
    }
    float2 p = DDGIOct(direction) * 8.0 + 0.5, blend = frac(p);
    int2 q = int2(floor(p)) + tile;
    return lerp(lerp(DDGILoad(q), DDGILoad(q + int2(1, 0)), blend.x),
                lerp(DDGILoad(q + int2(0, 1)), DDGILoad(q + int2(1, 1)), blend.x), blend.y);
}
float3 DDGIIrradiance(float3 worldPoint, float3 normal, float3 view)
{
    if (DDGIRelocation.w < 0.5 && Stage.x != 2u)
    {
        return float3(0, 0, 0);
    }
    float3 grid = (worldPoint - DDGIOrigin.xyz) / DDGISpacing.xyz;
    float3 upper = float3(DDGIGrid.xyz) - 1.0;
    float3 outside = max(max(-grid, grid - upper), float3(0, 0, 0));
    float fade = clamp(1.0 - max(outside.x, max(outside.y, outside.z)), 0.0, 1.0);
    if (fade <= 0.0)
    {
        return float3(0, 0, 0);
    }
    int3 base = int3(clamp(floor(grid), float3(0, 0, 0), upper - 1.0));
    float3 blend = clamp(grid - float3(base), 0.0, 1.0);
    float3 biased = worldPoint + normal * Trace.y + view * DDGIEnvironment.w;
    float3 sum = float3(0, 0, 0);
    float total = 0.0;
    for (uint i = 0u; i < 8u; ++i)
    {
        uint3 corner = uint3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        uint3 cell = uint3(base) + corner;
        uint probe = cell.x + DDGIGrid.x * (cell.y + DDGIGrid.y * cell.z);
        if (DDGIMeta(probe).w < 0.5)
        {
            continue;
        }
        float3 position = DDGIPosition(probe), offset = biased - position;
        float distance = length(offset);
        float3 direction = offset / max(distance, 1e-7);
        float2 moments = DDGISample(probe, direction, true).xy;
        float normalizedDistance = distance / max(Trace.x, 1e-5), delta = max(normalizedDistance - moments.x, 0.0);
        float variance = max(moments.y - moments.x * moments.x, 1e-6);
        float visibility = variance / (variance + delta * delta);
        visibility = delta > 0.0 ? visibility * visibility * visibility : 1.0;
        float wrap = clamp((dot(normal, -direction) + 1.0) * 0.5, 0.0, 1.0);
        float weight = (wrap * wrap + 0.05) * visibility;
        if (weight < 0.2)
        {
            weight *= weight * weight / 0.04;
        }
        float3 trilinear = lerp(1.0 - blend, blend, float3(corner));
        weight *= trilinear.x * trilinear.y * trilinear.z;
        sum += max(DDGISample(probe, normal, false).rgb, float3(0, 0, 0)) * weight;
        total += weight;
    }
    return sum / max(total, 1e-8) * fade;
}
float3 DDGIDiffuse(float3 albedo, float metal, float roughness, float3 normal, float3 view, float4 coat, float4 aniso)
{
    if (Options.x == Lambertian)
    {
        return max(albedo, float3(0, 0, 0));
    }
    albedo = clamp(albedo, 0.0, 1.0);
    float3 tangent = normalize(cross(abs(normal.z) < 0.99 ? float3(0, 0, 1) : float3(0, 1, 0), normal));
    float3 bitangent = cross(normal, tangent), sum = float3(0, 0, 0);
    for (uint i = 0u; i < 8u; ++i)
    {
        float radius = sqrt((float(i) + 0.5) / 8.0), phi = float(i) * 2.39996323;
        float3 direction =
            tangent * (radius * cos(phi)) + bitangent * (radius * sin(phi)) + normal * sqrt(1.0 - radius * radius);
        LobeResponse response =
            EvaluateSurfaceLobes(normal, view, direction, albedo, lerp(float3(0.04, 0.04, 0.04), albedo, metal),
                                 roughness, metal, coat, aniso);
        sum += response.Diffuse * albedo * (3.14159265359 / 8.0);
    }
    return sum;
}
float4 DDGITrace(int2 pixel)
{
    uint probe = (DDGIUpdate.x + uint(pixel.y)) % DDGIGrid.w;
    float3 origin = DDGIPosition(probe), direction = DDGIRay(probe, uint(pixel.x));
    Hit hit;
    if (!TraceScene(origin, direction, Trace.x, false, hit))
    {
        return float4(EnvironmentEmission(direction), 1.0);
    }
    HitSurface surface = ReadHit(hit, origin, direction);
    float distance = max(hit.Distance / max(Trace.x, 1e-5), 1e-5);
    if (dot(surface.Geometric, direction) > 0.0)
    {
        return float4(0, 0, 0, -distance);
    }
    if (pixel.x < 32)
    {
        return float4(0, 0, 0, distance);
    }
    uint state = Permute(probe ^ Permute(uint(pixel.x) ^ DDGIUpdate.w));
    float3 direct = surface.Emission + DirectLighting(surface, -direction, state);
    float3 indirect = DDGIIrradiance(surface.Position, surface.Normal, -direction);
    float3 reflectance = DDGIDiffuse(surface.Diffuse, surface.Metallic, surface.Roughness, surface.Normal, -direction,
                                     surface.CoatSheen, surface.Anisotropy);
    return float4(
        min(max(direct + indirect * reflectance / 3.14159265359, float3(0, 0, 0)), float3(65000, 65000, 65000)),
        distance);
}
float4 DDGIRayData(uint ray, uint row)
{
    return ProbeRays[row * DDGIUpdate.z + ray];
}
float4 DDGIIntegrate(int2 pixel)
{
    bool metadata = pixel.y >= int(DDGIAtlas.y * 2u);
    bool moments = !metadata && pixel.y >= int(DDGIAtlas.y);
    uint columns = DDGIAtlas.x / 10u;
    int2 tilePixel = int2(pixel.x, pixel.y % int(DDGIAtlas.y));
    uint probe = metadata ? uint(pixel.x) + (uint(pixel.y) - DDGIAtlas.y * 2u) * DDGIAtlas.x
                          : uint(tilePixel.x / 10) + uint(tilePixel.y / 10) * columns;
    if (probe >= DDGIGrid.w)
    {
        return float4(0, 0, 0, 0);
    }
    uint row = (probe + DDGIGrid.w - DDGIUpdate.x) % DDGIGrid.w;
    float4 old = DDGIOld(pixel);
    if (row >= DDGIUpdate.y)
    {
        return old;
    }
    if (metadata)
    {
        uint backfaces = 0u, nearestBack = 0u, nearestFront = 0u;
        float backDistance = 2.0, frontDistance = 2.0;
        for (uint ray = 0u; ray < 32u; ++ray)
        {
            float distance = DDGIRayData(ray, row).w;
            if (distance < 0.0)
            {
                ++backfaces;
                if (-distance < backDistance)
                {
                    backDistance = -distance;
                    nearestBack = ray;
                }
            }
            else if (distance < frontDistance)
            {
                frontDistance = distance;
                nearestFront = ray;
            }
        }
        bool inside = float(backfaces) / 32.0 > DDGIRelocation.y;
        float3 offset = old.xyz, move = float3(0, 0, 0);
        if (DDGIRelocation.z > 0.5)
        {
            if (inside && backDistance < 1.0)
            {
                move = DDGIRay(probe, nearestBack) * (backDistance * Trace.x + DDGIRelocation.x * 0.5);
            }
            else if (frontDistance * Trace.x < DDGIRelocation.x)
            {
                move = -DDGIRay(probe, nearestFront) * (DDGIRelocation.x - frontDistance * Trace.x);
            }
            float3 candidate = offset + move / DDGISpacing.xyz;
            if (dot(candidate, candidate) < 0.2025)
            {
                offset = candidate;
            }
        }
        bool moved = length((offset - old.xyz) * DDGISpacing.xyz) > max(Trace.y, 1e-4);
        return float4(offset, inside || moved ? 0.0 : 1.0);
    }
    float3 direction = DDGIDecode(tilePixel % 10);
    float3 radiance = float3(0, 0, 0);
    float2 distances = float2(0, 0);
    float total = 0.0;
    for (uint ray = 32u; ray < DDGIUpdate.z; ++ray)
    {
        float4 data = DDGIRayData(ray, row);
        float cosine = max(dot(direction, DDGIRay(probe, ray)), 0.0);
        float weight = moments ? pow(cosine, DDGISpacing.w) : cosine;
        float distance = abs(data.w);
        radiance += max(data.rgb, float3(0, 0, 0)) * weight;
        distances += float2(distance, distance * distance) * weight;
        total += weight;
    }
    float4 value =
        moments ? float4(distances / max(total, 1e-8), 0, 1) : float4(radiance * (3.14159265359 / max(total, 1e-8)), 1);
    value.rgb = min(value.rgb, float3(65000, 65000, 65000));
    float hysteresis = DDGIOld(DDGIMetadata(probe)).w > 0.5 ? DDGIOrigin.w : 0.0;
    if (!moments)
    {
        float delta = length(value.rgb - old.rgb) / max(length(old.rgb), 0.1);
        hysteresis = min(hysteresis, delta > 0.5 ? 0.5 : 0.99);
    }
    return lerp(value, old, hysteresis);
}

float4 PathSample(float2 pixel, uint component, inout uint randomState)
{
    float3 origin, direction;
    float maximum;
    if (!PrimaryRay(pixel, origin, direction, maximum))
    {
        return component == 2u ? float4(0, 0, 0, Background.a) : Background;
    }
    float3 radiance = 0, throughput = 1;
    float coverage = 1;
    float previousPDF = -1.0;
    [loop] for (uint depth = 0; depth < (component == 1u ? min(Sampling.z, 1u) : Sampling.z); ++depth)
    {
        Hit hit;
        if (!TraceScene(origin, direction, maximum, false, hit))
        {
            if (component == 0u || (component == 1u && depth == 0u) || (component == 2u && depth > 0u))
            {
                radiance +=
                    throughput * EnvironmentEmission(direction) * LightMIS(previousPDF, EnvironmentPDF(direction));
            }
            if (!depth)
            {
                coverage = Background.a;
            }
            break;
        }
        HitSurface surface = ReadHit(hit, origin, direction);
        float3 view = -direction;
        if (dot(surface.Normal, view) <= 0)
        {
            surface.Normal = dot(surface.Geometric, view) > 0 ? surface.Geometric : -surface.Geometric;
        }
        // Fresnel branching traces both dielectric reflection and transmission.
        // Thin opacity uses stochastic coverage, preserving the unweighted expectation.
        if (surface.IOR > 1.0)
        {
            bool entering = dot(direction, surface.Geometric) < 0.0;
            float3 face = entering ? surface.Geometric : -surface.Geometric;
            float eta = entering ? 1.0 / surface.IOR : surface.IOR;
            float f0 = (surface.IOR - 1.0) / (surface.IOR + 1.0);
            f0 *= f0;
            float cosine = clamp(-dot(direction, face), 0.0, 1.0);
            float fresnel = f0 + (1.0 - f0) * pow(1.0 - cosine, 5.0);
            float3 transmitted = refract(direction, face, eta);
            if (dot(transmitted, transmitted) < 0.000001 || Random(randomState) < fresnel)
            {
                direction = reflect(direction, face);
            }
            else
            {
                direction = transmitted;
                throughput *= clamp(surface.Diffuse, 0.0, 1.0) * (eta * eta);
            }
            origin = OffsetOrigin(surface, direction);
            maximum = Trace.x;
            previousPDF = -1.0;
            continue;
        }
        if (surface.Opacity < 1.0 && Random(randomState) > surface.Opacity)
        {
            origin = OffsetOrigin(surface, direction);
            maximum = Trace.x;
            previousPDF = -1.0;
            continue;
        }
        if (Stage.w != 0u)
        {
            float3 direct = surface.Emission + DirectLighting(surface, view, randomState);
            float3 reflectance = DDGIDiffuse(surface.Diffuse, surface.Metallic, surface.Roughness, surface.Normal, view,
                                             surface.CoatSheen, surface.Anisotropy);
            float3 indirect = DDGIIrradiance(surface.Position, surface.Normal, view) * reflectance * (Filtering.z / Pi);
            radiance += throughput * ((component == 2u ? 0.0 : direct) + (component == 1u ? 0.0 : indirect));
            break;
        }
        float3 vertexRadiance =
            throughput * (surface.Emission * LightMIS(previousPDF, EmissivePDF(hit.Index, direction, hit.Distance)) +
                          DirectLighting(surface, view, randomState) +
                          SamplePhysicalLights(surface, view, depth + 1 < Sampling.z, randomState));
        if (component == 0u || (component == 1u && depth == 0u) || (component == 2u && depth > 0u))
        {
            radiance += vertexRadiance;
        }
        if (depth + 1 == Sampling.z)
        {
            break;
        }
        float3 weight;
        if (!Scatter(surface, view, randomState, direction, weight))
        {
            break;
        }
        EvaluateBSDF(surface, view, direction, previousPDF);
        throughput *= weight;
        if (depth + 1 >= RouletteStartDepth)
        {
            float survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), RouletteFloor, RouletteCeiling);
            if (Random(randomState) >= survival)
            {
                break;
            }
            throughput /= survival;
        }
        origin = OffsetOrigin(surface, direction);
        maximum = Trace.x;
    }
    return float4(radiance, coverage);
}

// Reservoir reuse in canonical random-number space. Identity replay has unit
// Jacobian and retraces visibility, including delta chains, at every receiver.
// A positive target floor preserves proposal support when geometry or lights change.
float4 ReservoirLoad(int2 pixel)
{
    return ReservoirInput[PixelIndex(pixel)];
}
float3 ReservoirEvaluate(int2 pixel, uint seed)
{
    uint state = Permute(seed);
    float2 jitter = Random2(state);
    uint component = ReservoirControl.x == 3u ? 0u : ReservoirControl.x;
    return PathSample(float2(pixel) + jitter, component, state).rgb;
}
float ReservoirTarget(float3 value)
{
    return max(dot(max(value, float3(0, 0, 0)), float3(0.2126, 0.7152, 0.0722)), ReservoirSampling.w);
}
void ReservoirSelect(inout float4 reservoir, uint seed, float target, float weight, float count, inout uint state)
{
    reservoir.y += weight;
    reservoir.z += count;
    if (weight > 0.0 && Random(state) * reservoir.y < weight)
    {
        reservoir.x = float(seed);
        reservoir.w = target;
    }
}
void ReservoirMerge(int2 pixel, inout float4 reservoir, float4 source, inout uint state)
{
    if (source.y <= 0.0 || source.z <= 0.0)
    {
        return;
    }
    uint seed = uint(source.x);
    float count = min(source.z, ReservoirSampling.x);
    float target = ReservoirTarget(ReservoirEvaluate(pixel, seed));
    ReservoirSelect(reservoir, seed, target, target * source.y * count, count, state);
}
float4 ReservoirNormalize(float4 reservoir)
{
    reservoir.y = reservoir.y / max(reservoir.z * reservoir.w, 1e-20);
    return reservoir;
}
float4 ReservoirInitial(int2 pixel)
{
    uint state =
        Permute(uint(pixel.x) ^ Permute(uint(pixel.y) ^ Permute(uint(ReservoirSampling.z) ^ Sampling.w ^ 0x4f1bbcdcu)));
    float4 reservoir = float4(0, 0, 0, 0);
    for (uint i = 0u; i < ReservoirControl.y; ++i)
    {
        uint seed = uint(Random(state) * 16777216.0);
        float target = ReservoirTarget(ReservoirEvaluate(pixel, seed));
        ReservoirSelect(reservoir, seed, target, target, 1.0, state);
    }
    if (ReservoirControl.w != 0u)
    {
        float3 origin, direction;
        float maximum;
        Hit hit;
        int2 previous = pixel;
        if (PrimaryRay(float2(pixel) + 0.5, origin, direction, maximum))
        {
            float distance = maximum;
            if (TraceScene(origin, direction, maximum, false, hit))
            {
                distance = hit.Distance;
            }
            float4 clip = mul(ReservoirPreviousViewProjection, float4(origin + direction * distance, 1));
            if (clip.w > 1e-7)
            {
                float2 uv = clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
                previous = int2(floor(uv * Viewport.xy));
            }
            else
            {
                previous = int2(-1, -1);
            }
        }
        if (all(previous >= 0) && all(previous < int2(Viewport.xy)))
        {
            ReservoirMerge(pixel, reservoir, ReservoirLoad(previous), state);
        }
    }
    return ReservoirNormalize(reservoir);
}
float4 ReservoirSpatial(int2 pixel)
{
    uint state = Permute(uint(pixel.x) ^ Permute(uint(pixel.y) ^ Permute(uint(ReservoirSampling.z) ^ 0xb5297a4du)));
    float4 source = ReservoirLoad(pixel),
           reservoir = float4(source.x, source.y * source.z * source.w, source.z, source.w);
    for (uint i = 0u; i < ReservoirControl.z; ++i)
    {
        float2 xi = Random2(state);
        float radius = sqrt(xi.x) * ReservoirSampling.y, phi = xi.y * 6.28318530718;
        int2 q = pixel + int2(round(float2(cos(phi), sin(phi)) * radius));
        if (all(q >= 0) && all(q < int2(Viewport.xy)))
        {
            ReservoirMerge(pixel, reservoir, ReservoirLoad(q), state);
        }
    }
    return ReservoirNormalize(reservoir);
}
float4 ReservoirOutput(float2 samplePoint, inout uint state)
{
    if (ReservoirControl.x == 0u)
    {
        return PathSample(samplePoint, 0u, state);
    }
    int2 pixel = int2(samplePoint);
    float4 reservoir = ReservoirLoad(pixel);
    float3 value = ReservoirEvaluate(pixel, uint(reservoir.x)) * reservoir.y;
    if (ReservoirControl.x != 3u)
    {
        uint complement = ReservoirControl.x == 1u ? 2u : 1u;
        float4 remainder = PathSample(samplePoint, complement, state);
        return float4(remainder.rgb + value, remainder.a);
    }
    float3 origin, direction;
    float maximum;
    Hit hit;
    bool covered =
        PrimaryRay(samplePoint, origin, direction, maximum) && TraceScene(origin, direction, maximum, false, hit);
    return float4(value, covered ? 1.0 : Background.a);
}

float Luminance(float3 value)
{
    return dot(max(value, 0.0), float3(0.2126, 0.7152, 0.0722));
}
bool InsideImage(int2 pixel)
{
    return all(pixel >= 0) && all(pixel < int2(Viewport.xy));
}
Pixel CameraSample(int2 pixel)
{
    Pixel result = (Pixel)0;
    if (Sampling.x > 0u)
    {
        result.Mean = PreviousFrame[PixelIndex(pixel)].Mean;
    }
    for (uint neighbor = 0u; neighbor < Sampling.y; ++neighbor)
    {
        uint sequence = Sampling.x + neighbor;
        uint state = Permute(uint(pixel.x) ^ Permute(uint(pixel.y) ^ Permute(sequence ^ Sampling.w)));
        float2 jitter = Random2(state);
        float4 value = ReservoirOutput(float2(pixel) + jitter, state);
        if (!all(isfinite(value)))
        {
            value = float4(0, 0, 0, 1);
        }
        result.Mean += (value - result.Mean) / float(sequence + 1u);
        InterlockedAdd(Statistics[0], 1u);
    }
    float3 origin, direction;
    float maximum;
    Hit hit;
    PrimaryRay(float2(pixel) + 0.5, origin, direction, maximum);
    result.NormalDepth = float4(0, 0, 0, maximum);
    result.Position = float4(origin + direction * maximum, -1);
    if (TraceScene(origin, direction, maximum, false, hit))
    {
        HitSurface surface = ReadHit(hit, origin, direction);
        result.NormalDepth = float4(surface.Normal, hit.Distance);
        result.Position = float4(surface.Position, surface.Roughness);
    }
    result.History = result.Mean;
    float luminance = Luminance(result.Mean.rgb);
    result.Moments = float4(luminance, luminance * luminance, 1, 0);
    return result;
}
Pixel TemporalSample(int2 pixel)
{
    Pixel result = WorkInput[PixelIndex(pixel)];
    if (Stage.y == 0u)
    {
        return result;
    }
    float4 previousClip = mul(ReservoirPreviousViewProjection, float4(result.Position.xyz, 1));
    if (previousClip.w <= MinimumW)
    {
        return result;
    }
    float2 uv = previousClip.xy / previousClip.w * float2(0.5, -0.5) + 0.5;
    int2 previous = int2(floor(uv * Viewport.xy));
    if (!InsideImage(previous))
    {
        return result;
    }
    Pixel old = PreviousFrame[PixelIndex(previous)];
    bool sky = result.Position.w < 0.0;
    if (sky != (old.Position.w < 0.0))
    {
        return result;
    }
    if (!sky && (dot(result.NormalDepth.xyz, old.NormalDepth.xyz) < Denoising.z ||
                 length(result.Position.xyz - old.Position.xyz) > max(0.001, result.NormalDepth.w * Denoising.y) ||
                 abs(result.Position.w - old.Position.w) > 0.1))
    {
        return result;
    }
    float3 low = result.Mean.rgb, high = low;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 q = pixel + int2(x, y);
            if (!InsideImage(q))
            {
                continue;
            }
            float3 value = WorkInput[PixelIndex(q)].Mean.rgb;
            low = min(low, value);
            high = max(high, value);
        }
    }
    float count = min(old.Moments.z + 1.0, Denoising.w), weight = min(Denoising.x, (count - 1.0) / count);
    float3 history = clamp(old.History.rgb, low, high);
    result.History = float4(lerp(result.Mean.rgb, history, weight), result.Mean.a);
    float luminance = Luminance(result.Mean.rgb);
    result.Moments.xy = lerp(float2(luminance, luminance * luminance), old.Moments.xy, weight);
    result.Moments.z = count;
    result.Moments.w = max(result.Moments.y - result.Moments.x * result.Moments.x, 0.0) / count;
    return result;
}
Pixel AtrousSample(int2 pixel, uint iteration)
{
    Pixel result = WorkInput[PixelIndex(pixel)];
    uint stride = 1u << iteration;
    float luminance = Luminance(result.History.rgb), variance = result.Moments.w;
    float neighborhoodMean = 0.0, neighborhoodSecond = 0.0, count = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 q = pixel + int2(x, y);
            if (!InsideImage(q))
            {
                continue;
            }
            float value = Luminance(WorkInput[PixelIndex(q)].History.rgb);
            neighborhoodMean += value;
            neighborhoodSecond += value * value;
            count += 1.0;
        }
    }
    neighborhoodMean /= count;
    neighborhoodSecond /= count;
    variance =
        max(variance, max(neighborhoodSecond - neighborhoodMean * neighborhoodMean, 0.0) / max(result.Moments.z, 1.0));
    float sigma = max(Filtering.x * sqrt(variance), 0.001 + 0.01 * luminance);
    float3 sum = 0.0;
    float total = 0.0, varianceSum = 0.0;
    static const float kernel[5] = {1.0, 4.0, 6.0, 4.0, 1.0};
    for (int y = -2; y <= 2; ++y)
    {
        for (int x = -2; x <= 2; ++x)
        {
            int2 q = pixel + int2(x, y) * int(stride);
            if (!InsideImage(q))
            {
                continue;
            }
            Pixel neighbor = WorkInput[PixelIndex(q)];
            if ((result.Position.w < 0.0) != (neighbor.Position.w < 0.0))
            {
                continue;
            }
            float weight = kernel[x + 2] * kernel[y + 2];
            if (result.Position.w >= 0.0)
            {
                weight *= pow(saturate(dot(result.NormalDepth.xyz, neighbor.NormalDepth.xyz)), Filtering.y);
                float planeDistance = abs(dot(neighbor.Position.xyz - result.Position.xyz, result.NormalDepth.xyz));
                weight *= exp(-planeDistance / max(result.NormalDepth.w * Denoising.y * float(stride), 0.001));
                weight *= exp(-abs(result.Position.w - neighbor.Position.w) * 32.0);
            }
            weight *= exp(-abs(luminance - Luminance(neighbor.History.rgb)) / sigma);
            sum += neighbor.History.rgb * weight;
            total += weight;
            varianceSum += neighbor.Moments.w * weight * weight;
        }
    }
    if (total > 0.0)
    {
        result.History.rgb = sum / total;
        result.Moments.w = varianceSum / (total * total);
    }
    return result;
}
float3 EncodeSRGB(float3 color)
{
    float3 low = color * 12.92, high = 1.055 * pow(max(color, 0.0), 1.0 / 2.4) - 0.055;
    return float3(color.x <= 0.0031308 ? low.x : high.x, color.y <= 0.0031308 ? low.y : high.y,
                  color.z <= 0.0031308 ? low.z : high.z);
}
[shader("raygeneration")] void RayGen()
{
    int2 pixel = int2(DispatchRaysIndex().xy);
    if (Stage.x == 10u)
    {
        if (uint(pixel.x) < DDGIUpdate.z && uint(pixel.y) < DDGIUpdate.y)
        {
            ProbeOutput[uint(pixel.y) * DDGIUpdate.z + uint(pixel.x)] = DDGITrace(pixel);
        }
        return;
    }
    if (Stage.x == 11u)
    {
        if (uint(pixel.x) < DDGIAtlas.x && uint(pixel.y) < DDGIAtlas.y * 2u + DDGIAtlas.z)
        {
            ProbeOutput[uint(pixel.y) * DDGIAtlas.x + uint(pixel.x)] = DDGIIntegrate(pixel);
        }
        return;
    }
    if (!InsideImage(pixel))
    {
        return;
    }
    uint index = PixelIndex(pixel);
    if (Stage.x == 0u)
    {
        ReservoirOutputBuffer[index] = ReservoirInitial(pixel);
        return;
    }
    if (Stage.x == 1u)
    {
        ReservoirOutputBuffer[index] = ReservoirSpatial(pixel);
        return;
    }
    if (Stage.x == 2u)
    {
        WorkOutput[index] = CameraSample(pixel);
        return;
    }
    if (Stage.x == 3u)
    {
        WorkOutput[index] = TemporalSample(pixel);
        return;
    }
    if (Stage.x < 9u)
    {
        WorkOutput[index] = AtrousSample(pixel, Stage.x - 4u);
        return;
    }
    Pixel source = WorkInput[index];
    float3 color = max(source.History.rgb, 0.0);
    color /= max(1.0, max(color.x, max(color.y, color.z)));
    if (Stage.z != 0u)
    {
        color = EncodeSRGB(color);
    }
    uint3 encoded = uint3(saturate(color) * 255.0 + 0.5);
    OutputPixels[index] = encoded.x | (encoded.y << 8u) | (encoded.z << 16u) | 0xff000000u;
    InterlockedAdd(Statistics[3], 1u);
}
