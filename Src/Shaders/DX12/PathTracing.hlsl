// Independent DX12 camera-path integrator. Trace stores an FP32 running mean
// and center-ray depth; PSCompose publishes HDR color and opaque depth.
// Cosine/GGX VNDF mixture sampling uses the complete mixture PDF. Explicit
// analytic lights and intersectable mesh emission are disjoint emitter sets.
// PBRT 4e: https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Better_Path_Tracer
// Heitz 2018: https://jcgt.org/published/0007/04/01/
// Conservative FP32 triangle edges: https://jcgt.org/published/0002/01/05/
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
};
Texture2D<float4> PreviousMean : register(t0);
Texture2D<float4> CenterDepth : register(t1);
Texture2D<float4> ReservoirInput : register(t2);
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
    float4 CoatSheen, Anisotropy;
};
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

struct Light
{
    float4 PositionType, DirectionIntensity, ColorShadow, Area;
};
StructuredBuffer<Node> Nodes : register(t3);
StructuredBuffer<Triangle> Triangles : register(t4);
StructuredBuffer<CoverageMaterial> CoverageMaterials : register(t5);
StructuredBuffer<float> AlphaTexels : register(t6);
StructuredBuffer<Surface> Surfaces : register(t7);
StructuredBuffer<SurfaceMaterial> SurfaceMaterials : register(t8);
StructuredBuffer<float4> ColorTexels : register(t9);
StructuredBuffer<Light> Lights : register(t10);
struct ScreenVertex
{
    float4 Position : SV_POSITION;
};
ScreenVertex VSMain(uint index : SV_VertexID)
{
    float2 p = float2((index << 1) & 2, index & 2);
    ScreenVertex v;
    v.Position = float4(p * 2 - 1, 0, 1);
    return v;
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
#define EVANS_TRACE_SHADOW_COVERAGE 1
#include "SceneRayQuery.hlsli"
#undef EVANS_TRACE_SHADOW_COVERAGE
#include "MaterialTangent.hlsli"

#define EVANS_SHEEN_ATLAS ColorTexels
#include "LayeredMaterial.hlsli"
#undef EVANS_SHEEN_ATLAS

#include "MaterialSampling.hlsli"

struct HitSurface
{
    float3 Position, Normal, Geometric, Diffuse, Specular, Emission, AmbientColor;
    float Shininess, Opacity, IOR;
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
    result.Opacity = clamp(m.Base.w * (t.A.w * w.x + t.B.w * w.y + t.C.w * w.z), 0.0, 1.0);
    result.IOR = m.Emission.w;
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
float SpecularProbability(float3 albedo)
{
    if (Options.x == Lambertian)
    {
        return 0;
    }
    float3 f0 = lerp(DielectricF0.xxx, albedo, Material.y);
    float specular = max(f0.x, max(f0.y, f0.z));
    float3 kd = (1 - f0) * (1 - Material.y) * albedo;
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
    float3 probability = RayLobeProbabilities(SpecularProbability(albedo), surface.CoatSheen);
    pdf = RayLobePdf(normal, view, incoming, Material.x, surface.CoatSheen, surface.Anisotropy, probability);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, Material.y);
    LobeResponse lobes = EvaluateSurfaceLobes(normal, view, incoming, albedo, f0, Material.x, Material.y,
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
    float3 probability = Options.x == Lambertian ? float3(1, 0, 0)
                                                 : RayLobeProbabilities(SpecularProbability(albedo), surface.CoatSheen);
    float choice = Random(randomState);
    float2 xi = Random2(randomState);
    incoming =
        RayLobeSample(surface.Normal, view, Material.x, surface.CoatSheen, surface.Anisotropy, probability, choice, xi);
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
float3 AnalyticLight(HitSurface surface, float3 view, uint index, inout uint randomState)
{
    Light light = Lights[index];
    uint type = uint(light.PositionType.w);
    bool distant = type == DirectionalLight,
         rectangle = type != DirectionalLight && (type != PointLight && int(type) != 3);
    float3 source = light.PositionType.xyz, emitterNormal = Unit(light.DirectionIntensity.xyz, float3(0, -1, 0));
    float measure = 1;
    if (rectangle)
    {
        float3 helper = abs(emitterNormal.y) < ParallelAxis ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 tangent = Unit(cross(helper, emitterNormal), float3(1, 0, 0)), bitangent = cross(emitterNormal, tangent);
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
        return float3(0, 0, 0);
    }
    float distance = sqrt(squared);
    float3 incoming = displacement / distance;
    if (dot(surface.Geometric, incoming) * dot(surface.Geometric, view) <= 0)
    {
        return float3(0, 0, 0);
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
        return float3(0, 0, 0);
    }
    Hit blocker;
    if (Options.z != 0 && light.ColorShadow.w > 0 &&
        TraceScene(OffsetOrigin(surface, incoming), incoming, max(distance - Trace.y, 0), true, blocker))
    {
        return float3(0, 0, 0);
    }
    float pdf;
    return EvaluateBSDF(surface, view, incoming, pdf) * max(light.ColorShadow.rgb, 0) *
           max(light.DirectionIntensity.w, 0) * attenuation;
}
float3 DirectLighting(HitSurface surface, float3 view, inout uint randomState)
{
    if (ShadingCounts.w == 0u)
    {
        return float3(0, 0, 0);
    }
    if (ReservoirControl.x != 0u)
    {
        uint index = min(uint(Random(randomState) * float(ShadingCounts.w)), ShadingCounts.w - 1u);
        return AnalyticLight(surface, view, index, randomState) * float(ShadingCounts.w);
    }
    float3 sum = float3(0, 0, 0);
    [loop] for (uint index = 0u; index < ShadingCounts.w; ++index) sum +=
        AnalyticLight(surface, view, index, randomState);
    return sum;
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
    float2 uv = pixel * Viewport.zw;
    float3 interior, farPoint;
    direction = 0;
    maximum = Trace.x;
    if (!Unproject(uv, 0, origin) || !Unproject(uv, InteriorDepth, interior))
    {
        return false;
    }
    direction = Unit(interior - origin, 0);
    if (!(dot(direction, direction) > 0))
    {
        return false;
    }
    if (Unproject(uv, 1, farPoint))
    {
        maximum = min(maximum, length(farPoint - origin));
    }
    return maximum > 0;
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
    return emission * opacity;
}

// One sample from the environment/emissive mixture is paired with the BSDF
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
        return LIGHT_BACKGROUND.rgb;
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
    float3 direction = float3(0, 0, 0), radiance = float3(0, 0, 0);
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
    return ReservoirInput.Load(int3(pixel, 0));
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
    float4 result = float4(0, 0, 0, Background.a);
    [branch] if (ReservoirControl.x == 0u) result = PathSample(samplePoint, 0u, state);
    else
    {
        int2 pixel = int2(samplePoint);
        float4 reservoir = ReservoirLoad(pixel);
        float3 value = ReservoirEvaluate(pixel, uint(reservoir.x)) * reservoir.y;
        [branch] if (ReservoirControl.x != 3u)
        {
            uint complement = ReservoirControl.x == 1u ? 2u : 1u;
            float4 remainder = PathSample(samplePoint, complement, state);
            result = float4(remainder.rgb + value, remainder.a);
        }
        else
        {
            float3 origin = float3(0, 0, 0), direction = float3(0, 0, 0);
            float maximum = 0;
            Hit hit = (Hit)0;
            bool covered = PrimaryRay(samplePoint, origin, direction, maximum) &&
                           TraceScene(origin, direction, maximum, false, hit);
            result = float4(value, covered ? 1.0 : Background.a);
        }
    }
    return result;
}

struct TraceOutput
{
    float4 Mean : SV_TARGET0;
    float4 Depth : SV_TARGET1;
};
TraceOutput PSMain(ScreenVertex input)
{
    int2 pixel = int2(input.Position.xy);
    TraceOutput output;
    output.Mean = Sampling.x ? PreviousMean.Load(int3(pixel, 0)) : 0;
    [loop] for (uint sampleIndex = 0; sampleIndex < Sampling.y; ++sampleIndex)
    {
        uint sequence = Sampling.x + sampleIndex;
        uint randomState = Permute(uint(pixel.x) ^ Permute(uint(pixel.y) ^ Permute(sequence ^ Sampling.w)));
        float2 offset = Random2(randomState);
        float4 value = ReservoirOutput(float2(pixel) + offset, randomState);
        output.Mean += (value - output.Mean) / float(sequence + 1);
    }
    float3 origin, direction;
    float maximum;
    Hit center;
    output.Depth = float4(0, 0, 0, EmptyDepth);
    if (PrimaryRay(float2(pixel) + PixelCenter, origin, direction, maximum) &&
        TraceScene(origin, direction, maximum, false, center))
    {
        output.Depth.xyz = ReadHit(center, origin, direction).Normal;
        float4 clip = mul(ViewProjection, float4(origin + direction * center.Distance, 1));
        if (abs(clip.w) > MinimumW)
        {
            output.Depth.w = saturate(clip.z / clip.w);
        }
    }
    return output;
}
struct CompositeOutput
{
    float4 Color : SV_TARGET;
    float Depth : SV_DEPTH;
};
CompositeOutput PSCompose(ScreenVertex input)
{
    int2 pixel = int2(input.Position.xy);
    CompositeOutput output;
    float4 mean = PreviousMean.Load(int3(pixel, 0));
    output.Color = float4(clamp(mean.rgb, 0, HalfMaximum - HalfSpacing), saturate(mean.a));
    output.Depth = CenterDepth.Load(int3(pixel, 0)).a;
    return output;
}

float4 PSReservoirInitial(ScreenVertex input) : SV_TARGET
{
    return ReservoirInitial(int2(input.Position.xy));
}
float4 PSReservoirSpatial(ScreenVertex input) : SV_TARGET
{
    return ReservoirSpatial(int2(input.Position.xy));
}
