#include <metal_stdlib>
using namespace metal;
// Independent Metal camera paths. Compile without fast math: traversal keeps
// conservative FP32 edge predicates, and accumulation keeps the FP32 mean.
// Diffuse/GGX mixture continuation and explicit next-event light sampling:
// https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Better_Path_Tracer
// Heitz GGX VNDF (2018): https://jcgt.org/published/0007/04/01/
// Ray-aligned predicates: https://jcgt.org/published/0002/01/05/
constant uint Lambertian = 1, FlatFlag = 1, CasterFlag = 1, DirectionalLight = 0, PointLight = 1;
constant float Pi = 3.141592653589793, PixelCenter = 0.5, InteriorDepth = 0.5, EmptyDepth = 1;
constant float MinimumW = 1e-7, MinimumSquared = 1e-16, TangentEpsilon = 1e-8, ParallelAxis = 0.999;
constant float FloatEpsilon = 1.1920928955078125e-7, EdgeError = 3 * FloatEpsilon / (1 - 3 * FloatEpsilon);
constant float MinimumAlpha = 0.0025, MinimumCosine = 1e-6, DielectricF0 = 0.04, FresnelPower = 5;
constant float LightDistanceFloor = 0.01, LobeProbabilityFloor = 0.05;
constant float RouletteFloor = 0.05, RouletteCeiling = 0.95, HalfMaximum = 65504, HalfSpacing = 32;
constant uint RouletteStartDepth = 3;
// PCG RXS-M-XS/LCG constants specify the integer permutation and recurrence.
// Jarzynski and Olano (2020): https://jcgt.org/published/0009/03/02/
constant uint PcgMultiplier = 747796405u, PcgIncrement = 2891336453u, PcgOutputMultiplier = 277803737u;
constant uint PcgDynamicShift = 28, PcgMinimumShift = 4, PcgOutputShift = 22, FloatDiscardBits = 8;
constant float UnitIntervalScale = 1.0 / 16777216.0;
struct PathFrame
{
    float4 InverseViewProjection[4], ViewProjection[4];
    float4 Viewport, Trace, Background, Material;
    uint4 SceneCounts, ShadingCounts, Sampling, Options;
    uint4 Importance;
    float4 EmitterSampling;
    float4 ReservoirPreviousViewProjection[4];
    uint4 ReservoirControl;
    float4 ReservoirSampling;
};
struct BvhNode
{
    float4 Minimum, Maximum;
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
    float4 Coverage;
};
struct Surface
{
    float4 NormalA, NormalB, NormalC, ColorA, ColorB, ColorC;
};
struct MaterialRecord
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

struct LightRecord
{
    float4 PositionType, DirectionIntensity, ColorShadow, Area;
};
struct RayContext
{
    constant PathFrame* Frame;
    device const BvhNode* Nodes;
    device const Triangle* Triangles;
    device const CoverageMaterial* Coverage;
    device const float* AlphaTexels;
    device const Surface* Surfaces;
    device const MaterialRecord* Materials;
    device const float4* ColorTexels;
    device const LightRecord* Lights;
};
struct ScreenVertex
{
    float4 Position [[position]];
};
vertex ScreenVertex VSMain(uint index [[vertex_id]])
{
    float2 corner = float2((index << 1) & 2, index & 2);
    return {float4(corner * 2 - 1, 0, 1)};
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
void TexelAddresses(uint4 image, float2 uv, thread uint4& address, thread float2& blend)
{
    float2 position = fract(float2(uv.x, -uv.y)) * float2(image.yz) - PixelCenter;
    uint x = position.x < 0 ? image.y - 1 : uint(floor(position.x)),
         y = position.y < 0 ? image.z - 1 : uint(floor(position.y));
    uint nextX = x + 1 == image.y ? 0 : x + 1, nextY = y + 1 == image.z ? 0 : y + 1;
    address = image.x + uint4(y * image.y + x, y * image.y + nextX, nextY * image.y + x, nextY * image.y + nextX);
    blend = fract(position);
}
float SampleAlpha(uint4 image, float2 uv, thread const RayContext& context)
{
    if (!image.w)
    {
        return 1;
    }
    uint4 a;
    float2 t;
    TexelAddresses(image, uv, a, t);
    return mix(mix(context.AlphaTexels[a.x], context.AlphaTexels[a.y], t.x),
               mix(context.AlphaTexels[a.z], context.AlphaTexels[a.w], t.x), t.y);
}
float3 SampleColor(uint4 image, float2 uv, thread const RayContext& context)
{
    if (!image.w)
    {
        return float3(1);
    }
    uint4 a;
    float2 t;
    TexelAddresses(image, uv, a, t);
    return mix(mix(context.ColorTexels[a.x].rgb, context.ColorTexels[a.y].rgb, t.x),
               mix(context.ColorTexels[a.z].rgb, context.ColorTexels[a.w].rgb, t.x), t.y);
}
#define EVANS_TRACE_SHADOW_COVERAGE 1
#include "SceneRayQuery.metal"
#undef EVANS_TRACE_SHADOW_COVERAGE
#include "MaterialTangent.metal"

#define EVANS_RAY_MATERIAL_LOBES 1
#include "LayeredMaterial.metal"
#undef EVANS_RAY_MATERIAL_LOBES

#include "MaterialSampling.metal"

struct HitSurface
{
    float3 Position, Normal, Geometric, Diffuse, Specular, AmbientColor, Emission;
    float Shininess, Opacity, IOR;
    float4 CoatSheen, Anisotropy;
};
HitSurface ReadHit(Hit hit, float3 origin, float3 direction, thread const RayContext& context)
{
    Triangle triangle = context.Triangles[hit.Index];
    Surface surface = context.Surfaces[hit.Index];
    MaterialRecord material = context.Materials[triangle.Metadata.x];
    float3 w = hit.Weights;
    float3 ab = triangle.B.xyz - triangle.A.xyz, ac = triangle.C.xyz - triangle.A.xyz;
    float2 uv = triangle.UVAB.xy * w.x + triangle.UVAB.zw * w.y + triangle.UVC.xy * w.z;
    HitSurface result;
    result.Position = origin + direction * hit.Distance;
    result.Geometric = Unit(cross(Unit(ab, float3(1, 0, 0)), Unit(ac, float3(0, 1, 0))), float3(0, 0, 1));
    float3 normal =
        (context.Frame->Options.y & FlatFlag)
            ? result.Geometric
            : Unit(surface.NormalA.xyz * w.x + surface.NormalB.xyz * w.y + surface.NormalC.xyz * w.z, result.Geometric);
    if (dot(result.Geometric, direction) > 0)
    {
        normal = -normal;
    }
    if (material.Normal.w)
    {
        float2 uvB = float2(triangle.UVAB.z - triangle.UVAB.x, triangle.UVAB.y - triangle.UVAB.w);
        float2 uvC = float2(triangle.UVC.x - triangle.UVAB.x, triangle.UVAB.y - triangle.UVC.y);
        float determinant = uvB.x * uvC.y - uvB.y * uvC.x;
        if (abs(determinant) >= TangentEpsilon)
        {
            float3 tangent = (ab * uvC.y - ac * uvB.y) / determinant,
                   sourceBitangent = (ac * uvB.x - ab * uvC.x) / determinant;
            float3 helper = abs(normal.y) < ParallelAxis ? float3(0, 1, 0) : float3(1, 0, 0);
            tangent = Unit(tangent - normal * dot(normal, tangent), Unit(cross(helper, normal), float3(1, 0, 0)));
            float3 bitangent = cross(normal, tangent);
            bitangent *= dot(bitangent, sourceBitangent) < 0 ? -1.0f : 1.0f;
            float3 mapped = SampleColor(material.Normal, uv, context) * 2 - 1;
            normal = Unit(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
        }
    }
    result.Normal = normal;
    result.Diffuse = max((surface.ColorA.rgb * w.x + surface.ColorB.rgb * w.y + surface.ColorC.rgb * w.z) *
                             material.Base.rgb * SampleColor(material.Diffuse, uv, context),
                         float3(0));
    result.Specular = material.Specular.rgb;
    result.Shininess = material.Specular.w;
    result.AmbientColor = material.AmbientColor.rgb;
    result.Emission = material.Emission.rgb;
    result.Opacity = clamp(material.Base.w * (triangle.A.w * w.x + triangle.B.w * w.y + triangle.C.w * w.z), 0.0, 1.0);
    result.IOR = material.Emission.w;
    result.CoatSheen = material.CoatSheen;
    result.Anisotropy = PackSurfaceAnisotropy(result.Normal, ab, ac, triangle.UVAB.zw - triangle.UVAB.xy,
                                              triangle.UVC.xy - triangle.UVAB.xy, material.Anisotropy);
    return result;
}

uint Hash(uint value)
{
    uint state = value * PcgMultiplier + PcgIncrement;
    uint word = ((state >> ((state >> PcgDynamicShift) + PcgMinimumShift)) ^ state) * PcgOutputMultiplier;
    return (word >> PcgOutputShift) ^ word;
}
float Random(thread uint& state)
{
    state = state * PcgMultiplier + PcgIncrement;
    uint word = ((state >> ((state >> PcgDynamicShift) + PcgMinimumShift)) ^ state) * PcgOutputMultiplier;
    return float(((word >> PcgOutputShift) ^ word) >> FloatDiscardBits) * UnitIntervalScale;
}
float2 Random2(thread uint& state)
{
    float x = Random(state), y = Random(state);
    return float2(x, y);
}
float3 Fresnel(float3 f0, float cosine)
{
    return f0 + (1 - f0) * pow(1 - saturate(cosine), FresnelPower);
}
float Smith(float cosine, float alpha)
{
    return 2 * cosine / max(cosine + sqrt(alpha * alpha + (1 - alpha * alpha) * cosine * cosine), MinimumCosine);
}
float Distribution(float nh, float alpha)
{
    float a2 = alpha * alpha, d = nh * nh * (a2 - 1) + 1;
    return a2 / (Pi * d * d);
}
float SpecularProbability(float3 albedo, constant PathFrame& frame)
{
    if (frame.Options.x == Lambertian)
    {
        return 0;
    }
    float3 f0 = mix(float3(DielectricF0), albedo, frame.Material.y), kd = (1 - f0) * (1 - frame.Material.y) * albedo;
    float s = max(f0.x, max(f0.y, f0.z)), d = max(kd.x, max(kd.y, kd.z));
    return d <= 0 ? 1 : clamp(s / (s + d), LobeProbabilityFloor, 1 - LobeProbabilityFloor);
}
float3 EvaluateBSDF(HitSurface surface, float3 view, float3 incoming, thread const RayContext& context,
                    thread float& pdf)
{
    constant PathFrame& frame = *context.Frame;
    float3 normal = surface.Normal, albedo = clamp(surface.Diffuse, 0.0, 1.0);
    pdf = 0.0;
    float nv = dot(normal, view), nl = dot(normal, incoming);
    if (nv <= 0.0 || nl <= 0.0)
    {
        return float3(0, 0, 0);
    }
    if (frame.Options.x == Lambertian)
    {
        pdf = nl * 0.318309886183791;
        return albedo * pdf;
    }
    float3 probability = RayLobeProbabilities(SpecularProbability(albedo, frame), surface.CoatSheen);
    pdf = RayLobePdf(normal, view, incoming, frame.Material.x, surface.CoatSheen, surface.Anisotropy, probability);
    float3 f0 = mix(float3(0.04, 0.04, 0.04), albedo, frame.Material.y);
    LobeResponse lobes = EvaluateSurfaceLobes(context, normal, view, incoming, albedo, f0, frame.Material.x,
                                              frame.Material.y, surface.CoatSheen, surface.Anisotropy);
    return (lobes.Diffuse * albedo + lobes.Specular) * nl;
}
void Basis(float3 normal, thread float3& tangent, thread float3& bitangent)
{
    float3 helper = abs(normal.x) < abs(normal.y) ? float3(1, 0, 0) : float3(0, 1, 0);
    tangent = Unit(cross(helper, normal), float3(1, 0, 0));
    bitangent = cross(normal, tangent);
}
float3 VisibleNormal(float3 view, float alpha, float2 xi)
{
    float3 stretched = Unit(float3(view.xy * alpha, view.z), float3(0, 0, 1));
    float len = dot(stretched.xy, stretched.xy);
    float3 t = len > 0 ? float3(-stretched.y, stretched.x, 0) / sqrt(len) : float3(1, 0, 0), b = cross(stretched, t);
    float radius = sqrt(xi.x), angle = 2 * Pi * xi.y, x = radius * cos(angle), y = radius * sin(angle);
    y = mix(sqrt(max(0.0f, 1 - x * x)), y, (1 + stretched.z) / 2);
    float3 projected = t * x + b * y + stretched * sqrt(max(0.0f, 1 - x * x - y * y));
    return Unit(float3(projected.xy * alpha, max(projected.z, 0.0f)), float3(0, 0, 1));
}
bool Scatter(HitSurface surface, float3 view, thread const RayContext& context, thread uint& state,
             thread float3& incoming, thread float3& weight)
{
    constant PathFrame& frame = *context.Frame;
    float3 albedo = clamp(surface.Diffuse, 0.0, 1.0);
    float3 probability = frame.Options.x == Lambertian
                             ? float3(1, 0, 0)
                             : RayLobeProbabilities(SpecularProbability(albedo, frame), surface.CoatSheen);
    float choice = Random(state);
    float2 xi = Random2(state);
    incoming = RayLobeSample(surface.Normal, view, frame.Material.x, surface.CoatSheen, surface.Anisotropy, probability,
                             choice, xi);
    float pdf;
    float3 value = EvaluateBSDF(surface, view, incoming, context, pdf);
    weight = float3(0);
    if (!(pdf > 0) || dot(surface.Geometric, incoming) * dot(surface.Geometric, view) <= 0)
    {
        return false;
    }
    weight = value / pdf;
    return all(isfinite(weight)) && any(weight > 0);
}
float3 OffsetOrigin(HitSurface surface, float3 direction, constant PathFrame& frame)
{
    return surface.Position +
           surface.Geometric * (dot(surface.Geometric, direction) >= 0 ? frame.Trace.y : -frame.Trace.y);
}
float3 DirectLighting(HitSurface surface, float3 view, thread const RayContext& context, thread uint& state)
{
    constant PathFrame& frame = *context.Frame;
    float3 sum(0);
    if (frame.ShadingCounts.w == 0u)
    {
        return float3(0, 0, 0);
    }
    bool oneLight = frame.ReservoirControl.x != 0u;
    uint selected = oneLight ? min(uint(Random(state) * float(frame.ShadingCounts.w)), frame.ShadingCounts.w - 1u) : 0u;
    uint visits = oneLight ? 1u : frame.ShadingCounts.w;
    for (uint visit = 0u; visit < visits; ++visit)
    {
        uint index = oneLight ? selected : visit;
        LightRecord light = context.Lights[index];
        uint type = uint(light.PositionType.w);
        bool distant = type == DirectionalLight,
             rectangle = type != DirectionalLight && (type != PointLight && int(type) != 3);
        float3 source = light.PositionType.xyz, normal = Unit(light.DirectionIntensity.xyz, float3(0, -1, 0));
        float measure = 1;
        if (rectangle)
        {
            float3 helper = abs(normal.y) < ParallelAxis ? float3(0, 1, 0) : float3(1, 0, 0);
            float3 tangent = Unit(cross(helper, normal), float3(1, 0, 0)), bitangent = cross(normal, tangent);
            float2 uv = Random2(state) - PixelCenter;
            source += tangent * (uv.x * light.Area.x) + bitangent * (uv.y * light.Area.y);
            measure = light.Area.w > 0 ? abs(light.Area.x * light.Area.y) : 1;
        }
        float3 delta =
            distant ? Unit(light.DirectionIntensity.xyz, float3(0, 1, 0)) * frame.Trace.z : source - surface.Position;
        float squared = dot(delta, delta);
        if (!(squared > MinimumSquared))
        {
            continue;
        }
        float distance = sqrt(squared);
        float3 incoming = delta / distance;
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
            attenuation *= measure * max(dot(normal, -incoming), 0.0f);
        }
        if (!(attenuation > 0))
        {
            continue;
        }
        Hit blocker;
        if (frame.Options.z != 0 && light.ColorShadow.w > 0 &&
            TraceScene(OffsetOrigin(surface, incoming, frame), incoming, max(distance - frame.Trace.y, 0.0f), true,
                       context, blocker))
        {
            continue;
        }
        float pdf;
        sum += EvaluateBSDF(surface, view, incoming, context, pdf) * max(light.ColorShadow.rgb, float3(0)) *
               max(light.DirectionIntensity.w, 0.0f) * attenuation;
    }
    return sum * (oneLight ? float(frame.ShadingCounts.w) : 1.0);
}
float4 Transform(constant float4* rows, float4 vector)
{
    return float4(dot(rows[0], vector), dot(rows[1], vector), dot(rows[2], vector), dot(rows[3], vector));
}
bool Unproject(float2 uv, float depth, constant PathFrame& frame, thread float3& point)
{
    float4 h = Transform(frame.InverseViewProjection, float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1));
    point = float3(0);
    if (!(abs(h.w) > MinimumW))
    {
        return false;
    }
    point = h.xyz / h.w;
    return all(isfinite(point));
}
bool PrimaryRay(float2 pixel, constant PathFrame& frame, thread float3& origin, thread float3& direction,
                thread float& maximum)
{
    float2 uv = pixel * frame.Viewport.zw;
    float3 middle, farPoint;
    direction = float3(0);
    maximum = frame.Trace.x;
    if (!Unproject(uv, 0, frame, origin) || !Unproject(uv, InteriorDepth, frame, middle))
    {
        return false;
    }
    direction = Unit(middle - origin, float3(0));
    if (!(dot(direction, direction) > 0))
    {
        return false;
    }
    if (Unproject(uv, 1, frame, farPoint))
    {
        maximum = min(maximum, length(farPoint - origin));
    }
    return maximum > 0;
}
#define LIGHT_CONTEXT , thread const RayContext& context
#define LIGHT_ARGS , context
#define LIGHT_IMPORTANCE context.Frame->Importance
#define LIGHT_WEIGHTS context.Frame->EmitterSampling
#define LIGHT_BACKGROUND context.Frame->Background
#define LIGHT_TRACE context.Frame->Trace
#define LIGHT_TRIANGLE_COUNT context.Frame->SceneCounts.y
#define LIGHT_RANDOM(s) Random(s)
#define LIGHT_RANDOM2(s) Random2(s)
#define LIGHT_SURFACE HitSurface
#define LIGHT_HIT Hit
#define LIGHT_ORIGIN(s, d) OffsetOrigin(s, d, *context.Frame)
#define LIGHT_BSDF(s, v, d, p) EvaluateBSDF(s, v, d, context, p)
#define LIGHT_TRACE_SCENE(o, d, m, h) TraceScene(o, d, m, false, context, h)
float3 LightAtlas(uint index LIGHT_CONTEXT)
{
    return context.ColorTexels[index].rgb;
}
struct EmitterTriangle
{
    float3 A, B, C;
};
EmitterTriangle LightTriangle(uint index LIGHT_CONTEXT)
{
    Triangle t = context.Triangles[index];
    EmitterTriangle e;
    e.A = t.A.xyz;
    e.B = t.B.xyz;
    e.C = t.C.xyz;
    return e;
}
float3 LightEmission(uint index, float3 bary, float3 direction LIGHT_CONTEXT)
{
    Triangle t = context.Triangles[index];
    CoverageMaterial cutout = context.Coverage[t.Metadata.x];
    float vertexAlpha = dot(bary, float3(t.A.w, t.B.w, t.C.w));
    float2 uv = t.UVAB.xy * bary.x + t.UVAB.zw * bary.y + t.UVC.xy * bary.z;
    float coverage = vertexAlpha * cutout.Coverage.x * SampleAlpha(cutout.Diffuse, uv, context) *
                     SampleAlpha(cutout.Opacity, uv, context);
    if (coverage < cutout.Coverage.y)
    {
        return float3(0.0);
    }
    float3 emission = context.Materials[t.Metadata.x].Emission.rgb;
    float opacity = clamp(context.Materials[t.Metadata.x].Base.w * vertexAlpha, 0.0, 1.0);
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
    uint2 p = min(uint2(coordinate.xy * float(side)), uint2(side - 1u));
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
float3 SamplePhysicalLights(LIGHT_SURFACE surface, float3 view, bool continuation, thread uint& state LIGHT_CONTEXT)
{
    if (LIGHT_WEIGHTS.x + LIGHT_WEIGHTS.y <= 0.0)
    {
        return float3(0.0);
    }
    float3 direction, radiance;
    float distance = LIGHT_TRACE.x;
    bool environment = LIGHT_RANDOM(state) < LIGHT_WEIGHTS.x;
    uint triangleIndex = 0u;
    float3 bary = float3(0.0);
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
            return float3(0.0);
        }
        direction = delta / distance;
        radiance = LightEmission(triangleIndex, bary, direction LIGHT_ARGS);
    }
    if (dot(surface.Geometric, direction) * dot(surface.Geometric, view) <= 0.0)
    {
        return float3(0.0);
    }
    float pdf =
        environment ? EnvironmentPDF(direction LIGHT_ARGS) : EmissivePDF(triangleIndex, direction, distance LIGHT_ARGS);
    if (pdf <= 0.0)
    {
        return float3(0.0);
    }
    LIGHT_HIT blocker;
    float3 origin = LIGHT_ORIGIN(surface, direction);
    if (LIGHT_TRACE_SCENE(origin, direction, max(0.0, distance - LIGHT_TRACE.y * 2.0), blocker))
    {
        return float3(0.0);
    }
    float bsdfPDF;
    float3 response = LIGHT_BSDF(surface, view, direction, bsdfPDF);
    return response * radiance * ((continuation ? LightMIS(pdf, bsdfPDF) : 1.0) / pdf);
}

float4 PathSample(float2 pixel, uint component, thread const RayContext& context, thread uint& state)
{
    constant PathFrame& frame = *context.Frame;
    float3 origin, direction;
    float maximum;
    if (!PrimaryRay(pixel, frame, origin, direction, maximum))
    {
        return component == 2u ? float4(0, 0, 0, frame.Background.a) : frame.Background;
    }
    float3 radiance(0), throughput(1);
    float coverage = 1;
    float previousPDF = -1.0;
    for (uint depth = 0; depth < (component == 1u ? min(frame.Sampling.z, 1u) : frame.Sampling.z); ++depth)
    {
        Hit hit;
        if (!TraceScene(origin, direction, maximum, false, context, hit))
        {
            if (component == 0u || (component == 1u && depth == 0u) || (component == 2u && depth > 0u))
            {
                radiance += throughput * EnvironmentEmission(direction, context) *
                            LightMIS(previousPDF, EnvironmentPDF(direction, context));
            }
            if (!depth)
            {
                coverage = frame.Background.a;
            }
            break;
        }
        HitSurface surface = ReadHit(hit, origin, direction, context);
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
            if (dot(transmitted, transmitted) < 0.000001 || Random(state) < fresnel)
            {
                direction = reflect(direction, face);
            }
            else
            {
                direction = transmitted;
                throughput *= clamp(surface.Diffuse, 0.0, 1.0) * (eta * eta);
            }
            origin = OffsetOrigin(surface, direction, frame);
            maximum = frame.Trace.x;
            previousPDF = -1.0;
            continue;
        }
        if (surface.Opacity < 1.0 && Random(state) > surface.Opacity)
        {
            origin = OffsetOrigin(surface, direction, frame);
            maximum = frame.Trace.x;
            previousPDF = -1.0;
            continue;
        }
        float3 vertexRadiance =
            throughput *
            (surface.Emission * LightMIS(previousPDF, EmissivePDF(hit.Index, direction, hit.Distance, context)) +
             DirectLighting(surface, view, context, state) +
             SamplePhysicalLights(surface, view, depth + 1 < frame.Sampling.z, state, context));
        if (component == 0u || (component == 1u && depth == 0u) || (component == 2u && depth > 0u))
        {
            radiance += vertexRadiance;
        }
        if (depth + 1 == frame.Sampling.z)
        {
            break;
        }
        float3 weight;
        if (!Scatter(surface, view, context, state, direction, weight))
        {
            break;
        }
        EvaluateBSDF(surface, view, direction, context, previousPDF);
        throughput *= weight;
        if (depth + 1 >= RouletteStartDepth)
        {
            float survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), RouletteFloor, RouletteCeiling);
            if (Random(state) >= survival)
            {
                break;
            }
            throughput /= survival;
        }
        origin = OffsetOrigin(surface, direction, frame);
        maximum = frame.Trace.x;
    }
    return float4(radiance, coverage);
}

// Reservoir reuse in canonical random-number space. Identity replay has unit
// Jacobian and retraces visibility, including delta chains, at every receiver.
// A positive target floor preserves proposal support when geometry or lights change.
float4 ReservoirLoad(thread const RayContext& context, texture2d<float, access::read> reservoirTexture, int2 pixel)
{
    return reservoirTexture.read(uint2(pixel));
}
float3 ReservoirEvaluate(thread const RayContext& context, texture2d<float, access::read> reservoirTexture, int2 pixel,
                         uint seed)
{
    uint state = Hash(seed);
    float2 jitter = Random2(state);
    uint component = context.Frame->ReservoirControl.x == 3u ? 0u : context.Frame->ReservoirControl.x;
    return PathSample(float2(pixel) + jitter, component, context, state).rgb;
}
float ReservoirTarget(thread const RayContext& context, texture2d<float, access::read> reservoirTexture, float3 value)
{
    return max(dot(max(value, float3(0, 0, 0)), float3(0.2126, 0.7152, 0.0722)), context.Frame->ReservoirSampling.w);
}
void ReservoirSelect(thread const RayContext& context, texture2d<float, access::read> reservoirTexture,
                     thread float4& reservoir, uint seed, float target, float weight, float count, thread uint& state)
{
    reservoir.y += weight;
    reservoir.z += count;
    if (weight > 0.0 && Random(state) * reservoir.y < weight)
    {
        reservoir.x = float(seed);
        reservoir.w = target;
    }
}
void ReservoirMerge(thread const RayContext& context, texture2d<float, access::read> reservoirTexture, int2 pixel,
                    thread float4& reservoir, float4 source, thread uint& state)
{
    if (source.y <= 0.0 || source.z <= 0.0)
    {
        return;
    }
    uint seed = uint(source.x);
    float count = min(source.z, context.Frame->ReservoirSampling.x);
    float target =
        ReservoirTarget(context, reservoirTexture, ReservoirEvaluate(context, reservoirTexture, pixel, seed));
    ReservoirSelect(context, reservoirTexture, reservoir, seed, target, target * source.y * count, count, state);
}
float4 ReservoirNormalize(thread const RayContext& context, texture2d<float, access::read> reservoirTexture,
                          float4 reservoir)
{
    reservoir.y = reservoir.y / max(reservoir.z * reservoir.w, 1e-20);
    return reservoir;
}
float4 ReservoirInitial(thread const RayContext& context, texture2d<float, access::read> reservoirTexture, int2 pixel)
{
    uint state = Hash(uint(pixel.x) ^ Hash(uint(pixel.y) ^ Hash(uint(context.Frame->ReservoirSampling.z) ^
                                                                context.Frame->Sampling.w ^ 0x4f1bbcdcu)));
    float4 reservoir = float4(0, 0, 0, 0);
    for (uint i = 0u; i < context.Frame->ReservoirControl.y; ++i)
    {
        uint seed = uint(Random(state) * 16777216.0);
        float target =
            ReservoirTarget(context, reservoirTexture, ReservoirEvaluate(context, reservoirTexture, pixel, seed));
        ReservoirSelect(context, reservoirTexture, reservoir, seed, target, target, 1.0, state);
    }
    if (context.Frame->ReservoirControl.w != 0u)
    {
        float3 origin, direction;
        float maximum;
        Hit hit;
        int2 previous = pixel;
        if (PrimaryRay(float2(pixel) + 0.5, *context.Frame, origin, direction, maximum))
        {
            float distance = maximum;
            if (TraceScene(origin, direction, maximum, false, context, hit))
            {
                distance = hit.Distance;
            }
            float4 clip =
                Transform(context.Frame->ReservoirPreviousViewProjection, float4(origin + direction * distance, 1));
            if (clip.w > 1e-7)
            {
                float2 uv = clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
                previous = int2(floor(uv * context.Frame->Viewport.xy));
            }
            else
            {
                previous = int2(-1, -1);
            }
        }
        if (all(previous >= 0) && all(previous < int2(context.Frame->Viewport.xy)))
        {
            ReservoirMerge(context, reservoirTexture, pixel, reservoir,
                           ReservoirLoad(context, reservoirTexture, previous), state);
        }
    }
    return ReservoirNormalize(context, reservoirTexture, reservoir);
}
float4 ReservoirSpatial(thread const RayContext& context, texture2d<float, access::read> reservoirTexture, int2 pixel)
{
    uint state =
        Hash(uint(pixel.x) ^ Hash(uint(pixel.y) ^ Hash(uint(context.Frame->ReservoirSampling.z) ^ 0xb5297a4du)));
    float4 source = ReservoirLoad(context, reservoirTexture, pixel),
           reservoir = float4(source.x, source.y * source.z * source.w, source.z, source.w);
    for (uint i = 0u; i < context.Frame->ReservoirControl.z; ++i)
    {
        float2 xi = Random2(state);
        float radius = sqrt(xi.x) * context.Frame->ReservoirSampling.y, phi = xi.y * 6.28318530718;
        int2 q = pixel + int2(round(float2(cos(phi), sin(phi)) * radius));
        if (all(q >= 0) && all(q < int2(context.Frame->Viewport.xy)))
        {
            ReservoirMerge(context, reservoirTexture, pixel, reservoir, ReservoirLoad(context, reservoirTexture, q),
                           state);
        }
    }
    return ReservoirNormalize(context, reservoirTexture, reservoir);
}
float4 ReservoirOutput(thread const RayContext& context, texture2d<float, access::read> reservoirTexture,
                       float2 samplePoint, thread uint& state)
{
    if (context.Frame->ReservoirControl.x == 0u)
    {
        return PathSample(samplePoint, 0u, context, state);
    }
    int2 pixel = int2(samplePoint);
    float4 reservoir = ReservoirLoad(context, reservoirTexture, pixel);
    float3 value = ReservoirEvaluate(context, reservoirTexture, pixel, uint(reservoir.x)) * reservoir.y;
    if (context.Frame->ReservoirControl.x != 3u)
    {
        uint complement = context.Frame->ReservoirControl.x == 1u ? 2u : 1u;
        float4 remainder = PathSample(samplePoint, complement, context, state);
        return float4(remainder.rgb + value, remainder.a);
    }
    float3 origin, direction;
    float maximum;
    Hit hit;
    bool covered = PrimaryRay(samplePoint, *context.Frame, origin, direction, maximum) &&
                   TraceScene(origin, direction, maximum, false, context, hit);
    return float4(value, covered ? 1.0 : context.Frame->Background.a);
}

struct PathOutput
{
    float4 Mean [[color(0)]];
    float4 Depth [[color(1)]];
};
fragment PathOutput PSMain(ScreenVertex input [[stage_in]], constant PathFrame& frame [[buffer(0)]],
                           device const BvhNode* nodes [[buffer(1)]], device const Triangle* triangles [[buffer(2)]],
                           device const CoverageMaterial* coverage [[buffer(3)]],
                           device const float* alphaTexels [[buffer(4)]], device const Surface* surfaces [[buffer(5)]],
                           device const MaterialRecord* materials [[buffer(6)]],
                           device const float4* colorTexels [[buffer(7)]],
                           device const LightRecord* lights [[buffer(8)]],
                           texture2d<float, access::read> previous [[texture(0)]],
                           texture2d<float, access::read> reservoirTexture [[texture(2)]])
{
    uint2 pixel = uint2(input.Position.xy);
    PathOutput output;
    RayContext context{&frame, nodes, triangles, coverage, alphaTexels, surfaces, materials, colorTexels, lights};
    output.Mean = frame.Sampling.x ? previous.read(pixel) : float4(0);
    for (uint path = 0; path < frame.Sampling.y; ++path)
    {
        uint sequence = frame.Sampling.x + path,
             state = Hash(pixel.x ^ Hash(pixel.y ^ Hash(sequence ^ frame.Sampling.w)));
        float2 jitter = Random2(state);
        float4 value = ReservoirOutput(context, reservoirTexture, float2(pixel) + jitter, state);
        output.Mean += (value - output.Mean) / float(sequence + 1);
    }
    float3 origin, direction;
    float maximum;
    Hit center;
    output.Depth = float4(0, 0, 0, EmptyDepth);
    if (PrimaryRay(float2(pixel) + PixelCenter, frame, origin, direction, maximum) &&
        TraceScene(origin, direction, maximum, false, context, center))
    {
        output.Depth.xyz = ReadHit(center, origin, direction, context).Normal;
        float4 clip = Transform(frame.ViewProjection, float4(origin + direction * center.Distance, 1));
        if (abs(clip.w) > MinimumW)
        {
            output.Depth.w = saturate(clip.z / clip.w);
        }
    }
    return output;
}
struct CompositeOutput
{
    float4 Color [[color(0)]];
    float Depth [[depth(any)]];
};
fragment CompositeOutput PSCompose(ScreenVertex input [[stage_in]], texture2d<float, access::read> mean [[texture(0)]],
                                   texture2d<float, access::read> centerDepth [[texture(1)]])
{
    uint2 pixel = uint2(input.Position.xy);
    float4 value = mean.read(pixel);
    CompositeOutput output;
    output.Color = float4(clamp(value.rgb, float3(0), float3(HalfMaximum - HalfSpacing)), saturate(value.a));
    output.Depth = centerDepth.read(pixel).a;
    return output;
}

fragment float4 PSReservoirInitial(
    ScreenVertex input [[stage_in]], constant PathFrame& frame [[buffer(0)]], device const BvhNode* nodes [[buffer(1)]],
    device const Triangle* triangles [[buffer(2)]], device const CoverageMaterial* coverage [[buffer(3)]],
    device const float* alphaTexels [[buffer(4)]], device const Surface* surfaces [[buffer(5)]],
    device const MaterialRecord* materials [[buffer(6)]], device const float4* colorTexels [[buffer(7)]],
    device const LightRecord* lights [[buffer(8)]], texture2d<float, access::read> previous [[texture(0)]],
    texture2d<float, access::read> reservoirTexture [[texture(2)]])
{
    RayContext context{&frame, nodes, triangles, coverage, alphaTexels, surfaces, materials, colorTexels, lights};
    return ReservoirInitial(context, reservoirTexture, int2(input.Position.xy));
}

fragment float4 PSReservoirSpatial(
    ScreenVertex input [[stage_in]], constant PathFrame& frame [[buffer(0)]], device const BvhNode* nodes [[buffer(1)]],
    device const Triangle* triangles [[buffer(2)]], device const CoverageMaterial* coverage [[buffer(3)]],
    device const float* alphaTexels [[buffer(4)]], device const Surface* surfaces [[buffer(5)]],
    device const MaterialRecord* materials [[buffer(6)]], device const float4* colorTexels [[buffer(7)]],
    device const LightRecord* lights [[buffer(8)]], texture2d<float, access::read> previous [[texture(0)]],
    texture2d<float, access::read> reservoirTexture [[texture(2)]])
{
    RayContext context{&frame, nodes, triangles, coverage, alphaTexels, surfaces, materials, colorTexels, lights};
    return ReservoirSpatial(context, reservoirTexture, int2(input.Position.xy));
}
