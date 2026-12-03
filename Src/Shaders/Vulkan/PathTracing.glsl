#version 450
// Independent Vulkan GLSL, compiled in memory. Camera paths accumulate into
// FP32 means; a separate composition entry publishes HDR and center-ray depth.
// Each continuation evaluates both diffuse and GGX terms over the mixture PDF.
// Analytic lights use NEE; HDR and emissive proposals use MIS with BSDF hits.
// PBRT 4e: https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Better_Path_Tracer
// Heitz VNDF: https://jcgt.org/published/0007/04/01/
// Conservative FP32 edges: https://jcgt.org/published/0002/01/05/
#ifdef EVANS_VERTEX_STAGE
void main()
{
    vec2 corner = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
#else
layout(set = 0, binding = 0, std140, row_major) uniform PathParameters
{
    mat4 InverseViewProjection, ViewProjection;
    vec4 Viewport, Trace, Background, Material;
    uvec4 SceneCounts, ShadingCounts, Sampling, Options;
    uvec4 Importance;
    vec4 EmitterSampling;
    mat4 ReservoirPreviousViewProjection;
    uvec4 ReservoirControl;
    vec4 ReservoirSampling;
}
Frame;
layout(set = 0, binding = 1) uniform texture2D PreviousMean;
layout(set = 0, binding = 2) uniform texture2D CenterDepth;
layout(set = 0, binding = 3) uniform texture2D ReservoirInput;
layout(set = 0, binding = 4) uniform sampler PointSampler;
layout(location = 0) out vec4 OutColor;
#if !defined(EVANS_PATH_COMPOSE) && !defined(EVANS_RESERVOIR_INITIAL) && !defined(EVANS_RESERVOIR_SPATIAL)
layout(location = 1) out vec4 OutDepth;
#endif
const uint Lambertian = 1u, FlatNormals = 1u, ShadowCaster = 1u, DirectionalLight = 0u, PointLight = 1u;
const float Pi = 3.141592653589793, PixelCenter = 0.5, InteriorDepth = 0.5, EmptyDepth = 1.0;
const float MinimumW = 1e-7, MinimumSquared = 1e-16, TangentEpsilon = 1e-8, ParallelAxis = 0.999;
const float FloatEpsilon = 1.1920928955078125e-7, EdgeUncertainty = 3.0 * FloatEpsilon / (1.0 - 3.0 * FloatEpsilon);
const float MinimumAlpha = 0.0025, MinimumCosine = 1e-6, DielectricF0 = 0.04, SchlickExponent = 5.0;
const float LightDistanceFloor = 0.01, LobeFloor = 0.05, SurvivalFloor = 0.05, SurvivalCeiling = 0.95;
const float HalfMaximum = 65504.0, HalfSpacing = 32.0;
const uint RouletteStart = 3u;
// The integer constants define PCG RXS-M-XS, as analyzed by Jarzynski and
// Olano, Hash Functions for GPU Rendering: https://jcgt.org/published/0009/03/02/
const uint Multiplier = 747796405u, Increment = 2891336453u, OutputMultiplier = 277803737u;
const uint DynamicShift = 28u, MinimumShift = 4u, OutputShift = 22u, FloatShift = 8u;
const float RandomScale = 1.0 / 16777216.0;
struct BvhNode
{
    vec4 Minimum, Maximum;
    uvec4 Links;
};
struct Triangle
{
    vec4 A, B, C, UVAB, UVC;
    uvec4 Metadata;
};
struct CutoutMaterial
{
    uvec4 Diffuse, Opacity;
    vec4 Coverage;
};
struct Surface
{
    vec4 NormalA, NormalB, NormalC, ColorA, ColorB, ColorC;
};
struct MaterialRecord
{
    vec4 Base, AmbientColor, Specular, Emission;
    uvec4 Diffuse, Normal;
    vec4 CoatSheen, Anisotropy;
};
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

struct LightRecord
{
    vec4 PositionType, DirectionIntensity, ColorShadow, Area;
};
layout(set = 0, binding = 5, std430) readonly buffer NodeStorage
{
    BvhNode Nodes[];
};
layout(set = 0, binding = 6, std430) readonly buffer TriangleStorage
{
    Triangle Triangles[];
};
layout(set = 0, binding = 7, std430) readonly buffer CutoutStorage
{
    CutoutMaterial Cutouts[];
};
layout(set = 0, binding = 8, std430) readonly buffer AlphaStorage
{
    float AlphaTexels[];
};
layout(set = 0, binding = 9, std430) readonly buffer SurfaceStorage
{
    Surface Surfaces[];
};
layout(set = 0, binding = 10, std430) readonly buffer MaterialStorage
{
    MaterialRecord Materials[];
};
// Preserve the Float4 atlas exactly without depending on maxStorageBufferRange.
layout(set = 0, binding = 11) uniform texture2D ColorAtlas;
layout(set = 0, binding = 12, std430) readonly buffer LightStorage
{
    LightRecord Lights[];
};
bool Finite(vec3 value)
{
    return !any(isnan(value)) && !any(isinf(value));
}
vec3 Unit(vec3 value, vec3 fallback)
{
    float scale = max(abs(value.x), max(abs(value.y), abs(value.z)));
    if (!(scale > 0.0) || isinf(scale) || isnan(scale))
    {
        return fallback;
    }
    value /= scale;
    return value * inversesqrt(dot(value, value));
}
void AtlasAddresses(uvec4 image, vec2 uv, out uvec4 addresses, out vec2 weight)
{
    vec2 position = fract(vec2(uv.x, -uv.y)) * vec2(image.yz) - PixelCenter;
    uvec2 a = uvec2(position.x < 0.0 ? image.y - 1u : uint(floor(position.x)),
                    position.y < 0.0 ? image.z - 1u : uint(floor(position.y)));
    uvec2 b = uvec2(a.x + 1u == image.y ? 0u : a.x + 1u, a.y + 1u == image.z ? 0u : a.y + 1u);
    addresses = image.x + uvec4(a.y * image.y + a.x, a.y * image.y + b.x, b.y * image.y + a.x, b.y * image.y + b.x);
    weight = fract(position);
}
float Alpha(uvec4 image, vec2 uv)
{
    if (image.w == 0u)
    {
        return 1.0;
    }
    uvec4 p;
    vec2 w;
    AtlasAddresses(image, uv, p, w);
    return mix(mix(AlphaTexels[p.x], AlphaTexels[p.y], w.x), mix(AlphaTexels[p.z], AlphaTexels[p.w], w.x), w.y);
}
vec3 ReadColorTexel(uint index)
{
    uint rowWidth = uint(textureSize(sampler2D(ColorAtlas, PointSampler), 0).x);
    return texelFetch(sampler2D(ColorAtlas, PointSampler), ivec2(index % rowWidth, index / rowWidth), 0).rgb;
}
vec3 Color(uvec4 image, vec2 uv)
{
    if (image.w == 0u)
    {
        return vec3(1.0);
    }
    uvec4 p;
    vec2 w;
    AtlasAddresses(image, uv, p, w);
    return mix(mix(ReadColorTexel(p.x), ReadColorTexel(p.y), w.x), mix(ReadColorTexel(p.z), ReadColorTexel(p.w), w.x),
               w.y);
}
#define EVANS_TRACE_SHADOW_COVERAGE 1
#include "SceneRayQuery.glsl"
#undef EVANS_TRACE_SHADOW_COVERAGE
#include "MaterialTangent.glsl"

#define EVANS_SHEEN_ATLAS ColorAtlas
#include "LayeredMaterial.glsl"
#undef EVANS_SHEEN_ATLAS

#include "MaterialSampling.glsl"

struct HitSurface
{
    vec3 Position, Normal, Geometric, Diffuse, Specular, AmbientColor, Emission;
    float Shininess, Opacity, IOR;
    vec4 CoatSheen, Anisotropy;
};
HitSurface ReadHit(Hit hit, vec3 origin, vec3 direction)
{
    Triangle triangle = Triangles[hit.Index];
    Surface surface = Surfaces[hit.Index];
    MaterialRecord material = Materials[triangle.Metadata.x];
    vec3 w = hit.Weights, ab = triangle.B.xyz - triangle.A.xyz, ac = triangle.C.xyz - triangle.A.xyz;
    vec2 uv = triangle.UVAB.xy * w.x + triangle.UVAB.zw * w.y + triangle.UVC.xy * w.z;
    HitSurface result;
    result.Position = origin + direction * hit.Distance;
    result.Geometric = Unit(cross(Unit(ab, vec3(1, 0, 0)), Unit(ac, vec3(0, 1, 0))), vec3(0, 0, 1));
    vec3 normal =
        (Frame.Options.y & FlatNormals) != 0u
            ? result.Geometric
            : Unit(surface.NormalA.xyz * w.x + surface.NormalB.xyz * w.y + surface.NormalC.xyz * w.z, result.Geometric);
    if (dot(result.Geometric, direction) > 0.0)
    {
        normal = -normal;
    }
    if (material.Normal.w != 0u)
    {
        vec2 du = vec2(triangle.UVAB.z - triangle.UVAB.x, triangle.UVAB.y - triangle.UVAB.w);
        vec2 dv = vec2(triangle.UVC.x - triangle.UVAB.x, triangle.UVAB.y - triangle.UVC.y);
        float determinant = du.x * dv.y - du.y * dv.x;
        if (abs(determinant) >= TangentEpsilon)
        {
            vec3 tangent = (ab * dv.y - ac * du.y) / determinant,
                 sourceBitangent = (ac * du.x - ab * dv.x) / determinant;
            vec3 helper = abs(normal.y) < ParallelAxis ? vec3(0, 1, 0) : vec3(1, 0, 0);
            tangent = Unit(tangent - normal * dot(tangent, normal), Unit(cross(helper, normal), vec3(1, 0, 0)));
            vec3 crossed = cross(normal, tangent),
                 bitangent = crossed * (dot(crossed, sourceBitangent) < 0.0 ? -1.0 : 1.0);
            vec3 mapped = Color(material.Normal, uv) * 2.0 - 1.0;
            normal = Unit(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
        }
    }
    result.Normal = normal;
    result.Diffuse = max((surface.ColorA.rgb * w.x + surface.ColorB.rgb * w.y + surface.ColorC.rgb * w.z) *
                             material.Base.rgb * Color(material.Diffuse, uv),
                         vec3(0.0));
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
    uint state = value * Multiplier + Increment;
    uint word = ((state >> ((state >> DynamicShift) + MinimumShift)) ^ state) * OutputMultiplier;
    return (word >> OutputShift) ^ word;
}
float Random(inout uint state)
{
    state = state * Multiplier + Increment;
    uint word = ((state >> ((state >> DynamicShift) + MinimumShift)) ^ state) * OutputMultiplier;
    return float(((word >> OutputShift) ^ word) >> FloatShift) * RandomScale;
}
vec2 Random2(inout uint state)
{
    float x = Random(state), y = Random(state);
    return vec2(x, y);
}
vec3 Fresnel(vec3 f0, float cosine)
{
    return f0 + (1.0 - f0) * pow(1.0 - clamp(cosine, 0.0, 1.0), SchlickExponent);
}
float Smith(float cosine, float alpha)
{
    return 2.0 * cosine / max(cosine + sqrt(alpha * alpha + (1.0 - alpha * alpha) * cosine * cosine), MinimumCosine);
}
float Distribution(float nh, float alpha)
{
    float a2 = alpha * alpha, d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (Pi * d * d);
}
float SpecularProbability(vec3 albedo)
{
    if (Frame.Options.x == Lambertian)
    {
        return 0.0;
    }
    vec3 f0 = mix(vec3(DielectricF0), albedo, Frame.Material.y), kd = (1.0 - f0) * (1.0 - Frame.Material.y) * albedo;
    float s = max(f0.x, max(f0.y, f0.z)), d = max(kd.x, max(kd.y, kd.z));
    return d <= 0.0 ? 1.0 : clamp(s / (s + d), LobeFloor, 1.0 - LobeFloor);
}
vec3 EvaluateBSDF(HitSurface surface, vec3 view, vec3 incoming, out float pdf)
{
    vec3 normal = surface.Normal, albedo = clamp(surface.Diffuse, 0.0, 1.0);
    pdf = 0.0;
    float nv = dot(normal, view), nl = dot(normal, incoming);
    if (nv <= 0.0 || nl <= 0.0)
    {
        return vec3(0, 0, 0);
    }
    if (Frame.Options.x == Lambertian)
    {
        pdf = nl * 0.318309886183791;
        return albedo * pdf;
    }
    vec3 probability = RayLobeProbabilities(SpecularProbability(albedo), surface.CoatSheen);
    pdf = RayLobePdf(normal, view, incoming, Frame.Material.x, surface.CoatSheen, surface.Anisotropy, probability);
    vec3 f0 = mix(vec3(0.04, 0.04, 0.04), albedo, Frame.Material.y);
    LobeResponse lobes = EvaluateSurfaceLobes(normal, view, incoming, albedo, f0, Frame.Material.x, Frame.Material.y,
                                              surface.CoatSheen, surface.Anisotropy);
    return (lobes.Diffuse * albedo + lobes.Specular) * nl;
}
void Basis(vec3 normal, out vec3 tangent, out vec3 bitangent)
{
    vec3 helper = abs(normal.x) < abs(normal.y) ? vec3(1, 0, 0) : vec3(0, 1, 0);
    tangent = Unit(cross(helper, normal), vec3(1, 0, 0));
    bitangent = cross(normal, tangent);
}
vec3 VisibleNormal(vec3 view, float alpha, vec2 xi)
{
    vec3 stretched = Unit(vec3(view.xy * alpha, view.z), vec3(0, 0, 1));
    float len = dot(stretched.xy, stretched.xy);
    vec3 t = len > 0.0 ? vec3(-stretched.y, stretched.x, 0) / sqrt(len) : vec3(1, 0, 0), b = cross(stretched, t);
    float radius = sqrt(xi.x), angle = 2.0 * Pi * xi.y, x = radius * cos(angle), y = radius * sin(angle);
    y = mix(sqrt(max(0.0, 1.0 - x * x)), y, (1.0 + stretched.z) / 2.0);
    vec3 projected = t * x + b * y + stretched * sqrt(max(0.0, 1.0 - x * x - y * y));
    return Unit(vec3(projected.xy * alpha, max(projected.z, 0.0)), vec3(0, 0, 1));
}
bool Scatter(HitSurface surface, vec3 view, inout uint state, out vec3 incoming, out vec3 weight)
{
    vec3 albedo = clamp(surface.Diffuse, 0.0, 1.0);
    vec3 probability = Frame.Options.x == Lambertian
                           ? vec3(1, 0, 0)
                           : RayLobeProbabilities(SpecularProbability(albedo), surface.CoatSheen);
    float choice = Random(state);
    vec2 xi = Random2(state);
    incoming = RayLobeSample(surface.Normal, view, Frame.Material.x, surface.CoatSheen, surface.Anisotropy, probability,
                             choice, xi);
    float pdf;
    vec3 value = EvaluateBSDF(surface, view, incoming, pdf);
    weight = vec3(0);
    if (!(pdf > 0.0) || dot(surface.Geometric, incoming) * dot(surface.Geometric, view) <= 0.0)
    {
        return false;
    }
    weight = value / pdf;
    return !any(isnan(weight)) && !any(isinf(weight)) && any(greaterThan(weight, vec3(0)));
}
vec3 OffsetOrigin(HitSurface surface, vec3 direction)
{
    return surface.Position +
           surface.Geometric * (dot(surface.Geometric, direction) >= 0.0 ? Frame.Trace.y : -Frame.Trace.y);
}
vec3 DirectLighting(HitSurface surface, vec3 view, inout uint state)
{
    vec3 sum = vec3(0);
    if (Frame.ShadingCounts.w == 0u)
    {
        return vec3(0);
    }
    bool oneLight = Frame.ReservoirControl.x != 0u;
    uint selected = oneLight ? min(uint(Random(state) * float(Frame.ShadingCounts.w)), Frame.ShadingCounts.w - 1u) : 0u;
    uint visits = oneLight ? 1u : Frame.ShadingCounts.w;
    for (uint visit = 0u; visit < visits; ++visit)
    {
        uint index = oneLight ? selected : visit;
        LightRecord light = Lights[index];
        uint type = uint(light.PositionType.w);
        bool distant = type == DirectionalLight,
             rectangle = type != DirectionalLight && (type != PointLight && int(type) != 3);
        vec3 emitter = light.PositionType.xyz, normal = Unit(light.DirectionIntensity.xyz, vec3(0, -1, 0));
        float measure = 1.0;
        if (rectangle)
        {
            vec3 helper = abs(normal.y) < ParallelAxis ? vec3(0, 1, 0) : vec3(1, 0, 0);
            vec3 tangent = Unit(cross(helper, normal), vec3(1, 0, 0)), bitangent = cross(normal, tangent);
            vec2 uv = Random2(state) - PixelCenter;
            emitter += tangent * (uv.x * light.Area.x) + bitangent * (uv.y * light.Area.y);
            measure = light.Area.w > 0.0 ? abs(light.Area.x * light.Area.y) : 1.0;
        }
        vec3 delta =
            distant ? Unit(light.DirectionIntensity.xyz, vec3(0, 1, 0)) * Frame.Trace.z : emitter - surface.Position;
        float squared = dot(delta, delta);
        if (!(squared > MinimumSquared))
        {
            continue;
        }
        float distance = sqrt(squared);
        vec3 incoming = delta / distance;
        if (dot(surface.Geometric, incoming) * dot(surface.Geometric, view) <= 0.0)
        {
            continue;
        }
        float attenuation = 1.0;
        if (!distant)
        {
            float window = 1.0;
            if (light.Area.z > 0.0)
            {
                float ratio = distance / (light.Area.z > 0.0 ? light.Area.z : 1.0);
                window = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
                window *= window;
            }
            attenuation = window / max(squared, LightDistanceFloor);
            attenuation *= SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                          light.PositionType.xyz - surface.Position, light.Area.xy);
        }
        if (rectangle)
        {
            attenuation *= measure * max(dot(normal, -incoming), 0.0);
        }
        if (!(attenuation > 0.0))
        {
            continue;
        }
        Hit blocker;
        if (Frame.Options.z != 0u && light.ColorShadow.w > 0.0 &&
            TraceScene(OffsetOrigin(surface, incoming), incoming, max(distance - Frame.Trace.y, 0.0), true, blocker))
        {
            continue;
        }
        float pdf;
        sum += EvaluateBSDF(surface, view, incoming, pdf) * max(light.ColorShadow.rgb, vec3(0)) *
               max(light.DirectionIntensity.w, 0.0) * attenuation;
    }
    return sum * (oneLight ? float(Frame.ShadingCounts.w) : 1.0);
}
bool Unproject(vec2 uv, float depth, out vec3 point)
{
    vec4 h = Frame.InverseViewProjection * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    point = vec3(0);
    if (!(abs(h.w) > MinimumW))
    {
        return false;
    }
    point = h.xyz / h.w;
    return !any(isnan(point)) && !any(isinf(point));
}
bool PrimaryRay(vec2 pixel, out vec3 origin, out vec3 direction, out float maximum)
{
    vec2 uv = pixel * Frame.Viewport.zw;
    vec3 middle, farPoint;
    direction = vec3(0);
    maximum = Frame.Trace.x;
    if (!Unproject(uv, 0.0, origin) || !Unproject(uv, InteriorDepth, middle))
    {
        return false;
    }
    direction = Unit(middle - origin, vec3(0));
    if (!(dot(direction, direction) > 0.0))
    {
        return false;
    }
    if (Unproject(uv, 1.0, farPoint))
    {
        maximum = min(maximum, length(farPoint - origin));
    }
    return maximum > 0.0;
}
#define LIGHT_CONTEXT
#define LIGHT_ARGS
#define LIGHT_IMPORTANCE Frame.Importance
#define LIGHT_WEIGHTS Frame.EmitterSampling
#define LIGHT_BACKGROUND Frame.Background
#define LIGHT_TRACE Frame.Trace
#define LIGHT_TRIANGLE_COUNT Frame.SceneCounts.y
#define LIGHT_RANDOM(s) Random(s)
#define LIGHT_RANDOM2(s) Random2(s)
#define LIGHT_SURFACE HitSurface
#define LIGHT_HIT Hit
#define LIGHT_ORIGIN(s, d) OffsetOrigin(s, d)
#define LIGHT_BSDF(s, v, d, p) EvaluateBSDF(s, v, d, p)
#define LIGHT_TRACE_SCENE(o, d, m, h) TraceScene(o, d, m, false, h)
vec3 LightAtlas(uint index LIGHT_CONTEXT)
{
    return ReadColorTexel(index);
}
struct EmitterTriangle
{
    vec3 A, B, C;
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
vec3 LightEmission(uint index, vec3 bary, vec3 direction LIGHT_CONTEXT)
{
    Triangle t = Triangles[index];
    CutoutMaterial cutout = Cutouts[t.Metadata.x];
    float vertexAlpha = dot(bary, vec3(t.A.w, t.B.w, t.C.w));
    vec2 uv = t.UVAB.xy * bary.x + t.UVAB.zw * bary.y + t.UVC.xy * bary.z;
    float coverage = vertexAlpha * cutout.Coverage.x * Alpha(cutout.Diffuse, uv) * Alpha(cutout.Opacity, uv);
    if (coverage < cutout.Coverage.y)
    {
        return vec3(0.0);
    }
    vec3 emission = Materials[t.Metadata.x].Emission.rgb;
    float opacity = clamp(Materials[t.Metadata.x].Base.w * vertexAlpha, 0.0, 1.0);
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
vec3 EnvironmentDirection(uint face, vec2 uv)
{
    vec2 p = uv * 2.0 - 1.0;
    vec3 d;
    if (face == 0u)
    {
        d = vec3(1.0, -p.y, -p.x);
    }
    else if (face == 1u)
    {
        d = vec3(-1.0, -p.y, p.x);
    }
    else if (face == 2u)
    {
        d = vec3(p.x, 1.0, p.y);
    }
    else if (face == 3u)
    {
        d = vec3(p.x, -1.0, -p.y);
    }
    else if (face == 4u)
    {
        d = vec3(p.x, -p.y, 1.0);
    }
    else
    {
        d = vec3(-p.x, -p.y, -1.0);
    }
    return normalize(vec3(d.x, d.y, -d.z));
}
vec3 EnvironmentCoordinate(vec3 direction)
{
    vec3 d = vec3(direction.x, direction.y, -direction.z), a = abs(d);
    float face, major;
    vec2 p;
    if (a.x >= a.y && a.x >= a.z)
    {
        major = a.x;
        face = d.x >= 0.0 ? 0.0 : 1.0;
        p = vec2(d.x >= 0.0 ? -d.z : d.z, -d.y);
    }
    else if (a.y >= a.z)
    {
        major = a.y;
        face = d.y >= 0.0 ? 2.0 : 3.0;
        p = vec2(d.x, d.y >= 0.0 ? d.z : -d.z);
    }
    else
    {
        major = a.z;
        face = d.z >= 0.0 ? 4.0 : 5.0;
        p = vec2(d.z >= 0.0 ? d.x : -d.x, -d.y);
    }
    return vec3(p / max(major, 1e-10) * 0.5 + 0.5, face);
}
uint EnvironmentIndex(vec3 coordinate LIGHT_CONTEXT)
{
    uint side = LIGHT_IMPORTANCE.w;
    uvec2 p = min(uvec2(coordinate.xy * float(side)), uvec2(side - 1u));
    return (uint(coordinate.z) * side + p.y) * side + p.x;
}
float EnvironmentPDF(vec3 direction LIGHT_CONTEXT)
{
    if (LIGHT_IMPORTANCE.w == 0u)
    {
        return LIGHT_WEIGHTS.x / (4.0 * Pi);
    }
    vec3 coordinate = EnvironmentCoordinate(direction);
    vec2 p = coordinate.xy * 2.0 - 1.0;
    float pmf = LightAtlas(LIGHT_IMPORTANCE.y + EnvironmentIndex(coordinate LIGHT_ARGS) LIGHT_ARGS).y;
    float side = float(LIGHT_IMPORTANCE.w);
    return LIGHT_WEIGHTS.x * pmf * side * side * pow(1.0 + dot(p, p), 1.5) * 0.25;
}
vec3 EnvironmentEmission(vec3 direction LIGHT_CONTEXT)
{
    if (LIGHT_IMPORTANCE.w == 0u)
    {
        return LIGHT_BACKGROUND.rgb;
    }
    return LightAtlas(LIGHT_IMPORTANCE.z + EnvironmentIndex(EnvironmentCoordinate(direction) LIGHT_ARGS) LIGHT_ARGS);
}
float EmissivePDF(uint index, vec3 direction, float distance LIGHT_CONTEXT)
{
    if (LIGHT_WEIGHTS.y <= 0.0)
    {
        return 0.0;
    }
    vec3 entry = LightAtlas(LIGHT_IMPORTANCE.x + index LIGHT_ARGS);
    if (LIGHT_WEIGHTS.y <= 0.0 || entry.y <= 0.0 || entry.z <= 0.0)
    {
        return 0.0;
    }
    EmitterTriangle t = LightTriangle(index LIGHT_ARGS);
    vec3 n = normalize(cross(t.B - t.A, t.C - t.A));
    return LIGHT_WEIGHTS.y * entry.y * distance * distance / max(entry.z * abs(dot(n, -direction)), 1e-20);
}
vec3 SamplePhysicalLights(LIGHT_SURFACE surface, vec3 view, bool continuation, inout uint state LIGHT_CONTEXT)
{
    if (LIGHT_WEIGHTS.x + LIGHT_WEIGHTS.y <= 0.0)
    {
        return vec3(0.0);
    }
    vec3 direction, radiance;
    float distance = LIGHT_TRACE.x;
    bool environment = LIGHT_RANDOM(state) < LIGHT_WEIGHTS.x;
    uint triangleIndex = 0u;
    vec3 bary = vec3(0.0);
    if (environment)
    {
        vec2 xi = LIGHT_RANDOM2(state);
        if (LIGHT_IMPORTANCE.w == 0u)
        {
            float z = 1.0 - 2.0 * xi.x, radius = sqrt(max(0.0, 1.0 - z * z)), angle = 2.0 * Pi * xi.y;
            direction = vec3(radius * cos(angle), z, radius * sin(angle));
        }
        else
        {
            uint side = LIGHT_IMPORTANCE.w;
            uint texel = ImportanceIndex(LIGHT_IMPORTANCE.y, 6u * side * side, LIGHT_RANDOM(state) LIGHT_ARGS);
            uint face = texel / (side * side), local = texel % (side * side);
            direction = EnvironmentDirection(face, (vec2(local % side, local / side) + xi) / float(side));
        }
        radiance = EnvironmentEmission(direction LIGHT_ARGS);
    }
    else
    {
        triangleIndex = ImportanceIndex(LIGHT_IMPORTANCE.x, LIGHT_TRIANGLE_COUNT, LIGHT_RANDOM(state) LIGHT_ARGS);
        EmitterTriangle t = LightTriangle(triangleIndex LIGHT_ARGS);
        vec2 xi = LIGHT_RANDOM2(state);
        float root = sqrt(xi.x);
        bary = vec3(1.0 - root, root * (1.0 - xi.y), root * xi.y);
        vec3 delta = t.A * bary.x + t.B * bary.y + t.C * bary.z - surface.Position;
        distance = length(delta);
        if (distance <= LIGHT_TRACE.y * 2.0 || distance > LIGHT_TRACE.x)
        {
            return vec3(0.0);
        }
        direction = delta / distance;
        radiance = LightEmission(triangleIndex, bary, direction LIGHT_ARGS);
    }
    if (dot(surface.Geometric, direction) * dot(surface.Geometric, view) <= 0.0)
    {
        return vec3(0.0);
    }
    float pdf =
        environment ? EnvironmentPDF(direction LIGHT_ARGS) : EmissivePDF(triangleIndex, direction, distance LIGHT_ARGS);
    if (pdf <= 0.0)
    {
        return vec3(0.0);
    }
    LIGHT_HIT blocker;
    vec3 origin = LIGHT_ORIGIN(surface, direction);
    if (LIGHT_TRACE_SCENE(origin, direction, max(0.0, distance - LIGHT_TRACE.y * 2.0), blocker))
    {
        return vec3(0.0);
    }
    float bsdfPDF;
    vec3 response = LIGHT_BSDF(surface, view, direction, bsdfPDF);
    return response * radiance * ((continuation ? LightMIS(pdf, bsdfPDF) : 1.0) / pdf);
}

vec4 PathSample(vec2 pixel, uint component, inout uint state)
{
    vec3 origin, direction;
    float maximum;
    if (!PrimaryRay(pixel, origin, direction, maximum))
    {
        return component == 2u ? vec4(0, 0, 0, Frame.Background.a) : Frame.Background;
    }
    vec3 radiance = vec3(0), throughput = vec3(1);
    float coverage = 1.0;
    float previousPDF = -1.0;
    for (uint depth = 0u; depth < (component == 1u ? min(Frame.Sampling.z, 1u) : Frame.Sampling.z); ++depth)
    {
        Hit hit;
        if (!TraceScene(origin, direction, maximum, false, hit))
        {
            if (component == 0u || (component == 1u && depth == 0u) || (component == 2u && depth > 0u))
            {
                radiance +=
                    throughput * EnvironmentEmission(direction) * LightMIS(previousPDF, EnvironmentPDF(direction));
            }
            if (depth == 0u)
            {
                coverage = Frame.Background.a;
            }
            break;
        }
        HitSurface surface = ReadHit(hit, origin, direction);
        vec3 view = -direction;
        if (dot(surface.Normal, view) <= 0.0)
        {
            surface.Normal = dot(surface.Geometric, view) > 0.0 ? surface.Geometric : -surface.Geometric;
        }
        // Fresnel branching traces both dielectric reflection and transmission.
        // Thin opacity uses stochastic coverage, preserving the unweighted expectation.
        if (surface.IOR > 1.0)
        {
            bool entering = dot(direction, surface.Geometric) < 0.0;
            vec3 face = entering ? surface.Geometric : -surface.Geometric;
            float eta = entering ? 1.0 / surface.IOR : surface.IOR;
            float f0 = (surface.IOR - 1.0) / (surface.IOR + 1.0);
            f0 *= f0;
            float cosine = clamp(-dot(direction, face), 0.0, 1.0);
            float fresnel = f0 + (1.0 - f0) * pow(1.0 - cosine, 5.0);
            vec3 transmitted = refract(direction, face, eta);
            if (dot(transmitted, transmitted) < 0.000001 || Random(state) < fresnel)
            {
                direction = reflect(direction, face);
            }
            else
            {
                direction = transmitted;
                throughput *= clamp(surface.Diffuse, 0.0, 1.0) * (eta * eta);
            }
            origin = OffsetOrigin(surface, direction);
            maximum = Frame.Trace.x;
            previousPDF = -1.0;
            continue;
        }
        if (surface.Opacity < 1.0 && Random(state) > surface.Opacity)
        {
            origin = OffsetOrigin(surface, direction);
            maximum = Frame.Trace.x;
            previousPDF = -1.0;
            continue;
        }
        vec3 vertexRadiance =
            throughput * (surface.Emission * LightMIS(previousPDF, EmissivePDF(hit.Index, direction, hit.Distance)) +
                          DirectLighting(surface, view, state) +
                          SamplePhysicalLights(surface, view, depth + 1u < Frame.Sampling.z, state));
        if (component == 0u || (component == 1u && depth == 0u) || (component == 2u && depth > 0u))
        {
            radiance += vertexRadiance;
        }
        if (depth + 1u == Frame.Sampling.z)
        {
            break;
        }
        vec3 weight;
        if (!Scatter(surface, view, state, direction, weight))
        {
            break;
        }
        EvaluateBSDF(surface, view, direction, previousPDF);
        throughput *= weight;
        if (depth + 1u >= RouletteStart)
        {
            float survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), SurvivalFloor, SurvivalCeiling);
            if (Random(state) >= survival)
            {
                break;
            }
            throughput /= survival;
        }
        origin = OffsetOrigin(surface, direction);
        maximum = Frame.Trace.x;
    }
    return vec4(radiance, coverage);
}

// Reservoir reuse in canonical random-number space. Identity replay has unit
// Jacobian and retraces visibility, including delta chains, at every receiver.
// A positive target floor preserves proposal support when geometry or lights change.
vec4 ReservoirLoad(ivec2 pixel)
{
    return texelFetch(sampler2D(ReservoirInput, PointSampler), pixel, 0);
}
vec3 ReservoirEvaluate(ivec2 pixel, uint seed)
{
    uint state = Hash(seed);
    vec2 jitter = Random2(state);
    uint component = Frame.ReservoirControl.x == 3u ? 0u : Frame.ReservoirControl.x;
    return PathSample(vec2(pixel) + jitter, component, state).rgb;
}
float ReservoirTarget(vec3 value)
{
    return max(dot(max(value, vec3(0, 0, 0)), vec3(0.2126, 0.7152, 0.0722)), Frame.ReservoirSampling.w);
}
void ReservoirSelect(inout vec4 reservoir, uint seed, float target, float weight, float count, inout uint state)
{
    reservoir.y += weight;
    reservoir.z += count;
    if (weight > 0.0 && Random(state) * reservoir.y < weight)
    {
        reservoir.x = float(seed);
        reservoir.w = target;
    }
}
void ReservoirMerge(ivec2 pixel, inout vec4 reservoir, vec4 source, inout uint state)
{
    if (source.y <= 0.0 || source.z <= 0.0)
    {
        return;
    }
    uint seed = uint(source.x);
    float count = min(source.z, Frame.ReservoirSampling.x);
    float target = ReservoirTarget(ReservoirEvaluate(pixel, seed));
    ReservoirSelect(reservoir, seed, target, target * source.y * count, count, state);
}
vec4 ReservoirNormalize(vec4 reservoir)
{
    reservoir.y = reservoir.y / max(reservoir.z * reservoir.w, 1e-20);
    return reservoir;
}
vec4 ReservoirInitial(ivec2 pixel)
{
    uint state = Hash(uint(pixel.x) ^
                      Hash(uint(pixel.y) ^ Hash(uint(Frame.ReservoirSampling.z) ^ Frame.Sampling.w ^ 0x4f1bbcdcu)));
    vec4 reservoir = vec4(0, 0, 0, 0);
    for (uint i = 0u; i < Frame.ReservoirControl.y; ++i)
    {
        uint seed = uint(Random(state) * 16777216.0);
        float target = ReservoirTarget(ReservoirEvaluate(pixel, seed));
        ReservoirSelect(reservoir, seed, target, target, 1.0, state);
    }
    if (Frame.ReservoirControl.w != 0u)
    {
        vec3 origin, direction;
        float maximum;
        Hit hit;
        ivec2 previous = pixel;
        if (PrimaryRay(vec2(pixel) + 0.5, origin, direction, maximum))
        {
            float distance = maximum;
            if (TraceScene(origin, direction, maximum, false, hit))
            {
                distance = hit.Distance;
            }
            vec4 clip = (Frame.ReservoirPreviousViewProjection * vec4(origin + direction * distance, 1));
            if (clip.w > 1e-7)
            {
                vec2 uv = clip.xy / clip.w * vec2(0.5, -0.5) + 0.5;
                previous = ivec2(floor(uv * Frame.Viewport.xy));
            }
            else
            {
                previous = ivec2(-1, -1);
            }
        }
        if (all(greaterThanEqual(previous, ivec2(0))) && all(lessThan(previous, ivec2(Frame.Viewport.xy))))
        {
            ReservoirMerge(pixel, reservoir, ReservoirLoad(previous), state);
        }
    }
    return ReservoirNormalize(reservoir);
}
vec4 ReservoirSpatial(ivec2 pixel)
{
    uint state = Hash(uint(pixel.x) ^ Hash(uint(pixel.y) ^ Hash(uint(Frame.ReservoirSampling.z) ^ 0xb5297a4du)));
    vec4 source = ReservoirLoad(pixel), reservoir = vec4(source.x, source.y * source.z * source.w, source.z, source.w);
    for (uint i = 0u; i < Frame.ReservoirControl.z; ++i)
    {
        vec2 xi = Random2(state);
        float radius = sqrt(xi.x) * Frame.ReservoirSampling.y, phi = xi.y * 6.28318530718;
        ivec2 q = pixel + ivec2(round(vec2(cos(phi), sin(phi)) * radius));
        if (all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, ivec2(Frame.Viewport.xy))))
        {
            ReservoirMerge(pixel, reservoir, ReservoirLoad(q), state);
        }
    }
    return ReservoirNormalize(reservoir);
}
vec4 ReservoirOutput(vec2 samplePoint, inout uint state)
{
    if (Frame.ReservoirControl.x == 0u)
    {
        return PathSample(samplePoint, 0u, state);
    }
    ivec2 pixel = ivec2(samplePoint);
    vec4 reservoir = ReservoirLoad(pixel);
    vec3 value = ReservoirEvaluate(pixel, uint(reservoir.x)) * reservoir.y;
    if (Frame.ReservoirControl.x != 3u)
    {
        uint complement = Frame.ReservoirControl.x == 1u ? 2u : 1u;
        vec4 remainder = PathSample(samplePoint, complement, state);
        return vec4(remainder.rgb + value, remainder.a);
    }
    vec3 origin, direction;
    float maximum;
    Hit hit;
    bool covered =
        PrimaryRay(samplePoint, origin, direction, maximum) && TraceScene(origin, direction, maximum, false, hit);
    return vec4(value, covered ? 1.0 : Frame.Background.a);
}

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
#if defined(EVANS_RESERVOIR_INITIAL)
    OutColor = ReservoirInitial(pixel);
#elif defined(EVANS_RESERVOIR_SPATIAL)
    OutColor = ReservoirSpatial(pixel);
#elif defined(EVANS_PATH_COMPOSE)
    vec4 value = texelFetch(sampler2D(PreviousMean, PointSampler), pixel, 0);
    OutColor = vec4(clamp(value.rgb, 0.0, HalfMaximum - HalfSpacing), clamp(value.a, 0.0, 1.0));
    gl_FragDepth = texelFetch(sampler2D(CenterDepth, PointSampler), pixel, 0).a;
#else
    OutColor = Frame.Sampling.x > 0u ? texelFetch(sampler2D(PreviousMean, PointSampler), pixel, 0) : vec4(0);
    for (uint path = 0u; path < Frame.Sampling.y; ++path)
    {
        uint sequence = Frame.Sampling.x + path,
             state = Hash(uint(pixel.x) ^ Hash(uint(pixel.y) ^ Hash(sequence ^ Frame.Sampling.w)));
        vec2 jitter = Random2(state);
        vec4 value = ReservoirOutput(vec2(pixel) + jitter, state);
        OutColor += (value - OutColor) / float(sequence + 1u);
    }
    vec3 origin, direction;
    float maximum;
    Hit center;
    OutDepth = vec4(0, 0, 0, EmptyDepth);
    if (PrimaryRay(vec2(pixel) + PixelCenter, origin, direction, maximum) &&
        TraceScene(origin, direction, maximum, false, center))
    {
        OutDepth.xyz = ReadHit(center, origin, direction).Normal;
        vec4 projected = Frame.ViewProjection * vec4(origin + direction * center.Distance, 1);
        if (abs(projected.w) > MinimumW)
        {
            OutDepth.w = clamp(projected.z / projected.w, 0.0, 1.0);
        }
    }
#endif
}
#endif
