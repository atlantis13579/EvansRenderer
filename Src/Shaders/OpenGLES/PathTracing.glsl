#version 310 es
// Independent ES camera-path tracing. FP32 means are committed only after a
// successful frame; center-ray depth remains separate from stochastic coverage.
// Diffuse/GGX mixture PDFs follow PBRT; VNDF sampling follows Heitz (2018).
// https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Better_Path_Tracer
// https://jcgt.org/published/0007/04/01/
// Conservative edge predicates: https://jcgt.org/published/0002/01/05/
precision highp float;
precision highp int;
#ifdef EVANS_VERTEX_STAGE
void main()
{
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
#else
uniform mat4 WorldFromClip, ClipFromWorld;
uniform vec4 FrameSize, RayParameters, BackgroundColor, MaterialParameters;
uniform uvec4 GeometryCounts, SurfaceCounts, Samples, Control;
uniform uvec4 Importance;
uniform vec4 EmitterSampling;
uniform mat4 ReservoirPreviousViewProjection;
uniform uvec4 ReservoirControl;
vec4 ReservoirSampling;
uniform highp sampler2D CommittedMean, PathDepth, ReservoirInput;
layout(location = 0) out vec4 OutColor;
#if !defined(EVANS_PATH_COMPOSE) && !defined(EVANS_RESERVOIR_INITIAL) && !defined(EVANS_RESERVOIR_SPATIAL)
layout(location = 1) out vec4 OutDepth;
#endif
const uint Lambertian = 1u, FlatFlag = 1u, CasterFlag = 1u, Directional = 0u, Point = 1u;
const float Pi = 3.141592653589793, PixelCenter = 0.5, InteriorDepth = 0.5, BackgroundDepth = 1.0;
const float ProjectionEpsilon = 1e-7, VectorEpsilon = 1e-16, TangentEpsilon = 1e-8, ParallelAxis = 0.999;
const float FloatSpacing = 1.1920928955078125e-7, EdgeError = 3.0 * FloatSpacing / (1.0 - 3.0 * FloatSpacing);
const float AlphaFloor = 0.0025, CosineFloor = 1e-6, Dielectric = 0.04, FresnelPower = 5.0;
const float DistanceSquaredFloor = 0.01, MinimumLobeProbability = 0.05;
const float SurvivalFloor = 0.05, SurvivalCeiling = 0.95, RadianceMaximum = 65504.0, RadianceSpacing = 32.0;
const uint RouletteDepth = 3u;
// PCG constants specify the permutation, not scene-dependent tuning.
// Jarzynski and Olano (2020): https://jcgt.org/published/0009/03/02/
const uint PcgMultiplier = 747796405u, PcgIncrement = 2891336453u, PcgOutputMultiplier = 277803737u;
const uint PcgDynamicShift = 28u, PcgMinimumShift = 4u, PcgOutputShift = 22u, MantissaShift = 8u;
const float UnitInterval = 1.0 / 16777216.0;
struct NodeData
{
    vec4 Lower, Upper;
    uvec4 Link;
};
struct PrimitiveData
{
    vec4 A, B, C, UVAB, UVC;
    uvec4 Identity;
};
struct CoverageData
{
    uvec4 Diffuse, Opacity;
    vec4 Factor;
};
struct SurfaceData
{
    vec4 NA, NB, NC, CA, CB, CC;
};
struct MaterialData
{
    vec4 Base, Ambient, Specular, Emission;
    uvec4 Diffuse, Normal;
    vec4 CoatSheen, Anisotropy;
};
#ifndef EVANS_SPOT_CONE_WINDOW
#define EVANS_SPOT_CONE_WINDOW
// Smooth punctual cone attenuation; directions point from the emitter outward.
highp float SpotConeWindow(highp float kind, highp vec3 emission, highp vec3 toLight, highp vec2 cone)
{
    if (kind < 2.5 || kind > 3.5)
    {
        return 1.0;
    }
    highp float cosine =
        -dot(emission, toLight) * inversesqrt(max(dot(emission, emission) * dot(toLight, toLight), 1.0e-20));
    if (cone.x == cone.y)
    {
        return cosine >= cone.y ? 1.0 : 0.0;
    }
    highp float weight = clamp((cosine - cone.y) / (cone.x - cone.y), 0.0, 1.0);
    return weight * weight;
}
#endif

struct LightData
{
    vec4 PositionType, DirectionIntensity, ColorShadow, Area;
};
layout(std430, binding = 0) readonly buffer NodesBlock
{
    NodeData Nodes[];
};
layout(std430, binding = 1) readonly buffer PrimitivesBlock
{
    PrimitiveData Primitives[];
};
layout(std430, binding = 2) readonly buffer CoverageBlock
{
    CoverageData CoverageMaterials[];
};
layout(std430, binding = 3) readonly buffer AlphaBlock
{
    float AlphaTexels[];
};
layout(std430, binding = 4) readonly buffer SurfacesBlock
{
    SurfaceData Surfaces[];
};
layout(std430, binding = 5) readonly buffer MaterialsBlock
{
    MaterialData Materials[];
};
// RGBA32F texel addressing avoids the much smaller single-SSBO byte limit.
uniform highp sampler2D ColorAtlas;
layout(std430, binding = 7) readonly buffer LightsBlock
{
    LightData Lights[];
};

// Member loads also support ANGLE drivers whose aggregate SSBO load helpers
// cannot represent a returned structure on every generated HLSL control path.
NodeData ReadNode(uint index)
{
    NodeData value;
    value.Lower = Nodes[index].Lower;
    value.Upper = Nodes[index].Upper;
    value.Link = Nodes[index].Link;
    return value;
}
PrimitiveData ReadPrimitive(uint index)
{
    PrimitiveData value;
    value.A = Primitives[index].A;
    value.B = Primitives[index].B;
    value.C = Primitives[index].C;
    value.UVAB = Primitives[index].UVAB;
    value.UVC = Primitives[index].UVC;
    value.Identity = Primitives[index].Identity;
    return value;
}
CoverageData ReadCoverage(uint index)
{
    CoverageData value;
    value.Diffuse = CoverageMaterials[index].Diffuse;
    value.Opacity = CoverageMaterials[index].Opacity;
    value.Factor = CoverageMaterials[index].Factor;
    return value;
}
SurfaceData ReadAttributes(uint index)
{
    SurfaceData value;
    value.NA = Surfaces[index].NA;
    value.NB = Surfaces[index].NB;
    value.NC = Surfaces[index].NC;
    value.CA = Surfaces[index].CA;
    value.CB = Surfaces[index].CB;
    value.CC = Surfaces[index].CC;
    return value;
}
MaterialData ReadMaterial(uint index)
{
    MaterialData value;
    value.Base = Materials[index].Base;
    value.Ambient = Materials[index].Ambient;
    value.Specular = Materials[index].Specular;
    value.Emission = Materials[index].Emission;
    value.Diffuse = Materials[index].Diffuse;
    value.Normal = Materials[index].Normal;
    value.CoatSheen = Materials[index].CoatSheen;
    value.Anisotropy = Materials[index].Anisotropy;
    return value;
}
LightData ReadLight(uint index)
{
    LightData value;
    value.PositionType = Lights[index].PositionType;
    value.DirectionIntensity = Lights[index].DirectionIntensity;
    value.ColorShadow = Lights[index].ColorShadow;
    value.Area = Lights[index].Area;
    return value;
}
vec3 UnitVector(vec3 vector, vec3 fallback)
{
    float largest = max(abs(vector.x), max(abs(vector.y), abs(vector.z)));
    if (!(largest > 0.0) || isnan(largest) || isinf(largest))
    {
        return fallback;
    }
    vector /= largest;
    return vector * inversesqrt(dot(vector, vector));
}
void TexelFootprint(uvec4 image, vec2 uv, out uvec4 address, out vec2 blend)
{
    vec2 coordinate = fract(vec2(uv.x, -uv.y)) * vec2(image.yz) - PixelCenter;
    uint x = coordinate.x < 0.0 ? image.y - 1u : uint(floor(coordinate.x)),
         y = coordinate.y < 0.0 ? image.z - 1u : uint(floor(coordinate.y));
    uint right = x + 1u == image.y ? 0u : x + 1u, bottom = y + 1u == image.z ? 0u : y + 1u;
    address = image.x + uvec4(y * image.y + x, y * image.y + right, bottom * image.y + x, bottom * image.y + right);
    blend = fract(coordinate);
}
float SampleAlpha(uvec4 image, vec2 uv)
{
    if (image.w == 0u)
    {
        return 1.0;
    }
    uvec4 a;
    vec2 b;
    TexelFootprint(image, uv, a, b);
    return mix(mix(AlphaTexels[a.x], AlphaTexels[a.y], b.x), mix(AlphaTexels[a.z], AlphaTexels[a.w], b.x), b.y);
}
vec3 ReadColorTexel(uint index)
{
    uint rowWidth = uint(textureSize(ColorAtlas, 0).x);
    return texelFetch(ColorAtlas, ivec2(index % rowWidth, index / rowWidth), 0).rgb;
}
vec3 SampleColor(uvec4 image, vec2 uv)
{
    if (image.w == 0u)
    {
        return vec3(1.0);
    }
    uvec4 a;
    vec2 b;
    TexelFootprint(image, uv, a, b);
    return mix(mix(ReadColorTexel(a.x), ReadColorTexel(a.y), b.x), mix(ReadColorTexel(a.z), ReadColorTexel(a.w), b.x),
               b.y);
}
#define EVANS_TRACE_SHADOW_COVERAGE 1
#include "SceneRayQuery.glsl"
#undef EVANS_TRACE_SHADOW_COVERAGE
#include "MaterialTangent.glsl"

#define EVANS_SHEEN_ATLAS ColorAtlas
#include "LayeredMaterial.glsl"
#undef EVANS_SHEEN_ATLAS

#include "MaterialSampling.glsl"

struct ShadedPoint
{
    vec3 Position, Normal, Geometric, Diffuse, Specular, Ambient, Emission;
    float Shininess, Opacity, IOR;
    vec4 CoatSheen, Anisotropy;
};
ShadedPoint HitPoint(RayHit hit, vec3 origin, vec3 ray)
{
    PrimitiveData triangle = ReadPrimitive(hit.Index);
    SurfaceData surface = ReadAttributes(hit.Index);
    MaterialData material = ReadMaterial(triangle.Identity.x);
    vec3 weights = hit.Weights;
    vec2 uv = triangle.UVAB.xy * weights.x + triangle.UVAB.zw * weights.y + triangle.UVC.xy * weights.z;
    vec3 edgeB = triangle.B.xyz - triangle.A.xyz, edgeC = triangle.C.xyz - triangle.A.xyz;
    ShadedPoint point;
    point.Position = origin + ray * hit.Distance;
    point.Geometric =
        UnitVector(cross(UnitVector(edgeB, vec3(1, 0, 0)), UnitVector(edgeC, vec3(0, 1, 0))), vec3(0, 0, 1));
    point.Normal =
        (Control.y & FlatFlag) != 0u
            ? point.Geometric
            : UnitVector(surface.NA.xyz * weights.x + surface.NB.xyz * weights.y + surface.NC.xyz * weights.z,
                         point.Geometric);
    if (dot(point.Geometric, ray) > 0.0)
    {
        point.Normal = -point.Normal;
    }
    if (material.Normal.w != 0u)
    {
        vec2 uvB = vec2(triangle.UVAB.z - triangle.UVAB.x, triangle.UVAB.y - triangle.UVAB.w);
        vec2 uvC = vec2(triangle.UVC.x - triangle.UVAB.x, triangle.UVAB.y - triangle.UVC.y);
        float determinant = uvB.x * uvC.y - uvB.y * uvC.x;
        if (abs(determinant) >= TangentEpsilon)
        {
            vec3 tangent = (edgeB * uvC.y - edgeC * uvB.y) / determinant,
                 sourceBitangent = (edgeC * uvB.x - edgeB * uvC.x) / determinant;
            vec3 helper = abs(point.Normal.y) < ParallelAxis ? vec3(0, 1, 0) : vec3(1, 0, 0);
            tangent = UnitVector(tangent - point.Normal * dot(point.Normal, tangent),
                                 UnitVector(cross(helper, point.Normal), vec3(1, 0, 0)));
            vec3 bitangent = cross(point.Normal, tangent);
            bitangent *= dot(bitangent, sourceBitangent) < 0.0 ? -1.0 : 1.0;
            vec3 mapped = SampleColor(material.Normal, uv) * 2.0 - 1.0;
            point.Normal =
                UnitVector(tangent * mapped.x + bitangent * mapped.y + point.Normal * mapped.z, point.Normal);
        }
    }
    point.Diffuse = max((surface.CA.rgb * weights.x + surface.CB.rgb * weights.y + surface.CC.rgb * weights.z) *
                            material.Base.rgb * SampleColor(material.Diffuse, uv),
                        vec3(0));
    point.Specular = material.Specular.rgb;
    point.Shininess = material.Specular.w;
    point.Ambient = material.Ambient.rgb;
    point.Emission = material.Emission.rgb;
    point.Opacity = clamp(
        material.Base.w * (triangle.A.w * weights.x + triangle.B.w * weights.y + triangle.C.w * weights.z), 0.0, 1.0);
    point.IOR = material.Emission.w;
    point.CoatSheen = material.CoatSheen;
    point.Anisotropy = PackSurfaceAnisotropy(point.Normal, edgeB, edgeC, triangle.UVAB.zw - triangle.UVAB.xy,
                                             triangle.UVC.xy - triangle.UVAB.xy, material.Anisotropy);
    return point;
}

uint Hash(uint value)
{
    uint state = value * PcgMultiplier + PcgIncrement;
    uint word = ((state >> ((state >> PcgDynamicShift) + PcgMinimumShift)) ^ state) * PcgOutputMultiplier;
    return (word >> PcgOutputShift) ^ word;
}
float Random(inout uint state)
{
    state = state * PcgMultiplier + PcgIncrement;
    uint word = ((state >> ((state >> PcgDynamicShift) + PcgMinimumShift)) ^ state) * PcgOutputMultiplier;
    return float(((word >> PcgOutputShift) ^ word) >> MantissaShift) * UnitInterval;
}
vec2 Random2(inout uint state)
{
    float x = Random(state), y = Random(state);
    return vec2(x, y);
}
vec3 Schlick(vec3 f0, float cosine)
{
    return f0 + (1.0 - f0) * pow(1.0 - clamp(cosine, 0.0, 1.0), FresnelPower);
}
float Smith(float cosine, float alpha)
{
    return 2.0 * cosine / max(cosine + sqrt(alpha * alpha + (1.0 - alpha * alpha) * cosine * cosine), CosineFloor);
}
float Distribution(float nh, float alpha)
{
    float a2 = alpha * alpha, d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (Pi * d * d);
}
float SpecularChance(vec3 albedo)
{
    if (Control.x == Lambertian)
    {
        return 0.0;
    }
    vec3 f0 = mix(vec3(Dielectric), albedo, MaterialParameters.y);
    vec3 diffuse = (1.0 - f0) * (1.0 - MaterialParameters.y) * albedo;
    float s = max(f0.x, max(f0.y, f0.z)), d = max(diffuse.x, max(diffuse.y, diffuse.z));
    return d <= 0.0 ? 1.0 : clamp(s / (s + d), MinimumLobeProbability, 1.0 - MinimumLobeProbability);
}
vec3 Response(ShadedPoint point, vec3 view, vec3 incoming, out float pdf)
{
    vec3 normal = point.Normal, albedo = clamp(point.Diffuse, 0.0, 1.0);
    pdf = 0.0;
    float nv = dot(normal, view), nl = dot(normal, incoming);
    if (nv <= 0.0 || nl <= 0.0)
    {
        return vec3(0, 0, 0);
    }
    if (Control.x == Lambertian)
    {
        pdf = nl * 0.318309886183791;
        return albedo * pdf;
    }
    vec3 probability = RayLobeProbabilities(SpecularChance(albedo), point.CoatSheen);
    pdf = RayLobePdf(normal, view, incoming, MaterialParameters.x, point.CoatSheen, point.Anisotropy, probability);
    vec3 f0 = mix(vec3(0.04, 0.04, 0.04), albedo, MaterialParameters.y);
    LobeResponse lobes = EvaluateSurfaceLobes(normal, view, incoming, albedo, f0, MaterialParameters.x,
                                              MaterialParameters.y, point.CoatSheen, point.Anisotropy);
    return (lobes.Diffuse * albedo + lobes.Specular) * nl;
}
void Basis(vec3 normal, out vec3 tangent, out vec3 bitangent)
{
    vec3 helper = abs(normal.x) < abs(normal.y) ? vec3(1, 0, 0) : vec3(0, 1, 0);
    tangent = UnitVector(cross(helper, normal), vec3(1, 0, 0));
    bitangent = cross(normal, tangent);
}
vec3 VisibleNormal(vec3 view, float alpha, vec2 xi)
{
    vec3 stretched = UnitVector(vec3(alpha * view.xy, view.z), vec3(0, 0, 1));
    float len = dot(stretched.xy, stretched.xy);
    vec3 tangent = len > 0.0 ? vec3(-stretched.y, stretched.x, 0) / sqrt(len) : vec3(1, 0, 0),
         bitangent = cross(stretched, tangent);
    float radius = sqrt(xi.x), angle = 2.0 * Pi * xi.y, x = radius * cos(angle), y = radius * sin(angle);
    y = mix(sqrt(max(0.0, 1.0 - x * x)), y, (1.0 + stretched.z) / 2.0);
    vec3 projected = tangent * x + bitangent * y + stretched * sqrt(max(0.0, 1.0 - x * x - y * y));
    return UnitVector(vec3(alpha * projected.xy, max(projected.z, 0.0)), vec3(0, 0, 1));
}
bool Scatter(ShadedPoint point, vec3 view, inout uint state, out vec3 incoming, out vec3 weight)
{
    vec3 albedo = clamp(point.Diffuse, 0.0, 1.0);
    vec3 probability =
        Control.x == Lambertian ? vec3(1, 0, 0) : RayLobeProbabilities(SpecularChance(albedo), point.CoatSheen);
    float choice = Random(state);
    vec2 xi = Random2(state);
    incoming = RayLobeSample(point.Normal, view, MaterialParameters.x, point.CoatSheen, point.Anisotropy, probability,
                             choice, xi);
    float pdf;
    vec3 value = Response(point, view, incoming, pdf);
    weight = vec3(0);
    if (!(pdf > 0.0) || dot(point.Geometric, view) * dot(point.Geometric, incoming) <= 0.0)
    {
        return false;
    }
    weight = value / pdf;
    return !any(isnan(weight)) && !any(isinf(weight)) && any(greaterThan(weight, vec3(0)));
}
vec3 OffsetOrigin(ShadedPoint point, vec3 direction)
{
    return point.Position +
           point.Geometric * (dot(point.Geometric, direction) >= 0.0 ? RayParameters.y : -RayParameters.y);
}
vec3 DirectLighting(ShadedPoint point, vec3 view, inout uint state)
{
    vec3 sum = vec3(0);
    if (SurfaceCounts.w == 0u)
    {
        return vec3(0);
    }
    bool oneLight = ReservoirControl.x != 0u;
    uint selected = oneLight ? min(uint(Random(state) * float(SurfaceCounts.w)), SurfaceCounts.w - 1u) : 0u;
    uint visits = oneLight ? 1u : SurfaceCounts.w;
    for (uint visit = 0u; visit < visits; ++visit)
    {
        uint index = oneLight ? selected : visit;
        LightData light = ReadLight(index);
        uint type = uint(light.PositionType.w);
        bool distant = type == Directional, rectangle = type != Directional && (type != Point && int(type) != 3);
        vec3 source = light.PositionType.xyz, normal = UnitVector(light.DirectionIntensity.xyz, vec3(0, -1, 0));
        float measure = 1.0;
        if (rectangle)
        {
            vec3 helper = abs(normal.y) < ParallelAxis ? vec3(0, 1, 0) : vec3(1, 0, 0);
            vec3 tangent = UnitVector(cross(helper, normal), vec3(1, 0, 0)), bitangent = cross(normal, tangent);
            vec2 offset = Random2(state) - PixelCenter;
            source += tangent * (offset.x * light.Area.x) + bitangent * (offset.y * light.Area.y);
            measure = light.Area.w > 0.0 ? abs(light.Area.x * light.Area.y) : 1.0;
        }
        vec3 delta = distant ? UnitVector(light.DirectionIntensity.xyz, vec3(0, 1, 0)) * RayParameters.z
                             : source - point.Position;
        float squared = dot(delta, delta);
        if (!(squared > VectorEpsilon))
        {
            continue;
        }
        float distance = sqrt(squared);
        vec3 incoming = delta / distance;
        if (dot(point.Geometric, view) * dot(point.Geometric, incoming) <= 0.0)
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
            attenuation = window / max(squared, DistanceSquaredFloor);
            attenuation *= SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                          light.PositionType.xyz - point.Position, light.Area.xy);
        }
        if (rectangle)
        {
            attenuation *= measure * max(dot(normal, -incoming), 0.0);
        }
        if (!(attenuation > 0.0))
        {
            continue;
        }
        RayHit blocker;
        if (Control.z != 0u && light.ColorShadow.w > 0.0 &&
            TraceGeometry(OffsetOrigin(point, incoming), incoming, max(distance - RayParameters.y, 0.0), true, blocker))
        {
            continue;
        }
        float pdf;
        sum += Response(point, view, incoming, pdf) * max(light.ColorShadow.rgb, vec3(0)) *
               max(light.DirectionIntensity.w, 0.0) * attenuation;
    }
    return sum * (oneLight ? float(SurfaceCounts.w) : 1.0);
}
bool WorldPoint(vec2 uv, float depth, out vec3 point)
{
    vec4 h = WorldFromClip * vec4(uv * 2.0 - 1.0, depth, 1);
    point = vec3(0);
    if (!(abs(h.w) > ProjectionEpsilon))
    {
        return false;
    }
    point = h.xyz / h.w;
    return !any(isnan(point)) && !any(isinf(point));
}
bool PrimaryRay(vec2 pixel, out vec3 origin, out vec3 direction, out float maximum)
{
    vec2 uv = pixel * FrameSize.zw;
    vec3 middle, farPoint;
    direction = vec3(0);
    maximum = RayParameters.x;
    if (!WorldPoint(uv, 0.0, origin) || !WorldPoint(uv, InteriorDepth, middle))
    {
        return false;
    }
    direction = UnitVector(middle - origin, vec3(0));
    if (!(dot(direction, direction) > 0.0))
    {
        return false;
    }
    if (WorldPoint(uv, 1.0, farPoint))
    {
        maximum = min(maximum, length(farPoint - origin));
    }
    return maximum > 0.0;
}
#define LIGHT_CONTEXT
#define LIGHT_ARGS
#define LIGHT_IMPORTANCE Importance
#define LIGHT_WEIGHTS EmitterSampling
#define LIGHT_BACKGROUND BackgroundColor
#define LIGHT_TRACE RayParameters
#define LIGHT_TRIANGLE_COUNT GeometryCounts.y
#define LIGHT_RANDOM(s) Random(s)
#define LIGHT_RANDOM2(s) Random2(s)
#define LIGHT_SURFACE ShadedPoint
#define LIGHT_HIT RayHit
#define LIGHT_ORIGIN(s, d) OffsetOrigin(s, d)
#define LIGHT_BSDF(s, v, d, p) Response(s, v, d, p)
#define LIGHT_TRACE_SCENE(o, d, m, h) TraceGeometry(o, d, m, false, h)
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
    PrimitiveData t = ReadPrimitive(index);
    EmitterTriangle e;
    e.A = t.A.xyz;
    e.B = t.B.xyz;
    e.C = t.C.xyz;
    return e;
}
vec3 LightEmission(uint index, vec3 bary, vec3 direction LIGHT_CONTEXT)
{
    PrimitiveData t = ReadPrimitive(index);
    CoverageData cutout = ReadCoverage(t.Identity.x);
    float vertexAlpha = dot(bary, vec3(t.A.w, t.B.w, t.C.w));
    vec2 uv = t.UVAB.xy * bary.x + t.UVAB.zw * bary.y + t.UVC.xy * bary.z;
    float coverage = vertexAlpha * cutout.Factor.x * SampleAlpha(cutout.Diffuse, uv) * SampleAlpha(cutout.Opacity, uv);
    if (coverage < cutout.Factor.y)
    {
        return vec3(0.0);
    }
    vec3 emission = ReadMaterial(t.Identity.x).Emission.rgb;
    float opacity = clamp(ReadMaterial(t.Identity.x).Base.w * vertexAlpha, 0.0, 1.0);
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

vec4 Integrate(vec2 pixel, uint component, inout uint state)
{
    vec3 origin, direction;
    float maximum;
    if (!PrimaryRay(pixel, origin, direction, maximum))
    {
        return component == 2u ? vec4(0, 0, 0, BackgroundColor.a) : BackgroundColor;
    }
    vec3 radiance = vec3(0), throughput = vec3(1);
    float coverage = 1.0;
    float previousPDF = -1.0;
    for (uint depth = 0u; depth < (component == 1u ? min(Samples.z, 1u) : Samples.z); ++depth)
    {
        RayHit hit;
        if (!TraceGeometry(origin, direction, maximum, false, hit))
        {
            if (component == 0u || (component == 1u && depth == 0u) || (component == 2u && depth > 0u))
            {
                radiance +=
                    throughput * EnvironmentEmission(direction) * LightMIS(previousPDF, EnvironmentPDF(direction));
            }
            if (depth == 0u)
            {
                coverage = BackgroundColor.a;
            }
            break;
        }
        ShadedPoint point = HitPoint(hit, origin, direction);
        vec3 view = -direction;
        if (dot(point.Normal, view) <= 0.0)
        {
            point.Normal = dot(point.Geometric, view) > 0.0 ? point.Geometric : -point.Geometric;
        }
        // Fresnel branching traces both dielectric reflection and transmission.
        // Thin opacity uses stochastic coverage, preserving the unweighted expectation.
        if (point.IOR > 1.0)
        {
            bool entering = dot(direction, point.Geometric) < 0.0;
            vec3 face = entering ? point.Geometric : -point.Geometric;
            float eta = entering ? 1.0 / point.IOR : point.IOR;
            float f0 = (point.IOR - 1.0) / (point.IOR + 1.0);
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
                throughput *= clamp(point.Diffuse, 0.0, 1.0) * (eta * eta);
            }
            origin = OffsetOrigin(point, direction);
            maximum = RayParameters.x;
            previousPDF = -1.0;
            continue;
        }
        if (point.Opacity < 1.0 && Random(state) > point.Opacity)
        {
            origin = OffsetOrigin(point, direction);
            maximum = RayParameters.x;
            previousPDF = -1.0;
            continue;
        }
        vec3 vertexRadiance =
            throughput *
            (point.Emission * LightMIS(previousPDF, EmissivePDF(hit.Index, direction, hit.Distance)) +
             DirectLighting(point, view, state) + SamplePhysicalLights(point, view, depth + 1u < Samples.z, state));
        if (component == 0u || (component == 1u && depth == 0u) || (component == 2u && depth > 0u))
        {
            radiance += vertexRadiance;
        }
        if (depth + 1u == Samples.z)
        {
            break;
        }
        vec3 weight;
        if (!Scatter(point, view, state, direction, weight))
        {
            break;
        }
        Response(point, view, direction, previousPDF);
        throughput *= weight;
        if (depth + 1u >= RouletteDepth)
        {
            float survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), SurvivalFloor, SurvivalCeiling);
            if (Random(state) >= survival)
            {
                break;
            }
            throughput /= survival;
        }
        origin = OffsetOrigin(point, direction);
        maximum = RayParameters.x;
    }
    return vec4(radiance, coverage);
}

// Reservoir reuse in canonical random-number space. Identity replay has unit
// Jacobian and retraces visibility, including delta chains, at every receiver.
// A positive target floor preserves proposal support when geometry or lights change.
vec4 ReservoirLoad(ivec2 pixel)
{
    return texelFetch(ReservoirInput, pixel, 0);
}
vec3 ReservoirEvaluate(ivec2 pixel, uint seed)
{
    uint state = Hash(seed);
    vec2 jitter = Random2(state);
    jitter.y = 1.0 - jitter.y;
    uint component = ReservoirControl.x == 3u ? 0u : ReservoirControl.x;
    return Integrate(vec2(pixel) + jitter, component, state).rgb;
}
float ReservoirTarget(vec3 value)
{
    return max(dot(max(value, vec3(0, 0, 0)), vec3(0.2126, 0.7152, 0.0722)), ReservoirSampling.w);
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
    float count = min(source.z, ReservoirSampling.x);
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
    uint state = Hash(uint(pixel.x) ^ Hash(uint(pixel.y) ^ Hash(uint(ReservoirSampling.z) ^ Samples.w ^ 0x4f1bbcdcu)));
    vec4 reservoir = vec4(0, 0, 0, 0);
    for (uint i = 0u; i < ReservoirControl.y; ++i)
    {
        uint seed = uint(Random(state) * 16777216.0);
        float target = ReservoirTarget(ReservoirEvaluate(pixel, seed));
        ReservoirSelect(reservoir, seed, target, target, 1.0, state);
    }
    if (ReservoirControl.w != 0u)
    {
        vec3 origin, direction;
        float maximum;
        RayHit hit;
        ivec2 previous = pixel;
        if (PrimaryRay(vec2(pixel) + 0.5, origin, direction, maximum))
        {
            float distance = maximum;
            if (TraceGeometry(origin, direction, maximum, false, hit))
            {
                distance = hit.Distance;
            }
            vec4 clip = (ReservoirPreviousViewProjection * vec4(origin + direction * distance, 1));
            if (clip.w > 1e-7)
            {
                vec2 uv = clip.xy / clip.w * vec2(0.5, 0.5) + 0.5;
                previous = ivec2(floor(uv * FrameSize.xy));
            }
            else
            {
                previous = ivec2(-1, -1);
            }
        }
        if (all(greaterThanEqual(previous, ivec2(0))) && all(lessThan(previous, ivec2(FrameSize.xy))))
        {
            ReservoirMerge(pixel, reservoir, ReservoirLoad(previous), state);
        }
    }
    return ReservoirNormalize(reservoir);
}
vec4 ReservoirSpatial(ivec2 pixel)
{
    uint state = Hash(uint(pixel.x) ^ Hash(uint(pixel.y) ^ Hash(uint(ReservoirSampling.z) ^ 0xb5297a4du)));
    vec4 source = ReservoirLoad(pixel), reservoir = vec4(source.x, source.y * source.z * source.w, source.z, source.w);
    for (uint i = 0u; i < ReservoirControl.z; ++i)
    {
        vec2 xi = Random2(state);
        float radius = sqrt(xi.x) * ReservoirSampling.y, phi = xi.y * 6.28318530718;
        ivec2 q = pixel + ivec2(round(vec2(cos(phi), sin(phi)) * radius));
        if (all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, ivec2(FrameSize.xy))))
        {
            ReservoirMerge(pixel, reservoir, ReservoirLoad(q), state);
        }
    }
    return ReservoirNormalize(reservoir);
}
vec4 ReservoirOutput(vec2 samplePoint, inout uint state)
{
    if (ReservoirControl.x == 0u)
    {
        return Integrate(samplePoint, 0u, state);
    }
    ivec2 pixel = ivec2(samplePoint);
    vec4 reservoir = ReservoirLoad(pixel);
    vec3 value = ReservoirEvaluate(pixel, uint(reservoir.x)) * reservoir.y;
    if (ReservoirControl.x != 3u)
    {
        uint complement = ReservoirControl.x == 1u ? 2u : 1u;
        vec4 remainder = Integrate(samplePoint, complement, state);
        return vec4(remainder.rgb + value, remainder.a);
    }
    vec3 origin, direction;
    float maximum;
    RayHit hit;
    bool covered =
        PrimaryRay(samplePoint, origin, direction, maximum) && TraceGeometry(origin, direction, maximum, false, hit);
    return vec4(value, covered ? 1.0 : BackgroundColor.a);
}

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
#if defined(EVANS_RESERVOIR_INITIAL)
    OutColor = ReservoirInitial(pixel);
#elif defined(EVANS_RESERVOIR_SPATIAL)
    OutColor = ReservoirSpatial(pixel);
#elif defined(EVANS_PATH_COMPOSE)
    vec4 value = texelFetch(CommittedMean, pixel, 0);
    OutColor = vec4(clamp(value.rgb, 0.0, RadianceMaximum - RadianceSpacing), clamp(value.a, 0.0, 1.0));
    gl_FragDepth = texelFetch(PathDepth, pixel, 0).a;
#else
    OutColor = Samples.x > 0u ? texelFetch(CommittedMean, pixel, 0) : vec4(0);
    // Random dimensions use top-left coordinates; native ES ray coordinates
    // remain bottom-left, including the mirrored subpixel offset.
    uvec2 seedPixel = uvec2(pixel.x, int(FrameSize.y) - 1 - pixel.y);
    for (uint path = 0u; path < Samples.y; ++path)
    {
        uint sequence = Samples.x + path, state = Hash(seedPixel.x ^ Hash(seedPixel.y ^ Hash(sequence ^ Samples.w)));
        vec2 jitter = Random2(state);
        jitter.y = 1.0 - jitter.y;
        vec4 value = ReservoirOutput(vec2(pixel) + jitter, state);
        OutColor += (value - OutColor) / float(sequence + 1u);
    }
    vec3 origin, direction;
    float maximum;
    RayHit center;
    OutDepth = vec4(0, 0, 0, BackgroundDepth);
    if (PrimaryRay(vec2(pixel) + PixelCenter, origin, direction, maximum) &&
        TraceGeometry(origin, direction, maximum, false, center))
    {
        OutDepth.xyz = HitPoint(center, origin, direction).Normal;
        vec4 clip = ClipFromWorld * vec4(origin + direction * center.Distance, 1);
        if (abs(clip.w) > ProjectionEpsilon)
        {
            OutDepth.w = clamp(clip.z / clip.w, 0.0, 1.0);
        }
    }
#endif
}
#endif
