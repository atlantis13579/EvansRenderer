#version 310 es
// Independent ES diffuse GI paths. Cosine/pdf cancellation leaves albedo at
// every bounce; secondary lighting includes emission and visible direct lights.
// Seven fragment SSBOs and an RGBA32F material atlas preserve full texel data.
// PBRT 4e: https://pbr-book.org/4ed/Reflection_Models/Diffuse_Reflection
// https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Simple_Path_Tracer
// Ray-aligned FP32 intersections: https://jcgt.org/published/0002/01/05/ .
precision highp float;
precision highp int;
#ifdef EVANS_VERTEX_STAGE
void main()
{
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
#else
uniform mat4 WorldFromClip;
uniform vec4 FrameSize, RayParameters, EyeForward, Reserved, MaterialParameters;
uniform uvec4 GeometryCounts, SurfaceCounts, Control, LightControl;
uniform vec4 DDGIOrigin, DDGISpacing, DDGIEnvironment, DDGIRelocation;
uniform uvec4 DDGIGrid, DDGIUpdate, DDGIAtlas;
uniform highp sampler2D DepthImage, NormalImage, DiffuseImage, AmbientImage, PreviousRadiance, OpaqueColor;
uniform highp sampler2D CoatSheenImage, AnisotropyImage;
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
layout(location = 0) out vec4 OutColor;
// Ray hits retain the Toon palette, shallow normals and colored light ramp.
precision highp float;
precision highp int;
const float ToonShadingModel = 4.0;
const float ToonAlbedoExponent = 0.8;
const float ToonPaletteSteps = 16.0;
const float ToonColorSaturation = 1.12;
const float ToonNormalStrength = 0.12;
const float ToonLightScale = 0.45;
const float ToonBandSoftness = 0.4;
const float ToonShadowFloor = 0.18;
const float ToonHighlightThreshold = 0.8;
const float ToonHighlightStrength = 0.18;
const vec3 ToonLuma = vec3(0.2126, 0.7152, 0.0722);
const vec3 ToonCoolShadow = vec3(0.56, 0.68, 1.0);
const vec3 ToonWarmLight = vec3(1.0, 0.94, 0.82);
vec3 ToonAlbedo(vec3 value, float model)
{
    if (model != ToonShadingModel)
    {
        return value;
    }
    vec3 paint = pow(clamp(value, 0.0, 1.0), vec3(ToonAlbedoExponent));
    paint = floor(paint * ToonPaletteSteps + 0.5) / ToonPaletteSteps;
    return clamp(mix(vec3(dot(paint, ToonLuma)), paint, ToonColorSaturation), 0.0, 1.0);
}
vec3 ToonResponse(float cosine, float bands)
{
    float angularBand = clamp(cosine, 0.0, 1.0) * bands;
    float transition = smoothstep(1.0 - ToonBandSoftness, 1.0, fract(angularBand));
    float level = min(floor(angularBand) + transition, bands - 1.0) / (bands - 1.0);
    return mix(ToonCoolShadow, ToonWarmLight, level) * mix(ToonShadowFloor, 1.0, level) * ToonLightScale;
}
float ToonHighlight(float value)
{
    return step(ToonHighlightThreshold, value) * ToonHighlightStrength;
}

const uint RayStage = 0u, HorizontalStage = 1u, VerticalStage = 2u, CompositeStage = 3u;
const uint PBR = 3u, Toon = 4u, FlatFlag = 1u, CasterFlag = 1u, Directional = 0u, Point = 1u, LegacyGrid = 2u;
const float Pi = 3.141592653589793, SequenceStep = (3.0 - sqrt(5.0)) / 2.0;
const float PixelCenter = 0.5, BackgroundDepth = 1.0, ProjectionEpsilon = 1e-7, VectorEpsilon = 1e-16;
const float FloatSpacing = 1.1920928955078125e-7, EdgeError = 3.0 * FloatSpacing / (1.0 - 3.0 * FloatSpacing);
const float TangentEpsilon = 1e-8, ParallelAxis = 0.999, AlphaFloor = 0.0025, CosineFloor = 1e-6;
const float Dielectric = 0.04, FresnelPower = 5.0, DistanceSquaredFloor = 0.01;
const float ReflectanceSigma = 0.05;
const float RadianceMaximum = 65504.0, RadianceSpacing = 32.0, SpatialSigma = 1.5, NormalPower = 32.0;
const float BiasSigmaScale = 4.0, PixelSigmaScale = 2.0, DepthSigmaFloor = 1e-5, WeightFloor = 1e-7;
const int FilterRadius = 2;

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
#include "SceneRayQuery.glsl"
#include "MaterialTangent.glsl"

#define EVANS_SHEEN_ATLAS ColorAtlas
#include "LayeredMaterial.glsl"
#undef EVANS_SHEEN_ATLAS

#include "MaterialSampling.glsl"

struct ShadedPoint
{
    vec3 Position, Normal, Geometric, Diffuse, Specular, Ambient, Emission;
    float Shininess;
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
        (Control.w & FlatFlag) != 0u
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
            if (float(Control.z) == ToonShadingModel)
            {
                mapped = mix(vec3(0.0, 0.0, 1.0), mapped, ToonNormalStrength);
            }
            point.Normal =
                UnitVector(tangent * mapped.x + bitangent * mapped.y + point.Normal * mapped.z, point.Normal);
        }
    }
    point.Diffuse =
        ToonAlbedo(max((surface.CA.rgb * weights.x + surface.CB.rgb * weights.y + surface.CC.rgb * weights.z) *
                           material.Base.rgb * SampleColor(material.Diffuse, uv),
                       vec3(0)),
                   float(Control.z));
    point.Specular = material.Specular.rgb;
    point.Shininess = material.Specular.w;
    point.Ambient = material.Ambient.rgb;
    point.Emission = material.Emission.rgb;
    point.CoatSheen = material.CoatSheen;
    point.Anisotropy = PackSurfaceAnisotropy(point.Normal, edgeB, edgeC, triangle.UVAB.zw - triangle.UVAB.xy,
                                             triangle.UVC.xy - triangle.UVAB.xy, material.Anisotropy);
    return point;
}
vec3 Schlick(vec3 f0, float cosine)
{
    return f0 + (1.0 - f0) * pow(1.0 - clamp(cosine, 0.0, 1.0), FresnelPower);
}
float SmithG1(float cosine, float alpha)
{
    return 2.0 * cosine / max(cosine + sqrt(alpha * alpha + (1.0 - alpha * alpha) * cosine * cosine), CosineFloor);
}
vec3 Response(ShadedPoint point, vec3 view, vec3 incoming)
{
    float nl = dot(point.Normal, incoming), nv = dot(point.Normal, view);
    if (nl <= 0.0 || nv <= 0.0)
    {
        return vec3(0);
    }
    vec3 halfVector = UnitVector(view + incoming, point.Normal);
    float nh = clamp(dot(point.Normal, halfVector), 0.0, 1.0);
    if (Control.z != PBR)
    {
        float highlight = pow(nh, point.Shininess);
        if (Control.z == Toon)
        {
            return point.Diffuse * ToonResponse(max(nl, 0.0), MaterialParameters.z) +
                   point.Specular * ToonHighlight(highlight);
        }
        return point.Diffuse * nl + point.Specular * highlight;
    }
    vec3 albedo = clamp(point.Diffuse, 0.0, 1.0), f0 = mix(vec3(0.04, 0.04, 0.04), albedo, MaterialParameters.y);
    LobeResponse lobes = EvaluateSurfaceLobes(point.Normal, view, incoming, albedo, f0, MaterialParameters.x,
                                              MaterialParameters.y, point.CoatSheen, point.Anisotropy);
    return (lobes.Diffuse * albedo + lobes.Specular) * nl;
}
vec3 LightSample(ShadedPoint point, vec3 view, vec3 emitter, vec3 emission, vec3 emitterNormal, float measure,
                 bool distant, bool rectangle, bool shadows, float range)
{
    vec3 offset = distant ? emitter * EyeForward.w : emitter - point.Position;
    float squared = dot(offset, offset);
    if (!(squared > VectorEpsilon))
    {
        return vec3(0);
    }
    float distance = sqrt(squared);
    vec3 incoming = offset / distance;
    float falloff = 1.0;
    if (!distant)
    {
        float window = 1.0;
        if (range > 0.0)
        {
            float relative = distance / range;
            window = clamp(1.0 - relative * relative * relative * relative, 0.0, 1.0);
            window *= window;
        }
        falloff = measure * window * (rectangle ? max(dot(emitterNormal, -incoming), 0.0) : 1.0) /
                  max(squared, DistanceSquaredFloor);
    }
    vec3 result = Response(point, view, incoming) * emission * falloff;
    if (!any(greaterThan(result, vec3(0))))
    {
        return vec3(0);
    }
    if (LightControl.x != 0u && shadows)
    {
        vec3 start = point.Position +
                     point.Geometric * (dot(point.Geometric, incoming) >= 0.0 ? RayParameters.y : -RayParameters.y);
        vec3 segment = point.Position + offset - start;
        float extent = length(segment);
        RayHit blocker;
        if (extent > RayParameters.y && TraceGeometry(start, segment / extent, extent - RayParameters.y, true, blocker))
        {
            return vec3(0);
        }
    }
    return result;
}
vec3 Shade(ShadedPoint point, vec3 view)
{
    vec3 result = point.Emission;
    for (uint index = 0u; index < SurfaceCounts.w; ++index)
    {
        LightData light = ReadLight(index);
        uint type = uint(light.PositionType.w);
        bool shadows = light.ColorShadow.w > 0.0;
        vec3 emission = max(light.ColorShadow.rgb, vec3(0)) * max(light.DirectionIntensity.w, 0.0);
        emission *= SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                   light.PositionType.xyz - point.Position, light.Area.xy);
        if (!any(greaterThan(emission, vec3(0))))
        {
            continue;
        }
        if (type == Directional)
        {
            result += LightSample(point, view, UnitVector(light.DirectionIntensity.xyz, vec3(0, 1, 0)), emission,
                                  vec3(0), 1.0, true, false, shadows, 0.0);
        }
        else if ((type == Point || int(type) == 3))
        {
            result += LightSample(point, view, light.PositionType.xyz, emission, vec3(0), 1.0, false, false, shadows,
                                  light.Area.z);
        }
        else
        {
            vec3 normal = UnitVector(light.DirectionIntensity.xyz, vec3(0, -1, 0));
            vec3 helper = abs(normal.y) < ParallelAxis ? vec3(0, 1, 0) : vec3(1, 0, 0);
            vec3 tangent = UnitVector(cross(helper, normal), vec3(1, 0, 0)), bitangent = cross(normal, tangent);
            uint grid = light.Area.w > 0.0 ? uint(light.Area.w) : LegacyGrid;
            float area = light.Area.w > 0.0 ? abs(light.Area.x * light.Area.y) : 1.0;
            for (uint y = 0u; y < grid; ++y)
            {
                for (uint x = 0u; x < grid; ++x)
                {
                    vec2 uv = (vec2(x, y) + PixelCenter) / float(grid) - PixelCenter;
                    vec3 emitter =
                        light.PositionType.xyz + tangent * (uv.x * light.Area.x) + bitangent * (uv.y * light.Area.y);
                    result += LightSample(point, view, emitter, emission, normal, area / float(grid * grid), false,
                                          true, shadows, light.Area.z);
                }
            }
        }
    }
    return clamp(result, 0.0, RadianceMaximum - RadianceSpacing);
}
bool Unproject(vec2 uv, float depth, out vec3 point)
{
    point = vec3(0);
    vec4 homogeneous = WorldFromClip * vec4(uv * 2.0 - 1.0, depth, 1.0);
    if (!(abs(homogeneous.w) > ProjectionEpsilon))
    {
        return false;
    }
    point = homogeneous.xyz / homogeneous.w;
    return !any(isnan(point)) && !any(isinf(point));
}
bool Receiver(ivec2 pixel, out vec3 point, out vec3 normal, out float roughness)
{
    point = normal = vec3(0);
    vec4 n = texelFetch(NormalImage, pixel, 0);
    roughness = n.w;
    float squared = dot(n.xyz, n.xyz), depth = texelFetch(DepthImage, pixel, 0).r;
    if (!(depth < BackgroundDepth && roughness >= 0.0 && squared > VectorEpsilon) || isnan(squared) || isinf(squared))
    {
        return false;
    }
    normal = n.xyz * inversesqrt(squared);
    return Unproject((vec2(pixel) + PixelCenter) * FrameSize.zw, depth, point);
}
vec2 PathSample(ivec2 pixel, uint path, uint bounce)
{
    // Geometry stays bottom-left; only the sequence uses canonical top-left.
    vec2 canonical = vec2(float(pixel.x), FrameSize.y - 1.0 - float(pixel.y));
    float phase = fract(dot(canonical + PixelCenter, vec2(sqrt(2.0), sqrt(3.0))));
    return fract(float(LightControl.z) * vec2(0.754877666, 0.569840291) +
                 vec2((float(path) + PixelCenter) / float(Control.y), phase + SequenceStep * float(path)) +
                 float(bounce) * vec2(sqrt(5.0), sqrt(7.0)));
}
vec3 HemisphereRay(vec3 normal, vec2 xi)
{
    vec3 helper = abs(normal.x) < abs(normal.y) ? vec3(1, 0, 0) : vec3(0, 1, 0);
    vec3 tangent = UnitVector(cross(helper, normal), vec3(1, 0, 0)), bitangent = cross(normal, tangent);
    float radial = sqrt(xi.x), angle = 2.0 * Pi * xi.y;
    return UnitVector(tangent * (radial * cos(angle)) + bitangent * (radial * sin(angle)) + normal * sqrt(1.0 - xi.x),
                      normal);
}
vec3 DiffuseWeight(vec3 color, float metallic)
{
    vec3 result = clamp(color, 0.0, 1.0);
    if (Control.z == PBR)
    {
        result *= (1.0 - clamp(metallic, 0.0, 1.0)) * (1.0 - Dielectric);
    }
    return result;
}
vec3 ReceiverDiffuse(ivec2 pixel)
{
    return DiffuseWeight(texelFetch(DiffuseImage, pixel, 0).rgb, texelFetch(AmbientImage, pixel, 0).w);
}
vec3 Estimate(ivec2 pixel, vec3 point, vec3 normal)
{
    vec4 receiverCoat = texelFetch(CoatSheenImage, pixel, 0),
         receiverAnisotropy = texelFetch(AnisotropyImage, pixel, 0);
    float receiverRoughness = texelFetch(NormalImage, pixel, 0).a;
    bool layeredReceiver = Control.z == PBR;
    vec3 receiverAlbedo = clamp(texelFetch(DiffuseImage, pixel, 0).rgb, 0.0, 1.0), receiverView = normal, lobeNear,
         lobeInterior;
    float receiverMetal = clamp(texelFetch(AmbientImage, pixel, 0).a, 0.0, 1.0);
    vec2 lobeUV = (vec2(pixel) + 0.5) * FrameSize.zw;
    if (Unproject(lobeUV, 0.0, lobeNear) && Unproject(lobeUV, 0.5, lobeInterior))
    {
        receiverView = LobeUnit(lobeNear - lobeInterior, normal);
    }
    vec3 receiver = ReceiverDiffuse(pixel), result = vec3(0);
    if (!any(greaterThan(receiver, vec3(0))))
    {
        return result;
    }
    for (uint path = 0u; path < Control.y; ++path)
    {
        vec3 weight = receiver, origin = point + normal * RayParameters.y;
        vec3 ray = HemisphereRay(normal, PathSample(pixel, path, 0u));
        if (layeredReceiver)
        {
            vec3 f0 = mix(vec3(0.04, 0.04, 0.04), receiverAlbedo, receiverMetal);
            LobeResponse lobes = EvaluateSurfaceLobes(normal, receiverView, ray, receiverAlbedo, f0, receiverRoughness,
                                                      receiverMetal, receiverCoat, receiverAnisotropy);
            weight = lobes.Diffuse * receiverAlbedo * 3.141592653589793;
        }
        for (uint bounce = 0u; bounce < LightControl.y; ++bounce)
        {
            RayHit hit;
            if (!TraceGeometry(origin, ray, RayParameters.x, false, hit))
            {
                break;
            }
            ShadedPoint surface = HitPoint(hit, origin, ray);
            result += weight * min(Shade(surface, -ray), vec3(RadianceMaximum - RadianceSpacing));
            if (bounce + 1u == LightControl.y)
            {
                break;
            }
            vec3 nextDirection = HemisphereRay(surface.Normal, PathSample(pixel, path, bounce + 1u));
            vec3 bounceWeight = DiffuseWeight(surface.Diffuse, MaterialParameters.y);
            if (layeredReceiver)
            {
                vec3 albedo = clamp(surface.Diffuse, 0.0, 1.0),
                     f0 = mix(vec3(0.04, 0.04, 0.04), albedo, MaterialParameters.y);
                LobeResponse lobes =
                    EvaluateSurfaceLobes(surface.Normal, -ray, nextDirection, albedo, f0, MaterialParameters.x,
                                         MaterialParameters.y, surface.CoatSheen, surface.Anisotropy);
                bounceWeight = lobes.Diffuse * albedo * 3.141592653589793;
            }
            weight *= bounceWeight;
            if (!any(greaterThan(weight, vec3(0))))
            {
                break;
            }
            ray = nextDirection;
            if (dot(surface.Geometric, ray) * dot(surface.Geometric, surface.Normal) <= 0.0)
            {
                break;
            }
            origin = surface.Position +
                     surface.Geometric * (dot(surface.Geometric, ray) >= 0.0 ? RayParameters.y : -RayParameters.y);
        }
    }
    return min(result * (RayParameters.z / float(Control.y)), vec3(RadianceMaximum - RadianceSpacing));
}
vec3 Filter(ivec2 pixel, vec3 point, vec3 normal)
{
    ivec2 axis = Control.x == HorizontalStage ? ivec2(1, 0) : ivec2(0, 1);
    vec3 neighbor;
    if (!Unproject((vec2(pixel + axis) + PixelCenter) * FrameSize.zw, texelFetch(DepthImage, pixel, 0).r, neighbor))
    {
        neighbor = point;
    }
    float sigma =
        max(max(RayParameters.y * BiasSigmaScale, length(neighbor - point) * PixelSigmaScale), DepthSigmaFloor);
    vec3 result = vec3(0), centerDiffuse = ReceiverDiffuse(pixel);
    float total = 0.0;
    for (int offset = -FilterRadius; offset <= FilterRadius; ++offset)
    {
        ivec2 q = pixel + axis * offset;
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, ivec2(FrameSize.xy))))
        {
            continue;
        }
        vec3 position, n;
        float r;
        if (!Receiver(q, position, n, r))
        {
            continue;
        }
        float dz = dot(position - point, EyeForward.xyz) / sigma;
        vec3 df = (ReceiverDiffuse(q) - centerDiffuse) / ReflectanceSigma;
        float weight =
            exp(-float(offset * offset) / (2.0 * SpatialSigma * SpatialSigma) - (dz * dz + dot(df, df)) / 2.0) *
            pow(clamp(dot(normal, n), 0.0, 1.0), NormalPower);
        result += texelFetch(PreviousRadiance, q, 0).rgb * weight;
        total += weight;
    }
    return result / max(total, WeightFloor);
}

// Dynamic irradiance fields with directional distance moments (Majercik et al., JCGT 2019).
// Eight interior octahedral texels, a reflected border, and one metadata texel per probe.
ivec2 DDGIMetadata(uint probe)
{
    return ivec2(probe % DDGIAtlas.x, DDGIAtlas.y * 2u + probe / DDGIAtlas.x);
}
vec4 DDGILoad(ivec2 pixel)
{
    return texelFetch(PreviousRadiance, pixel, 0);
}
vec4 DDGIOld(ivec2 pixel)
{
    return DDGIRelocation.w > 0.5 ? DDGILoad(pixel) : vec4(0, 0, 0, 0);
}
vec4 DDGIMeta(uint probe)
{
    return (DDGIRelocation.w > 0.5 || Control.x == 6u) ? DDGILoad(DDGIMetadata(probe)) : vec4(0, 0, 0, 0);
}
vec3 DDGIPosition(uint probe)
{
    uvec3 cell = uvec3(probe % DDGIGrid.x, (probe / DDGIGrid.x) % DDGIGrid.y, probe / (DDGIGrid.x * DDGIGrid.y));
    return DDGIOrigin.xyz + (vec3(cell) + DDGIMeta(probe).xyz) * DDGISpacing.xyz;
}
vec3 DDGIRay(uint probe, uint ray)
{
    bool fixedRay = ray < 32u;
    uint sampleIndex = fixedRay ? ray : ray - 32u;
    uint count = fixedRay ? 32u : DDGIUpdate.z - 32u;
    float z = 1.0 - 2.0 * (float(sampleIndex) + 0.5) / float(count);
    float phi = float(sampleIndex) * 2.399963229728653;
    float radius = sqrt(max(1.0 - z * z, 0.0));
    vec3 direction = vec3(radius * cos(phi), radius * sin(phi), z);
    if (!fixedRay)
    {
        float a = 6.28318530718 * fract(float(DDGIUpdate.w % 4096u) * 0.618033989 + float(probe) * 0.414213562);
        float b = 6.28318530718 * fract(float(DDGIUpdate.w % 4096u) * 0.754877666 + float(probe) * 0.569840291);
        direction =
            vec3(direction.x * cos(a) - direction.z * sin(a), direction.y, direction.x * sin(a) + direction.z * cos(a));
        direction =
            vec3(direction.x, direction.y * cos(b) - direction.z * sin(b), direction.y * sin(b) + direction.z * cos(b));
    }
    return direction;
}
vec2 DDGIOct(vec3 n)
{
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0)
    {
        n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return n.xy * 0.5 + 0.5;
}
vec3 DDGIDecode(ivec2 texel)
{
    if (texel.x == 0 || texel.x == 9)
    {
        texel = ivec2(texel.x == 0 ? 1 : 8, 9 - texel.y);
    }
    if (texel.y == 0 || texel.y == 9)
    {
        texel = ivec2(9 - texel.x, texel.y == 0 ? 1 : 8);
    }
    vec2 oct = (vec2(texel) - 0.5) / 8.0 * 2.0 - 1.0;
    vec3 n = vec3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    if (n.z < 0.0)
    {
        n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return normalize(n);
}
vec4 DDGISample(uint probe, vec3 direction, bool moments)
{
    uint columns = DDGIAtlas.x / 10u;
    ivec2 tile = ivec2(probe % columns, probe / columns) * 10;
    if (moments)
    {
        tile.y += int(DDGIAtlas.y);
    }
    vec2 p = DDGIOct(direction) * 8.0 + 0.5, blend = fract(p);
    ivec2 q = ivec2(floor(p)) + tile;
    return mix(mix(DDGILoad(q), DDGILoad(q + ivec2(1, 0)), blend.x),
               mix(DDGILoad(q + ivec2(0, 1)), DDGILoad(q + ivec2(1, 1)), blend.x), blend.y);
}
vec3 DDGIIrradiance(vec3 point, vec3 normal, vec3 view)
{
    if (DDGIRelocation.w < 0.5 && Control.x != 6u)
    {
        return vec3(0, 0, 0);
    }
    vec3 grid = (point - DDGIOrigin.xyz) / DDGISpacing.xyz;
    vec3 upper = vec3(DDGIGrid.xyz) - 1.0;
    vec3 outside = max(max(-grid, grid - upper), vec3(0, 0, 0));
    float fade = clamp(1.0 - max(outside.x, max(outside.y, outside.z)), 0.0, 1.0);
    if (fade <= 0.0)
    {
        return vec3(0, 0, 0);
    }
    ivec3 base = ivec3(clamp(floor(grid), vec3(0, 0, 0), upper - 1.0));
    vec3 blend = clamp(grid - vec3(base), 0.0, 1.0);
    vec3 biased = point + normal * RayParameters.y + view * DDGIEnvironment.w;
    vec3 sum = vec3(0, 0, 0);
    float total = 0.0;
    for (uint i = 0u; i < 8u; ++i)
    {
        uvec3 corner = uvec3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        uvec3 cell = uvec3(base) + corner;
        uint probe = cell.x + DDGIGrid.x * (cell.y + DDGIGrid.y * cell.z);
        if (DDGIMeta(probe).w < 0.5)
        {
            continue;
        }
        vec3 position = DDGIPosition(probe), offset = biased - position;
        float distance = length(offset);
        vec3 direction = offset / max(distance, 1e-7);
        vec2 moments = DDGISample(probe, direction, true).xy;
        float normalizedDistance = distance / max(RayParameters.x, 1e-5),
              delta = max(normalizedDistance - moments.x, 0.0);
        float variance = max(moments.y - moments.x * moments.x, 1e-6);
        float visibility = variance / (variance + delta * delta);
        visibility = delta > 0.0 ? visibility * visibility * visibility : 1.0;
        float wrap = clamp((dot(normal, -direction) + 1.0) * 0.5, 0.0, 1.0);
        float weight = (wrap * wrap + 0.05) * visibility;
        if (weight < 0.2)
        {
            weight *= weight * weight / 0.04;
        }
        vec3 trilinear = mix(1.0 - blend, blend, vec3(corner));
        weight *= trilinear.x * trilinear.y * trilinear.z;
        sum += max(DDGISample(probe, normal, false).rgb, vec3(0, 0, 0)) * weight;
        total += weight;
    }
    return sum / max(total, 1e-8) * fade;
}
vec3 DDGIDiffuse(vec3 albedo, float metal, float roughness, vec3 normal, vec3 view, vec4 coat, vec4 aniso)
{
    if (Control.z != 3u)
    {
        return max(albedo, vec3(0, 0, 0));
    }
    albedo = clamp(albedo, 0.0, 1.0);
    vec3 tangent = normalize(cross(abs(normal.z) < 0.99 ? vec3(0, 0, 1) : vec3(0, 1, 0), normal));
    vec3 bitangent = cross(normal, tangent), sum = vec3(0, 0, 0);
    for (uint i = 0u; i < 8u; ++i)
    {
        float radius = sqrt((float(i) + 0.5) / 8.0), phi = float(i) * 2.39996323;
        vec3 direction =
            tangent * (radius * cos(phi)) + bitangent * (radius * sin(phi)) + normal * sqrt(1.0 - radius * radius);
        LobeResponse response = EvaluateSurfaceLobes(
            normal, view, direction, albedo, mix(vec3(0.04, 0.04, 0.04), albedo, metal), roughness, metal, coat, aniso);
        sum += response.Diffuse * albedo * (3.14159265359 / 8.0);
    }
    return sum;
}
vec4 DDGITrace(ivec2 pixel)
{
    uint probe = (DDGIUpdate.x + uint(pixel.y)) % DDGIGrid.w;
    vec3 origin = DDGIPosition(probe), direction = DDGIRay(probe, uint(pixel.x));
    RayHit hit;
    if (!TraceGeometry(origin, direction, RayParameters.x, false, hit))
    {
        return vec4(DDGIEnvironment.rgb, 1.0);
    }
    ShadedPoint surface = HitPoint(hit, origin, direction);
    float distance = max(hit.Distance / max(RayParameters.x, 1e-5), 1e-5);
    if (dot(surface.Geometric, direction) > 0.0)
    {
        return vec4(0, 0, 0, -distance);
    }
    if (pixel.x < 32)
    {
        return vec4(0, 0, 0, distance);
    }
    vec3 direct = Shade(surface, -direction);
    vec3 indirect = DDGIIrradiance(surface.Position, surface.Normal, -direction);
    vec3 reflectance = DDGIDiffuse(surface.Diffuse, MaterialParameters.y, MaterialParameters.x, surface.Normal,
                                   -direction, surface.CoatSheen, surface.Anisotropy);
    return vec4(min(max(direct + indirect * reflectance / 3.14159265359, vec3(0, 0, 0)), vec3(65000, 65000, 65000)),
                distance);
}
vec4 DDGIRayData(uint ray, uint row)
{
    return texelFetch(OpaqueColor, ivec2(ray, row), 0);
}
vec4 DDGIIntegrate(ivec2 pixel)
{
    bool metadata = pixel.y >= int(DDGIAtlas.y * 2u);
    bool moments = !metadata && pixel.y >= int(DDGIAtlas.y);
    uint columns = DDGIAtlas.x / 10u;
    ivec2 tilePixel = ivec2(pixel.x, pixel.y % int(DDGIAtlas.y));
    uint probe = metadata ? uint(pixel.x) + (uint(pixel.y) - DDGIAtlas.y * 2u) * DDGIAtlas.x
                          : uint(tilePixel.x / 10) + uint(tilePixel.y / 10) * columns;
    if (probe >= DDGIGrid.w)
    {
        return vec4(0, 0, 0, 0);
    }
    uint row = (probe + DDGIGrid.w - DDGIUpdate.x) % DDGIGrid.w;
    vec4 old = DDGIOld(pixel);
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
        vec3 offset = old.xyz, move = vec3(0, 0, 0);
        if (DDGIRelocation.z > 0.5)
        {
            if (inside && backDistance < 1.0)
            {
                move = DDGIRay(probe, nearestBack) * (backDistance * RayParameters.x + DDGIRelocation.x * 0.5);
            }
            else if (frontDistance * RayParameters.x < DDGIRelocation.x)
            {
                move = -DDGIRay(probe, nearestFront) * (DDGIRelocation.x - frontDistance * RayParameters.x);
            }
            vec3 candidate = offset + move / DDGISpacing.xyz;
            if (dot(candidate, candidate) < 0.2025)
            {
                offset = candidate;
            }
        }
        bool moved = length((offset - old.xyz) * DDGISpacing.xyz) > max(RayParameters.y, 1e-4);
        return vec4(offset, inside || moved ? 0.0 : 1.0);
    }
    vec3 direction = DDGIDecode(tilePixel % 10);
    vec3 radiance = vec3(0, 0, 0);
    vec2 distances = vec2(0, 0);
    float total = 0.0;
    for (uint ray = 32u; ray < DDGIUpdate.z; ++ray)
    {
        vec4 data = DDGIRayData(ray, row);
        float cosine = max(dot(direction, DDGIRay(probe, ray)), 0.0);
        float weight = moments ? pow(cosine, DDGISpacing.w) : cosine;
        float distance = abs(data.w);
        radiance += max(data.rgb, vec3(0, 0, 0)) * weight;
        distances += vec2(distance, distance * distance) * weight;
        total += weight;
    }
    vec4 value =
        moments ? vec4(distances / max(total, 1e-8), 0, 1) : vec4(radiance * (3.14159265359 / max(total, 1e-8)), 1);
    value.rgb = min(value.rgb, vec3(65000));
    float hysteresis = DDGIOld(DDGIMetadata(probe)).w > 0.5 ? DDGIOrigin.w : 0.0;
    // A rotating finite ray set can produce large innovations in a static scene.
    // Scene revision changes already lower DDGIOrigin.w; sampling noise must not
    // bypass the configured hysteresis and turn into visible irradiance flashes.
    return mix(value, old, hysteresis);
}

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    if (Control.x == 4u)
    {
        OutColor = DDGITrace(pixel);
        return;
    }
    if (Control.x == 5u)
    {
        OutColor = DDGIIntegrate(pixel);
        return;
    }
    if (Control.x == CompositeStage)
    {
        OutColor = vec4(texelFetch(PreviousRadiance, pixel, 0).rgb, 0);
        return;
    }
    vec3 point, normal;
    float roughness;
    if (!Receiver(pixel, point, normal, roughness))
    {
        OutColor = vec4(0);
        return;
    }
    if (RayParameters.z <= 0.0)
    {
        OutColor = vec4(0);
        return;
    }
    if (Control.x == 6u)
    {
        vec3 nearPoint, interior, view = normal;
        if (Unproject((vec2(pixel) + 0.5) * FrameSize.zw, 0.0, nearPoint) &&
            Unproject((vec2(pixel) + 0.5) * FrameSize.zw, 0.5, interior))
        {
            view = normalize(nearPoint - interior);
        }
        vec3 reflectance =
            DDGIDiffuse(texelFetch(DiffuseImage, pixel, 0).rgb, texelFetch(AmbientImage, pixel, 0).w, roughness, normal,
                        view, texelFetch(CoatSheenImage, pixel, 0), texelFetch(AnisotropyImage, pixel, 0));
        vec3 value = DDGIIrradiance(point, normal, view) * reflectance * (RayParameters.z / 3.14159265359);
        OutColor = vec4(min(value, max(vec3(65000) - texelFetch(OpaqueColor, pixel, 0).rgb, vec3(0))), 0);
        return;
    }
    vec3 result;
    if (Control.x == RayStage)
    {
        result = Estimate(pixel, point, normal);
    }
    else
    {
        result = Filter(pixel, point, normal);
    }
    if (Control.x == VerticalStage)
    {
        result =
            min(result, max(vec3(RadianceMaximum - RadianceSpacing) - texelFetch(OpaqueColor, pixel, 0).rgb, vec3(0)));
    }
    OutColor = vec4(result, 0);
}
#endif
