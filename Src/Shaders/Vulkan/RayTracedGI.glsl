#version 450
// Runtime-compiled Vulkan diffuse GI. Bounded cosine-sampled paths evaluate
// geometric hits and direct-light visibility; ambient and screen color do not
// supply secondary radiance. Separate spatial passes filter depth/normal/albedo.
// PBRT 4e: https://pbr-book.org/4ed/Reflection_Models/Diffuse_Reflection
// https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Simple_Path_Tracer
// Conservative triangle edges: https://jcgt.org/published/0002/01/05/ .
#ifdef EVANS_VERTEX_STAGE
void main()
{
    vec2 corner = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
#else
layout(set = 0, binding = 0, std140, row_major) uniform DiffuseGIParameters
{
    mat4 InverseViewProjection;
    vec4 Viewport, Trace, CameraForward, Reserved, Material;
    uvec4 SceneCounts, ShadingCounts, Options, Lighting;
    vec4 DDGIOrigin, DDGISpacing, DDGIEnvironment, DDGIRelocation;
    uvec4 DDGIGrid, DDGIUpdate, DDGIAtlas;
}
Frame;
layout(set = 0, binding = 1) uniform texture2D SceneDepth;
layout(set = 0, binding = 2) uniform texture2D NormalRoughness;
layout(set = 0, binding = 3) uniform texture2D DiffuseOpacity;
layout(set = 0, binding = 4) uniform texture2D AmbientMetallic;
layout(set = 0, binding = 5) uniform texture2D PreviousRadiance;
layout(set = 0, binding = 6) uniform texture2D SceneColor;
layout(set = 0, binding = 9) uniform sampler PointSampler;
layout(set = 0, binding = 7) uniform texture2D CoatSheenImage;
layout(set = 0, binding = 8) uniform texture2D AnisotropyImage;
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
layout(set = 0, binding = 10, std430) readonly buffer NodeStorage
{
    BvhNode Nodes[];
};
layout(set = 0, binding = 11, std430) readonly buffer TriangleStorage
{
    Triangle Triangles[];
};
layout(set = 0, binding = 12, std430) readonly buffer CutoutStorage
{
    CutoutMaterial Cutouts[];
};
layout(set = 0, binding = 13, std430) readonly buffer AlphaStorage
{
    float AlphaTexels[];
};
layout(set = 0, binding = 14, std430) readonly buffer SurfaceStorage
{
    Surface Surfaces[];
};
layout(set = 0, binding = 15, std430) readonly buffer MaterialStorage
{
    MaterialRecord Materials[];
};
// Preserve the Float4 atlas exactly without depending on maxStorageBufferRange.
layout(set = 0, binding = 16) uniform texture2D ColorAtlas;
layout(set = 0, binding = 17, std430) readonly buffer LightStorage
{
    LightRecord Lights[];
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

const uint TracePass = 0u, HorizontalPass = 1u, VerticalPass = 2u, CompositePass = 3u, PBRModel = 3u, ToonModel = 4u;
const uint FlatNormals = 1u, ShadowCaster = 1u, DirectionalLight = 0u, PointLight = 1u, LegacyAreaGrid = 2u;
const float Pi = 3.141592653589793, GoldenFraction = (3.0 - sqrt(5.0)) / 2.0;
const float PixelCenter = 0.5, ClearDepth = 1.0, MinimumW = 1e-7, MinimumSquared = 1e-16;
const float FloatEpsilon = 1.1920928955078125e-7, EdgeUncertainty = 3.0 * FloatEpsilon / (1.0 - 3.0 * FloatEpsilon);
const float TangentEpsilon = 1e-8, ParallelAxis = 0.999, MinimumAlpha = 0.0025, MinimumCosine = 1e-6;
const float DielectricF0 = 0.04, SchlickExponent = 5.0, LightDistanceFloor = 0.01;
const float ReflectanceSigma = 0.05;
const float HalfMaximum = 65504.0, HalfSpacing = 32.0, SpatialSigma = 1.5, NormalExponent = 32.0;
const float DepthBiasScale = 4.0, DepthFootprintScale = 2.0, MinimumDepthSigma = 1e-5, MinimumWeight = 1e-7;
const int FilterRadius = 2;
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
#include "SceneRayQuery.glsl"
#include "MaterialTangent.glsl"

#define EVANS_SHEEN_ATLAS ColorAtlas
#include "LayeredMaterial.glsl"
#undef EVANS_SHEEN_ATLAS

#include "MaterialSampling.glsl"

struct HitSurface
{
    vec3 Position, Normal, Geometric, Diffuse, Specular, AmbientColor, Emission;
    float Shininess;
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
        (Frame.Options.w & FlatNormals) != 0u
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
            if (float(Frame.Options.z) == ToonShadingModel)
            {
                mapped = mix(vec3(0.0, 0.0, 1.0), mapped, ToonNormalStrength);
            }
            normal = Unit(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
        }
    }
    result.Normal = normal;
    result.Diffuse = ToonAlbedo(max((surface.ColorA.rgb * w.x + surface.ColorB.rgb * w.y + surface.ColorC.rgb * w.z) *
                                        material.Base.rgb * Color(material.Diffuse, uv),
                                    vec3(0.0)),
                                float(Frame.Options.z));
    result.Specular = material.Specular.rgb;
    result.Shininess = material.Specular.w;
    result.AmbientColor = material.AmbientColor.rgb;
    result.Emission = material.Emission.rgb;
    result.CoatSheen = material.CoatSheen;
    result.Anisotropy = PackSurfaceAnisotropy(result.Normal, ab, ac, triangle.UVAB.zw - triangle.UVAB.xy,
                                              triangle.UVC.xy - triangle.UVAB.xy, material.Anisotropy);
    return result;
}
vec3 Fresnel(vec3 base, float cosine)
{
    return base + (1.0 - base) * pow(1.0 - clamp(cosine, 0.0, 1.0), SchlickExponent);
}
float Smith(float cosine, float alpha)
{
    return 2.0 * cosine / max(cosine + sqrt(alpha * alpha + (1.0 - alpha * alpha) * cosine * cosine), MinimumCosine);
}
vec3 BrdfCosine(HitSurface surface, vec3 view, vec3 direction)
{
    float nl = dot(surface.Normal, direction), nv = dot(surface.Normal, view);
    if (nl <= 0.0 || nv <= 0.0)
    {
        return vec3(0.0);
    }
    vec3 halfVector = Unit(view + direction, surface.Normal);
    float nh = clamp(dot(surface.Normal, halfVector), 0.0, 1.0);
    if (Frame.Options.z != PBRModel)
    {
        float highlight = pow(nh, surface.Shininess);
        if (Frame.Options.z == ToonModel)
        {
            return surface.Diffuse * ToonResponse(max(nl, 0.0), Frame.Material.z) +
                   surface.Specular * ToonHighlight(highlight);
        }
        return surface.Diffuse * nl + surface.Specular * highlight;
    }
    vec3 albedo = clamp(surface.Diffuse, 0.0, 1.0), f0 = mix(vec3(0.04, 0.04, 0.04), albedo, Frame.Material.y);
    LobeResponse lobes = EvaluateSurfaceLobes(surface.Normal, view, direction, albedo, f0, Frame.Material.x,
                                              Frame.Material.y, surface.CoatSheen, surface.Anisotropy);
    return (lobes.Diffuse * albedo + lobes.Specular) * nl;
}
vec3 Illuminate(HitSurface surface, vec3 view, vec3 emitter, vec3 energy, vec3 emitterNormal, float weight,
                bool distant, bool area, bool shadow, float range)
{
    vec3 delta = distant ? emitter * Frame.CameraForward.w : emitter - surface.Position;
    float squared = dot(delta, delta);
    if (!(squared > MinimumSquared))
    {
        return vec3(0.0);
    }
    float distance = sqrt(squared);
    vec3 direction = delta / distance;
    float attenuation = 1.0;
    if (!distant)
    {
        float window = 1.0;
        if (range > 0.0)
        {
            float relative = distance / range;
            window = clamp(1.0 - relative * relative * relative * relative, 0.0, 1.0);
            window *= window;
        }
        attenuation = weight * window * (area ? max(dot(emitterNormal, -direction), 0.0) : 1.0) /
                      max(squared, LightDistanceFloor);
    }
    vec3 radiance = BrdfCosine(surface, view, direction) * energy * attenuation;
    if (!any(greaterThan(radiance, vec3(0.0))))
    {
        return vec3(0.0);
    }
    if (Frame.Lighting.x != 0u && shadow)
    {
        vec3 origin = surface.Position +
                      surface.Geometric * (dot(surface.Geometric, direction) >= 0.0 ? Frame.Trace.y : -Frame.Trace.y);
        vec3 segment = surface.Position + delta - origin;
        float extent = length(segment);
        Hit blocker;
        if (extent > Frame.Trace.y && TraceScene(origin, segment / extent, extent - Frame.Trace.y, true, blocker))
        {
            return vec3(0.0);
        }
    }
    return radiance;
}
vec3 Shade(HitSurface surface, vec3 view)
{
    vec3 result = surface.Emission;
    for (uint index = 0u; index < Frame.ShadingCounts.w; ++index)
    {
        LightRecord light = Lights[index];
        uint type = uint(light.PositionType.w);
        bool shadows = light.ColorShadow.w > 0.0;
        vec3 energy = max(light.ColorShadow.rgb, vec3(0.0)) * max(light.DirectionIntensity.w, 0.0);
        energy *= SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                 light.PositionType.xyz - surface.Position, light.Area.xy);
        if (!any(greaterThan(energy, vec3(0.0))))
        {
            continue;
        }
        if (type == DirectionalLight)
        {
            result += Illuminate(surface, view, Unit(light.DirectionIntensity.xyz, vec3(0, 1, 0)), energy, vec3(0), 1.0,
                                 true, false, shadows, 0.0);
        }
        else if ((type == PointLight || int(type) == 3))
        {
            result += Illuminate(surface, view, light.PositionType.xyz, energy, vec3(0), 1.0, false, false, shadows,
                                 light.Area.z);
        }
        else
        {
            vec3 normal = Unit(light.DirectionIntensity.xyz, vec3(0, -1, 0));
            vec3 helper = abs(normal.y) < ParallelAxis ? vec3(0, 1, 0) : vec3(1, 0, 0);
            vec3 tangent = Unit(cross(helper, normal), vec3(1, 0, 0)), bitangent = cross(normal, tangent);
            uint axis = light.Area.w > 0.0 ? uint(light.Area.w) : LegacyAreaGrid;
            float area = light.Area.w > 0.0 ? abs(light.Area.x * light.Area.y) : 1.0;
            for (uint y = 0u; y < axis; ++y)
            {
                for (uint x = 0u; x < axis; ++x)
                {
                    vec2 uv = (vec2(x, y) + PixelCenter) / float(axis) - PixelCenter;
                    vec3 emitter =
                        light.PositionType.xyz + tangent * (uv.x * light.Area.x) + bitangent * (uv.y * light.Area.y);
                    result += Illuminate(surface, view, emitter, energy, normal, area / float(axis * axis), false, true,
                                         shadows, light.Area.z);
                }
            }
        }
    }
    return clamp(result, 0.0, HalfMaximum - HalfSpacing);
}
bool Unproject(vec2 uv, float depth, out vec3 position)
{
    position = vec3(0.0);
    vec4 world = Frame.InverseViewProjection * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    if (!(abs(world.w) > MinimumW))
    {
        return false;
    }
    position = world.xyz / world.w;
    return Finite(position);
}
bool Receiver(ivec2 pixel, out vec3 position, out vec3 normal, out float roughness)
{
    position = normal = vec3(0.0);
    vec4 value = texelFetch(sampler2D(NormalRoughness, PointSampler), pixel, 0);
    roughness = value.w;
    float squared = dot(value.xyz, value.xyz), depth = texelFetch(sampler2D(SceneDepth, PointSampler), pixel, 0).r;
    if (!(depth < ClearDepth && roughness >= 0.0 && squared > MinimumSquared) || isnan(squared) || isinf(squared))
    {
        return false;
    }
    normal = value.xyz * inversesqrt(squared);
    return Unproject((vec2(pixel) + PixelCenter) * Frame.Viewport.zw, depth, position);
}
vec2 DiffuseSequence(ivec2 pixel, uint path, uint bounce)
{
    float phase = fract(dot(vec2(pixel) + PixelCenter, vec2(sqrt(2.0), sqrt(3.0))));
    vec2 stratum = vec2((float(path) + PixelCenter) / float(Frame.Options.y), phase + GoldenFraction * float(path));
    return fract(float(Frame.Lighting.z) * vec2(0.754877666, 0.569840291) + stratum +
                 float(bounce) * vec2(sqrt(5.0), sqrt(7.0)));
}
vec3 CosineDirection(vec3 normal, vec2 xi)
{
    vec3 helper = abs(normal.x) < abs(normal.y) ? vec3(1, 0, 0) : vec3(0, 1, 0);
    vec3 tangent = Unit(cross(helper, normal), vec3(1, 0, 0)), bitangent = cross(normal, tangent);
    float radial = sqrt(xi.x), angle = 2.0 * Pi * xi.y;
    return Unit(tangent * (radial * cos(angle)) + bitangent * (radial * sin(angle)) + normal * sqrt(1.0 - xi.x),
                normal);
}
vec3 DiffuseWeight(vec3 color, float metallic)
{
    vec3 result = clamp(color, 0.0, 1.0);
    if (Frame.Options.z == PBRModel)
    {
        result *= (1.0 - clamp(metallic, 0.0, 1.0)) * (1.0 - DielectricF0);
    }
    return result;
}
vec3 ReceiverDiffuse(ivec2 pixel)
{
    return DiffuseWeight(texelFetch(sampler2D(DiffuseOpacity, PointSampler), pixel, 0).rgb,
                         texelFetch(sampler2D(AmbientMetallic, PointSampler), pixel, 0).w);
}
vec3 Estimate(ivec2 pixel, vec3 position, vec3 normal)
{
    vec4 receiverCoat = texelFetch(sampler2D(CoatSheenImage, PointSampler), pixel, 0),
         receiverAnisotropy = texelFetch(sampler2D(AnisotropyImage, PointSampler), pixel, 0);
    float receiverRoughness = texelFetch(sampler2D(NormalRoughness, PointSampler), pixel, 0).a;
    bool layeredReceiver = Frame.Options.z == PBRModel;
    vec3 receiverAlbedo = clamp(texelFetch(sampler2D(DiffuseOpacity, PointSampler), pixel, 0).rgb, 0.0, 1.0),
         receiverView = normal, lobeNear, lobeInterior;
    float receiverMetal = clamp(texelFetch(sampler2D(AmbientMetallic, PointSampler), pixel, 0).a, 0.0, 1.0);
    vec2 lobeUV = (vec2(pixel) + 0.5) * Frame.Viewport.zw;
    if (Unproject(lobeUV, 0.0, lobeNear) && Unproject(lobeUV, 0.5, lobeInterior))
    {
        receiverView = LobeUnit(lobeNear - lobeInterior, normal);
    }
    vec3 receiver = ReceiverDiffuse(pixel), sum = vec3(0);
    if (!any(greaterThan(receiver, vec3(0))))
    {
        return sum;
    }
    for (uint path = 0u; path < Frame.Options.y; ++path)
    {
        vec3 throughput = receiver, origin = position + normal * Frame.Trace.y;
        vec3 direction = CosineDirection(normal, DiffuseSequence(pixel, path, 0u));
        if (layeredReceiver)
        {
            vec3 f0 = mix(vec3(0.04, 0.04, 0.04), receiverAlbedo, receiverMetal);
            LobeResponse lobes =
                EvaluateSurfaceLobes(normal, receiverView, direction, receiverAlbedo, f0, receiverRoughness,
                                     receiverMetal, receiverCoat, receiverAnisotropy);
            throughput = lobes.Diffuse * receiverAlbedo * 3.141592653589793;
        }
        for (uint bounce = 0u; bounce < Frame.Lighting.y; ++bounce)
        {
            Hit hit;
            if (!TraceScene(origin, direction, Frame.Trace.x, false, hit))
            {
                break;
            }
            HitSurface surface = ReadHit(hit, origin, direction);
            sum += throughput * min(Shade(surface, -direction), vec3(HalfMaximum - HalfSpacing));
            if (bounce + 1u == Frame.Lighting.y)
            {
                break;
            }
            vec3 nextDirection = CosineDirection(surface.Normal, DiffuseSequence(pixel, path, bounce + 1u));
            vec3 bounceWeight = DiffuseWeight(surface.Diffuse, Frame.Material.y);
            if (layeredReceiver)
            {
                vec3 albedo = clamp(surface.Diffuse, 0.0, 1.0),
                     f0 = mix(vec3(0.04, 0.04, 0.04), albedo, Frame.Material.y);
                LobeResponse lobes =
                    EvaluateSurfaceLobes(surface.Normal, -direction, nextDirection, albedo, f0, Frame.Material.x,
                                         Frame.Material.y, surface.CoatSheen, surface.Anisotropy);
                bounceWeight = lobes.Diffuse * albedo * 3.141592653589793;
            }
            throughput *= bounceWeight;
            if (!any(greaterThan(throughput, vec3(0))))
            {
                break;
            }
            direction = nextDirection;
            if (dot(surface.Geometric, direction) * dot(surface.Geometric, surface.Normal) <= 0.0)
            {
                break;
            }
            origin = surface.Position +
                     surface.Geometric * (dot(surface.Geometric, direction) >= 0.0 ? Frame.Trace.y : -Frame.Trace.y);
        }
    }
    return min(sum * (Frame.Trace.z / float(Frame.Options.y)), vec3(HalfMaximum - HalfSpacing));
}
vec3 Filter(ivec2 pixel, vec3 position, vec3 normal)
{
    ivec2 axis = Frame.Options.x == HorizontalPass ? ivec2(1, 0) : ivec2(0, 1);
    vec3 adjacent;
    float depth = texelFetch(sampler2D(SceneDepth, PointSampler), pixel, 0).r;
    if (!Unproject((vec2(pixel + axis) + PixelCenter) * Frame.Viewport.zw, depth, adjacent))
    {
        adjacent = position;
    }
    float sigma =
        max(max(Frame.Trace.y * DepthBiasScale, length(adjacent - position) * DepthFootprintScale), MinimumDepthSigma);
    vec3 sum = vec3(0.0), centerDiffuse = ReceiverDiffuse(pixel);
    float total = 0.0;
    for (int offset = -FilterRadius; offset <= FilterRadius; ++offset)
    {
        ivec2 q = pixel + axis * offset;
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, ivec2(Frame.Viewport.xy))))
        {
            continue;
        }
        vec3 other, n;
        float r;
        if (!Receiver(q, other, n, r))
        {
            continue;
        }
        float dz = dot(other - position, Frame.CameraForward.xyz) / sigma;
        vec3 df = (ReceiverDiffuse(q) - centerDiffuse) / ReflectanceSigma;
        float weight =
            exp(-float(offset * offset) / (2.0 * SpatialSigma * SpatialSigma) - (dz * dz + dot(df, df)) / 2.0) *
            pow(clamp(dot(normal, n), 0.0, 1.0), NormalExponent);
        sum += texelFetch(sampler2D(PreviousRadiance, PointSampler), q, 0).rgb * weight;
        total += weight;
    }
    return sum / max(total, MinimumWeight);
}

// Dynamic irradiance fields with directional distance moments (Majercik et al., JCGT 2019).
// Eight interior octahedral texels, a reflected border, and one metadata texel per probe.
ivec2 DDGIMetadata(uint probe)
{
    return ivec2(probe % Frame.DDGIAtlas.x, Frame.DDGIAtlas.y * 2u + probe / Frame.DDGIAtlas.x);
}
vec4 DDGILoad(ivec2 pixel)
{
    return texelFetch(sampler2D(PreviousRadiance, PointSampler), pixel, 0);
}
vec4 DDGIOld(ivec2 pixel)
{
    return Frame.DDGIRelocation.w > 0.5 ? DDGILoad(pixel) : vec4(0, 0, 0, 0);
}
vec4 DDGIMeta(uint probe)
{
    return (Frame.DDGIRelocation.w > 0.5 || Frame.Options.x == 6u) ? DDGILoad(DDGIMetadata(probe)) : vec4(0, 0, 0, 0);
}
vec3 DDGIPosition(uint probe)
{
    uvec3 cell = uvec3(probe % Frame.DDGIGrid.x, (probe / Frame.DDGIGrid.x) % Frame.DDGIGrid.y,
                       probe / (Frame.DDGIGrid.x * Frame.DDGIGrid.y));
    return Frame.DDGIOrigin.xyz + (vec3(cell) + DDGIMeta(probe).xyz) * Frame.DDGISpacing.xyz;
}
vec3 DDGIRay(uint probe, uint ray)
{
    bool fixedRay = ray < 32u;
    uint sampleIndex = fixedRay ? ray : ray - 32u;
    uint count = fixedRay ? 32u : Frame.DDGIUpdate.z - 32u;
    float z = 1.0 - 2.0 * (float(sampleIndex) + 0.5) / float(count);
    float phi = float(sampleIndex) * 2.399963229728653;
    float radius = sqrt(max(1.0 - z * z, 0.0));
    vec3 direction = vec3(radius * cos(phi), radius * sin(phi), z);
    if (!fixedRay)
    {
        float a = 6.28318530718 * fract(float(Frame.DDGIUpdate.w % 4096u) * 0.618033989 + float(probe) * 0.414213562);
        float b = 6.28318530718 * fract(float(Frame.DDGIUpdate.w % 4096u) * 0.754877666 + float(probe) * 0.569840291);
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
    uint columns = Frame.DDGIAtlas.x / 10u;
    ivec2 tile = ivec2(probe % columns, probe / columns) * 10;
    if (moments)
    {
        tile.y += int(Frame.DDGIAtlas.y);
    }
    vec2 p = DDGIOct(direction) * 8.0 + 0.5, blend = fract(p);
    ivec2 q = ivec2(floor(p)) + tile;
    return mix(mix(DDGILoad(q), DDGILoad(q + ivec2(1, 0)), blend.x),
               mix(DDGILoad(q + ivec2(0, 1)), DDGILoad(q + ivec2(1, 1)), blend.x), blend.y);
}
vec3 DDGIIrradiance(vec3 point, vec3 normal, vec3 view)
{
    if (Frame.DDGIRelocation.w < 0.5 && Frame.Options.x != 6u)
    {
        return vec3(0, 0, 0);
    }
    vec3 grid = (point - Frame.DDGIOrigin.xyz) / Frame.DDGISpacing.xyz;
    vec3 upper = vec3(Frame.DDGIGrid.xyz) - 1.0;
    vec3 outside = max(max(-grid, grid - upper), vec3(0, 0, 0));
    float fade = clamp(1.0 - max(outside.x, max(outside.y, outside.z)), 0.0, 1.0);
    if (fade <= 0.0)
    {
        return vec3(0, 0, 0);
    }
    ivec3 base = ivec3(clamp(floor(grid), vec3(0, 0, 0), upper - 1.0));
    vec3 blend = clamp(grid - vec3(base), 0.0, 1.0);
    vec3 biased = point + normal * Frame.Trace.y + view * Frame.DDGIEnvironment.w;
    vec3 sum = vec3(0, 0, 0);
    float total = 0.0;
    for (uint i = 0u; i < 8u; ++i)
    {
        uvec3 corner = uvec3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        uvec3 cell = uvec3(base) + corner;
        uint probe = cell.x + Frame.DDGIGrid.x * (cell.y + Frame.DDGIGrid.y * cell.z);
        if (DDGIMeta(probe).w < 0.5)
        {
            continue;
        }
        vec3 position = DDGIPosition(probe), offset = biased - position;
        float distance = length(offset);
        vec3 direction = offset / max(distance, 1e-7);
        vec2 moments = DDGISample(probe, direction, true).xy;
        float normalizedDistance = distance / max(Frame.Trace.x, 1e-5),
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
    if (Frame.Options.z != 3u)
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
    uint probe = (Frame.DDGIUpdate.x + uint(pixel.y)) % Frame.DDGIGrid.w;
    vec3 origin = DDGIPosition(probe), direction = DDGIRay(probe, uint(pixel.x));
    Hit hit;
    if (!TraceScene(origin, direction, Frame.Trace.x, false, hit))
    {
        return vec4(Frame.DDGIEnvironment.rgb, 1.0);
    }
    HitSurface surface = ReadHit(hit, origin, direction);
    float distance = max(hit.Distance / max(Frame.Trace.x, 1e-5), 1e-5);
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
    vec3 reflectance = DDGIDiffuse(surface.Diffuse, Frame.Material.y, Frame.Material.x, surface.Normal, -direction,
                                   surface.CoatSheen, surface.Anisotropy);
    return vec4(min(max(direct + indirect * reflectance / 3.14159265359, vec3(0, 0, 0)), vec3(65000, 65000, 65000)),
                distance);
}
vec4 DDGIRayData(uint ray, uint row)
{
    return texelFetch(sampler2D(SceneColor, PointSampler), ivec2(ray, row), 0);
}
vec4 DDGIIntegrate(ivec2 pixel)
{
    bool metadata = pixel.y >= int(Frame.DDGIAtlas.y * 2u);
    bool moments = !metadata && pixel.y >= int(Frame.DDGIAtlas.y);
    uint columns = Frame.DDGIAtlas.x / 10u;
    ivec2 tilePixel = ivec2(pixel.x, pixel.y % int(Frame.DDGIAtlas.y));
    uint probe = metadata ? uint(pixel.x) + (uint(pixel.y) - Frame.DDGIAtlas.y * 2u) * Frame.DDGIAtlas.x
                          : uint(tilePixel.x / 10) + uint(tilePixel.y / 10) * columns;
    if (probe >= Frame.DDGIGrid.w)
    {
        return vec4(0, 0, 0, 0);
    }
    uint row = (probe + Frame.DDGIGrid.w - Frame.DDGIUpdate.x) % Frame.DDGIGrid.w;
    vec4 old = DDGIOld(pixel);
    if (row >= Frame.DDGIUpdate.y)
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
        bool inside = float(backfaces) / 32.0 > Frame.DDGIRelocation.y;
        vec3 offset = old.xyz, move = vec3(0, 0, 0);
        if (Frame.DDGIRelocation.z > 0.5)
        {
            if (inside && backDistance < 1.0)
            {
                move = DDGIRay(probe, nearestBack) * (backDistance * Frame.Trace.x + Frame.DDGIRelocation.x * 0.5);
            }
            else if (frontDistance * Frame.Trace.x < Frame.DDGIRelocation.x)
            {
                move = -DDGIRay(probe, nearestFront) * (Frame.DDGIRelocation.x - frontDistance * Frame.Trace.x);
            }
            vec3 candidate = offset + move / Frame.DDGISpacing.xyz;
            if (dot(candidate, candidate) < 0.2025)
            {
                offset = candidate;
            }
        }
        bool moved = length((offset - old.xyz) * Frame.DDGISpacing.xyz) > max(Frame.Trace.y, 1e-4);
        return vec4(offset, inside || moved ? 0.0 : 1.0);
    }
    vec3 direction = DDGIDecode(tilePixel % 10);
    vec3 radiance = vec3(0, 0, 0);
    vec2 distances = vec2(0, 0);
    float total = 0.0;
    for (uint ray = 32u; ray < Frame.DDGIUpdate.z; ++ray)
    {
        vec4 data = DDGIRayData(ray, row);
        float cosine = max(dot(direction, DDGIRay(probe, ray)), 0.0);
        float weight = moments ? pow(cosine, Frame.DDGISpacing.w) : cosine;
        float distance = abs(data.w);
        radiance += max(data.rgb, vec3(0, 0, 0)) * weight;
        distances += vec2(distance, distance * distance) * weight;
        total += weight;
    }
    vec4 value =
        moments ? vec4(distances / max(total, 1e-8), 0, 1) : vec4(radiance * (3.14159265359 / max(total, 1e-8)), 1);
    value.rgb = min(value.rgb, vec3(65000));
    float hysteresis = DDGIOld(DDGIMetadata(probe)).w > 0.5 ? Frame.DDGIOrigin.w : 0.0;
    // A rotating finite ray set can produce large innovations in a static scene.
    // Scene revision changes already lower DDGIOrigin.w; sampling noise must not
    // bypass the configured hysteresis and turn into visible irradiance flashes.
    return mix(value, old, hysteresis);
}

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    if (Frame.Options.x == 4u)
    {
        OutColor = DDGITrace(pixel);
        return;
    }
    if (Frame.Options.x == 5u)
    {
        OutColor = DDGIIntegrate(pixel);
        return;
    }
    if (Frame.Options.x == CompositePass)
    {
        OutColor = vec4(texelFetch(sampler2D(PreviousRadiance, PointSampler), pixel, 0).rgb, 0);
        return;
    }
    vec3 position, normal;
    float roughness;
    if (!Receiver(pixel, position, normal, roughness))
    {
        OutColor = vec4(0);
        return;
    }
    if (Frame.Trace.z <= 0.0)
    {
        OutColor = vec4(0);
        return;
    }
    if (Frame.Options.x == 6u)
    {
        vec3 nearPoint, interior, view = normal;
        if (Unproject((vec2(pixel) + 0.5) * Frame.Viewport.zw, 0.0, nearPoint) &&
            Unproject((vec2(pixel) + 0.5) * Frame.Viewport.zw, 0.5, interior))
        {
            view = normalize(nearPoint - interior);
        }
        vec3 reflectance = DDGIDiffuse(texelFetch(sampler2D(DiffuseOpacity, PointSampler), pixel, 0).rgb,
                                       texelFetch(sampler2D(AmbientMetallic, PointSampler), pixel, 0).w, roughness,
                                       normal, view, texelFetch(sampler2D(CoatSheenImage, PointSampler), pixel, 0),
                                       texelFetch(sampler2D(AnisotropyImage, PointSampler), pixel, 0));
        vec3 value = DDGIIrradiance(position, normal, view) * reflectance * (Frame.Trace.z / 3.14159265359);
        OutColor = vec4(
            min(value, max(vec3(65000) - texelFetch(sampler2D(SceneColor, PointSampler), pixel, 0).rgb, vec3(0))), 0);
        return;
    }
    vec3 value;
    if (Frame.Options.x == TracePass)
    {
        value = Estimate(pixel, position, normal);
    }
    else
    {
        value = Filter(pixel, position, normal);
    }
    if (Frame.Options.x == VerticalPass)
    {
        value = min(value,
                    max(vec3(HalfMaximum - HalfSpacing) - texelFetch(sampler2D(SceneColor, PointSampler), pixel, 0).rgb,
                        vec3(0)));
    }
    OutColor = vec4(value, 0);
}
#endif
