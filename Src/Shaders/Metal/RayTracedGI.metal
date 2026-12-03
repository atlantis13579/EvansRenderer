#include <metal_stdlib>
using namespace metal;
// Metal diffuse GI: scene-material evaluation, cosine-sampled paths, complete
// emitter lighting, then depth/normal/albedo bilateral reconstruction. Compile
// without fast math so conservative scene-edge predicates retain their meaning.
// PBRT 4e: https://pbr-book.org/4ed/Reflection_Models/Diffuse_Reflection
// https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Simple_Path_Tracer
// Ray-aligned triangle edges: https://jcgt.org/published/0002/01/05/ .
// Ray hits retain the Toon palette, shallow normals and colored light ramp.
constant float ToonShadingModel = 4.0;
constant float ToonAlbedoExponent = 0.8;
constant float ToonPaletteSteps = 16.0;
constant float ToonColorSaturation = 1.12;
constant float ToonNormalStrength = 0.12;
constant float ToonLightScale = 0.45;
constant float ToonBandSoftness = 0.4;
constant float ToonShadowFloor = 0.18;
constant float ToonHighlightThreshold = 0.8;
constant float ToonHighlightStrength = 0.18;
constant float3 ToonLuma = float3(0.2126, 0.7152, 0.0722);
constant float3 ToonCoolShadow = float3(0.56, 0.68, 1.0);
constant float3 ToonWarmLight = float3(1.0, 0.94, 0.82);
float3 ToonAlbedo(float3 value, float model)
{
    if (model != ToonShadingModel)
    {
        return value;
    }
    float3 paint = pow(saturate(value), float3(ToonAlbedoExponent));
    paint = floor(paint * ToonPaletteSteps + 0.5) / ToonPaletteSteps;
    return saturate(mix(float3(dot(paint, ToonLuma)), paint, ToonColorSaturation));
}
float3 ToonResponse(float cosine, float bands)
{
    float angularBand = saturate(cosine) * bands;
    float transition = smoothstep(1.0 - ToonBandSoftness, 1.0, fract(angularBand));
    float level = min(floor(angularBand) + transition, bands - 1.0) / (bands - 1.0);
    return mix(ToonCoolShadow, ToonWarmLight, level) * mix(ToonShadowFloor, 1.0, level) * ToonLightScale;
}
float ToonHighlight(float value)
{
    return step(ToonHighlightThreshold, value) * ToonHighlightStrength;
}

constant uint TraceStage = 0, HorizontalStage = 1, VerticalStage = 2, CompositeStage = 3;
constant uint PBRModel = 3, ToonModel = 4, FlatFlag = 1, CasterFlag = 1, DirectionalLight = 0, PointLight = 1,
              LegacyGrid = 2;
constant float Pi = 3.141592653589793, GoldenStep = (3 - sqrt(5.0f)) / 2;
constant float PixelCenter = 0.5, EmptyDepth = 1, MinimumW = 1e-7, MinimumSquared = 1e-16;
constant float FloatEpsilon = 1.1920928955078125e-7, EdgeError = 3 * FloatEpsilon / (1 - 3 * FloatEpsilon);
constant float TangentEpsilon = 1e-8, ParallelAxis = 0.999, MinimumAlpha = 0.0025, MinimumCosine = 1e-6;
constant float DielectricF0 = 0.04, FresnelPower = 5, LightDistanceFloor = 0.01;
constant float ReflectanceSigma = 0.05;
constant float HalfMaximum = 65504, HalfSpacing = 32, SpatialSigma = 1.5, NormalPower = 32;
constant float BiasSigmaScale = 4, FootprintSigmaScale = 2, MinimumDepthSigma = 1e-5, MinimumWeight = 1e-7;
constant int FilterRadius = 2;
struct DiffuseGIFrame
{
    float4 InverseViewProjection[4];
    float4 Viewport, Trace, CameraForward, Reserved, Material;
    uint4 SceneCounts, ShadingCounts, Options, Lighting;
    float4 DDGIOrigin, DDGISpacing, DDGIEnvironment, DDGIRelocation;
    uint4 DDGIGrid, DDGIUpdate, DDGIAtlas;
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
    constant DiffuseGIFrame* Frame;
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
#include "SceneRayQuery.metal"
#include "MaterialTangent.metal"

#define EVANS_RAY_MATERIAL_LOBES 1
#include "LayeredMaterial.metal"
#undef EVANS_RAY_MATERIAL_LOBES

#include "MaterialSampling.metal"

struct HitSurface
{
    float3 Position, Normal, Geometric, Diffuse, Specular, AmbientColor, Emission;
    float Shininess;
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
        (context.Frame->Options.w & FlatFlag)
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
            if (float(context.Frame->Options.z) == ToonShadingModel)
            {
                mapped = mix(float3(0.0, 0.0, 1.0), mapped, ToonNormalStrength);
            }
            normal = Unit(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
        }
    }
    result.Normal = normal;
    result.Diffuse = ToonAlbedo(max((surface.ColorA.rgb * w.x + surface.ColorB.rgb * w.y + surface.ColorC.rgb * w.z) *
                                        material.Base.rgb * SampleColor(material.Diffuse, uv, context),
                                    float3(0)),
                                float(context.Frame->Options.z));
    result.Specular = material.Specular.rgb;
    result.Shininess = material.Specular.w;
    result.AmbientColor = material.AmbientColor.rgb;
    result.Emission = material.Emission.rgb;
    result.CoatSheen = material.CoatSheen;
    result.Anisotropy = PackSurfaceAnisotropy(result.Normal, ab, ac, triangle.UVAB.zw - triangle.UVAB.xy,
                                              triangle.UVC.xy - triangle.UVAB.xy, material.Anisotropy);
    return result;
}
float3 Fresnel(float3 f0, float cosine)
{
    return f0 + (1 - f0) * pow(1 - saturate(cosine), FresnelPower);
}
float SmithG1(float cosine, float alpha)
{
    return 2 * cosine / max(cosine + sqrt(alpha * alpha + (1 - alpha * alpha) * cosine * cosine), MinimumCosine);
}
float3 BrdfCosine(HitSurface surface, float3 view, float3 incoming, thread const RayContext& context)
{
    constant DiffuseGIFrame& frame = *context.Frame;
    float nl = dot(surface.Normal, incoming), nv = dot(surface.Normal, view);
    if (nl <= 0 || nv <= 0)
    {
        return float3(0);
    }
    float3 halfVector = Unit(view + incoming, surface.Normal);
    float nh = saturate(dot(surface.Normal, halfVector));
    if (frame.Options.z != PBRModel)
    {
        float highlight = pow(nh, surface.Shininess);
        if (frame.Options.z == ToonModel)
        {
            return surface.Diffuse * ToonResponse(max(nl, 0.0), frame.Material.z) +
                   surface.Specular * ToonHighlight(highlight);
        }
        return surface.Diffuse * nl + surface.Specular * highlight;
    }
    float3 albedo = clamp(surface.Diffuse, 0.0, 1.0), f0 = mix(float3(0.04, 0.04, 0.04), albedo, frame.Material.y);
    LobeResponse lobes = EvaluateSurfaceLobes(context, surface.Normal, view, incoming, albedo, f0, frame.Material.x,
                                              frame.Material.y, surface.CoatSheen, surface.Anisotropy);
    return (lobes.Diffuse * albedo + lobes.Specular) * nl;
}
float3 EmitterSample(HitSurface surface, float3 view, float3 emitter, float3 energy, float3 emitterNormal,
                     float measure, bool distant, bool rectangle, bool castsShadow, float range,
                     thread const RayContext& context)
{
    constant DiffuseGIFrame& frame = *context.Frame;
    float3 delta = distant ? emitter * frame.CameraForward.w : emitter - surface.Position;
    float squared = dot(delta, delta);
    if (!(squared > MinimumSquared))
    {
        return float3(0);
    }
    float distance = sqrt(squared);
    float3 incoming = delta / distance;
    float attenuation = 1;
    if (!distant)
    {
        float window = 1;
        if (range > 0)
        {
            float relative = distance / range;
            window = saturate(1 - relative * relative * relative * relative);
            window *= window;
        }
        attenuation = measure * window * (rectangle ? max(dot(emitterNormal, -incoming), 0.0f) : 1) /
                      max(squared, LightDistanceFloor);
    }
    float3 value = BrdfCosine(surface, view, incoming, context) * energy * attenuation;
    if (!any(value > 0))
    {
        return float3(0);
    }
    if (frame.Lighting.x && castsShadow)
    {
        float3 origin = surface.Position +
                        surface.Geometric * (dot(surface.Geometric, incoming) >= 0 ? frame.Trace.y : -frame.Trace.y);
        float3 segment = surface.Position + delta - origin;
        float extent = length(segment);
        Hit blocker;
        if (extent > frame.Trace.y &&
            TraceScene(origin, segment / extent, extent - frame.Trace.y, true, context, blocker))
        {
            return float3(0);
        }
    }
    return value;
}
float3 Shade(HitSurface surface, float3 view, thread const RayContext& context)
{
    constant DiffuseGIFrame& frame = *context.Frame;
    float3 result = surface.Emission;
    for (uint index = 0; index < frame.ShadingCounts.w; ++index)
    {
        LightRecord light = context.Lights[index];
        uint type = uint(light.PositionType.w);
        bool shadows = light.ColorShadow.w > 0;
        float3 energy = max(light.ColorShadow.rgb, float3(0)) * max(light.DirectionIntensity.w, 0.0f);
        energy *= SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                 light.PositionType.xyz - surface.Position, light.Area.xy);
        if (!any(energy > 0))
        {
            continue;
        }
        if (type == DirectionalLight)
        {
            result += EmitterSample(surface, view, Unit(light.DirectionIntensity.xyz, float3(0, 1, 0)), energy,
                                    float3(0), 1, true, false, shadows, 0, context);
        }
        else if ((type == PointLight || int(type) == 3))
        {
            result += EmitterSample(surface, view, light.PositionType.xyz, energy, float3(0), 1, false, false, shadows,
                                    light.Area.z, context);
        }
        else
        {
            float3 normal = Unit(light.DirectionIntensity.xyz, float3(0, -1, 0));
            float3 helper = abs(normal.y) < ParallelAxis ? float3(0, 1, 0) : float3(1, 0, 0);
            float3 tangent = Unit(cross(helper, normal), float3(1, 0, 0)), bitangent = cross(normal, tangent);
            uint grid = light.Area.w > 0 ? uint(light.Area.w) : LegacyGrid;
            float area = light.Area.w > 0 ? abs(light.Area.x * light.Area.y) : 1;
            for (uint y = 0; y < grid; ++y)
            {
                for (uint x = 0; x < grid; ++x)
                {
                    float2 coordinate = (float2(x, y) + PixelCenter) / float(grid) - PixelCenter;
                    float3 emitter = light.PositionType.xyz + tangent * (coordinate.x * light.Area.x) +
                                     bitangent * (coordinate.y * light.Area.y);
                    result += EmitterSample(surface, view, emitter, energy, normal, area / float(grid * grid), false,
                                            true, shadows, light.Area.z, context);
                }
            }
        }
    }
    return clamp(result, 0.0f, HalfMaximum - HalfSpacing);
}
bool Unproject(float2 uv, float depth, constant DiffuseGIFrame& frame, thread float3& point)
{
    float4 clip = float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1);
    float4 world = float4(dot(frame.InverseViewProjection[0], clip), dot(frame.InverseViewProjection[1], clip),
                          dot(frame.InverseViewProjection[2], clip), dot(frame.InverseViewProjection[3], clip));
    point = 0;
    if (!(abs(world.w) > MinimumW))
    {
        return false;
    }
    point = world.xyz / world.w;
    return all(isfinite(point));
}
bool Receiver(uint2 pixel, constant DiffuseGIFrame& frame, texture2d<float, access::read> depth,
              texture2d<float, access::read> normals, thread float3& point, thread float3& normal,
              thread float& roughness)
{
    point = normal = 0;
    float4 value = normals.read(pixel);
    roughness = value.w;
    float squared = dot(value.xyz, value.xyz);
    float z = depth.read(pixel).r;
    if (!(z < EmptyDepth && roughness >= 0 && squared > MinimumSquared && isfinite(squared)))
    {
        return false;
    }
    normal = value.xyz * rsqrt(squared);
    return Unproject((float2(pixel) + PixelCenter) * frame.Viewport.zw, z, frame, point);
}
float2 PathSample(uint2 pixel, uint path, uint bounce, constant DiffuseGIFrame& frame)
{
    float phase = fract(dot(float2(pixel) + PixelCenter, float2(sqrt(2.0f), sqrt(3.0f))));
    float2 stratum = float2((float(path) + PixelCenter) / float(frame.Options.y), phase + GoldenStep * float(path));
    return fract(float(frame.Lighting.z) * float2(0.754877666, 0.569840291) + stratum +
                 float(bounce) * float2(sqrt(5.0f), sqrt(7.0f)));
}
float3 HemisphereDirection(float3 normal, float2 xi)
{
    float3 helper = abs(normal.x) < abs(normal.y) ? float3(1, 0, 0) : float3(0, 1, 0);
    float3 tangent = Unit(cross(helper, normal), float3(1, 0, 0)), bitangent = cross(normal, tangent);
    float radius = sqrt(xi.x), azimuth = 2 * Pi * xi.y;
    return Unit(tangent * (radius * cos(azimuth)) + bitangent * (radius * sin(azimuth)) + normal * sqrt(1 - xi.x),
                normal);
}
float3 DiffuseWeight(float3 color, float metallic, constant DiffuseGIFrame& frame)
{
    float3 result = saturate(color);
    if (frame.Options.z == PBRModel)
    {
        result *= (1 - saturate(metallic)) * (1 - DielectricF0);
    }
    return result;
}
float3 ReceiverDiffuse(uint2 pixel, constant DiffuseGIFrame& frame, texture2d<float, access::read> diffuse,
                       texture2d<float, access::read> ambient)
{
    return DiffuseWeight(diffuse.read(pixel).rgb, ambient.read(pixel).w, frame);
}
float3 Estimate(uint2 pixel, float3 point, float3 normal, thread const RayContext& context,
                texture2d<float, access::read> diffuse, texture2d<float, access::read> ambient, float4 receiverCoat,
                float4 receiverAnisotropy, float receiverRoughness)
{
    constant DiffuseGIFrame& frame = *context.Frame;
    bool layeredReceiver = frame.Options.z == PBRModel;
    float3 receiverAlbedo = clamp(diffuse.read(pixel).rgb, 0.0, 1.0), receiverView = normal, lobeNear, lobeInterior;
    float receiverMetal = clamp(ambient.read(pixel).a, 0.0, 1.0);
    float2 lobeUV = (float2(pixel) + 0.5) * frame.Viewport.zw;
    if (Unproject(lobeUV, 0.0, frame, lobeNear) && Unproject(lobeUV, 0.5, frame, lobeInterior))
    {
        receiverView = LobeUnit(lobeNear - lobeInterior, normal);
    }
    float3 receiver = ReceiverDiffuse(pixel, frame, diffuse, ambient), result = 0;
    if (!any(receiver > 0))
    {
        return result;
    }
    for (uint path = 0; path < frame.Options.y; ++path)
    {
        float3 throughput = receiver, origin = point + normal * frame.Trace.y;
        float3 direction = HemisphereDirection(normal, PathSample(pixel, path, 0, frame));
        if (layeredReceiver)
        {
            float3 f0 = mix(float3(0.04, 0.04, 0.04), receiverAlbedo, receiverMetal);
            LobeResponse lobes =
                EvaluateSurfaceLobes(context, normal, receiverView, direction, receiverAlbedo, f0, receiverRoughness,
                                     receiverMetal, receiverCoat, receiverAnisotropy);
            throughput = lobes.Diffuse * receiverAlbedo * 3.141592653589793;
        }
        for (uint bounce = 0; bounce < frame.Lighting.y; ++bounce)
        {
            Hit hit;
            if (!TraceScene(origin, direction, frame.Trace.x, false, context, hit))
            {
                break;
            }
            HitSurface surface = ReadHit(hit, origin, direction, context);
            result += throughput * min(Shade(surface, -direction, context), float3(HalfMaximum - HalfSpacing));
            if (bounce + 1 == frame.Lighting.y)
            {
                break;
            }
            float3 nextDirection = HemisphereDirection(surface.Normal, PathSample(pixel, path, bounce + 1, frame));
            float3 bounceWeight = DiffuseWeight(surface.Diffuse, frame.Material.y, frame);
            if (layeredReceiver)
            {
                float3 albedo = clamp(surface.Diffuse, 0.0, 1.0),
                       f0 = mix(float3(0.04, 0.04, 0.04), albedo, frame.Material.y);
                LobeResponse lobes =
                    EvaluateSurfaceLobes(context, surface.Normal, -direction, nextDirection, albedo, f0,
                                         frame.Material.x, frame.Material.y, surface.CoatSheen, surface.Anisotropy);
                bounceWeight = lobes.Diffuse * albedo * 3.141592653589793;
            }
            throughput *= bounceWeight;
            if (!any(throughput > 0))
            {
                break;
            }
            direction = nextDirection;
            if (dot(surface.Geometric, direction) * dot(surface.Geometric, surface.Normal) <= 0)
            {
                break;
            }
            origin = surface.Position +
                     surface.Geometric * (dot(surface.Geometric, direction) >= 0 ? frame.Trace.y : -frame.Trace.y);
        }
    }
    return min(result * (frame.Trace.z / float(frame.Options.y)), float3(HalfMaximum - HalfSpacing));
}
float3 Filter(uint2 pixel, float3 point, float3 normal, constant DiffuseGIFrame& frame,
              texture2d<float, access::read> depth, texture2d<float, access::read> normals,
              texture2d<float, access::read> previous, texture2d<float, access::read> diffuse,
              texture2d<float, access::read> ambient)
{
    int2 axis = frame.Options.x == HorizontalStage ? int2(1, 0) : int2(0, 1);
    float3 adjacent;
    if (!Unproject((float2(int2(pixel) + axis) + PixelCenter) * frame.Viewport.zw, depth.read(pixel).r, frame,
                   adjacent))
    {
        adjacent = point;
    }
    float sigma =
        max(max(frame.Trace.y * BiasSigmaScale, length(adjacent - point) * FootprintSigmaScale), MinimumDepthSigma);
    float3 sum = 0, centerDiffuse = ReceiverDiffuse(pixel, frame, diffuse, ambient);
    float total = 0;
    for (int offset = -FilterRadius; offset <= FilterRadius; ++offset)
    {
        int2 q = int2(pixel) + axis * offset;
        if (any(q < 0) || any(q >= int2(frame.Viewport.xy)))
        {
            continue;
        }
        float3 position, n;
        float r;
        if (!Receiver(uint2(q), frame, depth, normals, position, n, r))
        {
            continue;
        }
        float dz = dot(position - point, frame.CameraForward.xyz) / sigma;
        float3 df = (ReceiverDiffuse(uint2(q), frame, diffuse, ambient) - centerDiffuse) / ReflectanceSigma;
        float weight = exp(-float(offset * offset) / (2 * SpatialSigma * SpatialSigma) - (dz * dz + dot(df, df)) / 2) *
                       pow(saturate(dot(normal, n)), NormalPower);
        sum += previous.read(uint2(q)).rgb * weight;
        total += weight;
    }
    return sum / max(total, MinimumWeight);
}

// Dynamic irradiance fields with directional distance moments (Majercik et al., JCGT 2019).
// Eight interior octahedral texels, a reflected border, and one metadata texel per probe.
int2 DDGIMetadata(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                  uint probe)
{
    return int2(probe % context.Frame->DDGIAtlas.x,
                context.Frame->DDGIAtlas.y * 2u + probe / context.Frame->DDGIAtlas.x);
}
float4 DDGILoad(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                int2 pixel)
{
    return cache.read(uint2(pixel));
}
float4 DDGIOld(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
               int2 pixel)
{
    return context.Frame->DDGIRelocation.w > 0.5 ? DDGILoad(context, cache, rays, pixel) : float4(0, 0, 0, 0);
}
float4 DDGIMeta(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                uint probe)
{
    return (context.Frame->DDGIRelocation.w > 0.5 || context.Frame->Options.x == 6u)
               ? DDGILoad(context, cache, rays, DDGIMetadata(context, cache, rays, probe))
               : float4(0, 0, 0, 0);
}
float3 DDGIPosition(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                    uint probe)
{
    uint3 cell =
        uint3(probe % context.Frame->DDGIGrid.x, (probe / context.Frame->DDGIGrid.x) % context.Frame->DDGIGrid.y,
              probe / (context.Frame->DDGIGrid.x * context.Frame->DDGIGrid.y));
    return context.Frame->DDGIOrigin.xyz +
           (float3(cell) + DDGIMeta(context, cache, rays, probe).xyz) * context.Frame->DDGISpacing.xyz;
}
float3 DDGIRay(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
               uint probe, uint ray)
{
    bool fixedRay = ray < 32u;
    uint sampleIndex = fixedRay ? ray : ray - 32u;
    uint count = fixedRay ? 32u : context.Frame->DDGIUpdate.z - 32u;
    float z = 1.0 - 2.0 * (float(sampleIndex) + 0.5) / float(count);
    float phi = float(sampleIndex) * 2.399963229728653;
    float radius = sqrt(max(1.0 - z * z, 0.0));
    float3 direction = float3(radius * cos(phi), radius * sin(phi), z);
    if (!fixedRay)
    {
        float a = 6.28318530718 *
                  fract(float(context.Frame->DDGIUpdate.w % 4096u) * 0.618033989 + float(probe) * 0.414213562);
        float b = 6.28318530718 *
                  fract(float(context.Frame->DDGIUpdate.w % 4096u) * 0.754877666 + float(probe) * 0.569840291);
        direction = float3(direction.x * cos(a) - direction.z * sin(a), direction.y,
                           direction.x * sin(a) + direction.z * cos(a));
        direction = float3(direction.x, direction.y * cos(b) - direction.z * sin(b),
                           direction.y * sin(b) + direction.z * cos(b));
    }
    return direction;
}
float2 DDGIOct(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays, float3 n)
{
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0)
    {
        n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return n.xy * 0.5 + 0.5;
}
float3 DDGIDecode(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                  int2 texel)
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
float4 DDGISample(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                  uint probe, float3 direction, bool moments)
{
    uint columns = context.Frame->DDGIAtlas.x / 10u;
    int2 tile = int2(probe % columns, probe / columns) * 10;
    if (moments)
    {
        tile.y += int(context.Frame->DDGIAtlas.y);
    }
    float2 p = DDGIOct(context, cache, rays, direction) * 8.0 + 0.5, blend = fract(p);
    int2 q = int2(floor(p)) + tile;
    return mix(
        mix(DDGILoad(context, cache, rays, q), DDGILoad(context, cache, rays, q + int2(1, 0)), blend.x),
        mix(DDGILoad(context, cache, rays, q + int2(0, 1)), DDGILoad(context, cache, rays, q + int2(1, 1)), blend.x),
        blend.y);
}
float3 DDGIIrradiance(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                      float3 point, float3 normal, float3 view)
{
    if (context.Frame->DDGIRelocation.w < 0.5 && context.Frame->Options.x != 6u)
    {
        return float3(0, 0, 0);
    }
    float3 grid = (point - context.Frame->DDGIOrigin.xyz) / context.Frame->DDGISpacing.xyz;
    float3 upper = float3(context.Frame->DDGIGrid.xyz) - 1.0;
    float3 outside = max(max(-grid, grid - upper), float3(0, 0, 0));
    float fade = clamp(1.0 - max(outside.x, max(outside.y, outside.z)), 0.0, 1.0);
    if (fade <= 0.0)
    {
        return float3(0, 0, 0);
    }
    int3 base = int3(clamp(floor(grid), float3(0, 0, 0), upper - 1.0));
    float3 blend = clamp(grid - float3(base), 0.0, 1.0);
    float3 biased = point + normal * context.Frame->Trace.y + view * context.Frame->DDGIEnvironment.w;
    float3 sum = float3(0, 0, 0);
    float total = 0.0;
    for (uint i = 0u; i < 8u; ++i)
    {
        uint3 corner = uint3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        uint3 cell = uint3(base) + corner;
        uint probe = cell.x + context.Frame->DDGIGrid.x * (cell.y + context.Frame->DDGIGrid.y * cell.z);
        if (DDGIMeta(context, cache, rays, probe).w < 0.5)
        {
            continue;
        }
        float3 position = DDGIPosition(context, cache, rays, probe), offset = biased - position;
        float distance = length(offset);
        float3 direction = offset / max(distance, 1e-7);
        float2 moments = DDGISample(context, cache, rays, probe, direction, true).xy;
        float normalizedDistance = distance / max(context.Frame->Trace.x, 1e-5),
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
        float3 trilinear = mix(1.0 - blend, blend, float3(corner));
        weight *= trilinear.x * trilinear.y * trilinear.z;
        sum += max(DDGISample(context, cache, rays, probe, normal, false).rgb, float3(0, 0, 0)) * weight;
        total += weight;
    }
    return sum / max(total, 1e-8) * fade;
}
float3 DDGIDiffuse(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                   float3 albedo, float metal, float roughness, float3 normal, float3 view, float4 coat, float4 aniso)
{
    if (context.Frame->Options.z != 3u)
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
            EvaluateSurfaceLobes(context, normal, view, direction, albedo, mix(float3(0.04, 0.04, 0.04), albedo, metal),
                                 roughness, metal, coat, aniso);
        sum += response.Diffuse * albedo * (3.14159265359 / 8.0);
    }
    return sum;
}
float4 DDGITrace(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                 int2 pixel)
{
    uint probe = (context.Frame->DDGIUpdate.x + uint(pixel.y)) % context.Frame->DDGIGrid.w;
    float3 origin = DDGIPosition(context, cache, rays, probe),
           direction = DDGIRay(context, cache, rays, probe, uint(pixel.x));
    Hit hit;
    if (!TraceScene(origin, direction, context.Frame->Trace.x, false, context, hit))
    {
        return float4(context.Frame->DDGIEnvironment.rgb, 1.0);
    }
    HitSurface surface = ReadHit(hit, origin, direction, context);
    float distance = max(hit.Distance / max(context.Frame->Trace.x, 1e-5), 1e-5);
    if (dot(surface.Geometric, direction) > 0.0)
    {
        return float4(0, 0, 0, -distance);
    }
    if (pixel.x < 32)
    {
        return float4(0, 0, 0, distance);
    }
    float3 direct = Shade(surface, -direction, context);
    float3 indirect = DDGIIrradiance(context, cache, rays, surface.Position, surface.Normal, -direction);
    float3 reflectance =
        DDGIDiffuse(context, cache, rays, surface.Diffuse, context.Frame->Material.y, context.Frame->Material.x,
                    surface.Normal, -direction, surface.CoatSheen, surface.Anisotropy);
    return float4(
        min(max(direct + indirect * reflectance / 3.14159265359, float3(0, 0, 0)), float3(65000, 65000, 65000)),
        distance);
}
float4 DDGIRayData(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                   uint ray, uint row)
{
    return rays.read(uint2(ray, row));
}
float4 DDGIIntegrate(RayContext context, texture2d<float, access::read> cache, texture2d<float, access::read> rays,
                     int2 pixel)
{
    bool metadata = pixel.y >= int(context.Frame->DDGIAtlas.y * 2u);
    bool moments = !metadata && pixel.y >= int(context.Frame->DDGIAtlas.y);
    uint columns = context.Frame->DDGIAtlas.x / 10u;
    int2 tilePixel = int2(pixel.x, pixel.y % int(context.Frame->DDGIAtlas.y));
    uint probe = metadata
                     ? uint(pixel.x) + (uint(pixel.y) - context.Frame->DDGIAtlas.y * 2u) * context.Frame->DDGIAtlas.x
                     : uint(tilePixel.x / 10) + uint(tilePixel.y / 10) * columns;
    if (probe >= context.Frame->DDGIGrid.w)
    {
        return float4(0, 0, 0, 0);
    }
    uint row = (probe + context.Frame->DDGIGrid.w - context.Frame->DDGIUpdate.x) % context.Frame->DDGIGrid.w;
    float4 old = DDGIOld(context, cache, rays, pixel);
    if (row >= context.Frame->DDGIUpdate.y)
    {
        return old;
    }
    if (metadata)
    {
        uint backfaces = 0u, nearestBack = 0u, nearestFront = 0u;
        float backDistance = 2.0, frontDistance = 2.0;
        for (uint ray = 0u; ray < 32u; ++ray)
        {
            float distance = DDGIRayData(context, cache, rays, ray, row).w;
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
        bool inside = float(backfaces) / 32.0 > context.Frame->DDGIRelocation.y;
        float3 offset = old.xyz, move = float3(0, 0, 0);
        if (context.Frame->DDGIRelocation.z > 0.5)
        {
            if (inside && backDistance < 1.0)
            {
                move = DDGIRay(context, cache, rays, probe, nearestBack) *
                       (backDistance * context.Frame->Trace.x + context.Frame->DDGIRelocation.x * 0.5);
            }
            else if (frontDistance * context.Frame->Trace.x < context.Frame->DDGIRelocation.x)
            {
                move = -DDGIRay(context, cache, rays, probe, nearestFront) *
                       (context.Frame->DDGIRelocation.x - frontDistance * context.Frame->Trace.x);
            }
            float3 candidate = offset + move / context.Frame->DDGISpacing.xyz;
            if (dot(candidate, candidate) < 0.2025)
            {
                offset = candidate;
            }
        }
        bool moved = length((offset - old.xyz) * context.Frame->DDGISpacing.xyz) > max(context.Frame->Trace.y, 1e-4);
        return float4(offset, inside || moved ? 0.0 : 1.0);
    }
    float3 direction = DDGIDecode(context, cache, rays, tilePixel % 10);
    float3 radiance = float3(0, 0, 0);
    float2 distances = float2(0, 0);
    float total = 0.0;
    for (uint ray = 32u; ray < context.Frame->DDGIUpdate.z; ++ray)
    {
        float4 data = DDGIRayData(context, cache, rays, ray, row);
        float cosine = max(dot(direction, DDGIRay(context, cache, rays, probe, ray)), 0.0);
        float weight = moments ? pow(cosine, context.Frame->DDGISpacing.w) : cosine;
        float distance = abs(data.w);
        radiance += max(data.rgb, float3(0, 0, 0)) * weight;
        distances += float2(distance, distance * distance) * weight;
        total += weight;
    }
    float4 value =
        moments ? float4(distances / max(total, 1e-8), 0, 1) : float4(radiance * (3.14159265359 / max(total, 1e-8)), 1);
    value.rgb = min(value.rgb, float3(65000, 65000, 65000));
    float hysteresis = DDGIOld(context, cache, rays, DDGIMetadata(context, cache, rays, probe)).w > 0.5
                           ? context.Frame->DDGIOrigin.w
                           : 0.0;
    // A rotating finite ray set can produce large innovations in a static scene.
    // Scene revision changes already lower DDGIOrigin.w; sampling noise must not
    // bypass the configured hysteresis and turn into visible irradiance flashes.
    return mix(value, old, hysteresis);
}

fragment float4
PSMain(ScreenVertex input [[stage_in]], constant DiffuseGIFrame& frame [[buffer(0)]],
       device const BvhNode* nodes [[buffer(1)]], device const Triangle* triangles [[buffer(2)]],
       device const CoverageMaterial* coverage [[buffer(3)]], device const float* alphaTexels [[buffer(4)]],
       device const Surface* surfaces [[buffer(5)]], device const MaterialRecord* materials [[buffer(6)]],
       device const float4* colorTexels [[buffer(7)]], device const LightRecord* lights [[buffer(8)]],
       texture2d<float, access::read> depth [[texture(0)]], texture2d<float, access::read> normals [[texture(1)]],
       texture2d<float, access::read> diffuse [[texture(2)]], texture2d<float, access::read> ambient [[texture(3)]],
       texture2d<float, access::read> previous [[texture(4)]], texture2d<float, access::read> opaque [[texture(5)]],
       texture2d<float, access::read> CoatSheenImage [[texture(6)]],
       texture2d<float, access::read> AnisotropyImage [[texture(7)]])
{
    uint2 pixel = uint2(input.Position.xy);
    RayContext ddgiContext{&frame, nodes, triangles, coverage, alphaTexels, surfaces, materials, colorTexels, lights};
    if (frame.Options.x == 4u)
    {
        return DDGITrace(ddgiContext, previous, opaque, int2(pixel));
    }
    if (frame.Options.x == 5u)
    {
        return DDGIIntegrate(ddgiContext, previous, opaque, int2(pixel));
    }
    if (frame.Options.x == CompositeStage)
    {
        return float4(previous.read(pixel).rgb, 0);
    }
    float3 point, normal;
    float roughness;
    if (!Receiver(pixel, frame, depth, normals, point, normal, roughness))
    {
        return float4(0);
    }
    if (frame.Trace.z <= 0)
    {
        return float4(0);
    }
    if (frame.Options.x == 6u)
    {
        float3 nearPoint, interior, view = normal;
        if (Unproject((float2(pixel) + 0.5) * frame.Viewport.zw, 0.0, frame, nearPoint) &&
            Unproject((float2(pixel) + 0.5) * frame.Viewport.zw, 0.5, frame, interior))
        {
            view = normalize(nearPoint - interior);
        }
        float3 reflectance =
            DDGIDiffuse(ddgiContext, previous, opaque, diffuse.read(pixel).rgb, ambient.read(pixel).w, roughness,
                        normal, view, CoatSheenImage.read(pixel), AnisotropyImage.read(pixel));
        float3 value = DDGIIrradiance(ddgiContext, previous, opaque, point, normal, view) * reflectance *
                       (frame.Trace.z / 3.14159265359);
        return float4(min(value, max(float3(65000) - opaque.read(pixel).rgb, float3(0))), 0);
    }
    float3 value;
    if (frame.Options.x == TraceStage)
    {
        RayContext context{&frame, nodes, triangles, coverage, alphaTexels, surfaces, materials, colorTexels, lights};
        value = Estimate(pixel, point, normal, context, diffuse, ambient, CoatSheenImage.read(pixel),
                         AnisotropyImage.read(pixel), roughness);
    }
    else
    {
        value = Filter(pixel, point, normal, frame, depth, normals, previous, diffuse, ambient);
    }
    if (frame.Options.x == VerticalStage)
    {
        value = min(value, max(float3(HalfMaximum - HalfSpacing) - opaque.read(pixel).rgb, float3(0)));
    }
    return float4(value, 0);
}
