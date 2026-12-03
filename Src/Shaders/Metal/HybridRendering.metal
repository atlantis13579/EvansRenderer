// Hybrid primary rasterization and stochastic screen/scene reflections.
// Screen radiance and scene-hit lighting share one sampled GGX direction.
// https://gpuopen.com/fidelityfx-hybrid-reflections/
#include <metal_stdlib>
using namespace metal;
// Independent Metal scene-reflection stages. Secondary hits read scene material
// buffers and evaluate direct emitters, including optional per-sample shadows.
// GGX visible normals: Heitz (2018), https://jcgt.org/published/0007/04/01/ .
// Ray-aligned triangles: Woop et al. (2013), https://jcgt.org/published/0002/01/05/ .
// Compile without fast math; inclusive FP32 edge bands are not exact predicates.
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
constant float PixelCenter = 0.5, InteriorDepth = 0.5, EmptyDepth = 1, MinimumW = 1e-7, MinimumSquared = 1e-16;
constant float FloatEpsilon = 1.1920928955078125e-7, EdgeError = 3 * FloatEpsilon / (1 - 3 * FloatEpsilon);
constant float TangentEpsilon = 1e-8, ParallelAxis = 0.999, MinimumAlpha = 0.0025, MinimumCosine = 1e-6;
constant float DielectricF0 = 0.04, FresnelPower = 5, LightDistanceFloor = 0.01;
constant float ReflectanceSigma = 0.05;
constant float HalfMaximum = 65504, HalfSpacing = 32, SpatialSigma = 1.5, NormalPower = 32, RoughnessSigma = 0.1;
constant float BiasSigmaScale = 4, FootprintSigmaScale = 2, MinimumDepthSigma = 1e-5, MinimumWeight = 1e-7;
constant int FilterRadius = 2;
struct ReflectionFrame
{
    float4 InverseViewProjection[4];
    float4 Viewport, Trace, CameraForward, Ambient, Material;
    uint4 SceneCounts, ShadingCounts, Options, Lighting;
    float4 ViewProjection[4];
    float4 ScreenTrace;  // World thickness, pixel stride, edge fade pixels, reserved.
    uint4 HybridOptions; // Screen tracing, scene fallback, maximum screen steps, reserved.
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
    constant ReflectionFrame* Frame;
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
    constant ReflectionFrame& frame = *context.Frame;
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
    constant ReflectionFrame& frame = *context.Frame;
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
    constant ReflectionFrame& frame = *context.Frame;
    float diffuseFraction = frame.Options.z == PBRModel ? 1 - frame.Material.y : 1;
    float3 result = surface.Emission + surface.Diffuse * max(surface.AmbientColor, float3(0)) *
                                           max(frame.Ambient.rgb, float3(0)) * diffuseFraction;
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
bool Unproject(float2 uv, float depth, constant ReflectionFrame& frame, thread float3& point)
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
bool Receiver(uint2 pixel, constant ReflectionFrame& frame, texture2d<float, access::read> depth,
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
float3 VisibleNormal(float3 outgoing, float alpha, float2 random)
{
    float3 stretched = Unit(float3(outgoing.xy * alpha, outgoing.z), float3(0, 0, 1));
    float3 tangent = Unit(float3(-stretched.y, stretched.x, 0), float3(1, 0, 0)), bitangent = cross(stretched, tangent);
    float radius = sqrt(random.x), angle = 2 * Pi * random.y;
    float x = radius * cos(angle), y = radius * sin(angle), blend = (1 + stretched.z) / 2;
    y = (1 - blend) * sqrt(max(0.0f, 1 - x * x)) + blend * y;
    float3 hemisphere = tangent * x + bitangent * y + stretched * sqrt(max(0.0f, 1 - x * x - y * y));
    return Unit(float3(hemisphere.xy * alpha, max(hemisphere.z, 0.0f)), float3(0, 0, 1));
}
float3 ReceiverF0(uint2 pixel, constant ReflectionFrame& frame, texture2d<float, access::read> specular,
                  texture2d<float, access::read> diffuse, texture2d<float, access::read> ambient)
{
    if (frame.Options.z == PBRModel)
    {
        return mix(float3(DielectricF0), saturate(diffuse.read(pixel).rgb), saturate(ambient.read(pixel).w));
    }
    return saturate(specular.read(pixel).rgb);
}
constant float ScreenSelfPixels = 2, ScreenRootTolerance = 1e-7, ScreenDistanceFadeStart = 0.8;
float4 ScreenClipPoint(float3 point, constant ReflectionFrame& frame)
{
    float4 p = float4(point, 1);
    return float4(dot(frame.ViewProjection[0], p), dot(frame.ViewProjection[1], p), dot(frame.ViewProjection[2], p),
                  dot(frame.ViewProjection[3], p));
}
bool ClipScreenPlane(float a, float b, thread float& enter, thread float& leave)
{
    if (a < 0 && b < 0)
    {
        return false;
    }
    if ((a < 0) != (b < 0))
    {
        float t = a / (a - b);
        if (a < 0)
        {
            enter = max(enter, t);
        }
        else
        {
            leave = min(leave, t);
        }
    }
    return enter < leave;
}
bool ClipScreenRay(thread float3& start, thread float3& finish, constant ReflectionFrame& frame)
{
    float4 a = ScreenClipPoint(start, frame), b = ScreenClipPoint(finish, frame);
    if (!all(isfinite(a)) || !all(isfinite(b)))
    {
        return false;
    }
    float enter = 0, leave = 1;
    if (!ClipScreenPlane(a.w - MinimumW, b.w - MinimumW, enter, leave) ||
        !ClipScreenPlane(a.w + a.x, b.w + b.x, enter, leave) || !ClipScreenPlane(a.w - a.x, b.w - b.x, enter, leave) ||
        !ClipScreenPlane(a.w + a.y, b.w + b.y, enter, leave) || !ClipScreenPlane(a.w - a.y, b.w - b.y, enter, leave) ||
        !ClipScreenPlane(a.z, b.z, enter, leave) || !ClipScreenPlane(a.w - a.z, b.w - b.z, enter, leave))
    {
        return false;
    }
    float3 span = finish - start;
    finish = start + span * leave;
    start += span * enter;
    return true;
}
bool ScreenSurface(int2 pixel, constant ReflectionFrame& frame, texture2d<float, access::read> depth,
                   texture2d<float, access::read> normals, thread float3& point, thread float3& normal,
                   thread float3& eyeRay)
{
    point = normal = eyeRay = float3(0);
    if (any(pixel < 0) || any(pixel >= int2(frame.Viewport.xy)))
    {
        return false;
    }
    float roughness;
    if (!Receiver(uint2(pixel), frame, depth, normals, point, normal, roughness))
    {
        return false;
    }
    float2 uv = (float2(pixel) + PixelCenter) * frame.Viewport.zw;
    float3 nearPoint, interior;
    if (!Unproject(uv, 0, frame, nearPoint) || !Unproject(uv, InteriorDepth, frame, interior))
    {
        return false;
    }
    eyeRay = Unit(interior - nearPoint, float3(0));
    return dot(eyeRay, eyeRay) > 0;
}
float3 ScreenColor(float2 uv, constant ReflectionFrame& frame, texture2d<float, access::read> opaque)
{
    float2 texel = uv * frame.Viewport.xy - PixelCenter, blend = fract(texel);
    int2 p = int2(floor(texel)), last = int2(frame.Viewport.xy) - 1;
    float3 a = opaque.read(uint2(clamp(p, int2(0), last))).rgb;
    float3 b = opaque.read(uint2(clamp(p + int2(1, 0), int2(0), last))).rgb;
    float3 c = opaque.read(uint2(clamp(p + int2(0, 1), int2(0), last))).rgb;
    float3 d = opaque.read(uint2(clamp(p + 1, int2(0), last))).rgb;
    return max(mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y), float3(0));
}
float ScreenIncoming(float3 origin, float3 direction, constant ReflectionFrame& frame,
                     texture2d<float, access::read> depth, texture2d<float, access::read> normals,
                     texture2d<float, access::read> opaque, thread float3& incoming)
{
    incoming = float3(0);
    if (!frame.HybridOptions.x)
    {
        return 0;
    }
    float3 start = origin, finish = origin + direction * frame.Trace.x;
    if (!ClipScreenRay(start, finish, frame))
    {
        return 0;
    }
    float4 a = ScreenClipPoint(start, frame), b = ScreenClipPoint(finish, frame);
    float ka = 1 / a.w, kb = 1 / b.w;
    float3 qa = start * ka, qb = finish * kb;
    float2 pa = (a.xy * ka * float2(0.5, -0.5) + PixelCenter) * frame.Viewport.xy;
    float2 pb = (b.xy * kb * float2(0.5, -0.5) + PixelCenter) * frame.Viewport.xy;
    float major = max(abs(pb.x - pa.x), abs(pb.y - pa.y));
    if (major <= ScreenSelfPixels)
    {
        return 0;
    }
    float stride = frame.ScreenTrace.y / major, first = ScreenSelfPixels / major;
    for (uint step = 0; step < frame.HybridOptions.z; ++step)
    {
        float lo = first + float(step) * stride;
        if (lo >= 1)
        {
            break;
        }
        float hi = min(lo + stride, 1.0f), middle = (lo + hi) / 2;
        int2 pixel = int2(floor(mix(pa, pb, middle)));
        float3 point, n, eyeRay;
        if (!ScreenSurface(pixel, frame, depth, normals, point, n, eyeRay) || dot(n, -direction) <= 0)
        {
            continue;
        }
        float da = dot(qa - point * ka, eyeRay), db = dot(qb - point * kb, eyeRay);
        float za = mix(da, db, lo) / mix(ka, kb, lo), zb = mix(da, db, hi) / mix(ka, kb, hi);
        if (max(za, zb) < 0 || min(za, zb) > frame.ScreenTrace.x)
        {
            continue;
        }
        float slope = db - da, t = abs(slope) > ScreenRootTolerance ? -da / slope : middle;
        t = clamp(t, lo, hi);
        float2 hitPixel = mix(pa, pb, t);
        int2 refined = int2(floor(hitPixel));
        if (!ScreenSurface(refined, frame, depth, normals, point, n, eyeRay) || dot(n, -direction) <= 0)
        {
            continue;
        }
        float3 hit = mix(qa, qb, t) / mix(ka, kb, t);
        float separation = dot(hit - point, eyeRay);
        if (separation < -ScreenRootTolerance || separation > frame.ScreenTrace.x)
        {
            continue;
        }
        float2 uv = hitPixel * frame.Viewport.zw, edge = min(uv, 1 - uv) * frame.Viewport.xy;
        float confidence = frame.ScreenTrace.z > 0 ? saturate(min(edge.x, edge.y) / frame.ScreenTrace.z) : 1;
        confidence *= 1 - smoothstep(frame.Trace.x * ScreenDistanceFadeStart, frame.Trace.x, length(hit - origin));
        incoming = ScreenColor(uv, frame, opaque);
        return confidence;
    }
    return 0;
}
float3 Estimate(uint2 pixel, float3 point, float3 normal, float roughness, thread const RayContext& context,
                texture2d<float, access::read> specular, texture2d<float, access::read> diffuse,
                texture2d<float, access::read> ambient, texture2d<float, access::read> depth,
                texture2d<float, access::read> normals, texture2d<float, access::read> opaque, float4 receiverCoat,
                float4 receiverAnisotropy)
{
    constant ReflectionFrame& frame = *context.Frame;
    bool layeredReceiver = frame.Options.z == PBRModel;
    float3 lobeAlbedo = clamp(diffuse.read(pixel).rgb, 0.0, 1.0),
           lobeProbability = RayLobeProbabilities(1.0, receiverCoat);
    float lobeMetal = clamp(ambient.read(pixel).a, 0.0, 1.0);
    if (frame.Trace.z <= 0 || (roughness >= frame.Trace.w &&
                               (!layeredReceiver || ((receiverCoat.x <= 0.0 || receiverCoat.y >= frame.Trace.w) &&
                                                     (receiverCoat.z <= 0.0 || receiverCoat.w >= frame.Trace.w)))))
    {
        return float3(0);
    }
    float2 uv = (float2(pixel) + PixelCenter) * frame.Viewport.zw;
    float3 nearPoint, interior;
    if (!Unproject(uv, 0, frame, nearPoint) || !Unproject(uv, InteriorDepth, frame, interior))
    {
        return float3(0);
    }
    float3 view = Unit(nearPoint - interior, float3(0));
    float nv = dot(normal, view);
    if (nv <= 0)
    {
        return float3(0);
    }
    float3 helper = abs(normal.x) < abs(normal.y) ? float3(1, 0, 0) : float3(0, 1, 0);
    float3 tangent = Unit(cross(helper, normal), float3(1, 0, 0)), bitangent = cross(normal, tangent);
    float3 localView = float3(dot(view, tangent), dot(view, bitangent), nv),
           f0 = ReceiverF0(pixel, frame, specular, diffuse, ambient);
    float alpha = max(roughness * roughness, MinimumAlpha),
          phase = fract(dot(float2(pixel) + PixelCenter, float2(sqrt(2.0f), sqrt(3.0f))));
    float3 result = 0, origin = point + normal * frame.Trace.y;
    for (uint index = 0; index < frame.Options.y; ++index)
    {
        float2 random =
            float2((float(index) + PixelCenter) / float(frame.Options.y), fract(phase + GoldenStep * float(index)));
        random = fract(random + float(frame.Lighting.z) * float2(0.754877666, 0.569840291));
        float3 sampled = VisibleNormal(localView, alpha, random),
               halfVector = tangent * sampled.x + bitangent * sampled.y + normal * sampled.z;
        float3 direction = Unit(reflect(-view, halfVector), normal);
        if (layeredReceiver)
        {
            float lobeChoice =
                fract((float(index) + 0.5) * 0.41421356237 + phase + float(frame.Lighting.z) * 0.438579021);
            direction = RayLobeSample(normal, view, roughness, receiverCoat, receiverAnisotropy, lobeProbability,
                                      lobeChoice, random);
        }
        float nl = dot(normal, direction);
        if (nl <= 0)
        {
            continue;
        }
        float3 receiverWeight = Fresnel(f0, dot(view, halfVector)) * SmithG1(nl, alpha);
        if (layeredReceiver)
        {
            float lobePdf =
                RayLobePdf(normal, view, direction, roughness, receiverCoat, receiverAnisotropy, lobeProbability);
            LobeResponse lobes = EvaluateSurfaceLobes(context, normal, view, direction, lobeAlbedo, f0, roughness,
                                                      lobeMetal, receiverCoat, receiverAnisotropy);
            receiverWeight = lobes.Specular * (nl / max(lobePdf, 1.0e-12));
        }
        float3 screen;
        float confidence = ScreenIncoming(origin, direction, frame, depth, normals, opaque, screen);
        float3 incoming = screen * confidence;
        if (confidence < 1 && frame.HybridOptions.y)
        {
            Hit hit;
            if (TraceScene(origin, direction, frame.Trace.x, false, context, hit))
            {
                incoming += Shade(ReadHit(hit, origin, direction, context), -direction, context) * (1 - confidence);
            }
        }
        result += incoming * receiverWeight;
    }
    return min(result * (frame.Trace.z / float(frame.Options.y)), float3(HalfMaximum - HalfSpacing));
}
float3 Filter(uint2 pixel, float3 point, float3 normal, float roughness, constant ReflectionFrame& frame,
              texture2d<float, access::read> depth, texture2d<float, access::read> normals,
              texture2d<float, access::read> previous, texture2d<float, access::read> specular,
              texture2d<float, access::read> diffuse, texture2d<float, access::read> ambient)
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
    float3 sum = 0, centerF0 = ReceiverF0(pixel, frame, specular, diffuse, ambient);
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
        float dz = dot(position - point, frame.CameraForward.xyz) / sigma, dr = (r - roughness) / RoughnessSigma;
        float3 df = (ReceiverF0(uint2(q), frame, specular, diffuse, ambient) - centerF0) / ReflectanceSigma;
        float weight =
            exp(-float(offset * offset) / (2 * SpatialSigma * SpatialSigma) - (dz * dz + dr * dr + dot(df, df)) / 2) *
            pow(saturate(dot(normal, n)), NormalPower);
        sum += previous.read(uint2(q)).rgb * weight;
        total += weight;
    }
    return sum / max(total, MinimumWeight);
}
fragment float4 PSMain(
    ScreenVertex input [[stage_in]], constant ReflectionFrame& frame [[buffer(0)]],
    device const BvhNode* nodes [[buffer(1)]], device const Triangle* triangles [[buffer(2)]],
    device const CoverageMaterial* coverage [[buffer(3)]], device const float* alphaTexels [[buffer(4)]],
    device const Surface* surfaces [[buffer(5)]], device const MaterialRecord* materials [[buffer(6)]],
    device const float4* colorTexels [[buffer(7)]], device const LightRecord* lights [[buffer(8)]],
    texture2d<float, access::read> depth [[texture(0)]], texture2d<float, access::read> normals [[texture(1)]],
    texture2d<float, access::read> specular [[texture(2)]], texture2d<float, access::read> diffuse [[texture(3)]],
    texture2d<float, access::read> ambient [[texture(4)]], texture2d<float, access::read> previous [[texture(5)]],
    texture2d<float, access::read> opaque [[texture(6)]], texture2d<float, access::read> CoatSheenImage [[texture(7)]],
    texture2d<float, access::read> AnisotropyImage [[texture(8)]])
{
    uint2 pixel = uint2(input.Position.xy);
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
    if (frame.Trace.z <= 0 || roughness >= frame.Trace.w)
    {
        return float4(0);
    }
    float3 value;
    if (frame.Options.x == TraceStage)
    {
        RayContext context{&frame, nodes, triangles, coverage, alphaTexels, surfaces, materials, colorTexels, lights};
        value = Estimate(pixel, point, normal, roughness, context, specular, diffuse, ambient, depth, normals, opaque,
                         CoatSheenImage.read(pixel), AnisotropyImage.read(pixel));
    }
    else
    {
        value = Filter(pixel, point, normal, roughness, frame, depth, normals, previous, specular, diffuse, ambient);
    }
    if (frame.Options.x == VerticalStage)
    {
        value = min(value, max(float3(HalfMaximum - HalfSpacing) - opaque.read(pixel).rgb, float3(0)));
    }
    return float4(value, 0);
}
