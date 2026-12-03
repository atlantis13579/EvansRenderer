// Hybrid primary rasterization and stochastic screen/scene reflections.
// Screen radiance and scene-hit lighting share one sampled GGX direction.
// https://gpuopen.com/fidelityfx-hybrid-reflections/
// DX11 single-bounce scene reflections. The trace owns closest-hit material
// shading and direct-light visibility; failed screen and scene queries return black.
// GGX VNDF: Heitz, JCGT 2018, https://jcgt.org/published/0007/04/01/ .
// Ray-aligned triangle edges: Woop et al., JCGT 2013,
// https://jcgt.org/published/0002/01/05/ . FP32 edge bands are conservative.
cbuffer RayReflectionParameters : register(b0)
{
    row_major float4x4 InverseViewProjection;
    float4 Viewport, Trace, CameraForward, Ambient, Material;
    uint4 SceneCounts, ShadingCounts, Options, Lighting;
    row_major float4x4 ViewProjection;
    float4 ScreenTrace;  // World thickness, pixel stride, edge fade pixels, reserved.
    uint4 HybridOptions; // Screen tracing, scene fallback, maximum screen steps, reserved.
};
Texture2D<float> SceneDepth : register(t0);
Texture2D<float4> NormalRoughness : register(t1), SpecularShininess : register(t2), DiffuseOpacity : register(t3);
Texture2D<float4> AmbientMetallic : register(t4), PreviousRadiance : register(t5), SceneColor : register(t6);
Texture2D<float4> CoatSheenImage : register(t7);
Texture2D<float4> AnisotropyImage : register(t8);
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
StructuredBuffer<Node> Nodes : register(t9);
StructuredBuffer<Triangle> Triangles : register(t10);
StructuredBuffer<CoverageMaterial> CoverageMaterials : register(t11);
StructuredBuffer<float> AlphaTexels : register(t12);
StructuredBuffer<Surface> Surfaces : register(t13);
StructuredBuffer<SurfaceMaterial> SurfaceMaterials : register(t14);
StructuredBuffer<float4> ColorTexels : register(t15);
StructuredBuffer<Light> Lights : register(t16);
// Ray hits retain the Toon palette, shallow normals and colored light ramp.
static const float ToonShadingModel = 4.0;
static const float ToonAlbedoExponent = 0.8;
static const float ToonPaletteSteps = 16.0;
static const float ToonColorSaturation = 1.12;
static const float ToonNormalStrength = 0.12;
static const float ToonLightScale = 0.45;
static const float ToonBandSoftness = 0.4;
static const float ToonShadowFloor = 0.18;
static const float ToonHighlightThreshold = 0.8;
static const float ToonHighlightStrength = 0.18;
static const float3 ToonLuma = float3(0.2126, 0.7152, 0.0722);
static const float3 ToonCoolShadow = float3(0.56, 0.68, 1.0);
static const float3 ToonWarmLight = float3(1.0, 0.94, 0.82);
float3 ToonAlbedo(float3 color, float model)
{
    if (model != ToonShadingModel)
    {
        return color;
    }
    float3 paint = pow(saturate(color), ToonAlbedoExponent);
    paint = floor(paint * ToonPaletteSteps + 0.5) / ToonPaletteSteps;
    return saturate(lerp(dot(paint, ToonLuma).xxx, paint, ToonColorSaturation));
}
float3 ToonResponse(float cosine, float bands)
{
    float angularBand = saturate(cosine) * bands;
    float transition = smoothstep(1.0 - ToonBandSoftness, 1.0, frac(angularBand));
    float level = min(floor(angularBand) + transition, bands - 1.0) / (bands - 1.0);
    return lerp(ToonCoolShadow, ToonWarmLight, level) * lerp(ToonShadowFloor, 1.0, level) * ToonLightScale;
}
float ToonHighlight(float value)
{
    return step(ToonHighlightThreshold, value) * ToonHighlightStrength;
}

static const uint TracePass = 0, HorizontalPass = 1, VerticalPass = 2, CompositePass = 3, PBRModel = 3, ToonModel = 4;
static const uint FlatNormals = 1, ShadowCaster = 1, DirectionalLight = 0, PointLight = 1, LegacyAreaAxis = 2;
static const float Pi = 3.141592653589793, GoldenFraction = (3 - sqrt(5.0)) / 2;
static const float PixelCenter = 0.5, InteriorDepth = 0.5, EmptyDepth = 1, MinimumW = 1e-7, MinimumSquared = 1e-16;
static const float Binary32Epsilon = 1.1920928955078125e-7, EdgeError = 3 * Binary32Epsilon / (1 - 3 * Binary32Epsilon);
static const float TangentEpsilon = 1e-8, ParallelAxis = 0.999, MinimumAlpha = 0.0025, MinimumCosine = 1e-6;
static const float DielectricF0 = 0.04, SchlickPower = 5, LightDistanceFloor = 0.01;
static const float ReflectanceSigma = 0.05;
static const float HalfMaximum = 65504, HalfSpacing = 32, SpatialSigma = 1.5, NormalPower = 32, RoughnessSigma = 0.1;
static const float DepthBiasScale = 4, DepthFootprintScale = 2, MinimumFilterDepth = 1e-5, MinimumWeight = 1e-7;
static const int FilterRadius = 2;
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
#include "SceneRayQuery.hlsli"
#include "MaterialTangent.hlsli"

#define EVANS_SHEEN_ATLAS ColorTexels
#include "LayeredMaterial.hlsli"
#undef EVANS_SHEEN_ATLAS

#include "MaterialSampling.hlsli"

struct HitSurface
{
    float3 Position, Normal, Geometric, Diffuse, Specular, Emission, AmbientColor;
    float Shininess;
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
    float3 normal = (Options.w & FlatNormals)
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
            if (float(Options.z) == ToonShadingModel)
            {
                mapped = lerp(float3(0.0, 0.0, 1.0), mapped, ToonNormalStrength);
            }
            normal = Unit(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
        }
    }
    result.Normal = normal;
    result.Diffuse = ToonAlbedo(
        max((s.ColorA.rgb * w.x + s.ColorB.rgb * w.y + s.ColorC.rgb * w.z) * m.Base.rgb * TextureRGB(m.Diffuse, uv), 0),
        float(Options.z));
    result.Specular = m.Specular.rgb;
    result.Shininess = m.Specular.w;
    result.Emission = m.Emission.rgb;
    result.AmbientColor = m.AmbientColor.rgb;
    result.CoatSheen = m.CoatSheen;
    result.Anisotropy =
        PackSurfaceAnisotropy(result.Normal, edgeB, edgeC, t.UVAB.zw - t.UVAB.xy, t.UVC.xy - t.UVAB.xy, m.Anisotropy);
    return result;
}
float3 Fresnel(float3 f0, float cosine)
{
    return f0 + (1 - f0) * pow(1 - saturate(cosine), SchlickPower);
}
float SmithG1(float cosine, float alpha)
{
    return 2 * cosine / max(cosine + sqrt(alpha * alpha + (1 - alpha * alpha) * cosine * cosine), MinimumCosine);
}
float3 BrdfCosine(HitSurface surface, float3 view, float3 direction)
{
    float nl = dot(surface.Normal, direction), nv = dot(surface.Normal, view);
    if (nl <= 0 || nv <= 0)
    {
        return 0;
    }
    float3 halfVector = Unit(view + direction, surface.Normal);
    float nh = saturate(dot(surface.Normal, halfVector));
    if (Options.z != PBRModel)
    {
        float highlight = pow(nh, surface.Shininess);
        if (Options.z == ToonModel)
        {
            return surface.Diffuse * ToonResponse(max(nl, 0.0), Material.z) +
                   surface.Specular * ToonHighlight(highlight);
        }
        return surface.Diffuse * nl + surface.Specular * highlight;
    }
    float3 albedo = clamp(surface.Diffuse, 0.0, 1.0), f0 = lerp(float3(0.04, 0.04, 0.04), albedo, Material.y);
    LobeResponse lobes = EvaluateSurfaceLobes(surface.Normal, view, direction, albedo, f0, Material.x, Material.y,
                                              surface.CoatSheen, surface.Anisotropy);
    return (lobes.Diffuse * albedo + lobes.Specular) * nl;
}
float3 LitSample(HitSurface surface, float3 view, float3 emitter, float3 emitted, float3 emitterNormal, float weight,
                 bool directional, bool area, bool castsShadow, float range)
{
    float3 offset = directional ? emitter * CameraForward.w : emitter - surface.Position;
    float squared = dot(offset, offset);
    if (!(squared > MinimumSquared))
    {
        return 0;
    }
    float distance = sqrt(squared);
    float3 direction = offset / distance;
    float attenuation = 1;
    if (!directional)
    {
        float window = 1;
        // Keep the denominator defined in FXC's specialized unbounded-light path.
        if (range > 0)
        {
            float ratio = distance / (range > 0 ? range : 1);
            window = saturate(1 - ratio * ratio * ratio * ratio);
            window *= window;
        }
        attenuation =
            weight * window * (area ? max(dot(emitterNormal, -direction), 0) : 1) / max(squared, LightDistanceFloor);
    }
    float3 value = BrdfCosine(surface, view, direction) * emitted * attenuation;
    if (!any(value > 0))
    {
        return 0;
    }
    if (Lighting.x && castsShadow)
    {
        float3 origin =
            surface.Position + surface.Geometric * (dot(surface.Geometric, direction) >= 0 ? Trace.y : -Trace.y);
        float3 segment = surface.Position + offset - origin;
        float length = sqrt(dot(segment, segment));
        Hit blocker;
        if (length > Trace.y && TraceScene(origin, segment / length, length - Trace.y, true, blocker))
        {
            return 0;
        }
    }
    return value;
}
float3 Shade(HitSurface surface, float3 view)
{
    float diffuseFraction = Options.z == PBRModel ? 1 - Material.y : 1;
    float3 result =
        surface.Emission + surface.Diffuse * max(surface.AmbientColor, 0) * max(Ambient.rgb, 0) * diffuseFraction;
    [loop] for (uint index = 0; index < ShadingCounts.w; ++index)
    {
        Light light = Lights[index];
        uint type = uint(light.PositionType.w);
        float3 emitted = max(light.ColorShadow.rgb, 0) * max(light.DirectionIntensity.w, 0);
        emitted *= SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                  light.PositionType.xyz - surface.Position, light.Area.xy);
        if (!any(emitted > 0))
        {
            continue;
        }
        bool shadows = light.ColorShadow.w > 0;
        if (type == DirectionalLight)
        {
            result += LitSample(surface, view, Unit(light.DirectionIntensity.xyz, float3(0, 1, 0)), emitted, 0, 1, true,
                                false, shadows, 0);
        }
        else if ((type == PointLight || int(type) == 3))
        {
            result +=
                LitSample(surface, view, light.PositionType.xyz, emitted, 0, 1, false, false, shadows, light.Area.z);
        }
        else
        {
            float3 normal = Unit(light.DirectionIntensity.xyz, float3(0, -1, 0));
            float3 helper = abs(normal.y) < ParallelAxis ? float3(0, 1, 0) : float3(1, 0, 0);
            float3 tangent = Unit(cross(helper, normal), float3(1, 0, 0)), bitangent = cross(normal, tangent);
            uint axis = light.Area.w > 0 ? uint(light.Area.w) : LegacyAreaAxis;
            float measure = light.Area.w > 0 ? abs(light.Area.x * light.Area.y) : 1;
            [loop] for (uint y = 0; y < axis; ++y)[loop] for (uint x = 0; x < axis; ++x)
            {
                float2 uv = (float2(x, y) + PixelCenter) / axis - PixelCenter;
                float3 emitter =
                    light.PositionType.xyz + tangent * (uv.x * light.Area.x) + bitangent * (uv.y * light.Area.y);
                result += LitSample(surface, view, emitter, emitted, normal, measure / (axis * axis), false, true,
                                    shadows, light.Area.z);
            }
        }
    }
    return min(max(result, 0), HalfMaximum - HalfSpacing);
}
bool Unproject(float2 uv, float depth, out float3 surfacePoint)
{
    float4 h = mul(InverseViewProjection, float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1));
    surfacePoint = 0;
    if (!(abs(h.w) > MinimumW))
    {
        return false;
    }
    surfacePoint = h.xyz / h.w;
    return all(isfinite(surfacePoint));
}
bool Receiver(int2 pixel, out float3 surfacePoint, out float3 normal, out float roughness)
{
    surfacePoint = normal = 0;
    float4 n = NormalRoughness.Load(int3(pixel, 0));
    roughness = n.w;
    float depth = SceneDepth.Load(int3(pixel, 0));
    float lengthSquared = dot(n.xyz, n.xyz);
    if (!(depth < EmptyDepth && roughness >= 0 && lengthSquared > MinimumSquared && isfinite(lengthSquared)))
    {
        return false;
    }
    normal = n.xyz * rsqrt(lengthSquared);
    return Unproject((float2(pixel) + PixelCenter) * Viewport.zw, depth, surfacePoint);
}
float3 VisibleNormal(float3 view, float alpha, float2 random)
{
    float3 stretched = Unit(float3(view.xy * alpha, view.z), float3(0, 0, 1));
    float3 tangent = Unit(float3(-stretched.y, stretched.x, 0), float3(1, 0, 0)), bitangent = cross(stretched, tangent);
    float radius = sqrt(random.x), angle = 2 * Pi * random.y;
    float x = radius * cos(angle), y = radius * sin(angle), blend = (1 + stretched.z) / 2;
    y = (1 - blend) * sqrt(max(0, 1 - x * x)) + blend * y;
    float3 hemisphere = tangent * x + bitangent * y + stretched * sqrt(max(0, 1 - x * x - y * y));
    return Unit(float3(hemisphere.xy * alpha, max(hemisphere.z, 0)), float3(0, 0, 1));
}
float3 ReceiverF0(int2 pixel)
{
    float3 result = saturate(SpecularShininess.Load(int3(pixel, 0)).rgb);
    if (Options.z == PBRModel)
    {
        result = lerp(DielectricF0.xxx, saturate(DiffuseOpacity.Load(int3(pixel, 0)).rgb),
                      saturate(AmbientMetallic.Load(int3(pixel, 0)).w));
    }
    return result;
}
static const float ScreenSelfPixels = 2, ScreenIntersectionEpsilon = 1e-7, ScreenDistanceFadeStart = 0.8;
bool ScreenPlane(float a, float b, inout float first, inout float last)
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
            first = max(first, t);
        }
        else
        {
            last = min(last, t);
        }
    }
    return first < last;
}
bool ScreenSegment(inout float3 a, inout float3 b)
{
    float4 p = mul(ViewProjection, float4(a, 1)), q = mul(ViewProjection, float4(b, 1));
    if (!all(isfinite(p)) || !all(isfinite(q)))
    {
        return false;
    }
    float first = 0, last = 1;
    if (!ScreenPlane(p.w - MinimumW, q.w - MinimumW, first, last) || !ScreenPlane(p.w + p.x, q.w + q.x, first, last) ||
        !ScreenPlane(p.w - p.x, q.w - q.x, first, last) || !ScreenPlane(p.w + p.y, q.w + q.y, first, last) ||
        !ScreenPlane(p.w - p.y, q.w - q.y, first, last) || !ScreenPlane(p.z, q.z, first, last) ||
        !ScreenPlane(p.w - p.z, q.w - q.z, first, last))
    {
        return false;
    }
    float3 extent = b - a;
    b = a + extent * last;
    a += extent * first;
    return true;
}
bool ScreenSurface(int2 pixel, out float3 position, out float3 normal, out float3 cameraRay)
{
    position = normal = cameraRay = 0;
    if (any(pixel < 0) || any(pixel >= int2(Viewport.xy)))
    {
        return false;
    }
    float roughness;
    if (!Receiver(pixel, position, normal, roughness))
    {
        return false;
    }
    float2 uv = (float2(pixel) + PixelCenter) * Viewport.zw;
    float3 nearPoint, interior;
    if (!Unproject(uv, 0, nearPoint) || !Unproject(uv, InteriorDepth, interior))
    {
        return false;
    }
    cameraRay = Unit(interior - nearPoint, 0);
    return dot(cameraRay, cameraRay) > 0;
}
float3 CameraRadiance(float2 uv)
{
    float2 texel = uv * Viewport.xy - PixelCenter, blend = frac(texel);
    int2 p = int2(floor(texel)), last = int2(Viewport.xy) - 1;
    float3 a = SceneColor.Load(int3(clamp(p, 0, last), 0)).rgb,
           b = SceneColor.Load(int3(clamp(p + int2(1, 0), 0, last), 0)).rgb;
    float3 c = SceneColor.Load(int3(clamp(p + int2(0, 1), 0, last), 0)).rgb,
           d = SceneColor.Load(int3(clamp(p + 1, 0, last), 0)).rgb;
    return max(lerp(lerp(a, b, blend.x), lerp(c, d, blend.x), blend.y), 0);
}
float ScreenRadiance(float3 origin, float3 direction, out float3 incoming)
{
    incoming = 0;
    if (HybridOptions.x == 0u)
    {
        return 0;
    }
    float3 start = origin, end = origin + direction * Trace.x;
    if (!ScreenSegment(start, end))
    {
        return 0;
    }
    float4 a = mul(ViewProjection, float4(start, 1)), b = mul(ViewProjection, float4(end, 1));
    float ka = rcp(a.w), kb = rcp(b.w);
    float3 qa = start * ka, qb = end * kb;
    float2 pa = (a.xy * ka * float2(0.5, -0.5) + PixelCenter) * Viewport.xy;
    float2 pb = (b.xy * kb * float2(0.5, -0.5) + PixelCenter) * Viewport.xy;
    float major = max(abs(pb.x - pa.x), abs(pb.y - pa.y));
    if (major <= ScreenSelfPixels)
    {
        return 0;
    }
    float stride = ScreenTrace.y / major, first = ScreenSelfPixels / major;
    // Perspective DDA follows McGuire and Mara (2014). A refined texel must
    // agree with the same world-space slab before camera radiance is trusted.
    [loop] for (uint step = 0; step < HybridOptions.z; ++step)
    {
        float lo = first + step * stride;
        if (lo >= 1)
        {
            break;
        }
        float hi = min(lo + stride, 1), mid = (lo + hi) / 2;
        int2 pixel = int2(floor(lerp(pa, pb, mid)));
        float3 surface, n, cameraRay;
        if (!ScreenSurface(pixel, surface, n, cameraRay) || dot(n, -direction) <= 0)
        {
            continue;
        }
        float da = dot(qa - surface * ka, cameraRay), db = dot(qb - surface * kb, cameraRay);
        float za = lerp(da, db, lo) / lerp(ka, kb, lo), zb = lerp(da, db, hi) / lerp(ka, kb, hi);
        if (max(za, zb) < 0 || min(za, zb) > ScreenTrace.x)
        {
            continue;
        }
        float slope = db - da, t = abs(slope) > ScreenIntersectionEpsilon ? -da / slope : mid;
        t = clamp(t, lo, hi);
        float2 hitPixel = lerp(pa, pb, t);
        int2 refined = int2(floor(hitPixel));
        if (!ScreenSurface(refined, surface, n, cameraRay) || dot(n, -direction) <= 0)
        {
            continue;
        }
        float3 hit = lerp(qa, qb, t) / lerp(ka, kb, t);
        float separation = dot(hit - surface, cameraRay);
        if (separation < -ScreenIntersectionEpsilon || separation > ScreenTrace.x)
        {
            continue;
        }
        float2 uv = hitPixel * Viewport.zw, edge = min(uv, 1 - uv) * Viewport.xy;
        float confidence = ScreenTrace.z > 0 ? saturate(min(edge.x, edge.y) / ScreenTrace.z) : 1;
        confidence *= 1 - smoothstep(Trace.x * ScreenDistanceFadeStart, Trace.x, length(hit - origin));
        incoming = CameraRadiance(uv);
        return confidence;
    }
    return 0;
}
float3 Estimate(int2 pixel, float3 surfacePoint, float3 normal, float roughness)
{
    float4 receiverCoat = CoatSheenImage.Load(int3(pixel, 0)),
           receiverAnisotropy = AnisotropyImage.Load(int3(pixel, 0));
    bool layeredReceiver = Options.z == PBRModel;
    float3 lobeAlbedo = clamp(DiffuseOpacity.Load(int3(pixel, 0)).rgb, 0.0, 1.0),
           lobeProbability = RayLobeProbabilities(1.0, receiverCoat);
    float lobeMetal = clamp(AmbientMetallic.Load(int3(pixel, 0)).a, 0.0, 1.0);
    if (Trace.z <= 0 ||
        (roughness >= Trace.w && (!layeredReceiver || ((receiverCoat.x <= 0.0 || receiverCoat.y >= Trace.w) &&
                                                       (receiverCoat.z <= 0.0 || receiverCoat.w >= Trace.w)))))
    {
        return 0;
    }
    float2 uv = (float2(pixel) + PixelCenter) * Viewport.zw;
    float3 nearPoint, interior;
    if (!Unproject(uv, 0, nearPoint) || !Unproject(uv, InteriorDepth, interior))
    {
        return 0;
    }
    float3 view = Unit(nearPoint - interior, 0);
    float nv = dot(normal, view);
    if (nv <= 0)
    {
        return 0;
    }
    float3 helper = abs(normal.x) < abs(normal.y) ? float3(1, 0, 0) : float3(0, 1, 0);
    float3 tangent = Unit(cross(helper, normal), float3(1, 0, 0)), bitangent = cross(normal, tangent);
    float3 localView = float3(dot(view, tangent), dot(view, bitangent), nv);
    float3 f0 = ReceiverF0(pixel);
    float alpha = max(roughness * roughness, MinimumAlpha),
          rotation = frac(dot(float2(pixel) + PixelCenter, float2(sqrt(2.0), sqrt(3.0))));
    float3 sum = 0, origin = surfacePoint + normal * Trace.y;
    [loop] for (uint index = 0; index < Options.y; ++index)
    {
        float2 random = float2((index + PixelCenter) / Options.y, frac(rotation + GoldenFraction * index));
        random = frac(random + float(Lighting.z) * float2(0.754877666, 0.569840291));
        float3 sampled = VisibleNormal(localView, alpha, random),
               halfVector = tangent * sampled.x + bitangent * sampled.y + normal * sampled.z;
        float3 direction = Unit(reflect(-view, halfVector), normal);
        if (layeredReceiver)
        {
            float lobeChoice = frac((float(index) + 0.5) * 0.41421356237 + rotation + float(Lighting.z) * 0.438579021);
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
            LobeResponse lobes = EvaluateSurfaceLobes(normal, view, direction, lobeAlbedo, f0, roughness, lobeMetal,
                                                      receiverCoat, receiverAnisotropy);
            receiverWeight = lobes.Specular * (nl / max(lobePdf, 1.0e-12));
        }
        float3 screen;
        float confidence = ScreenRadiance(origin, direction, screen), fallbackWeight = 1 - confidence;
        float3 incoming = screen * confidence;
        [branch] if (fallbackWeight > 0 && HybridOptions.y != 0u)
        {
            Hit hit;
            if (TraceScene(origin, direction, Trace.x, false, hit))
            {
                incoming += Shade(ReadHit(hit, origin, direction), -direction) * fallbackWeight;
            }
        }
        // Separable Smith G2/G1 cancels to G1(wi) under VNDF sampling.
        sum += incoming * receiverWeight;
    }
    return min(sum * (Trace.z / Options.y), HalfMaximum - HalfSpacing);
}
float3 Filter(int2 pixel, float3 surfacePoint, float3 normal, float roughness)
{
    int2 axis = Options.x == HorizontalPass ? int2(1, 0) : int2(0, 1);
    float3 adjacent;
    float depth = SceneDepth.Load(int3(pixel, 0));
    if (!Unproject((float2(pixel + axis) + PixelCenter) * Viewport.zw, depth, adjacent))
    {
        adjacent = surfacePoint;
    }
    float sigma =
        max(max(Trace.y * DepthBiasScale, length(adjacent - surfacePoint) * DepthFootprintScale), MinimumFilterDepth);
    float3 sum = 0, centerF0 = ReceiverF0(pixel);
    float weights = 0;
    [unroll] for (int offset = -FilterRadius; offset <= FilterRadius; ++offset)
    {
        int2 q = pixel + axis * offset;
        if (any(q < 0) || any(q >= int2(Viewport.xy)))
        {
            continue;
        }
        float3 other, n;
        float r;
        if (!Receiver(q, other, n, r))
        {
            continue;
        }
        float dz = dot(other - surfacePoint, CameraForward.xyz) / sigma, dr = (r - roughness) / RoughnessSigma;
        float3 df = (ReceiverF0(q) - centerF0) / ReflectanceSigma;
        float weight =
            exp(-offset * offset / (2 * SpatialSigma * SpatialSigma) - (dz * dz + dr * dr + dot(df, df)) / 2) *
            pow(saturate(dot(normal, n)), NormalPower);
        sum += PreviousRadiance.Load(int3(q, 0)).rgb * weight;
        weights += weight;
    }
    return sum / max(weights, MinimumWeight);
}
float4 PSMain(ScreenVertex input) : SV_TARGET
{
    int2 pixel = int2(input.Position.xy);
    if (Options.x == CompositePass)
    {
        return float4(PreviousRadiance.Load(int3(pixel, 0)).rgb, 0);
    }
    float3 surfacePoint, normal;
    float roughness;
    // Keep BVH loops behind a real branch: background normals are invalid rays.
    [branch] if (!Receiver(pixel, surfacePoint, normal, roughness)) return 0;
    [branch] if (Trace.z <= 0 || roughness >= Trace.w) return 0;
    float3 value;
    [branch] if (Options.x == TracePass) value = Estimate(pixel, surfacePoint, normal, roughness);
    else value = Filter(pixel, surfacePoint, normal, roughness);
    if (Options.x == VerticalPass)
    {
        value = min(value, max(HalfMaximum - HalfSpacing - SceneColor.Load(int3(pixel, 0)).rgb, 0));
    }
    return float4(value, 0);
}
