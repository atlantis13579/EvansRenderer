// DX11 bounded diffuse GI: cosine-weighted scene paths, explicit secondary
// lighting, two depth/normal/albedo-aware filters and RGB-only composition.
// Bounces exclude recursive ambient and stop at the configured transport depth.
// PBRT 4e: https://pbr-book.org/4ed/Reflection_Models/Diffuse_Reflection
// https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Simple_Path_Tracer
// Conservative FP32 triangle edges: Woop et al., JCGT 2013,
// https://jcgt.org/published/0002/01/05/ .
cbuffer RayGIParameters : register(b0)
{
    row_major float4x4 InverseViewProjection;
    float4 Viewport, Trace, CameraForward, Reserved, Material;
    uint4 SceneCounts, ShadingCounts, Options, Lighting;
    float4 DDGIOrigin, DDGISpacing, DDGIEnvironment, DDGIRelocation;
    uint4 DDGIGrid, DDGIUpdate, DDGIAtlas;
};
Texture2D<float> SceneDepth : register(t0);
Texture2D<float4> NormalRoughness : register(t1), DiffuseOpacity : register(t2);
Texture2D<float4> AmbientMetallic : register(t3), PreviousRadiance : register(t4), SceneColor : register(t5);
Texture2D<float4> CoatSheenImage : register(t6);
Texture2D<float4> AnisotropyImage : register(t7);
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
StructuredBuffer<Node> Nodes : register(t8);
StructuredBuffer<Triangle> Triangles : register(t9);
StructuredBuffer<CoverageMaterial> CoverageMaterials : register(t10);
StructuredBuffer<float> AlphaTexels : register(t11);
StructuredBuffer<Surface> Surfaces : register(t12);
StructuredBuffer<SurfaceMaterial> SurfaceMaterials : register(t13);
StructuredBuffer<float4> ColorTexels : register(t14);
StructuredBuffer<Light> Lights : register(t15);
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
static const float PixelCenter = 0.5, EmptyDepth = 1, MinimumW = 1e-7, MinimumSquared = 1e-16;
static const float Binary32Epsilon = 1.1920928955078125e-7, EdgeError = 3 * Binary32Epsilon / (1 - 3 * Binary32Epsilon);
static const float TangentEpsilon = 1e-8, ParallelAxis = 0.999, MinimumAlpha = 0.0025, MinimumCosine = 1e-6;
static const float DielectricF0 = 0.04, SchlickPower = 5, LightDistanceFloor = 0.01;
static const float ReflectanceSigma = 0.05;
static const float HalfMaximum = 65504, HalfSpacing = 32, SpatialSigma = 1.5, NormalPower = 32;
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
    float3 result = surface.Emission;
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
// Stratified disk radii and irrational rotations decorrelate path dimensions.
float2 DiffuseSequence(int2 pixel, uint sampleIndex, uint bounce)
{
    float rotation = frac(dot(float2(pixel) + PixelCenter, float2(sqrt(2.0), sqrt(3.0))));
    return frac(float(Lighting.z) * float2(0.754877666, 0.569840291) +
                float2((sampleIndex + PixelCenter) / Options.y, rotation + GoldenFraction * sampleIndex) +
                bounce * float2(sqrt(5.0), sqrt(7.0)));
}
float3 CosineDirection(float3 normal, float2 xi)
{
    float3 helper = abs(normal.x) < abs(normal.y) ? float3(1, 0, 0) : float3(0, 1, 0);
    float3 tangent = Unit(cross(helper, normal), float3(1, 0, 0)), bitangent = cross(normal, tangent);
    float radius = sqrt(xi.x), angle = 2 * Pi * xi.y;
    return Unit(tangent * (radius * cos(angle)) + bitangent * (radius * sin(angle)) + normal * sqrt(1 - xi.x), normal);
}
float3 DiffuseWeight(float3 color, float metallic)
{
    float3 result = saturate(color);
    if (Options.z == PBRModel)
    {
        result *= (1 - saturate(metallic)) * (1 - DielectricF0);
    }
    return result;
}
float3 ReceiverDiffuse(int2 pixel)
{
    return DiffuseWeight(DiffuseOpacity.Load(int3(pixel, 0)).rgb, AmbientMetallic.Load(int3(pixel, 0)).w);
}
float3 Estimate(int2 pixel, float3 surfacePoint, float3 normal)
{
    float4 receiverCoat = CoatSheenImage.Load(int3(pixel, 0)),
           receiverAnisotropy = AnisotropyImage.Load(int3(pixel, 0));
    float receiverRoughness = NormalRoughness.Load(int3(pixel, 0)).a;
    bool layeredReceiver = Options.z == PBRModel;
    float3 receiverAlbedo = clamp(DiffuseOpacity.Load(int3(pixel, 0)).rgb, 0.0, 1.0), receiverView = normal, lobeNear,
           lobeInterior;
    float receiverMetal = clamp(AmbientMetallic.Load(int3(pixel, 0)).a, 0.0, 1.0);
    float2 lobeUV = (float2(pixel) + 0.5) * Viewport.zw;
    if (Unproject(lobeUV, 0.0, lobeNear) && Unproject(lobeUV, 0.5, lobeInterior))
    {
        receiverView = LobeUnit(lobeNear - lobeInterior, normal);
    }
    float3 receiver = ReceiverDiffuse(pixel);
    if (!any(receiver > 0))
    {
        return 0;
    }
    float3 sum = 0;
    [loop] for (uint sampleIndex = 0; sampleIndex < Options.y; ++sampleIndex)
    {
        float3 throughput = receiver, origin = surfacePoint + normal * Trace.y;
        float3 direction = CosineDirection(normal, DiffuseSequence(pixel, sampleIndex, 0));
        if (layeredReceiver)
        {
            float3 f0 = lerp(float3(0.04, 0.04, 0.04), receiverAlbedo, receiverMetal);
            LobeResponse lobes =
                EvaluateSurfaceLobes(normal, receiverView, direction, receiverAlbedo, f0, receiverRoughness,
                                     receiverMetal, receiverCoat, receiverAnisotropy);
            throughput = lobes.Diffuse * receiverAlbedo * 3.141592653589793;
        }
        [loop] for (uint bounce = 0; bounce < Lighting.y; ++bounce)
        {
            Hit hit;
            if (!TraceScene(origin, direction, Trace.x, false, hit))
            {
                break;
            }
            HitSurface surface = ReadHit(hit, origin, direction);
            sum += throughput * min(Shade(surface, -direction), HalfMaximum - HalfSpacing);
            if (bounce + 1 == Lighting.y)
            {
                break;
            }
            float3 nextDirection = CosineDirection(surface.Normal, DiffuseSequence(pixel, sampleIndex, bounce + 1));
            float3 bounceWeight = DiffuseWeight(surface.Diffuse, Material.y);
            if (layeredReceiver)
            {
                float3 albedo = clamp(surface.Diffuse, 0.0, 1.0),
                       f0 = lerp(float3(0.04, 0.04, 0.04), albedo, Material.y);
                LobeResponse lobes =
                    EvaluateSurfaceLobes(surface.Normal, -direction, nextDirection, albedo, f0, Material.x, Material.y,
                                         surface.CoatSheen, surface.Anisotropy);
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
            origin =
                surface.Position + surface.Geometric * (dot(surface.Geometric, direction) >= 0 ? Trace.y : -Trace.y);
        }
    }
    return min(sum * (Trace.z / Options.y), HalfMaximum - HalfSpacing);
}
float3 Filter(int2 pixel, float3 surfacePoint, float3 normal)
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
    float3 sum = 0, centerDiffuse = ReceiverDiffuse(pixel);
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
        float dz = dot(other - surfacePoint, CameraForward.xyz) / sigma;
        float3 df = (ReceiverDiffuse(q) - centerDiffuse) / ReflectanceSigma;
        float weight = exp(-offset * offset / (2 * SpatialSigma * SpatialSigma) - (dz * dz + dot(df, df)) / 2) *
                       pow(saturate(dot(normal, n)), NormalPower);
        sum += PreviousRadiance.Load(int3(q, 0)).rgb * weight;
        weights += weight;
    }
    return sum / max(weights, MinimumWeight);
}

// Dynamic irradiance fields with directional distance moments (Majercik et al., JCGT 2019).
// Eight interior octahedral texels, a reflected border, and one metadata texel per probe.
int2 DDGIMetadata(uint probe)
{
    return int2(probe % DDGIAtlas.x, DDGIAtlas.y * 2u + probe / DDGIAtlas.x);
}
float4 DDGILoad(int2 pixel)
{
    return PreviousRadiance.Load(int3(pixel, 0));
}
float4 DDGIOld(int2 pixel)
{
    return DDGIRelocation.w > 0.5 ? DDGILoad(pixel) : float4(0, 0, 0, 0);
}
float4 DDGIMeta(uint probe)
{
    return (DDGIRelocation.w > 0.5 || Options.x == 6u) ? DDGILoad(DDGIMetadata(probe)) : float4(0, 0, 0, 0);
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
    if (DDGIRelocation.w < 0.5 && Options.x != 6u)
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
    if (Options.z != 3u)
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
        return float4(DDGIEnvironment.rgb, 1.0);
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
    float3 direct = Shade(surface, -direction);
    float3 indirect = DDGIIrradiance(surface.Position, surface.Normal, -direction);
    float3 reflectance = DDGIDiffuse(surface.Diffuse, Material.y, Material.x, surface.Normal, -direction,
                                     surface.CoatSheen, surface.Anisotropy);
    return float4(
        min(max(direct + indirect * reflectance / 3.14159265359, float3(0, 0, 0)), float3(65000, 65000, 65000)),
        distance);
}
float4 DDGIRayData(uint ray, uint row)
{
    return SceneColor.Load(int3(int(ray), int(row), 0));
}
float4 DDGIIntegrate(int2 pixel)
{
    bool metadata = pixel.y >= int(DDGIAtlas.y * 2u);
    bool moments = !metadata && pixel.y >= int(DDGIAtlas.y);
    uint columns = DDGIAtlas.x / 10u;
    uint2 tilePixel = uint2(uint(pixel.x), uint(pixel.y) % DDGIAtlas.y);
    uint probe = metadata ? uint(pixel.x) + (uint(pixel.y) - DDGIAtlas.y * 2u) * DDGIAtlas.x
                          : tilePixel.x / 10u + tilePixel.y / 10u * columns;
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
    float3 direction = DDGIDecode(int2(tilePixel % 10u));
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
    // A rotating finite ray set can produce large innovations in a static scene.
    // Scene revision changes already lower DDGIOrigin.w; sampling noise must not
    // bypass the configured hysteresis and turn into visible irradiance flashes.
    return lerp(value, old, hysteresis);
}

float4 PSMain(ScreenVertex input) : SV_TARGET
{
    int2 pixel = int2(input.Position.xy);
    if (Options.x == 4u)
    {
        return DDGITrace(pixel);
    }
    if (Options.x == 5u)
    {
        return DDGIIntegrate(pixel);
    }
    if (Options.x == CompositePass)
    {
        return float4(PreviousRadiance.Load(int3(pixel, 0)).rgb, 0);
    }
    float3 surfacePoint, normal;
    float roughness;
    // Keep BVH loops behind a real branch: background normals are invalid rays.
    [branch] if (!Receiver(pixel, surfacePoint, normal, roughness)) return 0;
    [branch] if (Trace.z <= 0) return 0;
    if (Options.x == 6u)
    {
        float3 nearPoint, interior, view = normal;
        if (Unproject((float2(pixel) + 0.5) * Viewport.zw, 0.0, nearPoint) &&
            Unproject((float2(pixel) + 0.5) * Viewport.zw, 0.5, interior))
        {
            view = normalize(nearPoint - interior);
        }
        float3 reflectance =
            DDGIDiffuse(DiffuseOpacity.Load(int3(pixel, 0)).rgb, AmbientMetallic.Load(int3(pixel, 0)).w, roughness,
                        normal, view, CoatSheenImage.Load(int3(pixel, 0)), AnisotropyImage.Load(int3(pixel, 0)));
        float3 value = DDGIIrradiance(surfacePoint, normal, view) * reflectance * (Trace.z / 3.14159265359);
        return float4(
            min(value, max(float3(65000, 65000, 65000) - SceneColor.Load(int3(pixel, 0)).rgb, float3(0, 0, 0))), 0);
    }
    float3 value;
    [branch] if (Options.x == TracePass) value = Estimate(pixel, surfacePoint, normal);
    else value = Filter(pixel, surfacePoint, normal);
    if (Options.x == VerticalPass)
    {
        value = min(value, max(HalfMaximum - HalfSpacing - SceneColor.Load(int3(pixel, 0)).rgb, 0));
    }
    return float4(value, 0);
}
