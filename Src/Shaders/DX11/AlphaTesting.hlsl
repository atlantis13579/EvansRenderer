
#include "TextureSampling.hlsli"

#include "ShadowAtlasReceiver.hlsli"

#include "MaterialTangent.hlsli"

#include "MaterialRoughness.hlsli"

cbuffer LTCLookup : register(b10)
{
    float4 LTCValues[864];
};

#define EVANS_PIXEL_MATERIAL_LOBES 1
#include "LayeredMaterial.hlsli"
#undef EVANS_PIXEL_MATERIAL_LOBES

// Anime environment palette: lift photographic albedo, keep broad form lighting,
// tint the diffuse ramp and limit highlights. These are artistic defaults, not
// a reproduction of Genshin assets. Art direction: Cai, GDC 2021,
// "Genshin Impact: Crafting an Anime Style Open World".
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
static const float3 ToonSkyFill = float3(0.24, 0.29, 0.4);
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
float3 ToonAmbient(float3 albedo, float3 ambient, float model)
{
    return model == ToonShadingModel ? max(ambient, albedo * ToonSkyFill) : ambient;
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

// Integrate a small screen-space footprint in the existing diffuse texture.
// Alpha remains the center sample, preserving foliage and curtain coverage.
static const float ToonTextureRadius = 1.25;
static const int ToonTextureKernelRadius = 1;
static const int ToonTextureKernelWidth = ToonTextureKernelRadius * 2 + 1;
static const float ToonTextureSampleWeight = 1.0 / (ToonTextureKernelWidth * ToonTextureKernelWidth);
float3 ToonTextureColor(Texture2D<float4> image, SamplerState surfaceSampler, float2 uv, float2 uvDx, float2 uvDy,
                        float virtualFlags)
{
    float3 color = 0;
    [unroll] for (int y = -ToonTextureKernelRadius; y <= ToonTextureKernelRadius;
                  ++y)[unroll] for (int x = -ToonTextureKernelRadius; x <= ToonTextureKernelRadius; ++x) color +=
        EVSampleGrad(image, surfaceSampler, uv + ToonTextureRadius * (x * uvDx + y * uvDy), uvDx, uvDy, virtualFlags)
            .rgb;
    return color * ToonTextureSampleWeight;
}

// Alpha testing: vertex alpha, scalar opacity, diffuse alpha and opacity-red
// form one coverage value. Discard below the cutoff before color/depth writes.
// Shadow, visibility and velocity producers retain their own coverage consumers.
// Standalone DX11 source. G-buffer and forward entry points share this
// file's material contract; specialized lighting pipelines own their consumers.
#if defined(EVANS_MATERIAL_GBUFFER)
// Material capture writes attributes; the independent Deferred/Tiled stage lights them.
static const uint MaximumLights = 4u;
static const uint FlatModel = 1u;
static const uint PbrModel = 3u;
static const uint ToonModel = 4u;
static const uint DirectionalLight = 0u;
static const uint PointLight = 1u;
static const float MaximumHalfFloatRadiance = 65504.0f;
static const float NormalLengthEpsilon = 1.0e-12f;
static const float ProjectionEpsilon = 1.0e-7f;
static const float TangentDeterminantEpsilon = 1.0e-10f;
static const float ParallelAxisLimit = 0.999f;
static const float LightDistanceEpsilon = 1.0e-6f;
static const float SrgbThreshold = 0.04045f;
static const float SrgbLinearScale = 12.92f;
static const float SrgbScale = 1.055f;
static const float SrgbOffset = 0.055f;
static const float SrgbGamma = 2.4f;
static const float MinimumRoughness = 0.045f;
static const float UnlitRoughness = -1.0f;
static const float ClearDepth = 1.0f;

struct LightConstants
{
    float4 PositionType;
    float4 DirectionIntensity;
    float4 ColorCastShadows;
    float4 AreaSizePadding;
};
cbuffer DrawConstants : register(b0)
{
    row_major float4x4 World;
    row_major float4x4 NormalWorld;
    row_major float4x4 ViewProjection;
    row_major float4x4 LightViewProjection;
    float4 PipelineColor;
    float4 MaterialDiffuseColor;
    float4 MaterialAmbientColor;
    float4 MaterialSpecularColor;
    float4 MaterialEmissiveColor;
    float4 MaterialParameters;
    float4 AmbientColorStrength;
    float4 CameraLightCount;
    float4 RenderParameters;
    uint4 TextureFlags;
    LightConstants Lights[MaximumLights];
    float4 ShadingParameters;
    float4 CoatSheen, Anisotropy;
};
Texture2D<float4> DiffuseMap : register(t1);
Texture2D<float4> NormalMap : register(t2);
Texture2D<float4> OpacityMap : register(t3);
SamplerState SurfaceSampler : register(s0);

float3 SafeNormal(float3 value, float3 fallback)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > NormalLengthEpsilon ? value * rsqrt(lengthSquared) : fallback;
}
float3 DecodeSRGB(float3 color)
{
    float3 low = color / SrgbLinearScale;
    float3 high = pow((color + SrgbOffset) / SrgbScale, SrgbGamma);
    return float3(color.r <= SrgbThreshold ? low.r : high.r, color.g <= SrgbThreshold ? low.g : high.g,
                  color.b <= SrgbThreshold ? low.b : high.b);
}
struct MeshVertex
{
    float3 Position : POSITION;
    float3 Normal : NORMAL;
    float4 Color : COLOR0;
    float2 TexCoord : TEXCOORD0;
};
struct SurfaceVertex
{
    float4 Position : SV_POSITION;
    float3 WorldPosition : TEXCOORD0;
    float3 Normal : TEXCOORD1;
    float4 Color : COLOR0;
    float2 UV : TEXCOORD2;
};
SurfaceVertex VSMain(MeshVertex input)
{
    SurfaceVertex output;
    float4 world = mul(World, float4(input.Position, 1.0f));
    output.Position = mul(ViewProjection, world);
    output.WorldPosition = world.xyz / max(abs(world.w), ProjectionEpsilon);
    output.Normal = SafeNormal(mul((float3x3)NormalWorld, input.Normal), float3(0.0f, 1.0f, 0.0f));
    output.Color = float4(DecodeSRGB(saturate(input.Color.rgb)), input.Color.a);
    output.UV = float2(input.TexCoord.x, 1.0f - input.TexCoord.y);
    return output;
}
float3 SurfaceNormal(SurfaceVertex input, bool front)
{
    float3 normal = SafeNormal(input.Normal, float3(0.0f, 1.0f, 0.0f));
    float3 dx = ddx(input.WorldPosition);
    float3 dy = ddy(input.WorldPosition);
    if (TextureFlags.w == FlatModel)
    {
        float3 face = SafeNormal(cross(dx, dy), normal);
        normal = dot(face, normal) < 0.0f ? -face : face;
    }
    if (!front)
    {
        normal = -normal;
    }
    if (TextureFlags.w == FlatModel || TextureFlags.y == 0u)
    {
        return normal;
    }
    float2 uvDx = ddx(input.UV);
    float2 uvDy = ddy(input.UV);
    float determinant = uvDx.x * uvDy.y - uvDx.y * uvDy.x;
    if (abs(determinant) < TangentDeterminantEpsilon)
    {
        return normal;
    }
    float3 tangent = (dx * uvDy.y - dy * uvDx.y) / determinant;
    float3 sourceBitangent = (-dx * uvDy.x + dy * uvDx.x) / determinant;
    tangent -= normal * dot(normal, tangent);
    float3 helper = abs(normal.y) < ParallelAxisLimit ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    tangent = SafeNormal(tangent, SafeNormal(cross(helper, normal), float3(1.0f, 0.0f, 0.0f)));
    float handedness = dot(cross(normal, tangent), sourceBitangent) < 0.0f ? -1.0f : 1.0f;
    float3 bitangent = SafeNormal(cross(normal, tangent) * handedness, float3(0.0f, 0.0f, 1.0f));
    float3 mapped = EVSample(NormalMap, SurfaceSampler, input.UV, TextureFlags.y).xyz * 2.0f - 1.0f;
    if (float(TextureFlags.w) == ToonShadingModel)
    {
        mapped = lerp(float3(0.0, 0.0, 1.0), mapped, ToonNormalStrength);
    }
    return SafeNormal(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z, normal);
}
struct MaterialTargets
{
    float4 Diffuse : SV_TARGET0;
    float4 Normal : SV_TARGET1;
    float4 Specular : SV_TARGET2;
    float4 Ambient : SV_TARGET3;
    float4 Emission : SV_TARGET4;

    float4 LobeCoatSheen : SV_TARGET5;
    float4 LobeAnisotropy : SV_TARGET6;
};
MaterialTargets PSMain(SurfaceVertex input, bool front : SV_IsFrontFace)
{
    float4 textureColor = TextureFlags.x != 0u ? EVSample(DiffuseMap, SurfaceSampler, input.UV, TextureFlags.x) : 1.0f;
    if (float(TextureFlags.w) == ToonShadingModel && TextureFlags.x != 0u)
    {
        textureColor.rgb =
            ToonTextureColor(DiffuseMap, SurfaceSampler, input.UV, ddx(input.UV), ddy(input.UV), TextureFlags.x);
    }
    float3 surfaceMap =
        TextureFlags.z != 0 ? EVSample(OpacityMap, SurfaceSampler, input.UV, TextureFlags.z).rgb : float3(1, 1, 1);
    float2 roughnessMetallic = ShadingParameters.xy;
    if ((uint(TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= surfaceMap.gb;
    }
    if (float(TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x, EVSample(NormalMap, SurfaceSampler, input.UV, TextureFlags.y).xyz * 2.0 - 1.0);
    }
    float opacity = surfaceMap.r;
    float alpha = saturate(input.Color.a * MaterialParameters.y * textureColor.a * opacity);
    if (MaterialParameters.z > 0.0f)
    {
        clip(alpha - MaterialParameters.z);
    }
    float3 surface =
        ToonAlbedo(input.Color.rgb * max(PipelineColor.rgb, 0.0f) * max(textureColor.rgb, 0.0f), float(TextureFlags.w));
    float metallic = saturate(roughnessMetallic.y);
    float3 ambient = ToonAmbient(surface * max(MaterialDiffuseColor.rgb, 0.0),
                                 surface * max(MaterialAmbientColor.rgb, 0.0f) * max(AmbientColorStrength.rgb, 0.0f) *
                                     max(AmbientColorStrength.w, 0.0f),
                                 float(TextureFlags.w));
    if (TextureFlags.w == PbrModel)
    {
        ambient *= 1.0f - metallic;
    }
    MaterialTargets output;
    output.Diffuse = float4(clamp(surface * MaterialDiffuseColor.rgb, 0.0f, MaximumHalfFloatRadiance), alpha);
    output.Normal = float4(SurfaceNormal(input, front), clamp(roughnessMetallic.x, MinimumRoughness, 1.0f));
    output.Specular =
        clamp(float4(MaterialSpecularColor.rgb, max(MaterialParameters.x, 1.0f)), 0.0f, MaximumHalfFloatRadiance);
    output.Ambient = float4(clamp(ambient, 0.0f, MaximumHalfFloatRadiance), metallic);
    output.Emission =
        float4(clamp(MaterialEmissiveColor.rgb, 0.0f, MaximumHalfFloatRadiance), saturate(MaterialParameters.w));
    // Rasterize the same triangle depth as the fill; keep a pixel-width edge.
    if (RenderParameters.y > 1.0 && RenderParameters.y < 1.5)
    {
        float3 wireBary = input.Color.rgb;
        float3 wireDx = ddx(wireBary), wireDy = ddy(wireBary);
        float3 wireDistance = wireBary / max(sqrt(wireDx * wireDx + wireDy * wireDy), 1.0e-8);
        if (min(wireDistance.x, min(wireDistance.y, wireDistance.z)) > 0.75)
        {
            discard;
        }
    }
    if (RenderParameters.y > 0.5f)
    {
        output.Normal.w = UnlitRoughness;
        output.Emission.rgb = DecodeSRGB(saturate(PipelineColor.rgb));
    }
    output.LobeCoatSheen = CoatSheen;
    output.LobeAnisotropy = PackSurfaceAnisotropy(output.Normal.xyz, ddx(input.WorldPosition), ddy(input.WorldPosition),
                                                  ddx(input.UV), ddy(input.UV), Anisotropy);
    return output;
}

#else
// Percentage-closer filtering: average visibility comparisons, not depths.
// Reeves, Salesin and Cook, Rendering Antialiased Shadows with Depth Maps (1987).
// Radius, reciprocal tap count and activation arrive in immutable frame controls.
#include "LumenTranslucentReceiver.hlsli"

// Smooth finite support for inverse-square point and rectangle samples.
// Karis' attenuation window; Filament, Punctual lights / Attenuation function.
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

float LightRangeWindow(float3 toEmitter, float radius)
{
    if (radius <= 0.0f)
    {
        return 1.0f;
    }
    if (any(abs(toEmitter) >= radius))
    {
        return 0.0f;
    }
    float3 relative = toEmitter / radius;
    float distanceRatioSquared = dot(relative, relative);
    float window = saturate(1.0f - distanceRatioSquared * distanceRatioSquared);
    return window * window;
}

// Contact visibility is an independent producer. Combine only the selected
// light's direct visibility; primary filters already include artistic strength.
// This algebra applies that strength once: (1-s) + s * mapRaw * contactRaw.
float ReadContact(float4 position, uint sampleIndex)
{
    return 1.0f;
}
float ComposeContact(float primary, float contact)
{
    const float ContactShadowStrength = 0.55f;
    return lerp(1.0f - ContactShadowStrength, primary, contact);
}

// Forward material stage: mapping, coverage, selected surface model and hard-map visibility.
#define MATERIAL_FLAT 1
#define MATERIAL_GOURAUD 2
#define MATERIAL_PBR 3
#define MATERIAL_TOON 4
static const uint LightCapacity = 4, CascadeCapacity = 4, MapCapacity = 5;
static const uint DirectionalLight = 0, PointLight = 1;
static const float Pi = 3.14159265358979323846;
static const float NormalEpsilon = 1.0e-12, ProjectionEpsilon = 1.0e-7;
static const float HalfRadianceLimit = 65504.0, PixelCenter = 0.5;
static const float MaximumMapFraction = 0.25;
static const float SurfaceShadowStrength = 0.55;
static const float MinimumCosine = 0.15, ConstantBias = 0.00035, SlopeBias = 0.00060, MaximumBias = 0.0045;
struct Light
{
    float4 PositionType;
    float4 DirectionIntensity;
    float4 ColorCastShadows;
    float4 AreaSize;
};

cbuffer PCFReceiverConstants : register(b5)
{
    float4 PcfKernel;
};

Texture2D<float> ShadowMap : register(t0);
Texture2D<float> CascadeMaps[CascadeCapacity] : register(t10);
cbuffer CascadedShadowConstants : register(b2)
{
    row_major float4x4 CascadeLightViewProjection[CascadeCapacity];
    float4 CascadeFarDistances, CascadeBlendStarts, CascadeEyeDepthPlane, CascadeParameters, ShadowFiltering;
};
cbuffer DrawConstants : register(b0)
{
    row_major float4x4 World, NormalWorld, ViewProjection, LightViewProjection;
    float4 PipelineColor, MaterialDiffuseColor, MaterialAmbientColor, MaterialSpecularColor, MaterialEmissiveColor;
    float4 MaterialParameters, AmbientColorStrength, CameraLightCount, RenderParameters;
    uint4 TextureFlags;
    Light Lights[LightCapacity];
    float4 ShadingParameters;
    float4 CoatSheen, Anisotropy;
};
Texture2D<float4> DiffuseMap : register(t1);
Texture2D<float4> NormalMap : register(t2);
Texture2D<float4> OpacityMap : register(t3);
SamplerState SurfaceSampler : register(s0);
#include "SurfaceFog.hlsli"
cbuffer WeightedTransparencyConstants : register(b4)
{
    float4 TransparencyWeights;
    uint4 TransparencyOptions;
};

float3 SafeNormal(float3 value, float3 fallback)
{
    float squared = dot(value, value);
    return squared > NormalEpsilon ? value * rsqrt(squared) : fallback;
}
uint2 MapSize(uint map)
{
    uint width = 1, height = 1;
    if (map == 0)
    {
        ShadowMap.GetDimensions(width, height);
    }
    else
    {
        CascadeMaps[0].GetDimensions(width, height);
    }
    return uint2(width, height);
}
float DepthAt(uint map, int2 pixel, uint2 size)
{
    if (map == 0)
    {
        pixel = clamp(pixel, 0, int2(size) - 1);
    }
    if (any(pixel < 0) || any(pixel >= int2(size)))
    {
        return 1;
    }
    // SM5 resource arrays require literal indices. Map zero is the single map.
    if (map == 0)
    {
        return ShadowMap.Load(int3(pixel, 0));
    }
    if (map == 1)
    {
        return CascadeMaps[0].Load(int3(pixel, 0));
    }
    if (map == 2)
    {
        return CascadeMaps[1].Load(int3(pixel, 0));
    }
    if (map == 3)
    {
        return CascadeMaps[2].Load(int3(pixel, 0));
    }
    return CascadeMaps[3].Load(int3(pixel, 0));
}

float FilterComparison(uint map, float2 uv, uint2 size, float receiver)
{
    float2 texel = uv * size - PixelCenter;
    int2 base = int2(floor(texel));
    float2 weight = frac(texel);
    float a = DepthAt(map, base, size) >= receiver;
    float b = DepthAt(map, base + int2(1, 0), size) >= receiver;
    float c = DepthAt(map, base + int2(0, 1), size) >= receiver;
    float d = DepthAt(map, base + int2(1, 1), size) >= receiver;
    return lerp(lerp(a, b, weight.x), lerp(c, d, weight.x), weight.y);
}
float MapVisibility(uint map, float4 clip, float bias)
{
    if (PcfKernel.z < 0.5 || clip.w <= ProjectionEpsilon)
    {
        return 1;
    }
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0) || any(uv > 1) || projected.z < 0 || projected.z > 1)
    {
        return 1;
    }
    uint2 extent = MapSize(map);
    if (PcfKernel.x == 0)
    {
        return DepthAt(map, min(int2(floor(uv * extent)), int2(extent) - 1), extent) >= projected.z - bias;
    }
    int radius = int(PcfKernel.x);
    float visibility = 0;
    [loop] for (int row = -radius; row <= radius; ++row)[loop] for (int column = -radius; column <= radius; ++column)
        visibility += FilterComparison(map, uv + float2(column, row) / float2(extent), extent, projected.z - bias);
    return visibility * PcfKernel.y;
}
float PrimaryVisibility(float3 world, float bias, bool cascades)
{
    float result = 1;
    if (!cascades)
    {
        result = MapVisibility(0, mul(LightViewProjection, float4(world, 1)), bias);
    }
    else
    {
        float eyeDistance = dot(CascadeEyeDepthPlane, float4(world, 1));
        uint count = uint(CascadeParameters.z);
        if (eyeDistance >= CascadeParameters.x && eyeDistance <= CascadeParameters.y)
        {
            uint cascade = 0;
            [loop] while (cascade + 1 < count && eyeDistance > CascadeFarDistances[cascade])++ cascade;
            result = MapVisibility(cascade + 1, mul(CascadeLightViewProjection[cascade], float4(world, 1)), bias);
            float interval = CascadeFarDistances[cascade] - CascadeBlendStarts[cascade];
            if (interval > 0 && eyeDistance >= CascadeBlendStarts[cascade])
            {
                float next = 1;
                if (cascade + 1 < count)
                {
                    next = MapVisibility(cascade + 2, mul(CascadeLightViewProjection[cascade + 1], float4(world, 1)),
                                         bias);
                }
                result = lerp(result, next, saturate((eyeDistance - CascadeBlendStarts[cascade]) / interval));
            }
        }
    }
    return result;
}

float SurfaceVisibility(float3 world, float3 normal, float3 toLight)
{
    float cosine = max(dot(SafeNormal(normal, float3(0, 1, 0)), SafeNormal(toLight, float3(0, 1, 0))), 0);
    float slope = sqrt(max(1 - cosine * cosine, 0)) / max(cosine, MinimumCosine);
    float bias = min(ConstantBias + SlopeBias * slope, MaximumBias);
    float visibility = PrimaryVisibility(world, bias, CascadeParameters.z > 0);
    return 1 - SurfaceShadowStrength * (1 - visibility);
}
struct MaterialSurface
{
    float3 Position, Normal, View, Diffuse, Specular;
    float Roughness, Metallic, Shininess, Bands;
    uint Model;
};
// Separate direct diffuse before screen-space diffusion; ordinary lighting is unchanged.
static const uint DirectDiffuseOutput = 1u;
bool DirectDiffuseOnly()
{
    return false;
}
float3 LightSample(MaterialSurface surface, float3 toLight, float3 radiance)
{
    const float MinimumRoughness = 0.045, DielectricReflectance = 0.04;
    const float BrdfEpsilon = 1.0e-6, DistributionEpsilon = 1.0e-12, FresnelExponent = 5;
    const float MinimumBands = 2;
    const float MaximumBands = 16;
    if (surface.Model <= MATERIAL_FLAT && dot(toLight, toLight) <= NormalEpsilon)
    {
        return 0;
    }
    float3 direction = SafeNormal(toLight, surface.Normal);
    float noL = saturate(dot(surface.Normal, direction));
    float3 halfway = SafeNormal(direction + surface.View, surface.Normal);
    float3 result = 0;
    if (surface.Model == MATERIAL_PBR)
    {
        float noV = saturate(dot(surface.Normal, surface.View));
        if (noL > 0 && noV > 0)
        {
            float noH = saturate(dot(surface.Normal, halfway)), voH = saturate(dot(surface.View, halfway));
            float roughness = clamp(surface.Roughness, MinimumRoughness, 1);
            float alpha = roughness * roughness, alphaSquared = alpha * alpha;
            float denominator = noH * noH * (alphaSquared - 1) + 1;
            float distribution = alphaSquared / max(Pi * denominator * denominator, DistributionEpsilon);
            float smithV = 2 * noV / max(noV + sqrt(alphaSquared + (1 - alphaSquared) * noV * noV), BrdfEpsilon);
            float smithL = 2 * noL / max(noL + sqrt(alphaSquared + (1 - alphaSquared) * noL * noL), BrdfEpsilon);
            float3 f0 = lerp(DielectricReflectance.xxx, saturate(surface.Diffuse), surface.Metallic);
            float3 fresnel = f0 + (1 - f0) * pow(1 - voH, FresnelExponent);
            float3 diffuse = surface.Diffuse * (1 - fresnel) * (1 - surface.Metallic) / Pi;
            float3 specular = distribution * smithV * smithL *
                              (fresnel * MicrofacetEnergyCompensation(f0, noV, roughness)) /
                              max(4 * noV * noL, BrdfEpsilon);
            if (UsesSurfaceLobes())
            {
                LobeResponse layers =
                    EvaluateSurfaceLobes(surface.Normal, surface.View, direction, surface.Diffuse, f0,
                                         surface.Roughness, surface.Metallic, PixelCoatSheen, PixelAnisotropy);
                diffuse = surface.Diffuse * layers.Diffuse;
                specular = layers.Specular;
            }
            result = radiance * noL * (diffuse + (DirectDiffuseOnly() ? 0.0 : specular));
        }
    }
    else
    {
        float specular = noL > 0 ? pow(saturate(dot(surface.Normal, halfway)), max(surface.Shininess, 1)) : 0;
        if (surface.Model == MATERIAL_TOON)
        {
            float bands = clamp(round(surface.Bands), MinimumBands, MaximumBands);
            result = radiance * (surface.Diffuse * ToonResponse(noL, bands) +
                                 (DirectDiffuseOnly() ? 0.0 : surface.Specular * ToonHighlight(specular)));
        }
        else
        {
            result = radiance * (surface.Diffuse * noL + (DirectDiffuseOnly() ? 0.0 : surface.Specular * specular));
        }
    }
    return result;
}
#include "LTCAreaLight.hlsli"

float3 SceneLight(MaterialSurface surface, uint index, bool shadows, int shadowIndex, float contactVisibility)
{
    const float DistanceEpsilon = 1.0e-6, ParallelThreshold = 0.999;
    const int AreaSamplesPerAxis = 2;
    const float AreaSampleOffset = 0.25, AreaSampleWeight = 0.25;
    Light light = Lights[index];
    uint type = uint(light.PositionType.w + 0.5);
    float3 shadowDirection =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - surface.Position;
    float visibility = shadows && int(index) == shadowIndex && light.ColorCastShadows.w > 0.5
                           ? SurfaceVisibility(surface.Position, surface.Normal, shadowDirection)
                           : 1;
    if (light.ColorCastShadows.w > 1.5)
    {
        visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, surface.Position, surface.Normal,
                                            shadowDirection, shadows);
    }
    if (int(index) == shadowIndex && light.ColorCastShadows.w > 0.5)
    {
        visibility = ComposeContact(visibility, contactVisibility);
    }
    float3 radiance = max(light.ColorCastShadows.rgb, 0) * max(light.DirectionIntensity.w, 0) * visibility;
    float3 contribution = 0;
    if (type == DirectionalLight)
    {
        contribution = LightSample(surface, light.DirectionIntensity.xyz, radiance);
    }
    else if ((type == PointLight || int(type) == 3))
    {
        float3 delta = light.PositionType.xyz - surface.Position;
        contribution = LightSample(
            surface, delta,
            radiance *
                (LightRangeWindow(delta, light.AreaSize.z) *
                 SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                max(dot(delta, delta), DistanceEpsilon));
    }
    else
    {
        float3 emission = SafeNormal(light.DirectionIntensity.xyz, float3(0, -1, 0));
        float3 helper = abs(emission.y) < ParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 tangent = SafeNormal(cross(helper, emission), float3(1, 0, 0));
        float3 bitangent = SafeNormal(cross(emission, tangent), float3(0, 0, 1));
        // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
        const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
        const float EmitterStratumCenter = 0.5;
        if (surface.Model == MATERIAL_PBR && light.AreaSize.w > 0.0 && !UsesSurfaceLobes() &&
            frac(light.AreaSize.w) > 0.25)
        {
            float3 ltcDiffuse, ltcSpecular;
            LTCEvaluate(light.PositionType.xyz - surface.Position, emission, tangent * (0.5 * light.AreaSize.x),
                        bitangent * (0.5 * light.AreaSize.y), surface.Normal, surface.View, surface.Roughness,
                        surface.Metallic, lerp(saturate(surface.Specular), saturate(surface.Diffuse), surface.Metallic),
                        ltcDiffuse, ltcSpecular);
            contribution = radiance * LightRangeWindow(light.PositionType.xyz - surface.Position, light.AreaSize.z) *
                           (surface.Diffuse * ltcDiffuse + (DirectDiffuseOnly() ? float3(0, 0, 0) : ltcSpecular));
        }
        else
        {
            bool physicalEmitter = light.AreaSize.w > 0.0;
            int emitterGrid = physicalEmitter ? int(clamp(light.AreaSize.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                              : AreaSamplesPerAxis;
            float emitterSampleWeight =
                (physicalEmitter ? abs(light.AreaSize.x * light.AreaSize.y) : 1.0) / float(emitterGrid * emitterGrid);
            [loop] for (int y = 0; y < emitterGrid; ++y)[loop] for (int x = 0; x < emitterGrid; ++x)
            {
                float2 offset = float2(((float(x) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter),
                                       ((float(y) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter));
                float3 delta = light.PositionType.xyz + tangent * offset.x * light.AreaSize.x +
                               bitangent * offset.y * light.AreaSize.y - surface.Position;
                float distanceSquared = max(dot(delta, delta), DistanceEpsilon);
                float emitterCosine = max(dot(emission, -delta * rsqrt(distanceSquared)), 0);
                contribution += LightSample(
                    surface, delta,
                    radiance * emitterCosine * emitterSampleWeight *
                        (LightRangeWindow(delta, light.AreaSize.z) *
                         SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, delta, light.AreaSize.xy)) /
                        distanceSquared);
            }
        }
    }
    return contribution;
}

struct SurfaceVertex
{
    float4 Position : SV_POSITION;
    float3 WorldPosition : TEXCOORD0;
    float3 Normal : TEXCOORD1;
    float4 Color : COLOR0;
    float4 LightPosition : TEXCOORD2;
    float2 TexCoord : TEXCOORD3;
#if EVANS_MATERIAL_PROGRAM == MATERIAL_GOURAUD
    float3 DiffuseFront : TEXCOORD4;
    float3 SpecularFront : TEXCOORD5;
    float3 ShadowDiffuseFront : TEXCOORD6;
    float3 ShadowSpecularFront : TEXCOORD7;
    float3 DiffuseBack : TEXCOORD8;
    float3 SpecularBack : TEXCOORD9;
    float3 ShadowDiffuseBack : TEXCOORD10;
    float3 ShadowSpecularBack : TEXCOORD11;
#endif
};
float3 SurfaceNormal(SurfaceVertex input, bool front)
{
    const float TangentEpsilon = 1.0e-10, ParallelThreshold = 0.999;
#if EVANS_MATERIAL_PROGRAM == MATERIAL_FLAT
    float3 normal = SafeNormal(cross(ddx(input.WorldPosition), ddy(input.WorldPosition)), input.Normal);
    if (dot(normal, input.Normal) < 0)
    {
        normal = -normal;
    }
#else
    float3 normal = SafeNormal(input.Normal, float3(0, 1, 0));
#endif
    if (!front)
    {
        normal = -normal;
    }
#if EVANS_MATERIAL_PROGRAM == MATERIAL_FLAT || EVANS_MATERIAL_PROGRAM == MATERIAL_GOURAUD
    return normal;
#else
    if (TextureFlags.y == 0)
    {
        return normal;
    }
    float3 dx = ddx(input.WorldPosition), dy = ddy(input.WorldPosition);
    float2 tx = ddx(input.TexCoord), ty = ddy(input.TexCoord);
    float determinant = tx.x * ty.y - tx.y * ty.x;
    if (abs(determinant) < TangentEpsilon)
    {
        return normal;
    }
    float3 tangent = (dx * ty.y - dy * tx.y) / determinant;
    float3 originalBitangent = (-dx * ty.x + dy * tx.x) / determinant;
    float3 helper = abs(normal.y) < ParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
    tangent = SafeNormal(tangent - normal * dot(normal, tangent), SafeNormal(cross(helper, normal), float3(1, 0, 0)));
    float handedness = dot(cross(normal, tangent), originalBitangent) < 0 ? -1 : 1;
    float3 bitangent = SafeNormal(cross(normal, tangent) * handedness, float3(0, 0, 1));
    float3 bump = EVSample(NormalMap, SurfaceSampler, input.TexCoord, TextureFlags.y).xyz * 2 - 1;
    if (float(TextureFlags.w) == ToonShadingModel)
    {
        bump = lerp(float3(0.0, 0.0, 1.0), bump, ToonNormalStrength);
    }
    return SafeNormal(tangent * bump.x + bitangent * bump.y + normal * bump.z, normal);
#endif
}
float3 DecodeSRGB(float3 color)
{
    const float LinearScale = 12.92, Offset = 0.055, Scale = 1.055, Gamma = 2.4, Threshold = 0.04045;
    float3 low = color / LinearScale, high = pow((color + Offset) / Scale, Gamma);
    return float3(color.x <= Threshold ? low.x : high.x, color.y <= Threshold ? low.y : high.y,
                  color.z <= Threshold ? low.z : high.z);
}

float4 PSMain(SurfaceVertex input, bool front : SV_IsFrontFace) : SV_TARGET
{
    const uint contactSample = 0u;
    float4 textureColor =
        TextureFlags.x != 0 ? EVSample(DiffuseMap, SurfaceSampler, input.TexCoord, TextureFlags.x) : 1;
    if (float(TextureFlags.w) == ToonShadingModel && TextureFlags.x != 0u)
    {
        textureColor.rgb = ToonTextureColor(DiffuseMap, SurfaceSampler, input.TexCoord, ddx(input.TexCoord),
                                            ddy(input.TexCoord), TextureFlags.x);
    }
    float3 surfaceMap = TextureFlags.z != 0 ? EVSample(OpacityMap, SurfaceSampler, input.TexCoord, TextureFlags.z).rgb
                                            : float3(1, 1, 1);
    float2 roughnessMetallic = ShadingParameters.xy;
    if ((uint(TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= surfaceMap.gb;
    }
    if (float(TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x, EVSample(NormalMap, SurfaceSampler, input.TexCoord, TextureFlags.y).xyz * 2.0 - 1.0);
    }
    float opacity = surfaceMap.r;
    float alpha = saturate(input.Color.a * MaterialParameters.y * textureColor.a * opacity);
    if (MaterialParameters.z > 0)
    {
        clip(alpha - MaterialParameters.z);
    }
    float3 color = 0;
    // Rasterize the same triangle depth as the fill; keep a pixel-width edge.
    if (RenderParameters.y > 1.0 && RenderParameters.y < 1.5)
    {
        float3 wireBary = input.Color.rgb;
        float3 wireDx = ddx(wireBary), wireDy = ddy(wireBary);
        float3 wireDistance = wireBary / max(sqrt(wireDx * wireDx + wireDy * wireDy), 1.0e-8);
        if (min(wireDistance.x, min(wireDistance.y, wireDistance.z)) > 0.75)
        {
            discard;
        }
    }
    if (RenderParameters.y > 0.5)
    {
        color = ApplySurfaceFog(DecodeSRGB(saturate(PipelineColor.rgb)), input.Position);
    }
    else
    {
        float3 base =
            ToonAlbedo(input.Color.rgb * max(PipelineColor.rgb, 0) * max(textureColor.rgb, 0), float(TextureFlags.w));
        MaterialSurface surface;
        surface.Position = input.WorldPosition;
        surface.Normal = SurfaceNormal(input, front);
        PixelCoatSheen = CoatSheen;
        PixelAnisotropy = PackSurfaceAnisotropy(surface.Normal, ddx(input.WorldPosition), ddy(input.WorldPosition),
                                                ddx(input.TexCoord), ddy(input.TexCoord), Anisotropy);
        surface.View = SafeNormal(CameraLightCount.xyz - surface.Position, surface.Normal);
        surface.Diffuse = base * max(MaterialDiffuseColor.rgb, 0);
        surface.Specular = max(MaterialSpecularColor.rgb, 0);
        surface.Roughness = roughnessMetallic.x;
        surface.Metallic = saturate(roughnessMetallic.y);
        surface.Shininess = MaterialParameters.x;
        surface.Bands = ShadingParameters.z;
        surface.Model = EVANS_MATERIAL_PROGRAM;
        color = ToonAmbient(base * max(MaterialDiffuseColor.rgb, 0.0),
                            base * max(MaterialAmbientColor.rgb, 0) * max(AmbientColorStrength.rgb, 0) *
                                max(AmbientColorStrength.w, 0),
                            float(TextureFlags.w));
#if EVANS_MATERIAL_PROGRAM == MATERIAL_PBR
        color *= 1 - surface.Metallic;
#endif
        color += max(MaterialEmissiveColor.rgb, 0);
#if EVANS_MATERIAL_PROGRAM == MATERIAL_GOURAUD
        float visibility = 1;
        int shadowIndex = int(RenderParameters.z);
        if (RenderParameters.x > 0.5 && shadowIndex >= 0 && shadowIndex < int(LightCapacity))
        {
            Light light = Lights[shadowIndex];
            float3 direction = uint(light.PositionType.w + 0.5) == DirectionalLight
                                   ? light.DirectionIntensity.xyz
                                   : light.PositionType.xyz - surface.Position;
            visibility = SurfaceVisibility(surface.Position, surface.Normal, direction);
            if (light.ColorCastShadows.w > 1.5)
            {
                visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, surface.Position,
                                                    surface.Normal, direction, RenderParameters.x > 0.5);
            }
        }
        visibility = ComposeContact(visibility, ReadContact(input.Position, contactSample));
        float3 diffuse = front ? input.DiffuseFront + visibility * input.ShadowDiffuseFront
                               : input.DiffuseBack + visibility * input.ShadowDiffuseBack;
        float3 specular = front ? input.SpecularFront + visibility * input.ShadowSpecularFront
                                : input.SpecularBack + visibility * input.ShadowSpecularBack;
        color += surface.Diffuse * diffuse + surface.Specular * specular;
#else
        [loop] for (uint index = 0; index < min(uint(CameraLightCount.w + 0.5), LightCapacity); ++index) color +=
            SceneLight(surface, index, RenderParameters.x > 0.5, int(RenderParameters.z),
                       ReadContact(input.Position, contactSample));
#endif
        color += surface.Diffuse *
                 (surface.Model == MATERIAL_PBR ? (1 - LumenDielectricReflectance) * (1 - surface.Metallic) : 1) *
                 LumenTranslucentIrradiance(surface.Position, surface.Normal);
        color = max(ApplySurfaceFog(color, input.Position), 0);
        color = ShadingParameters.w > 0.5 ? min(color, HalfRadianceLimit)
                                          : saturate(color / max(1, max(color.r, max(color.g, color.b))));
    }
    return float4(color, alpha);
}
struct WeightedOutput
{
    float4 Accumulation : SV_Target0;
    float Revealage : SV_Target1;
};
WeightedOutput PSWeighted(SurfaceVertex input, bool front : SV_IsFrontFace)
{
    float4 color = PSMain(input, front);
    WeightedOutput output = (WeightedOutput)0;
    float alpha = saturate(color.a);
    if (alpha == 0)
    {
        return output;
    }
    float weight = max(pow(alpha, TransparencyWeights.x) *
                           pow(max(1 - saturate(input.Position.z) * TransparencyWeights.z, 0), TransparencyWeights.y),
                       TransparencyWeights.w);
    output.Accumulation = float4(color.rgb * alpha * weight, alpha * weight);
    output.Revealage = alpha;
    return output;
}

#endif
