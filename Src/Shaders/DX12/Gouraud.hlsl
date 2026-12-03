
#include "TextureSampling.hlsli"

#include "ShadowAtlasReceiver.hlsli"
Texture2D<float4> VertexShadowAtlas : register(t23);

#include "LumenTranslucentReceiver.hlsli"

// Finite support is part of the light model, shared by every emitter sample.
// Karis' smooth attenuation window; Filament, Punctual lights.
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

float LightRangeWindow(float3 displacement, float range)
{
    if (range == 0.0f)
    {
        return 1.0f;
    }
    float3 magnitude = abs(displacement);
    if (max(magnitude.x, max(magnitude.y, magnitude.z)) >= range)
    {
        return 0.0f;
    }
    float3 scaled = displacement / range;
    float squaredRatio = dot(scaled, scaled);
    float fade = max(1.0f - squaredRatio * squaredRatio, 0.0f);
    return fade * fade;
}

// The independent contact producer supplies raw visibility for this raster sample.
// Only the selected direct light consumes it. Primary map filters already apply
// artistic strength, so the composition below applies that strength just once.
#if defined(EVANS_CONTACT_RECEIVER)
cbuffer ContactReceiver : register(b7)
{
    uint ContactEnabled;
};
Texture2DArray<float> ContactImage : register(t15);
#endif
float ReadContactVisibility(float4 pixel, uint sampleIndex)
{
#if defined(EVANS_CONTACT_RECEIVER)
    if (ContactEnabled != 0)
    {
        return ContactImage.Load(int4(int2(pixel.xy), sampleIndex, 0));
    }
#endif
    return 1.0f;
}
float CombineContactVisibility(float primary, float contact, float strength)
{
    return lerp(1.0f - strength, primary, contact);
}

// DX12 Gouraud shading: standalone native HLSL, with forward material prerequisites.
// Numeric policy is explicit so these teaching shaders can be tuned without
// searching expressions. Registers and vertex semantics belong to the API ABI.
static const uint MaximumLights = 4u;
static const float MaximumHalfFloatRadiance = 65504.0f;
static const uint DirectionalLight = 0u;
static const uint PointLight = 1u;
static const float SrgbLinearScale = 12.92f;
static const float SrgbOffset = 0.055f;
static const float SrgbScale = 1.055f;
static const float SrgbGamma = 2.4f;
static const float SrgbThreshold = 0.04045f;
static const float NormalLengthEpsilon = 1.0e-12f;
static const float ProjectionEpsilon = 1.0e-7f;
static const float TangentDeterminantEpsilon = 1.0e-10f;
static const float LightDistanceEpsilon = 1.0e-6f;
static const float ParallelAxisLimit = 0.999f;
static const float ShadowMinimumCosine = 0.15f;
static const float ShadowMaximumBias = 0.0045f;
static const float ShadowConstantBias = 0.00035f;
static const float ShadowSlopeBias = 0.00060f;

static const float ShadowStrength = 0.55f;
static const float CoverageNoiseScale = 52.9829189f;
static const float2 CoverageNoiseDirection = float2(0.06711056f, 0.00583715f);
static const int AreaSamplesPerAxis = 2;
static const float AreaSampleOffset = 0.25f;
static const float AreaSampleWeight = 0.25f;
static const float OutlineWorldScale = 0.01f;
static const float OutlineModeThreshold = 1.5f;
static const float ByteMaximum = 255.0f;
static const float PackedOutlineMaximum = 65535.0f;
static const uint OutlineRadiusShift = 8u;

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
    float4 ShadingParameters; // roughness, metallic, toon bands, HDR output
    float4 CoatSheen, Anisotropy;
};

Texture2D<float> ShadowMap : register(t0);
Texture2D<float4> DiffuseMap : register(t1);
Texture2D<float4> NormalMap : register(t2);
Texture2D<float4> OpacityMap : register(t3);
SamplerState SurfaceSampler : register(s0);

float3 SRGBToLinear(float3 color)
{
    float3 low = color / SrgbLinearScale;
    float3 high = pow((color + SrgbOffset) / SrgbScale, SrgbGamma);
    return float3(color.r <= SrgbThreshold ? low.r : high.r, color.g <= SrgbThreshold ? low.g : high.g,
                  color.b <= SrgbThreshold ? low.b : high.b);
}

float3 PrepareDisplayLinear(float3 color)
{
    color = max(color, 0.0f);
    // Float scene attachments retain radiance for the later HDR chain.
    if (ShadingParameters.w > 0.5f)
    {
        return min(color, MaximumHalfFloatRadiance);
    }
    color /= max(1.0f, max(color.r, max(color.g, color.b)));
    return saturate(color);
}

float3 NormalizeSafe(float3 value, float3 fallback)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > NormalLengthEpsilon ? value * rsqrt(lengthSquared) : fallback;
}

struct VSInput
{
    float3 Position : POSITION;
    float3 Normal : NORMAL;
    float4 Color : COLOR0;
    float2 TexCoord : TEXCOORD0;
};

struct VSOutput
{
    precise float4 Position : SV_POSITION;
    float3 WorldPosition : TEXCOORD0;
    float3 Normal : TEXCOORD1;
    float4 Color : COLOR0;
    float4 LightPosition : TEXCOORD2;
    float2 TexCoord : TEXCOORD3;
    float3 DiffuseFront : TEXCOORD4;
    float3 SpecularFront : TEXCOORD5;
    float3 ShadowDiffuseFront : TEXCOORD6;
    float3 ShadowSpecularFront : TEXCOORD7;
    float3 DiffuseBack : TEXCOORD8;
    float3 SpecularBack : TEXCOORD9;
    float3 ShadowDiffuseBack : TEXCOORD10;
    float3 ShadowSpecularBack : TEXCOORD11;
};

void EvaluateVertexLighting(inout VSOutput output);

VSOutput VSMain(VSInput input)
{
    VSOutput output;
    float4 worldPosition = mul(World, float4(input.Position, 1.0f));
    float3 worldNormal = NormalizeSafe(mul((float3x3)NormalWorld, input.Normal), float3(0.0f, 1.0f, 0.0f));
    if (RenderParameters.y > OutlineModeThreshold)
    {
        worldPosition.xyz += worldNormal * (MaterialParameters.w * OutlineWorldScale);
    }
    output.Position = mul(ViewProjection, worldPosition);
    output.WorldPosition = worldPosition.xyz / max(abs(worldPosition.w), ProjectionEpsilon);
    output.Normal = worldNormal;
    output.Color = float4(SRGBToLinear(saturate(input.Color.rgb)), input.Color.a);
    output.LightPosition = mul(LightViewProjection, worldPosition);
    output.TexCoord = float2(input.TexCoord.x, 1.0f - input.TexCoord.y);
    EvaluateVertexLighting(output);
    return output;
}

#include "MaterialCoverage.hlsli"

// CSM: positive eye-depth intervals choose one map, or two in their overlap.
// The terminal interval blends toward an unshadowed receiver. Separate resource
// declarations match independent DX12 descriptor tables at t10 through t13.
static const uint SplitCapacity = 4u;

static const float SplitDarkening = 0.55f;
static const float SplitBiasBase = 0.00035f;
static const float SplitBiasSlope = 0.00060f;
static const float SplitBiasLimit = 0.0045f;
static const float SplitCosineFloor = 0.15f;
static const float SplitVectorEpsilon = 1.0e-12f;
cbuffer CascadeUniforms : register(b2)
{
    row_major float4x4 SplitToLight[SplitCapacity];
    float4 SplitEndDistances;
    float4 SplitFadeDistances;
    float4 CameraDistancePlane;
    float4 SplitRange;      // near, far, count, map resolution
    float4 ShadowFiltering; // radius (zero means hard), comparison count, reserved
};
Texture2D<float> SplitDepth0 : register(t10);
Texture2D<float> SplitDepth1 : register(t11);
Texture2D<float> SplitDepth2 : register(t12);
Texture2D<float> SplitDepth3 : register(t13);
#include "CascadedShadowReceiver.hlsli"

float SampleShadow(float3 receiverWorld, float4 lightPosition, float3 surfaceNormal, float3 directionToLight)
{
    if (RenderParameters.x >= 0.5f && SplitRange.z > 0.0f)
    {
        return CascadedReceiverVisibility(receiverWorld, surfaceNormal, directionToLight);
    }
    if (RenderParameters.x < 0.5f || abs(lightPosition.w) < ProjectionEpsilon)
    {
        return 1.0f;
    }
    float3 projected = lightPosition.xyz / lightPosition.w;
    float2 uv = float2(projected.x * 0.5f + 0.5f, 0.5f - projected.y * 0.5f);
    if (any(uv < 0.0f) || any(uv > 1.0f) || projected.z < 0.0f || projected.z > 1.0f)
    {
        return 1.0f;
    }
    uint width;
    uint height;
    ShadowMap.GetDimensions(width, height);
    if (width == 0 || height == 0)
    {
        return 1.0f;
    }

    float directionLengthSquared = dot(directionToLight, directionToLight);
    float3 direction =
        directionLengthSquared > NormalLengthEpsilon ? directionToLight * rsqrt(directionLengthSquared) : surfaceNormal;
    float normalToLight = saturate(dot(surfaceNormal, direction));
    float sineToLight = sqrt(max(1.0f - normalToLight * normalToLight, 0.0f));
    float slope = sineToLight / max(normalToLight, ShadowMinimumCosine);
    float receiverBias = min(ShadowMaximumBias, ShadowConstantBias + ShadowSlopeBias * slope);
    // Hard shadows bypass the bilinear comparison kernel.
    if (ShadowFiltering.x == 0.0f)
    {
        int2 pixel = clamp(int2(floor(uv * float2(width, height))), 0, int2(width, height) - 1);
        return 1.0f - ShadowStrength * ((projected.z - receiverBias) > ShadowMap.Load(int3(pixel, 0)) ? 1.0f : 0.0f);
    }
    float2 texelPosition = uv * float2(width, height) - 0.5f;
    float2 interpolation = frac(texelPosition);
    int2 basePixel = int2(floor(texelPosition));
    float occlusion = 0.0f;
    [loop] for (int y = -int(ShadowFiltering.x); y <= int(ShadowFiltering.x); ++y)
    {
        [loop] for (int x = -int(ShadowFiltering.x); x <= int(ShadowFiltering.x); ++x)
        {
            int2 pixel00 = clamp(basePixel + int2(x, y), int2(0, 0), int2(width - 1, height - 1));
            int2 pixel10 = clamp(pixel00 + int2(1, 0), int2(0, 0), int2(width - 1, height - 1));
            int2 pixel01 = clamp(pixel00 + int2(0, 1), int2(0, 0), int2(width - 1, height - 1));
            int2 pixel11 = clamp(pixel00 + int2(1, 1), int2(0, 0), int2(width - 1, height - 1));
            float comparisonDepth = projected.z - receiverBias;
            float comparison00 = comparisonDepth > ShadowMap.Load(int3(pixel00, 0)) ? 1.0f : 0.0f;
            float comparison10 = comparisonDepth > ShadowMap.Load(int3(pixel10, 0)) ? 1.0f : 0.0f;
            float comparison01 = comparisonDepth > ShadowMap.Load(int3(pixel01, 0)) ? 1.0f : 0.0f;
            float comparison11 = comparisonDepth > ShadowMap.Load(int3(pixel11, 0)) ? 1.0f : 0.0f;
            float comparisonTop = lerp(comparison00, comparison10, interpolation.x);
            float comparisonBottom = lerp(comparison01, comparison11, interpolation.x);
            occlusion += lerp(comparisonTop, comparisonBottom, interpolation.y);
        }
    }
    return 1.0f - ShadowStrength * occlusion / ShadowFiltering.y;
}

#include "MaterialNormal.hlsli"

void AccumulateLightSample(float3 lightDirection, float3 radiance, float visibility, float3 normal,
                           float3 viewDirection, inout float3 diffuseLight, inout float3 specularLight)
{
    float lengthSquared = dot(lightDirection, lightDirection);
    if (lengthSquared <= NormalLengthEpsilon)
    {
        return;
    }
    float3 direction = lightDirection * rsqrt(lengthSquared);
    float normalToLight = max(dot(normal, direction), 0.0f);
    if (normalToLight <= 0.0f)
    {
        return;
    }
    float3 visibleRadiance = radiance * visibility;
    diffuseLight += visibleRadiance * normalToLight;
    float3 halfVector = NormalizeSafe(direction + viewDirection, normal);
    float specularAmount = pow(max(dot(normal, halfVector), 0.0f), max(MaterialParameters.x, 1.0f));
    specularLight += visibleRadiance * specularAmount;
}

void AccumulateSceneLight(uint lightIndex, VSOutput input, float3 normal, float3 viewDirection,
                          inout float3 diffuseLight, inout float3 specularLight)
{
    LightConstants light = Lights[lightIndex];
    uint type = (uint)(light.PositionType.w + 0.5f);
    float3 shadowDirection =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - input.WorldPosition;
    bool isShadowLight = int(lightIndex) == int(RenderParameters.z) && light.ColorCastShadows.w > 0.5f;
    float visibility = 1.0f;
    float3 radiance = max(light.ColorCastShadows.rgb, 0.0f) * max(light.DirectionIntensity.w, 0.0f);
    if (type == DirectionalLight)
    {
        AccumulateLightSample(light.DirectionIntensity.xyz, radiance, visibility, normal, viewDirection, diffuseLight,
                              specularLight);
        return;
    }
    if ((type == PointLight || int(type) == 3))
    {
        float3 toLight = light.PositionType.xyz - input.WorldPosition;
        float distanceSquared = max(dot(toLight, toLight), LightDistanceEpsilon);
        AccumulateLightSample(toLight,
                              radiance *
                                  (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                   SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, toLight,
                                                  light.AreaSizePadding.xy)) /
                                  distanceSquared,
                              visibility, normal, viewDirection, diffuseLight, specularLight);
        return;
    }

    float3 emissionDirection = NormalizeSafe(light.DirectionIntensity.xyz, float3(0.0f, -1.0f, 0.0f));
    float3 helper = abs(emissionDirection.y) < ParallelAxisLimit ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 tangent = NormalizeSafe(cross(helper, emissionDirection), float3(1.0f, 0.0f, 0.0f));
    float3 bitangent = NormalizeSafe(cross(emissionDirection, tangent), float3(0.0f, 0.0f, 1.0f));
    [unroll] for (int sampleY = 0; sampleY < AreaSamplesPerAxis; ++sampleY)
    {
        [unroll] for (int sampleX = 0; sampleX < AreaSamplesPerAxis; ++sampleX)
        {
            float offsetX = sampleX == 0 ? -AreaSampleOffset : AreaSampleOffset;
            float offsetY = sampleY == 0 ? -AreaSampleOffset : AreaSampleOffset;
            float3 samplePosition = light.PositionType.xyz + tangent * (offsetX * light.AreaSizePadding.x) +
                                    bitangent * (offsetY * light.AreaSizePadding.y);
            float3 toLight = samplePosition - input.WorldPosition;
            float distanceSquared = max(dot(toLight, toLight), LightDistanceEpsilon);
            float3 direction = toLight * rsqrt(distanceSquared);
            float emitterCosine = max(dot(emissionDirection, -direction), 0.0f);
            AccumulateLightSample(direction,
                                  radiance * (AreaSampleWeight * emitterCosine *
                                              (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                               SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                                              toLight, light.AreaSizePadding.xy)) /
                                              distanceSquared),
                                  visibility, normal, viewDirection, diffuseLight, specularLight);
        }
    }
}

// Gouraud, "Continuous Shading of Curved Surfaces" (1971): evaluate
// lighting at vertices, then interpolate radiance across each triangle.
// Only the selected light's visibility is applied per pixel; normal maps
// deliberately do not alter this vertex-lighting demonstration.
void EvaluateVertexLightSet(VSOutput input, float3 normal, out float3 diffuse, out float3 specular,
                            out float3 shadowDiffuse, out float3 shadowSpecular)
{
    diffuse = 0.0f;
    specular = 0.0f;
    shadowDiffuse = 0.0f;
    shadowSpecular = 0.0f;
    float3 view = NormalizeSafe(CameraLightCount.xyz - input.WorldPosition, normal);
    uint count = min((uint)(CameraLightCount.w + 0.5f), MaximumLights);
    for (uint index = 0; index < count; ++index)
    {
        float3 lightDiffuse = 0.0f;
        float3 lightSpecular = 0.0f;
        AccumulateSceneLight(index, input, normal, view, lightDiffuse, lightSpecular);
        if (int(index) != int(RenderParameters.z) && Lights[index].ColorCastShadows.w > 1.5)
        {
            float3 direction = Lights[index].PositionType.w < 0.5
                                   ? Lights[index].DirectionIntensity.xyz
                                   : Lights[index].PositionType.xyz - input.WorldPosition;
            float visibility = AtlasSurfaceVisibility(VertexShadowAtlas, Lights[index].ColorCastShadows.w,
                                                      input.WorldPosition, normal, direction, RenderParameters.x > 0.5);
            lightDiffuse *= visibility;
            lightSpecular *= visibility;
        }
        bool shadowCaster = int(index) == int(RenderParameters.z) && Lights[index].ColorCastShadows.w > 0.5f;
        if (shadowCaster)
        {
            shadowDiffuse += lightDiffuse;
            shadowSpecular += lightSpecular;
        }
        else
        {
            diffuse += lightDiffuse;
            specular += lightSpecular;
        }
    }
}

void EvaluateVertexLighting(inout VSOutput output)
{
    EvaluateVertexLightSet(output, output.Normal, output.DiffuseFront, output.SpecularFront, output.ShadowDiffuseFront,
                           output.ShadowSpecularFront);
    EvaluateVertexLightSet(output, -output.Normal, output.DiffuseBack, output.SpecularBack, output.ShadowDiffuseBack,
                           output.ShadowSpecularBack);
}

#include "SurfaceFog.hlsli"

#if defined(EVANS_CONTACT_RECEIVER)
float4 PSContact(VSOutput input, bool isFrontFace : SV_IsFrontFace, uint contactSample : SV_SampleIndex) : SV_TARGET
#else
float4 PSMain(VSOutput input, bool isFrontFace : SV_IsFrontFace) : SV_TARGET
#endif
{
#if !defined(EVANS_CONTACT_RECEIVER)
    const uint contactSample = 0;
#endif
    EVMaterialCoverage material = ReadMaterialCoverage(input);
    float4 diffuseSample = material.Diffuse;
    float alpha = material.Alpha;
    ApplyAlphaClip(alpha);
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
        return float4(ApplySurfaceFog(SRGBToLinear(saturate(PipelineColor.rgb)), input.Position), alpha);
    }

    float3 surfaceBase = input.Color.rgb * max(PipelineColor.rgb, 0.0f) * max(diffuseSample.rgb, 0.0f);
    float visibility = 1.0f;
    int shadowIndex = int(RenderParameters.z);
    if (shadowIndex >= 0 && shadowIndex < int(MaximumLights))
    {
        LightConstants light = Lights[shadowIndex];
        float3 direction = uint(light.PositionType.w + 0.5f) == DirectionalLight
                               ? light.DirectionIntensity.xyz
                               : light.PositionType.xyz - input.WorldPosition;
        float3 normal = NormalizeSafe(input.Normal, float3(0.0f, 1.0f, 0.0f));
        visibility = SampleShadow(input.WorldPosition, input.LightPosition, isFrontFace ? normal : -normal, direction);
        if (light.ColorCastShadows.w > 1.5)
        {
            visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, input.WorldPosition,
                                                isFrontFace ? normal : -normal, direction, RenderParameters.x > 0.5);
        }
        if (light.ColorCastShadows.w > 0.5f)
        {
            visibility = CombineContactVisibility(visibility, ReadContactVisibility(input.Position, contactSample),
                                                  ShadowStrength);
        }
    }
    float3 diffuseLight = isFrontFace ? input.DiffuseFront + visibility * input.ShadowDiffuseFront
                                      : input.DiffuseBack + visibility * input.ShadowDiffuseBack;
    float3 specularLight = isFrontFace ? input.SpecularFront + visibility * input.ShadowSpecularFront
                                       : input.SpecularBack + visibility * input.ShadowSpecularBack;

    float3 color = surfaceBase * max(MaterialAmbientColor.rgb, 0.0f) * max(AmbientColorStrength.rgb, 0.0f) *
                       max(AmbientColorStrength.w, 0.0f) +
                   surfaceBase * max(MaterialDiffuseColor.rgb, 0.0f) * diffuseLight +
                   max(MaterialSpecularColor.rgb, 0.0f) * specularLight + max(MaterialEmissiveColor.rgb, 0.0f);
    color += surfaceBase * max(MaterialDiffuseColor.rgb, 0) *
             LumenTranslucentIrradiance(input.WorldPosition, (isFrontFace ? input.Normal : -input.Normal));
    return float4(PrepareDisplayLinear(ApplySurfaceFog(color, input.Position)), alpha);
}

#if defined(EVANS_CONTACT_RECEIVER)
float4 PSMain(VSOutput fragment, bool frontFacing : SV_IsFrontFace) : SV_TARGET
{
    return PSContact(fragment, frontFacing, 0);
}
#endif

// Native DX12 weighted accumulation consumes this material's lit, fogged HDR
// result. Additive radiance/opacity and product revealage have distinct MRT
// blend states; the independent WeightedBlendedOIT source resolves them.
cbuffer TransparencyParameters : register(b5)
{
    float4 OpacityAndDepthWeights; // alpha exponent, depth exponent, depth scale, weight floor
    uint4 TransparencyFlags;
};
struct TransparencyFragment
{
    float4 WeightedRadiance : SV_Target0;
    float OpacityForRevealage : SV_Target1;
};
TransparencyFragment PSWeighted(VSOutput fragment, bool frontFacing : SV_IsFrontFace)
{
    float4 shaded = PSMain(fragment, frontFacing);
    float opacity = saturate(shaded.a);
    TransparencyFragment result = (TransparencyFragment)0;
    if (opacity <= 0.0)
    {
        return result;
    }
    float nearPreference = 1.0 - saturate(fragment.Position.z) * OpacityAndDepthWeights.z;
    float weight = max(pow(opacity, OpacityAndDepthWeights.x) * pow(nearPreference, OpacityAndDepthWeights.y),
                       OpacityAndDepthWeights.w);
    float weightedOpacity = weight * opacity;
    result.WeightedRadiance = float4(shaded.rgb * weightedOpacity, weightedOpacity);
    result.OpacityForRevealage = opacity;
    return result;
}

float4 PSOutline(VSOutput input) : SV_TARGET
{
    float4 diffuseSample = SampleDiffuse(input.TexCoord);
    ApplyAlphaClip(SurfaceAlpha(input, diffuseSample));
    return float4(SRGBToLinear(saturate(PipelineColor.rgb)), PipelineColor.a);
}
