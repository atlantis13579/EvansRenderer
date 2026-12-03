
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

#include "ShadowRayQuery.hlsli"

static const float ShadowRaySurfaceStrength = 0.55;
#include "LumenTranslucentReceiver.hlsli"

// DX12 physically based rectangle emitters: midpoint surface quadrature of the
// full GGX/Smith/Schlick BRDF. CPU preparation converts one-sided total power
// to radiance (Phi = pi * area * Le); W selects the N x N integration grid.
// Visibility comes from the selected raster shadow method, shared by emitter
// samples. This does not claim exact per-sample visibility or analytic GGX.
// Reference: PBRT 4e, Area Lights, https://pbr-book.org/4ed/Light_Sources/Area_Lights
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

// DX12 PBR shading: standalone native HLSL, with forward material prerequisites.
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
};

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
    return output;
}

#include "MaterialCoverage.hlsli"
#include "MaterialParameters.hlsli"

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
    if (RenderParameters.x >= 0.5f && ShadowRayEnabled())
    {
        return 1.0 -
               ShadowRaySurfaceStrength * (1.0 - ShadowRayVisibility(receiverWorld, surfaceNormal, directionToLight));
    }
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

// A metallic/roughness Cook-Torrance BRDF. GGX controls the normal
// distribution; separable Smith masking and Schlick Fresnel conserve the
// reflected/diffuse energy split. Walter et al., EGSR 2007:
// https://www.cs.cornell.edu/~srm/publications/EGSR07-btdf.pdf
float SmithMasking(float cosine, float alphaSquared)
{
    const float MaskingEpsilon = 1.0e-6f;
    float projectedVariance = alphaSquared + (1.0f - alphaSquared) * cosine * cosine;
    return (2.0f * cosine) / max(cosine + sqrt(projectedVariance), MaskingEpsilon);
}

void AccumulateLightSample(float2 roughnessMetallic, float3 lightDirection, float3 radiance, float visibility,
                           float3 normal, float3 viewDirection, inout float3 diffuseLight, inout float3 specularLight,
                           float3 baseColor)
{
    if (UsesSurfaceLobes())
    {
        float3 layeredDirection = LobeUnit(lightDirection, normal);
        LobeResponse layers = EvaluateSurfaceLobes(
            normal, viewDirection, layeredDirection, baseColor,
            lerp(float3(0.04, 0.04, 0.04), clamp(baseColor, 0.0, 1.0), clamp(roughnessMetallic.y, 0.0, 1.0)),
            roughnessMetallic.x, roughnessMetallic.y, PixelCoatSheen, PixelAnisotropy);
        float3 incident = radiance * visibility * max(dot(normal, layeredDirection), 0.0);
        diffuseLight += incident * layers.Diffuse;
        specularLight += incident * layers.Specular;
        return;
    }
    const float Pi = 3.14159265359f;
    const float MinimumRoughness = 0.045f;
    const float DielectricF0 = 0.04f;
    const float BrdfEpsilon = 1.0e-6f;
    const float DistributionEpsilon = 1.0e-12f;
    const float FresnelPower = 5.0f;
    float3 light = NormalizeSafe(lightDirection, normal);
    float lightCosine = saturate(dot(normal, light));
    float viewCosine = saturate(dot(normal, viewDirection));
    if (lightCosine == 0.0f || viewCosine == 0.0f)
    {
        return;
    }
    float3 halfway = NormalizeSafe(viewDirection + light, normal);
    float normalHalf = saturate(dot(normal, halfway));
    float viewHalf = saturate(dot(viewDirection, halfway));
    float perceptualRoughness = max(MinimumRoughness, saturate(roughnessMetallic.x));
    float alpha = perceptualRoughness * perceptualRoughness;
    float alphaSquared = alpha * alpha;
    float ggxDenominator = 1.0f + (alphaSquared - 1.0f) * normalHalf * normalHalf;
    float ggx = alphaSquared / max(Pi * ggxDenominator * ggxDenominator, DistributionEpsilon);
    float metal = saturate(roughnessMetallic.y);
    float3 f0 = lerp(float3(DielectricF0, DielectricF0, DielectricF0), saturate(baseColor), metal);
    float3 fresnel = f0 + (1.0f - f0) * pow(1.0f - viewHalf, FresnelPower);
    float geometry = SmithMasking(lightCosine, alphaSquared) * SmithMasking(viewCosine, alphaSquared);
    float3 irradiance = max(radiance, 0.0f) * visibility * lightCosine;
    float3 diffuseWeight = (1.0f - fresnel) * (1.0f - metal);
    diffuseLight += irradiance * diffuseWeight / Pi;
    specularLight += irradiance * (fresnel * MicrofacetEnergyCompensation(f0, viewCosine, perceptualRoughness)) * ggx *
                     geometry / max(4.0f * lightCosine * viewCosine, BrdfEpsilon);
}

#include "LTCAreaLight.hlsli"

void AccumulateSceneLight(float2 roughnessMetallic, uint lightIndex, VSOutput input, float3 normal,
                          float3 viewDirection, float contactVisibility, inout float3 diffuseLight,
                          inout float3 specularLight, float3 baseColor)
{
    LightConstants light = Lights[lightIndex];
    uint type = (uint)(light.PositionType.w + 0.5f);
    float3 shadowDirection =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - input.WorldPosition;
    bool isShadowLight = int(lightIndex) == int(RenderParameters.z) && light.ColorCastShadows.w > 0.5f;
    float visibility =
        isShadowLight ? SampleShadow(input.WorldPosition, input.LightPosition, normal, shadowDirection) : 1.0f;
    if (light.ColorCastShadows.w > 1.5)
    {
        visibility = AtlasSurfaceVisibility(ShadowMap, light.ColorCastShadows.w, input.WorldPosition, normal,
                                            shadowDirection, RenderParameters.x > 0.5);
    }
    if (isShadowLight)
    {
        visibility = CombineContactVisibility(visibility, contactVisibility, ShadowStrength);
    }
    float3 radiance = max(light.ColorCastShadows.rgb, 0.0f) * max(light.DirectionIntensity.w, 0.0f);
    if (type == DirectionalLight)
    {
        AccumulateLightSample(roughnessMetallic, light.DirectionIntensity.xyz, radiance, visibility, normal,
                              viewDirection, diffuseLight, specularLight, baseColor);
        return;
    }
    if ((type == PointLight || int(type) == 3))
    {
        float3 toLight = light.PositionType.xyz - input.WorldPosition;
        float distanceSquared = max(dot(toLight, toLight), LightDistanceEpsilon);
        AccumulateLightSample(roughnessMetallic, toLight,
                              radiance *
                                  (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                   SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, toLight,
                                                  light.AreaSizePadding.xy)) /
                                  distanceSquared,
                              visibility, normal, viewDirection, diffuseLight, specularLight, baseColor);
        return;
    }

    float3 emissionDirection = NormalizeSafe(light.DirectionIntensity.xyz, float3(0.0f, -1.0f, 0.0f));
    float3 helper = abs(emissionDirection.y) < ParallelAxisLimit ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 tangent = NormalizeSafe(cross(helper, emissionDirection), float3(1.0f, 0.0f, 0.0f));
    float3 bitangent = NormalizeSafe(cross(emissionDirection, tangent), float3(0.0f, 0.0f, 1.0f));
    // Area-to-solid-angle Jacobian: dA * emitterCosine / distanceSquared.
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0;
    const float EmitterStratumCenter = 0.5;
    if (true && light.AreaSizePadding.w > 0.0 && !UsesSurfaceLobes() && frac(light.AreaSizePadding.w) > 0.25)
    {
        float3 ltcDiffuse, ltcSpecular;
        LTCEvaluate(light.PositionType.xyz - input.WorldPosition, emissionDirection,
                    tangent * (0.5 * light.AreaSizePadding.x), bitangent * (0.5 * light.AreaSizePadding.y), normal,
                    viewDirection, roughnessMetallic.x, roughnessMetallic.y,
                    lerp(float3(0.04, 0.04, 0.04), clamp(baseColor, 0.0, 1.0), clamp(roughnessMetallic.y, 0.0, 1.0)),
                    ltcDiffuse, ltcSpecular);
        float3 ltcRadiance = radiance * visibility *
                             LightRangeWindow(light.PositionType.xyz - input.WorldPosition, light.AreaSizePadding.z);
        diffuseLight += ltcRadiance * ltcDiffuse;
        specularLight += ltcRadiance * ltcSpecular;
        return;
    }
    bool physicalEmitter = light.AreaSizePadding.w > 0.0;
    int emitterGrid = physicalEmitter ? int(clamp(light.AreaSizePadding.w, MinimumEmitterGrid, MaximumEmitterGrid))
                                      : AreaSamplesPerAxis;
    float emitterSampleWeight = (physicalEmitter ? abs(light.AreaSizePadding.x * light.AreaSizePadding.y) : 1.0) /
                                float(emitterGrid * emitterGrid);
    [loop] for (int sampleY = 0; sampleY < emitterGrid; ++sampleY)
    {
        [loop] for (int sampleX = 0; sampleX < emitterGrid; ++sampleX)
        {
            float offsetX = ((float(sampleX) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter);
            float offsetY = ((float(sampleY) + EmitterStratumCenter) / float(emitterGrid) - EmitterStratumCenter);
            float3 samplePosition = light.PositionType.xyz + tangent * (offsetX * light.AreaSizePadding.x) +
                                    bitangent * (offsetY * light.AreaSizePadding.y);
            float3 toLight = samplePosition - input.WorldPosition;
            float distanceSquared = max(dot(toLight, toLight), LightDistanceEpsilon);
            float3 direction = toLight * rsqrt(distanceSquared);
            float emitterCosine = max(dot(emissionDirection, -direction), 0.0f);
            AccumulateLightSample(roughnessMetallic, direction,
                                  radiance * (emitterSampleWeight * emitterCosine *
                                              (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                               SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                                              toLight, light.AreaSizePadding.xy)) /
                                              distanceSquared),
                                  visibility, normal, viewDirection, diffuseLight, specularLight, baseColor);
        }
    }
}

#include "SurfaceFog.hlsli"

#if defined(EVANS_CONTACT_RECEIVER)
float4 PSContact(VSOutput input, bool isFrontFace : SV_IsFrontFace, uint contactSample : SV_SampleIndex) : SV_TARGET
#else
float4 PSMain(VSOutput input, bool isFrontFace : SV_IsFrontFace) : SV_TARGET
#endif
{
    float2 roughnessMetallic = ReadMaterialParameters(input);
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
    float3 baseColor = saturate(surfaceBase * MaterialDiffuseColor.rgb);
    float3 normal = ResolveSurfaceNormal(input, isFrontFace);
    PixelCoatSheen = CoatSheen;
    PixelAnisotropy = PackSurfaceAnisotropy(normal, ddx(input.WorldPosition), ddy(input.WorldPosition),
                                            ddx(input.TexCoord), ddy(input.TexCoord), Anisotropy);
    float3 viewDirection = NormalizeSafe(CameraLightCount.xyz - input.WorldPosition, normal);
    float3 diffuseLight = 0.0f;
    float3 specularLight = 0.0f;
    uint lightCount = min((uint)(CameraLightCount.w + 0.5f), MaximumLights);
    [loop] for (uint lightIndex = 0; lightIndex < lightCount; ++lightIndex)
    {
        AccumulateSceneLight(roughnessMetallic, lightIndex, input, normal, viewDirection,
                             ReadContactVisibility(input.Position, contactSample), diffuseLight, specularLight,
                             baseColor);
    }

    float3 color = surfaceBase * max(MaterialAmbientColor.rgb, 0.0f) * max(AmbientColorStrength.rgb, 0.0f) *
                       max(AmbientColorStrength.w, 0.0f) * (1.0f - saturate(roughnessMetallic.y)) +
                   surfaceBase * max(MaterialDiffuseColor.rgb, 0.0f) * diffuseLight + specularLight +
                   max(MaterialEmissiveColor.rgb, 0.0f);
    color += surfaceBase * max(MaterialDiffuseColor.rgb, 0) * (1 - LumenDielectricReflectance) *
             (1 - saturate(roughnessMetallic.y)) * LumenTranslucentIrradiance(input.WorldPosition, normal);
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
