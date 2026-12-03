// Gouraud (1971), Continuous Shading of Curved Surfaces. Vertex-stage lighting is interpolated; material textures and shadow visibility are sampled per fragment.
#include <metal_stdlib>
using namespace metal;

#include "TextureSampling.metal"

#include "ShadowAtlasReceiver.metal"
float AtlasVertexVisibility(constant ShadowAtlasBlock& atlas, depth2d<float, access::read> atlasDepth,
                            texture2d<float, access::read> atlasMoments, float identity, float3 position, float3 normal,
                            float3 direction, bool enabled)
{
    return atlas.AtlasControl.z == 3u
               ? AtlasSurfaceVisibility(atlas, atlasMoments, identity, position, normal, direction, enabled)
               : AtlasSurfaceVisibility(atlas, atlasDepth, identity, position, normal, direction, enabled);
}

#include "LumenTranslucentReceiver.metal"

// Metal 2.1 adds the attribute; guaranteed cross-pass invariance also needs
// the runtime preserveInvariance option (macOS 11 / iOS 14 or newer).
#if __METAL_VERSION__ >= 210
#define EVANS_POSITION [[position, invariant]]
#else
#define EVANS_POSITION [[position]]
#endif

// Karis' smooth inverse-square window; Filament, Punctual lights.
// The host canonicalizes range: zero is unbounded, positive is finite support.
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

float LightRangeWindow(float3 offset, float radius)
{
    if (radius <= 0.0f)
    {
        return 1.0f;
    }
    if (any(abs(offset) >= float3(radius)))
    {
        return 0.0f;
    }
    float3 normalizedOffset = offset / radius;
    float squaredFraction = dot(normalizedOffset, normalizedOffset);
    float window = max(1.0f - squaredFraction * squaredFraction, 0.0f);
    return window * window;
}

// Contact variants read the matching opaque sample; inactive draws retain their
// ordinary entry points. MSL keeps material varyings at pixel-centre interpolation.
#ifndef EVANS_CONTACT_SHADOWS
#define EVANS_CONTACT_SHADOWS 0
#endif
#ifndef EVANS_CONTACT_MULTISAMPLE
#define EVANS_CONTACT_MULTISAMPLE 0
#endif

constant uint MaximumLights = 4;

constant float ShadowStrength = 0.55;
constant float Pi = 3.141592653589793;
constant float MinimumRoughness = 0.045;
constant float MinimumCosine = 0.0001;
constant float DielectricReflectance = 0.04;
constant float SrgbLinearScale = 12.92;
constant float SrgbPowerOffset = 0.055;
constant float SrgbPowerScale = 1.055;
constant float SrgbExponent = 2.4;
constant float SrgbLinearThreshold = 0.04045;
constant float NormalizeEpsilon = 1.0e-12;
constant float HomogeneousEpsilon = 1.0e-7;
constant float UvDeterminantEpsilon = 1.0e-10;
constant float DistanceEpsilon = 1.0e-6;
constant float ParallelAxisThreshold = 0.999;
constant float OutlineWorldScale = 0.01;
constant float MinimumShadowCosine = 0.15;
constant float MaximumReceiverBias = 0.0045;
constant float ReceiverBias = 0.00035;
constant float ReceiverSlopeBias = 0.00060;
constant float AreaSampleWeight = 0.25;
constant float OutlineMode = 1.5;
constant int DirectionalLight = 0;
constant int PointLight = 1;
constant int RectangularLight = 2;
constant int AreaGridSize = 2;

struct EvansVertex
{
    float Values[12];
};

struct LightConstants
{
    float4 PositionType;
    float4 DirectionIntensity;
    float4 ColorCastShadows;
    float4 AreaSizePadding;
};

struct DrawConstants
{
    float4 World[4];
    float4 NormalWorld[4];
    float4 ViewProjection[4];
    float4 LightViewProjection[4];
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

struct VertexOutput
{
    float4 Position EVANS_POSITION;
    float3 WorldPosition;
    float3 Normal;
    float4 Color;
    float4 LightPosition;
    float2 TexCoord;
    float3 DiffuseFront;
    float3 DiffuseBack;
    float3 SpecularFront;
    float3 SpecularBack;
    float3 ShadowDiffuseFront;
    float3 ShadowSpecularFront;
    float3 ShadowDiffuseBack;
    float3 ShadowSpecularBack;
};

float4 TransformRows(constant float4* rows, float4 value)
{
    return float4(dot(rows[0], value), dot(rows[1], value), dot(rows[2], value), dot(rows[3], value));
}

float3 SRGBToLinear(float3 color)
{
    float3 low = color / SrgbLinearScale;
    float3 high = pow((color + SrgbPowerOffset) / SrgbPowerScale, SrgbExponent);
    return float3(color.r <= SrgbLinearThreshold ? low.r : high.r, color.g <= SrgbLinearThreshold ? low.g : high.g,
                  color.b <= SrgbLinearThreshold ? low.b : high.b);
}

float3 PrepareDisplayLinear(float3 color)
{
    color = max(color, 0.0);
    color /= max(1.0, max(color.r, max(color.g, color.b)));
    return saturate(color);
}

float3 NormalizeSafe(float3 value, float3 fallbackValue)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > NormalizeEpsilon ? value * rsqrt(lengthSquared) : fallbackValue;
}

void EvaluateVertexLight(constant ShadowAtlasBlock& atlas, depth2d<float, access::read> atlasDepth,
                         texture2d<float, access::read> atlasMoments, float3 position, float3 normal,
                         constant DrawConstants& constants, thread float3& diffuse, thread float3& specular,
                         thread float3& shadowDiffuse, thread float3& shadowSpecular)
{
    diffuse = float3(0.0);
    specular = float3(0.0);
    shadowDiffuse = shadowSpecular = float3(0.0);
    float3 viewDirection = NormalizeSafe(constants.CameraLightCount.xyz - position, normal);
    for (uint lightIndex = 0; lightIndex < min(uint(constants.CameraLightCount.w), MaximumLights); ++lightIndex)
    {
        LightConstants light = constants.Lights[lightIndex];
        uint type = uint(light.PositionType.w + 0.5);
        float3 emission = NormalizeSafe(light.DirectionIntensity.xyz, float3(0.0, -1.0, 0.0));
        float3 axis = abs(emission.y) < ParallelAxisThreshold ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 tangent = NormalizeSafe(cross(axis, emission), float3(1.0, 0.0, 0.0));
        float3 bitangent = cross(emission, tangent);
        const uint AreaSampleCount = 4;
        uint count = type == RectangularLight ? AreaSampleCount : 1;
        for (uint sampleIndex = 0; sampleIndex < count; ++sampleIndex)
        {
            const float QuarterExtent = 0.25;
            float2 offset =
                float2(sampleIndex % 2 == 0 ? -1.0 : 1.0, sampleIndex / 2 == 0 ? -1.0 : 1.0) * QuarterExtent;
            float3 samplePosition = light.PositionType.xyz + tangent * offset.x * light.AreaSizePadding.x +
                                    bitangent * offset.y * light.AreaSizePadding.y;
            float3 toLight =
                type == DirectionalLight
                    ? light.DirectionIntensity.xyz
                    : ((type == PointLight || int(type) == 3) ? light.PositionType.xyz : samplePosition) - position;
            float3 direction = NormalizeSafe(toLight, normal);
            float attenuation = type == DirectionalLight
                                    ? 1.0
                                    : (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                       SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, toLight,
                                                      light.AreaSizePadding.xy)) /
                                          max(dot(toLight, toLight), DistanceEpsilon);
            if (type == RectangularLight)
            {
                attenuation *= max(dot(emission, -direction), 0.0) / float(AreaSampleCount);
            }
            float3 radiance = max(light.ColorCastShadows.rgb, 0.0) * max(light.DirectionIntensity.w, 0.0) * attenuation;
            if (lightIndex != int(constants.RenderParameters.z) && light.ColorCastShadows.w > 1.5)
            {
                radiance *= AtlasVertexVisibility(atlas, atlasDepth, atlasMoments, light.ColorCastShadows.w, position,
                                                  normal, direction, constants.RenderParameters.x > 0.5);
            }
            float cosine = max(dot(normal, direction), 0.0);
            float3 diffuseContribution = radiance * cosine;
            float3 specularContribution =
                cosine > 0.0 ? radiance * pow(max(dot(normal, NormalizeSafe(direction + viewDirection, normal)), 0.0),
                                              max(constants.MaterialParameters.x, 1.0))
                             : float3(0.0);
            diffuse += diffuseContribution;
            specular += specularContribution;
            if (int(lightIndex) == int(constants.RenderParameters.z))
            {
                shadowDiffuse += diffuseContribution;
                shadowSpecular += specularContribution;
            }
        }
    }
}

vertex VertexOutput EvansVertexMain(constant ShadowAtlasBlock& atlas [[buffer(13)]],
                                    depth2d<float, access::read> atlasDepth [[texture(23)]],
                                    texture2d<float, access::read> atlasMoments [[texture(24)]],
                                    device const EvansVertex* vertices [[buffer(0)]],
                                    constant DrawConstants& constants [[buffer(1)]], uint vertexId [[vertex_id]])
{
    const device EvansVertex& input = vertices[vertexId];
    const float3 position = float3(input.Values[0], input.Values[1], input.Values[2]);
    const float3 inputNormal = float3(input.Values[3], input.Values[4], input.Values[5]);
    float4 worldPosition = TransformRows(constants.World, float4(position, 1.0));
    float3 normal =
        NormalizeSafe(TransformRows(constants.NormalWorld, float4(inputNormal, 0.0)).xyz, float3(0.0, 1.0, 0.0));
    if (constants.RenderParameters.y > OutlineMode)
    {
        worldPosition.xyz += normal * (constants.MaterialParameters.w * OutlineWorldScale);
    }

    VertexOutput output;
    output.Position = TransformRows(constants.ViewProjection, worldPosition);
    output.WorldPosition = worldPosition.xyz / max(abs(worldPosition.w), HomogeneousEpsilon);
    output.Normal = normal;
    output.Color =
        float4(SRGBToLinear(saturate(float3(input.Values[6], input.Values[7], input.Values[8]))), input.Values[9]);
    output.LightPosition = TransformRows(constants.LightViewProjection, worldPosition);
    output.TexCoord = float2(input.Values[10], 1.0 - input.Values[11]);
    EvaluateVertexLight(atlas, atlasDepth, atlasMoments, output.WorldPosition, normal, constants, output.DiffuseFront,
                        output.SpecularFront, output.ShadowDiffuseFront, output.ShadowSpecularFront);
    EvaluateVertexLight(atlas, atlasDepth, atlasMoments, output.WorldPosition, -normal, constants, output.DiffuseBack,
                        output.SpecularBack, output.ShadowDiffuseBack, output.ShadowSpecularBack);
    return output;
}

#include "MaterialCoverage.metal"

// Each light matrix is four CPU row vectors; the full block matches the
// renderer's 336-byte shadow receiver contract. Depth textures use top-left coordinates.
constant uint CsmCascadeLimit = 4;
constant float CsmProjectionEpsilon = 1.0e-7;
constant float CsmDirectionEpsilon = 1.0e-12;
constant float CsmOverlapEpsilon = 1.0e-6;
constant float CsmMinimumCosine = 0.15;
constant float CsmConstantBias = 0.00035;
constant float CsmSlopeBias = 0.00060;
constant float CsmMaximumBias = 0.0045;
constant float CsmShadowStrength = 0.55;

struct CascadeConstants
{
    float4 LightRows[CsmCascadeLimit][4];
    float4 FarDepths;
    float4 BlendDepths;
    float4 EyeDepthPlane;
    float4 Parameters; // near, far, count, map resolution
    float4 Filtering;  // radius (zero means hard), comparison count, reserved
};

#include "CascadedShadowReceiver.metal"

float SampleShadow(VertexOutput input, constant DrawConstants& constants, depth2d<float, access::read> shadowMap,
                   float4 filtering, float3 surfaceNormal, float3 directionToLight)
{
    if (constants.RenderParameters.x < 0.5 || abs(input.LightPosition.w) < HomogeneousEpsilon)
    {
        return 1.0;
    }

    const float3 projected = input.LightPosition.xyz / input.LightPosition.w;
    const float2 uv = float2(projected.x * 0.5 + 0.5, -projected.y * 0.5 + 0.5);
    if (!all(uv >= 0.0) || !all(uv <= 1.0) || projected.z < 0.0 || projected.z > 1.0)
    {
        return 1.0;
    }

    const uint width = shadowMap.get_width();
    const uint height = shadowMap.get_height();
    if (width == 0 || height == 0)
    {
        return 1.0;
    }
    float directionLengthSquared = dot(directionToLight, directionToLight);
    float3 direction =
        directionLengthSquared > NormalizeEpsilon ? directionToLight * rsqrt(directionLengthSquared) : surfaceNormal;
    float normalToLight = saturate(dot(surfaceNormal, direction));
    float sineToLight = sqrt(max(1.0 - normalToLight * normalToLight, 0.0));
    float slope = sineToLight / max(normalToLight, MinimumShadowCosine);
    float receiverBias = min(MaximumReceiverBias, ReceiverBias + ReceiverSlopeBias * slope);
    // Hard mode compares a single nearest texel without bilinear mixing.
    if (filtering.x == 0.0)
    {
        int2 pixel = clamp(int2(floor(uv * float2(width, height))), int2(0), int2(width, height) - 1);
        return 1.0 - ShadowStrength * (projected.z - receiverBias > shadowMap.read(uint2(pixel)) ? 1.0 : 0.0);
    }
    float2 texelPosition = uv * float2(width, height) - 0.5;
    float2 interpolation = fract(texelPosition);
    int2 basePixel = int2(floor(texelPosition));
    float occlusion = 0.0;
    for (int y = -int(filtering.x); y <= int(filtering.x); ++y)
    {
        for (int x = -int(filtering.x); x <= int(filtering.x); ++x)
        {
            int2 pixel00 = clamp(basePixel + int2(x, y), int2(0), int2(width - 1, height - 1));
            int2 pixel10 = clamp(pixel00 + int2(1, 0), int2(0), int2(width - 1, height - 1));
            int2 pixel01 = clamp(pixel00 + int2(0, 1), int2(0), int2(width - 1, height - 1));
            int2 pixel11 = clamp(pixel00 + int2(1, 1), int2(0), int2(width - 1, height - 1));
            float comparisonDepth = projected.z - receiverBias;
            float comparison00 = comparisonDepth > shadowMap.read(uint2(pixel00)) ? 1.0 : 0.0;
            float comparison10 = comparisonDepth > shadowMap.read(uint2(pixel10)) ? 1.0 : 0.0;
            float comparison01 = comparisonDepth > shadowMap.read(uint2(pixel01)) ? 1.0 : 0.0;
            float comparison11 = comparisonDepth > shadowMap.read(uint2(pixel11)) ? 1.0 : 0.0;
            float comparisonTop = mix(comparison00, comparison10, interpolation.x);
            float comparisonBottom = mix(comparison01, comparison11, interpolation.x);
            occlusion += mix(comparisonTop, comparisonBottom, interpolation.y);
        }
    }
    return 1.0 - ShadowStrength * occlusion / filtering.y;
}

float3 ResolveSurfaceNormal(VertexOutput input, constant DrawConstants& constants, texture2d<float> normalMap,
                            sampler surfaceSampler, bool frontFacing)
{
    float3 normal = NormalizeSafe(input.Normal, float3(0.0, 1.0, 0.0));
    if (!frontFacing)
    {
        normal = -normal;
    }
    return normal;
}

void AccumulateLightSample(float3 lightDirection, float3 radiance, float visibility, float3 normal,
                           float3 viewDirection, constant DrawConstants& constants, thread float3& diffuseLight,
                           thread float3& specularLight)
{
    float lengthSquared = dot(lightDirection, lightDirection);
    if (lengthSquared <= NormalizeEpsilon)
    {
        return;
    }
    float3 direction = lightDirection * rsqrt(lengthSquared);
    float normalToLight = max(dot(normal, direction), 0.0);
    if (normalToLight <= 0.0)
    {
        return;
    }
    float3 visibleRadiance = radiance * visibility;
    diffuseLight += visibleRadiance * normalToLight;
    float3 halfVector = NormalizeSafe(direction + viewDirection, normal);
    float specularAmount = pow(max(dot(normal, halfVector), 0.0), max(constants.MaterialParameters.x, 1.0));
    specularLight += visibleRadiance * specularAmount;
}

void AccumulateSceneLight(uint lightIndex, VertexOutput input, float3 normal, float3 viewDirection,
                          constant DrawConstants& constants, depth2d<float, access::read> shadowMap, float4 filtering,
                          thread float3& diffuseLight, thread float3& specularLight)
{
    LightConstants light = constants.Lights[lightIndex];
    uint type = uint(light.PositionType.w + 0.5);
    float3 shadowDirection =
        type == DirectionalLight ? light.DirectionIntensity.xyz : light.PositionType.xyz - input.WorldPosition;
    bool isShadowLight = int(lightIndex) == int(constants.RenderParameters.z) && light.ColorCastShadows.w > 0.5;
    float visibility =
        isShadowLight ? SampleShadow(input, constants, shadowMap, filtering, normal, shadowDirection) : 1.0;
    float3 radiance = max(light.ColorCastShadows.rgb, 0.0) * max(light.DirectionIntensity.w, 0.0);
    if (type == DirectionalLight)
    {
        AccumulateLightSample(light.DirectionIntensity.xyz, radiance, visibility, normal, viewDirection, constants,
                              diffuseLight, specularLight);
        return;
    }
    if ((type == PointLight || int(type) == 3))
    {
        float3 toLight = light.PositionType.xyz - input.WorldPosition;
        float distanceSquared = max(dot(toLight, toLight), DistanceEpsilon);
        AccumulateLightSample(toLight,
                              radiance *
                                  (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                   SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz, toLight,
                                                  light.AreaSizePadding.xy)) /
                                  distanceSquared,
                              visibility, normal, viewDirection, constants, diffuseLight, specularLight);
        return;
    }
    float3 emissionDirection = NormalizeSafe(light.DirectionIntensity.xyz, float3(0.0, -1.0, 0.0));
    float3 helper = abs(emissionDirection.y) < ParallelAxisThreshold ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = NormalizeSafe(cross(helper, emissionDirection), float3(1.0, 0.0, 0.0));
    float3 bitangent = NormalizeSafe(cross(emissionDirection, tangent), float3(0.0, 0.0, 1.0));
    for (int sampleY = 0; sampleY < AreaGridSize; ++sampleY)
    {
        for (int sampleX = 0; sampleX < AreaGridSize; ++sampleX)
        {
            float offsetX = sampleX == 0 ? -AreaSampleWeight : AreaSampleWeight;
            float offsetY = sampleY == 0 ? -AreaSampleWeight : AreaSampleWeight;
            float3 samplePosition = light.PositionType.xyz + tangent * (offsetX * light.AreaSizePadding.x) +
                                    bitangent * (offsetY * light.AreaSizePadding.y);
            float3 toLight = samplePosition - input.WorldPosition;
            float distanceSquared = max(dot(toLight, toLight), DistanceEpsilon);
            float3 direction = toLight * rsqrt(distanceSquared);
            float emitterCosine = max(dot(emissionDirection, -direction), 0.0);
            AccumulateLightSample(direction,
                                  radiance * (AreaSampleWeight * emitterCosine *
                                              (LightRangeWindow(toLight, light.AreaSizePadding.z) *
                                               SpotConeWindow(light.PositionType.w, light.DirectionIntensity.xyz,
                                                              toLight, light.AreaSizePadding.xy)) /
                                              distanceSquared),
                                  visibility, normal, viewDirection, constants, diffuseLight, specularLight);
        }
    }
}

// Transparent fragments use their own depth, then ordinary source-over blends
// the fogged radiance. The standalone VolumetricFog source produces the atlas.
#include "SurfaceFog.metal"
float4 EvaluateMaterialSurface(constant ShadowAtlasBlock& atlas, VertexOutput input, constant DrawConstants& constants,
                               constant CascadeConstants& cascades, constant SurfaceFogParameters& fog,
                               texture2d<float> fogAtlas, constant LumenVolumeParameters& lumenVolume,
                               texture2d<float> lumenAtlas, depth2d<float, access::read> cascade0,
                               depth2d<float, access::read> cascade1, depth2d<float, access::read> cascade2,
                               depth2d<float, access::read> cascade3, depth2d<float, access::read> shadowMap,
                               texture2d<float> diffuseMap, texture2d<float> normalMap, texture2d<float> opacityMap,
                               sampler surfaceSampler, bool frontFacing, float contactVisibility = 1.0)
{
    EVMaterialCoverage material = ReadMaterialCoverage(input, constants, diffuseMap, opacityMap, surfaceSampler);
    float4 diffuseSample = material.Diffuse;
    float alpha = material.Alpha;
    ApplyAlphaClip(alpha, constants);
    // Rasterize the same triangle depth as the fill; keep a pixel-width edge.
    if (constants.RenderParameters.y > 1.0 && constants.RenderParameters.y < 1.5)
    {
        float3 wireBary = input.Color.rgb;
        float3 wireDx = dfdx(wireBary), wireDy = dfdy(wireBary);
        float3 wireDistance = wireBary / max(sqrt(wireDx * wireDx + wireDy * wireDy), 1.0e-8);
        if (min(wireDistance.x, min(wireDistance.y, wireDistance.z)) > 0.75)
        {
            discard_fragment();
        }
    }
    if (constants.RenderParameters.y > 0.5)
    {
        return float4(
            ApplySurfaceFog(SRGBToLinear(saturate(constants.PipelineColor.rgb)), input.Position.xyz, fog, fogAtlas),
            alpha);
    }
    float3 surfaceBase = input.Color.rgb * max(constants.PipelineColor.rgb, 0.0) * max(diffuseSample.rgb, 0.0);
    float3 normal = ResolveSurfaceNormal(input, constants, normalMap, surfaceSampler, frontFacing);
    float3 viewDirection = NormalizeSafe(constants.CameraLightCount.xyz - input.WorldPosition, normal);
    float3 diffuseLight = frontFacing ? input.DiffuseFront : input.DiffuseBack;
    float3 specularLight = frontFacing ? input.SpecularFront : input.SpecularBack;
    int shadowIndex = int(constants.RenderParameters.z);
    if (shadowIndex >= 0 && shadowIndex < int(MaximumLights) && constants.Lights[shadowIndex].ColorCastShadows.w > 0.5)
    {
        LightConstants light = constants.Lights[shadowIndex];
        float3 direction = uint(light.PositionType.w + 0.5) == 0 ? light.DirectionIntensity.xyz
                                                                 : light.PositionType.xyz - input.WorldPosition;
        float visibility = cascades.Parameters.z > 0.0 && constants.RenderParameters.x >= 0.5
                               ? CsmVisibility(input.WorldPosition, normal, direction, cascades, cascade0, cascade1,
                                               cascade2, cascade3)
                               : SampleShadow(input, constants, shadowMap, cascades.Filtering, normal, direction);
        if (light.ColorCastShadows.w > 1.5)
        {
            visibility = AtlasSurfaceVisibility(atlas, shadowMap, light.ColorCastShadows.w, input.WorldPosition, normal,
                                                direction, constants.RenderParameters.x > 0.5);
        }
        // Compose raw primary/contact visibility before applying shadow strength once.
        if (contactVisibility < 1.0)
        {
            visibility = mix(1.0 - ShadowStrength, visibility, contactVisibility);
        }
        diffuseLight -= (1.0 - visibility) * (frontFacing ? input.ShadowDiffuseFront : input.ShadowDiffuseBack);
        specularLight -= (1.0 - visibility) * (frontFacing ? input.ShadowSpecularFront : input.ShadowSpecularBack);
    }
    float3 color = surfaceBase * max(constants.MaterialAmbientColor.rgb, 0.0) *
                       max(constants.AmbientColorStrength.rgb, 0.0) * max(constants.AmbientColorStrength.w, 0.0) +
                   surfaceBase * max(constants.MaterialDiffuseColor.rgb, 0.0) * diffuseLight +
                   max(constants.MaterialSpecularColor.rgb, 0.0) * specularLight +
                   max(constants.MaterialEmissiveColor.rgb, 0.0);
    color += surfaceBase * max(constants.MaterialDiffuseColor.rgb, 0.0) *
             LumenTranslucentIrradiance(input.WorldPosition, (frontFacing ? input.Normal : -input.Normal), lumenVolume,
                                        lumenAtlas);
    color = ApplySurfaceFog(color, input.Position.xyz, fog, fogAtlas);
    // Floating-point targets preserve radiance until display tone mapping.
    const float MaximumHalfFloatRadiance = 65504.0;
    return float4(constants.ShadingParameters.w > 0.5 ? clamp(color, 0.0, MaximumHalfFloatRadiance)
                                                      : PrepareDisplayLinear(color),
                  alpha);
}

fragment float4 EvansFragmentMain(
    constant ShadowAtlasBlock& atlas [[buffer(13)]], VertexOutput input [[stage_in]],
#if EVANS_CONTACT_SHADOWS
    texture2d_array<float, access::read> contactMask [[texture(15)]],
#if EVANS_CONTACT_MULTISAMPLE
    uint contactSample [[sample_id]],
#endif
#endif
    constant DrawConstants& constants [[buffer(1)]], constant CascadeConstants& cascades [[buffer(2)]],
    constant SurfaceFogParameters& fog [[buffer(4)]], texture2d<float> fogAtlas [[texture(14)]],
    constant LumenVolumeParameters& lumenVolume [[buffer(11)]], texture2d<float> lumenAtlas [[texture(19)]],
    depth2d<float, access::read> cascade0 [[texture(10)]], depth2d<float, access::read> cascade1 [[texture(11)]],
    depth2d<float, access::read> cascade2 [[texture(12)]], depth2d<float, access::read> cascade3 [[texture(13)]],
    depth2d<float, access::read> shadowMap [[texture(0)]], texture2d<float> diffuseMap [[texture(1)]],
    texture2d<float> normalMap [[texture(2)]], texture2d<float> opacityMap [[texture(3)]],
    sampler surfaceSampler [[sampler(0)]], bool frontFacing [[front_facing]])
{
    float contactVisibility = 1.0;
#if EVANS_CONTACT_SHADOWS
#if EVANS_CONTACT_MULTISAMPLE
    contactVisibility = contactMask.read(uint2(input.Position.xy), contactSample).x;
#else
    contactVisibility = contactMask.read(uint2(input.Position.xy), 0).x;
#endif
#endif
    return EvaluateMaterialSurface(atlas, input, constants, cascades, fog, fogAtlas, lumenVolume, lumenAtlas, cascade0,
                                   cascade1, cascade2, cascade3, shadowMap, diffuseMap, normalMap, opacityMap,
                                   surfaceSampler, frontFacing, contactVisibility);
}

struct WeightedCoverageParameters
{
    float4 Weights; // Opacity/depth exponents, depth scale, positive weight floor.
    uint4 Options;
};
struct WeightedSurfaceOutput
{
    float4 RadianceSum [[color(0)]];
    float Opacity [[color(1)]];
};
fragment WeightedSurfaceOutput EvansWeightedFragment(
    constant ShadowAtlasBlock& atlas [[buffer(13)]], VertexOutput input [[stage_in]],
    constant DrawConstants& constants [[buffer(1)]], constant CascadeConstants& cascades [[buffer(2)]],
    constant SurfaceFogParameters& fog [[buffer(4)]], texture2d<float> fogAtlas [[texture(14)]],
    constant LumenVolumeParameters& lumenVolume [[buffer(11)]], texture2d<float> lumenAtlas [[texture(19)]],
    depth2d<float, access::read> cascade0 [[texture(10)]], depth2d<float, access::read> cascade1 [[texture(11)]],
    depth2d<float, access::read> cascade2 [[texture(12)]], depth2d<float, access::read> cascade3 [[texture(13)]],
    depth2d<float, access::read> shadowMap [[texture(0)]], texture2d<float> diffuseMap [[texture(1)]],
    texture2d<float> normalMap [[texture(2)]], texture2d<float> opacityMap [[texture(3)]],
    sampler surfaceSampler [[sampler(0)]], constant WeightedCoverageParameters& transparency [[buffer(5)]],
    bool frontFacing [[front_facing]])
{
    // Preserve this model's lighting and fragment-depth fog before accumulation.
    float4 surface = EvaluateMaterialSurface(atlas, input, constants, cascades, fog, fogAtlas, lumenVolume, lumenAtlas,
                                             cascade0, cascade1, cascade2, cascade3, shadowMap, diffuseMap, normalMap,
                                             opacityMap, surfaceSampler, frontFacing);
    float coverage = clamp(surface.a, 0.0, 1.0);
    WeightedSurfaceOutput output{float4(0.0), coverage};
    if (coverage == 0.0)
    {
        return output;
    }
    float depthFactor = 1.0 - clamp(input.Position.z, 0.0, 1.0) * transparency.Weights.z;
    float contribution =
        coverage *
        max(pow(coverage, transparency.Weights.x) * pow(depthFactor, transparency.Weights.y), transparency.Weights.w);
    output.RadianceSum = float4(surface.rgb * contribution, contribution);
    return output;
}
