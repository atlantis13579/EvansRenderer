#version 450

#include "ShadowAtlasReceiver.glsl"

// Filterable exponential variance and Hamburger four-moment shadows.
// Lauritzen (2008); Peters and Klein, Moment Shadow Mapping (2015).
// Affine-normalized exponential warps keep the clear value (1,1,1,1).
vec2 ShadowExponentialWarp(float depth)
{
    const float Exponent = 5.0;
    return vec2((exp(Exponent * depth) - 1.0) / (exp(Exponent) - 1.0),
                (1.0 - exp(-Exponent * depth)) / (1.0 - exp(-Exponent)));
}
vec2 ShadowExponentialSlope(float depth)
{
    const float Exponent = 5.0;
    return vec2(Exponent * exp(Exponent * depth) / (exp(Exponent) - 1.0),
                Exponent * exp(-Exponent * depth) / (1.0 - exp(-Exponent)));
}
vec4 EncodeShadowMoments(float depth, float variance, uint method)
{
    if (method == 1u)
    {
        vec2 warped = ShadowExponentialWarp(depth), slope = ShadowExponentialSlope(depth);
        vec2 second = warped * warped + variance * slope * slope;
        return vec4(warped.x, second.x, warped.y, second.y);
    }
    float squared = depth * depth;
    return vec4(depth, squared + variance, depth * (squared + 3.0 * variance),
                squared * squared + 6.0 * squared * variance + 3.0 * variance * variance);
}
float MomentChebyshev(vec2 moments, float receiver, float minimumVariance)
{
    float difference = receiver - moments.x;
    if (difference <= 0.0)
    {
        return 1.0;
    }
    float variance = max(moments.y - moments.x * moments.x, minimumVariance);
    return variance / max(variance + difference * difference, 1.0e-20);
}
float MomentShadowVisibility(vec4 moments, float receiver, float varianceFloor, float bleeding, float method)
{
    float visibility = MomentChebyshev(moments.xy, receiver, varianceFloor);
    if (method > 0.5 && method < 1.5)
    {
        vec2 warp = ShadowExponentialWarp(clamp(receiver, 0.0, 1.0));
        vec2 derivative = ShadowExponentialSlope(clamp(receiver, 0.0, 1.0));
        visibility = min(MomentChebyshev(moments.xy, warp.x, varianceFloor * derivative.x * derivative.x),
                         MomentChebyshev(moments.zw, warp.y, varianceFloor * derivative.y * derivative.y));
    }
    else if (method > 1.5)
    {
        // A small uniform-depth mixture regularizes the positive moment matrix.
        vec4 b = moments * 0.9999 + vec4(0.5, 1.0 / 3.0, 0.25, 0.2) * 0.0001;
        float d22 = b.y - b.x * b.x;
        float l32d22 = b.z - b.x * b.y;
        float d33d22 = (b.w - b.y * b.y) * d22 - l32d22 * l32d22;
        if (d22 > 1.0e-8 && d33d22 > 1.0e-12)
        {
            // Solve the Hankel moment system through its LDL transpose factors.
            float l32 = l32d22 / d22;
            vec3 polynomial = vec3(1.0, receiver - b.x, receiver * receiver - b.y);
            polynomial.z = (polynomial.z - l32 * polynomial.y) * d22 / d33d22;
            polynomial.y = polynomial.y / d22 - l32 * polynomial.z;
            polynomial.x -= dot(polynomial.yz, b.xy);
            if (abs(polynomial.z) > 1.0e-8)
            {
                float p = polynomial.y / polynomial.z, q = polynomial.x / polynomial.z;
                float root = sqrt(max(p * p * 0.25 - q, 0.0));
                float z1 = -0.5 * p - root, z2 = -0.5 * p + root;
                float occlusion = 0.0;
                if (receiver > z1)
                {
                    float first = receiver > z2 ? z1 : receiver;
                    float second = receiver > z2 ? receiver : z1;
                    float denominator = (z2 - second) * (receiver - z1);
                    if (abs(denominator) > 1.0e-12)
                    {
                        float weight = (first * z2 - b.x * (first + z2) + b.y) / denominator;
                        occlusion = (receiver > z2 ? 1.0 : 0.0) + weight;
                        visibility = 1.0 - clamp(occlusion, 0.0, 1.0);
                    }
                }
                else
                {
                    visibility = 1.0;
                }
            }
        }
    }
    return clamp((visibility - bleeding) / max(1.0 - bleeding, 0.0001), 0.0, 1.0);
}

#include "ShadowRayQuery.glsl"

// Independent Vulkan procedural cloud transport and opaque composition.
// Pharr, Jakob and Humphreys, PBRT v4, Volume Scattering and Equation of Transfer.
// https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance
// EVANS_CLOUD_COMPOSITE selects the resolved-scene consumer of paired S.rgb/T.rgb planes.
#if defined(EVANS_CLOUD_COMPOSITE)
// Resolved opaque composition consumes paired RGB transport planes.
#ifdef EVANS_VERTEX_STAGE
void main()
{
    const float FullscreenTriangleExtent = 3.0;
    vec2 corner = gl_VertexIndex == 0   ? vec2(-1.0)
                  : gl_VertexIndex == 1 ? vec2(FullscreenTriangleExtent, -1.0)
                                        : vec2(-1.0, FullscreenTriangleExtent);
    gl_Position = vec4(corner, 0.0, 1.0);
}
#else
layout(set = 0, binding = 0, std140, row_major) uniform FogParameters
{
    mat4 InverseCamera;
    vec4 DensityHeightRange;
    vec4 AmbientSource;
    vec4 ViewAndGrid;
    uvec4 StageSlicesSamplesEnabled;
    vec4 WaterBounds, WaterSun, WaterIrradiance, WaterWaveA, WaterWaveB;
}
Fog;
layout(set = 0, binding = 1) uniform sampler2D SceneRadiance;
layout(set = 0, binding = 2) uniform sampler2D SceneDepth;
layout(set = 0, binding = 3) uniform sampler2D CumulativeMedium;
layout(location = 0) out vec4 Result;

const float SampleMidpoint = 0.5;
const float MinimumRayLength = 1.0e-6;
const float MaximumStoredRadiance = 65504.0;
const vec4 IdentityMedium = vec4(0.0, 0.0, 0.0, 1.0);

vec3 PositionOnRay(vec2 uv, float depth)
{
    // The surface vertex shaders flip clip Y. Positive-height Vulkan viewports
    // give top-left image coordinates, so undo that flip before unprojection.
    vec2 ndc = uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    vec4 point = Fog.InverseCamera * vec4(ndc, depth, 1.0);
    return point.xyz / point.w;
}

vec4 ReadPrefixTransmission(vec2 uv, uint boundary)
{
    if (boundary == 0u)
    {
        return vec4(1, 1, 1, 1);
    }
    vec2 border = SampleMidpoint / Fog.ViewAndGrid.zw;
    vec2 localUV = clamp(uv, border, 1.0 - border);
    localUV.x = (float(boundary - 1u) + localUV.x) / float(Fog.StageSlicesSamplesEnabled.y);
    localUV.y = (localUV.y + 1.0) * 0.5;
    return textureLod(CumulativeMedium, localUV, 0.0);
}
vec4 ReadPrefix(vec2 uv, uint boundary)
{
    if (boundary == 0u)
    {
        return IdentityMedium;
    }
    vec2 border = SampleMidpoint / Fog.ViewAndGrid.zw;
    vec2 localUV = clamp(uv, border, 1.0 - border);
    localUV.x = (float(boundary - 1u) + localUV.x) / float(Fog.StageSlicesSamplesEnabled.y);
    localUV.y *= 0.5;
    return textureLod(CumulativeMedium, localUV, 0.0);
}
vec3 LakeTransport(vec3 origin, vec3 endpoint, vec3 background)
{
    vec4 body = Fog.WaterBounds;
    if (body.w <= 0.0)
    {
        return background;
    }
    vec3 delta = endpoint - origin;
    float reach = length(delta);
    vec3 dir = delta / max(reach, 1e-6);
    if (abs(dir.y) > 1e-5)
    {
        reach = min(reach, ((dir.y > 0.0 ? body.x : body.y) - origin.y) / dir.y);
    }
    float h = dot(dir.xz, dir.xz), offset = dot(origin.xz, dir.xz);
    if (h > 1e-5)
    {
        reach = min(reach,
                    (sqrt(max(0.0, offset * offset + h * (body.z * body.z - dot(origin.xz, origin.xz)))) - offset) / h);
    }
    reach = min(reach, 8.0 / body.w);
    if (reach <= 0.0)
    {
        return background;
    }
    vec3 sigma = body.w * vec3(2.5, 0.83, 0.64);
    float hg = 0.84 * pow(max(0.36, 1.16 - 0.8 * dot(dir, Fog.WaterSun.xyz)), -1.5);
    vec3 sourceColor = Fog.WaterIrradiance.rgb * vec3(0.015, 0.075, 0.10);
    vec3 S = vec3(0.0), T = vec3(1.0);
    // Anchor near samples to the eye; clipping the final segment then preserves
    // the phase of the shafts as the endpoint crosses a depth discontinuity.
    float t = 0.0, stride = 0.55;
    while (t < reach)
    {
        float nextT = min(t + stride, reach);
        vec3 segmentT = exp(-sigma * (nextT - t));
        vec3 p = origin + dir * (0.5 * (t + nextT));
        float depth = max(0.0, body.x - p.y), toSurface = depth / max(Fog.WaterSun.y, 0.05);
        vec2 q = p.xz + Fog.WaterSun.xz * toSurface;
        vec2 coord = vec2(dot(q, Fog.WaterWaveA.xy), dot(q, Fog.WaterWaveB.xy));
        vec2 phase = vec2(Fog.WaterWaveA.z, Fog.WaterWaveB.z);
        float warp = sin(dot(coord, vec2(0.43, -0.63)) + phase.x - phase.y);
        vec2 crests =
            coord + phase + vec2(2.1 * sin(coord.y + phase.y + 0.65 * warp), -1.2 * sin(0.63 * coord.x + phase.x));
        vec2 ridges = pow(clamp(0.5 + 0.5 * cos(crests), 0.0, 1.0), vec2(16.0, 12.0));
        vec2 strength = vec2(Fog.WaterWaveA.w, Fog.WaterWaveB.w);
        float total = strength.x + strength.y;
        float focus = mix(1.0, 0.07 + dot(strength * ridges, vec2(8.2, 5.8)) / max(total, 0.01),
                          min(1.0, 1.35 * total) * (1.0 - exp(-0.65 * depth)));
        S += T * (1.0 - segmentT) * sourceColor * (0.045 + hg * focus * exp(-0.85 * body.w * toSurface));
        T *= segmentT;
        t = nextT;
        stride *= 1.06;
    }
    return S + T * background;
}
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec2 uv = gl_FragCoord.xy / Fog.ViewAndGrid.xy;
    vec3 origin = PositionOnRay(uv, 0.0);
    float range = min(length(PositionOnRay(uv, 1.0) - origin), Fog.DensityHeightRange.w);
    vec3 hit = PositionOnRay(uv, texelFetch(SceneDepth, pixel, 0).r);
    float distance = length(hit - origin);
    float boundary = clamp(distance / max(range, MinimumRayLength), 0.0, 1.0) * float(Fog.StageSlicesSamplesEnabled.y);
    uint lower = uint(boundary), upper = min(lower + 1u, Fog.StageSlicesSamplesEnabled.y);
    vec4 medium = mix(ReadPrefix(uv, lower), ReadPrefix(uv, upper), fract(boundary));
    vec3 transmittance =
        (mix(ReadPrefixTransmission(uv, lower), ReadPrefixTransmission(uv, upper), fract(boundary))).rgb;
    vec4 scene = texelFetch(SceneRadiance, pixel, 0);
    vec3 lit = LakeTransport(origin, hit, scene.rgb * transmittance + medium.rgb);
    Result = vec4(clamp(lit, 0.0, MaximumStoredRadiance), scene.a);
}
#endif

#else
// Karis' smooth inverse-square window (Filament, Punctual lights).
// Range is measured at each emitter sample; zero keeps infinite support.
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

float LightRangeWindow(vec3 delta, float range)
{
    if (range <= 0.0)
    {
        return 1.0;
    }
    if (any(greaterThanEqual(abs(delta), vec3(range))))
    {
        return 0.0;
    }
    vec3 ratio = delta / range;
    float radiusFractionSquared = dot(ratio, ratio);
    float window = clamp(1.0 - radiusFractionSquared * radiusFractionSquared, 0.0, 1.0);
    return window * window;
}

// Independent Vulkan single-scattering producer. Each invocation integrates a
// local depth segment; ordered prefix composition produces the cumulative atlas.
// Hillis and Steele, "Data Parallel Algorithms" (1986).
// Phase convention: https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions
// Single scattering includes camera and incident-light extinction. Opaque
// visibility uses the selected primary shadow filter; rectangles use quadrature.
#ifdef EVANS_VERTEX_STAGE
void main()
{
    const float TriangleEdge = 3.0;
    vec2 corner = gl_VertexIndex == 1   ? vec2(TriangleEdge, -1.0)
                  : gl_VertexIndex == 2 ? vec2(-1.0, TriangleEdge)
                                        : vec2(-1.0);
    gl_Position = vec4(corner, 0.0, 1.0);
}
#else
const uint SceneLightLimit = 4u;
const uint ShadowCascadeLimit = 4u;
struct LightRecord
{
    vec4 PositionKind;
    vec4 DirectionStrength;
    vec4 ColorCastsShadow;
    vec4 RectangleExtent;
};
// The host packs 128-byte camera data, 704-byte lights, 112-byte shadow
// descriptors and 96-byte bounded-medium and cloud coefficients in the dynamic UBO.
// Each pass owns a distinct dynamic UBO range and immutable descriptor set.
layout(set = 0, binding = 0, std140, row_major) uniform TransportParameters
{
    mat4 InverseCamera;
    vec4 DensityHeightRange;
    vec4 AmbientRadiance;
    vec4 ViewportCells;
    uvec4 MediumControl;
    vec4 AlbedoPhase;
    vec4 IntensityBias;
    uvec4 LightControl;
    mat4 PrimaryShadowMatrix;
    LightRecord SceneLights[SceneLightLimit];
    mat4 CascadeMatrices[ShadowCascadeLimit];
    vec4 CascadeFarPlanes;
    vec4 CascadeBlendPlanes;
    vec4 EyeDepthPlane;
    vec4 CascadeParameters;
    vec4 ShadowFilter;
    vec4 ShadowEncoding[ShadowCascadeLimit + 1u];
    vec4 ShadowParameters;
    uvec4 ShadowOptions;
    vec4 AbsorptionDensity;
    vec4 ScatteringModulation;
    vec4 EmissionFrequency;
    vec4 BoundsMinimum;
    vec4 BoundsMaximum;
    uvec4 MaterialOptions;
    vec4 DensityGrid;
    vec4 CloudCoverageWeather; // coverage, weather variation, weather frequency, shape frequency
    vec4 CloudDetailProfile;   // erosion frequency/strength, bottom fade end, top fade start
    vec4 CloudOffsetSeed;      // world-space field offset XYZ, integer seed
    vec4 CloudShape;           // horizontal edge fade, density contrast, reserved
}
Parameters;
// Full-scene storage preserves lights before the opaque depth interval.
layout(set = 0, binding = 7, std430) readonly buffer VolumeSceneStorage
{
    LightRecord VolumeSceneLights[];
};
layout(set = 0, binding = 1) uniform sampler2D PreviousTransport;
layout(set = 0, binding = 2) uniform sampler2D PrimaryShadowDepth;
layout(set = 0, binding = 3) uniform sampler2D FirstCascadeDepth;
layout(set = 0, binding = 4) uniform sampler2D SecondCascadeDepth;
layout(set = 0, binding = 5) uniform sampler2D ThirdCascadeDepth;
layout(set = 0, binding = 6) uniform sampler2D FourthCascadeDepth;
layout(set = 0, binding = 8) uniform sampler2D DensityAtlas;
layout(location = 0) out vec4 IntegratedTransport;

const float Pi = 3.14159265358979323846;
const float OpticalDepthCeiling = 80.0;
const float SmallRayDistance = 1.0e-6;
const float SmallSquaredLightDistance = 1.0e-4;
const float SmallProjectiveW = 1.0e-7;
const float HalfFloatCeiling = 65504.0;
const float ParallelNormalThreshold = 0.99;
const uint DirectionalKind = 0u, PointKind = 1u;
const uint PrimaryShadowMode = 1u, CascadeShadowMode = 2u;
const int RectangleSamplesPerAxis = 2;
const float RectangleSampleWeight = 1.0 / float(RectangleSamplesPerAxis * RectangleSamplesPerAxis);

vec3 DirectionOr(vec3 value, vec3 fallback)
{
    float squaredLength = dot(value, value);
    return squaredLength > SmallSquaredLightDistance ? value * inversesqrt(squaredLength) : fallback;
}
vec3 CameraRayPosition(vec2 uv, float depth)
{
    // Positive-height viewports address images from the top left. Undo the
    // surface vertex shader's clip-Y flip before applying the canonical inverse.
    vec2 clipXY = vec2(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
    vec4 homogeneous = Parameters.InverseCamera * vec4(clipXY, depth, 1.0);
    return homogeneous.xyz / homogeneous.w;
}
float PhaseProbability(vec3 towardEmitter, vec3 outwardCameraRay)
{
    float cosine = clamp(dot(towardEmitter, outwardCameraRay), -1.0, 1.0);
    float g = Parameters.AlbedoPhase.w;
    // Actual incoming and outgoing travel vectors are both negated here.
    // Positive g peaks at equal travel directions (cosine = +1).
    float denominator = 1.0 + g * g - 2.0 * g * cosine;
    return (1.0 - g * g) / (4.0 * Pi * denominator * sqrt(denominator));
}
float CompareDepth(sampler2D image, ivec2 location, float receiver)
{
    if (any(lessThan(location, ivec2(0))) || any(greaterThanEqual(location, textureSize(image, 0))))
    {
        return 1.0;
    }
    return receiver <= texelFetch(image, location, 0).r ? 1.0 : 0.0;
}
float BilinearVisibility(sampler2D image, vec2 uv, float receiver)
{
    vec2 pixel = uv * vec2(textureSize(image, 0)) - 0.5;
    ivec2 corner = ivec2(floor(pixel));
    vec2 fraction = fract(pixel);
    float top =
        mix(CompareDepth(image, corner, receiver), CompareDepth(image, corner + ivec2(1, 0), receiver), fraction.x);
    float bottom = mix(CompareDepth(image, corner + ivec2(0, 1), receiver),
                       CompareDepth(image, corner + ivec2(1, 1), receiver), fraction.x);
    return mix(top, bottom, fraction.y);
}
ivec2 ShadowExtent(uint map)
{
    if (map == 0u)
    {
        return textureSize(PrimaryShadowDepth, 0);
    }
    if (map == 1u)
    {
        return textureSize(FirstCascadeDepth, 0);
    }
    if (map == 2u)
    {
        return textureSize(SecondCascadeDepth, 0);
    }
    if (map == 3u)
    {
        return textureSize(ThirdCascadeDepth, 0);
    }
    return textureSize(FourthCascadeDepth, 0);
}
float ShadowDepthAt(uint map, ivec2 pixel)
{
    if (map == 0u)
    {
        return texelFetch(PrimaryShadowDepth, pixel, 0).r;
    }
    if (map == 1u)
    {
        return texelFetch(FirstCascadeDepth, pixel, 0).r;
    }
    if (map == 2u)
    {
        return texelFetch(SecondCascadeDepth, pixel, 0).r;
    }
    if (map == 3u)
    {
        return texelFetch(ThirdCascadeDepth, pixel, 0).r;
    }
    return texelFetch(FourthCascadeDepth, pixel, 0).r;
}
// Fernando, "Percentage-Closer Soft Shadows" (SIGGRAPH 2005 sketch).
// https://developer.download.nvidia.com/shaderlibrary/docs/shadow_PCSS.pdf
// Blockers are averaged in linear light distance, not projected depth. Bias
// classifies blockers/comparisons but does not change the penumbra geometry.
// The disk quadrature is deterministic; both loops have independent GUI budgets.
const float PcssPi = 3.14159265358979323846;
const float GoldenAngle = PcssPi * (3.0 - sqrt(5.0));
const float PcssProjectionEpsilon = 1.0e-7;
const float MaximumMapFraction = 0.25;

vec2 DiskSample(uint index, uint count)
{
    float angle = float(index) * GoldenAngle;
    float radius = sqrt((float(index) + 0.5) / float(count));
    return radius * vec2(cos(angle), sin(angle));
}
float LinearLightDistance(float depth, vec4 projection)
{
    if (projection.x == 0.0)
    {
        return depth * projection.y;
    }
    return projection.x * projection.y / (projection.y - depth * (projection.y - projection.x));
}
vec2 CappedFootprint(vec2 radius, ivec2 extent, float requestedLimit)
{
    vec2 texels = radius * vec2(extent);
    float largest = max(texels.x, texels.y);
    float limit = min(requestedLimit, float(min(extent.x, extent.y)) * MaximumMapFraction);
    // A uniform scale preserves non-square projection/texture ellipses.
    return largest > limit ? radius * (limit / largest) : radius;
}
float VisibilityTexel(uint map, ivec2 pixel, float receiver)
{
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, ShadowExtent(map))))
    {
        return 1.0;
    }
    return receiver <= ShadowDepthAt(map, pixel) ? 1.0 : 0.0;
}
float ComparisonBilinear(uint map, vec2 uv, float receiver)
{
    vec2 texel = uv * vec2(ShadowExtent(map)) - 0.5;
    ivec2 origin = ivec2(floor(texel));
    vec2 fraction = fract(texel);
    float upper =
        mix(VisibilityTexel(map, origin, receiver), VisibilityTexel(map, origin + ivec2(1, 0), receiver), fraction.x);
    float lower = mix(VisibilityTexel(map, origin + ivec2(0, 1), receiver),
                      VisibilityTexel(map, origin + ivec2(1, 1), receiver), fraction.x);
    return mix(upper, lower, fraction.y);
}
float PcssVisibility(uint map, vec4 clip, float bias)
{
    if ((Parameters.ShadowOptions.z & (1u << map)) == 0u || clip.w <= PcssProjectionEpsilon)
    {
        return 1.0;
    }
    vec3 ndc = clip.xyz / clip.w;
    // Native Vulkan depth producers flip clip Y for a positive-height viewport.
    // The resulting image and this kernel both use top-left coordinates.
    vec2 uv = ndc.xy * vec2(0.5, -0.5) + 0.5;
    if (ndc.z < 0.0 || ndc.z > 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    {
        return 1.0;
    }
    ivec2 extent = ShadowExtent(map);
    vec4 projection = Parameters.ShadowEncoding[map];
    bool perspective = projection.x > 0.0;
    float emitter = perspective ? Parameters.ShadowParameters.x : Parameters.ShadowParameters.y;
    float receiver = ndc.z - bias;
    if (emitter == 0.0)
    {
        return VisibilityTexel(map, min(ivec2(uv * vec2(extent)), extent - 1), receiver);
    }
    float receiverDistance = LinearLightDistance(ndc.z, projection);
    if (receiverDistance <= 0.0)
    {
        return 1.0;
    }
    float searchWidth = perspective ? emitter * max(receiverDistance - projection.x, 0.0) / receiverDistance
                                    : emitter * receiverDistance;
    vec2 searchRadius = CappedFootprint(searchWidth / projection.zw, extent, Parameters.ShadowParameters.z);
    float blockerDistance = 0.0;
    uint blockers = 0u;
    for (uint index = 0u; index < Parameters.ShadowOptions.x; ++index)
    {
        ivec2 pixel = ivec2(floor((uv + DiskSample(index, Parameters.ShadowOptions.x) * searchRadius) * vec2(extent)));
        if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, extent)))
        {
            continue;
        }
        float depth = ShadowDepthAt(map, pixel);
        if (depth < receiver)
        {
            blockerDistance += LinearLightDistance(depth, projection);
            ++blockers;
        }
    }
    if (blockers == 0u)
    {
        return 1.0;
    }
    blockerDistance /= float(blockers);
    float separation = max(receiverDistance - blockerDistance, 0.0);
    // Perspective widths are measured at the near plane. An orthographic
    // directional emitter uses tan(angular half-angle) times the separation.
    float filterWidth = emitter * separation;
    if (perspective)
    {
        filterWidth *= projection.x / (blockerDistance * receiverDistance);
    }
    vec2 filterRadius = CappedFootprint(filterWidth / projection.zw, extent, Parameters.ShadowParameters.w);
    float visible = 0.0;
    for (uint index = 0u; index < Parameters.ShadowOptions.y; ++index)
    {
        visible += ComparisonBilinear(map, uv + DiskSample(index, Parameters.ShadowOptions.y) * filterRadius, receiver);
    }
    return visible / float(Parameters.ShadowOptions.y);
}

vec4 MomentTexel(uint map, ivec2 pixel)
{
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, ShadowExtent(map))))
    {
        return vec4(1.0);
    }
    if (map == 0u)
    {
        return texelFetch(PrimaryShadowDepth, pixel, 0).rgba;
    }
    if (map == 1u)
    {
        return texelFetch(FirstCascadeDepth, pixel, 0).rgba;
    }
    if (map == 2u)
    {
        return texelFetch(SecondCascadeDepth, pixel, 0).rgba;
    }
    if (map == 3u)
    {
        return texelFetch(ThirdCascadeDepth, pixel, 0).rgba;
    }
    return texelFetch(FourthCascadeDepth, pixel, 0).rgba;
}
vec4 FilteredMoments(uint map, vec2 uv)
{
    const float TexelCenter = 0.5;
    vec2 pixel = uv * vec2(ShadowExtent(map)) - TexelCenter;
    ivec2 lower = ivec2(floor(pixel));
    vec2 weight = fract(pixel);
    vec4 upper = mix(MomentTexel(map, lower), MomentTexel(map, lower + ivec2(1, 0)), weight.x);
    vec4 bottom = mix(MomentTexel(map, lower + ivec2(0, 1)), MomentTexel(map, lower + ivec2(1)), weight.x);
    return mix(upper, bottom, weight.y);
}
float VarianceVisibility(uint map, vec4 clip, float linearBias)
{
    if ((Parameters.ShadowOptions.x & (1u << map)) == 0u || clip.w <= SmallProjectiveW)
    {
        return 1.0;
    }
    vec3 device = clip.xyz / clip.w;
    vec2 uv = vec2(device.x + 1.0, 1.0 - device.y) * 0.5;
    if (device.z < 0.0 || device.z > 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    {
        return 1.0;
    }
    float depth = dot(Parameters.ShadowEncoding[map].xyz, vec3(clip.zw, 1.0));
    vec4 distribution = FilteredMoments(map, uv);
    return MomentShadowVisibility(distribution, depth - linearBias, Parameters.ShadowParameters.x,
                                  Parameters.ShadowParameters.y, Parameters.ShadowEncoding[map].w);
}

const uint SoftShadowFilter = 2u, MomentShadowFilter = 3u;
float MapVisibility(sampler2D image, vec4 clip, uint map)
{
    if (Parameters.MaterialOptions.y == SoftShadowFilter)
    {
        return PcssVisibility(map, clip, Parameters.IntensityBias.y);
    }
    if (Parameters.MaterialOptions.y == MomentShadowFilter)
    {
        return VarianceVisibility(map, clip, Parameters.IntensityBias.y);
    }
    if (clip.w <= SmallProjectiveW)
    {
        return 1.0;
    }
    vec3 projected = clip.xyz / clip.w;
    vec2 uv = projected.xy * vec2(0.5, -0.5) + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    {
        return 1.0;
    }
    float receiver = projected.z - Parameters.IntensityBias.y;
    ivec2 extent = textureSize(image, 0);
    int radius = int(Parameters.ShadowFilter.x);
    if (radius == 0)
    {
        return CompareDepth(image, min(ivec2(uv * vec2(extent)), extent - 1), receiver);
    }
    float sum = 0.0;
    for (int y = -radius; y <= radius; ++y)
    {
        for (int x = -radius; x <= radius; ++x)
        {
            sum += BilinearVisibility(image, uv + vec2(x, y) / vec2(extent), receiver);
        }
    }
    return sum / Parameters.ShadowFilter.y;
}
float CascadeVisibility(uint cascade, vec3 world)
{
    vec4 clip = Parameters.CascadeMatrices[cascade] * vec4(world, 1.0);
    if (cascade == 0u)
    {
        return MapVisibility(FirstCascadeDepth, clip, cascade + 1u);
    }
    if (cascade == 1u)
    {
        return MapVisibility(SecondCascadeDepth, clip, cascade + 1u);
    }
    if (cascade == 2u)
    {
        return MapVisibility(ThirdCascadeDepth, clip, cascade + 1u);
    }
    return MapVisibility(FourthCascadeDepth, clip, cascade + 1u);
}
// Virtual depth and page directory share the exclusive cascade slots.
// Each PCF corner resolves its own page or pinned coarse ancestor.
#include "VirtualShadowVolume.glsl"

float OpaqueVisibility(vec3 world)
{
    if (ShadowRayEnabled())
    {
        return 1.0;
    }
    if (Parameters.ShadowFilter.z != 0.0 && Parameters.LightControl.y != 0u)
    {
        return VirtualVisibility(world, Parameters.IntensityBias.y);
    }
    if (Parameters.LightControl.y == PrimaryShadowMode)
    {
        return MapVisibility(PrimaryShadowDepth, Parameters.PrimaryShadowMatrix * vec4(world, 1.0), 0u);
    }
    if (Parameters.LightControl.y != CascadeShadowMode)
    {
        return 1.0;
    }
    float eyeDepth = dot(Parameters.EyeDepthPlane, vec4(world, 1.0));
    if (eyeDepth < Parameters.CascadeParameters.x || eyeDepth > Parameters.CascadeParameters.y)
    {
        return 1.0;
    }
    uint count = uint(Parameters.CascadeParameters.z), cascade = 0u;
    while (cascade + 1u < count && eyeDepth > Parameters.CascadeFarPlanes[cascade])
    {
        ++cascade;
    }
    float visibility = CascadeVisibility(cascade, world);
    if (cascade + 1u < count && eyeDepth > Parameters.CascadeBlendPlanes[cascade])
    {
        float span =
            max(Parameters.CascadeFarPlanes[cascade] - Parameters.CascadeBlendPlanes[cascade], SmallRayDistance);
        float blend = clamp((eyeDepth - Parameters.CascadeBlendPlanes[cascade]) / span, 0.0, 1.0);
        visibility = mix(visibility, CascadeVisibility(cascade + 1u, world), blend);
    }
    return visibility;
}
// Clip before quadrature so a thin bounded medium contributes even if its
// support lies between the original uniform camera-ray sample positions.
vec2 MediumInterval(vec3 origin, vec3 direction, float limit)
{
    const float ParallelRayTolerance = 1.0e-8;
    float nearDistance = 0.0, farDistance = limit;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (abs(direction[axis]) < ParallelRayTolerance)
        {
            if (origin[axis] < Parameters.BoundsMinimum[axis] || origin[axis] > Parameters.BoundsMaximum[axis])
            {
                return vec2(0.0);
            }
        }
        else
        {
            float first = (Parameters.BoundsMinimum[axis] - origin[axis]) / direction[axis];
            float second = (Parameters.BoundsMaximum[axis] - origin[axis]) / direction[axis];
            nearDistance = max(nearDistance, min(first, second));
            farDistance = min(farDistance, max(first, second));
        }
    }
    return farDistance > nearDistance ? vec2(nearDistance, farDistance) : vec2(0.0);
}
// A regional coverage field and finite height envelope modulate shape noise.
// Cellular distance erodes sparse edges; camera and light paths sample one field.
// Schneider/Vos, The Real-Time Volumetric Cloudscapes of Horizon Zero Dawn (2015).
// This asset-free reference uses value fBm rather than their noise textures.
// PCG3D: Jarzynski/Olano, Hash Functions for GPU Rendering (JCGT, 2020).
// https://jcgt.org/published/0009/03/02/
vec3 CloudHash(ivec3 lattice)
{
    const uint GeneratorMultiplier = 1664525u, GeneratorIncrement = 1013904223u;
    const uint AvalancheShift = 16u, FractionMask = 0x00ffffffu;
    const float FractionScale = 1.0 / 16777216.0;
    uvec3 value = uvec3(lattice) + uint(Parameters.CloudOffsetSeed.w);
    value = value * GeneratorMultiplier + GeneratorIncrement;
    value.x += value.y * value.z;
    value.y += value.z * value.x;
    value.z += value.x * value.y;
    value ^= value >> AvalancheShift;
    value.x += value.y * value.z;
    value.y += value.z * value.x;
    value.z += value.x * value.y;
    return vec3(value & FractionMask) * FractionScale;
}
float CloudLattice(vec3 point)
{
    const float SmoothCubic = 3.0;
    ivec3 origin = ivec3(floor(point));
    vec3 local = fract(point), blend = local * local * (SmoothCubic - 2.0 * local);
    float value = 0.0;
    for (uint z = 0u; z < 2u; ++z)
    {
        for (uint y = 0u; y < 2u; ++y)
        {
            for (uint x = 0u; x < 2u; ++x)
            {
                vec3 basis = mix(vec3(1.0) - blend, blend, vec3(x, y, z));
                value += basis.x * basis.y * basis.z * CloudHash(origin + ivec3(x, y, z)).x;
            }
        }
    }
    return value;
}
float CloudFbm(vec3 point)
{
    const uint OctaveCount = 3u;
    const float Lacunarity = 2.0, Persistence = 0.5;
    float value = 0.0, weight = 1.0, weightSum = 0.0;
    for (uint octave = 0u; octave < OctaveCount; ++octave)
    {
        value += weight * CloudLattice(point);
        weightSum += weight;
        point *= Lacunarity;
        weight *= Persistence;
    }
    return value / weightSum;
}
float CloudErosion(vec3 point)
{
    const float InitialSquaredDistance = 3.0;
    ivec3 cell = ivec3(floor(point));
    vec3 local = fract(point);
    float nearest = InitialSquaredDistance;
    for (int x = -1; x <= 1; ++x)
    {
        for (int y = -1; y <= 1; ++y)
        {
            for (int z = -1; z <= 1; ++z)
            {
                ivec3 neighbor = ivec3(x, y, z);
                vec3 displacement = vec3(neighbor) + CloudHash(cell + neighbor) - local;
                nearest = min(nearest, dot(displacement, displacement));
            }
        }
    }
    return clamp(sqrt(nearest), 0.0, 1.0);
}
float GridCell(ivec3 cell)
{
    ivec3 dimensions = ivec3(Parameters.DensityGrid.xyz);
    if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, dimensions)))
    {
        return 0.0;
    }
    int columns = int(Parameters.DensityGrid.w);
    ivec2 address = ivec2(cell.z % columns, cell.z / columns) * dimensions.xy + cell.xy;
    const float ByteRange = 255.0;
    const uint ByteWidth = 8u;
    uvec4 bytes = uvec4(round(texelFetch(DensityAtlas, address, 0) * ByteRange));
    return uintBitsToFloat(bytes.x | (bytes.y << ByteWidth) | (bytes.z << (2u * ByteWidth)) |
                           (bytes.w << (3u * ByteWidth)));
}
float GridDensity(vec3 world)
{
    // Decode lossless float bytes at cell centers, then interpolate eight values.
    vec3 coordinate = (world - Parameters.BoundsMinimum.xyz) /
                          (Parameters.BoundsMaximum.xyz - Parameters.BoundsMinimum.xyz) * Parameters.DensityGrid.xyz -
                      0.5;
    ivec3 base = ivec3(floor(coordinate));
    vec3 fraction = coordinate - vec3(base);
    float result = 0.0;
    for (int corner = 0; corner < 8; ++corner)
    {
        ivec3 offset = ivec3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
        vec3 weight = mix(vec3(1.0) - fraction, fraction, vec3(offset));
        result += GridCell(base + offset) * weight.x * weight.y * weight.z;
    }
    return Parameters.AbsorptionDensity.w * result;
}
float MediumDensity(vec3 world)
{
    if (Parameters.DensityGrid.x > 0.0)
    {
        return GridDensity(world + Parameters.CloudOffsetSeed.xyz);
    }
    const float CoverageFloor = 1.0e-4;
    vec3 box = (world - Parameters.BoundsMinimum.xyz) / (Parameters.BoundsMaximum.xyz - Parameters.BoundsMinimum.xyz);
    float heightProfile = smoothstep(0.0, Parameters.CloudDetailProfile.z, box.y) *
                          (1.0 - smoothstep(Parameters.CloudDetailProfile.w, 1.0, box.y));
    float edgeDistance = min(min(box.x, 1.0 - box.x), min(box.z, 1.0 - box.z));
    float envelope = heightProfile * smoothstep(0.0, Parameters.CloudShape.x, edgeDistance);
    float density = 0.0;
    if (envelope > 0.0 && Parameters.CloudCoverageWeather.x > 0.0)
    {
        vec3 point = world - Parameters.BoundsMinimum.xyz + Parameters.CloudOffsetSeed.xyz;
        float weather = CloudFbm(vec3(point.x, 0.0, point.z) * Parameters.CloudCoverageWeather.z);
        float coverage = clamp(
            Parameters.CloudCoverageWeather.x + Parameters.CloudCoverageWeather.y * (2.0 * weather - 1.0), 0.0, 1.0);
        float shape = clamp((CloudFbm(point * Parameters.CloudCoverageWeather.w) - (1.0 - coverage)) /
                                max(coverage, CoverageFloor),
                            0.0, 1.0);
        if (shape > 0.0 && Parameters.CloudDetailProfile.y > 0.0)
        {
            shape = clamp(shape - (1.0 - shape) * Parameters.CloudDetailProfile.y *
                                      CloudErosion(point * Parameters.CloudDetailProfile.x),
                          0.0, 1.0);
        }
        density = Parameters.AbsorptionDensity.w * pow(clamp(shape * envelope, 0.0, 1.0), Parameters.CloudShape.y);
    }
    return density;
}
vec3 IncidentTransmission(vec3 world, vec3 direction, float distance)
{
    vec2 segment = MediumInterval(world, direction, distance);
    float integratedDensity = 0.0;
    if (segment.y > segment.x && Parameters.AbsorptionDensity.w > 0.0)
    {
        integratedDensity = 0.0;
        float spacing = (segment.y - segment.x) / float(Parameters.MaterialOptions.x);
        for (uint index = 0u; index < Parameters.MaterialOptions.x; ++index)
        {
            integratedDensity +=
                spacing * MediumDensity(world + direction * (segment.x + (float(index) + 0.5) * spacing));
        }
    }
    vec3 opticalDepth = (Parameters.AbsorptionDensity.rgb + Parameters.ScatteringModulation.rgb) * integratedDensity;
    return exp(-min(opticalDepth, vec3(OpticalDepthCeiling)));
}
vec3 EmitterIntegral(LightRecord light, vec3 world, vec3 cameraRay)
{
    uint kind = uint(light.PositionKind.w);
    bool sun = kind == DirectionalKind, area = kind != DirectionalKind && (kind != PointKind && int(kind) != 3);
    vec3 normal = DirectionOr(light.DirectionStrength.xyz, vec3(0.0, 1.0, 0.0));
    vec3 axisU = vec3(0.0), axisV = vec3(0.0);
    const float MinimumEmitterGrid = 2.0, MaximumEmitterGrid = 16.0, StratumCenter = 0.5;
    int axisSamples = 1;
    if (area)
    {
        vec3 helper = abs(normal.y) < ParallelNormalThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        axisU = normalize(cross(helper, normal));
        axisV = cross(normal, axisU);
        axisSamples = light.RectangleExtent.w > 0.0
                          ? int(clamp(light.RectangleExtent.w, MinimumEmitterGrid, MaximumEmitterGrid))
                          : RectangleSamplesPerAxis;
    }
    vec3 result = vec3(0.0);
    // A shared sample body bounds SPIR-V/driver inlining of the density trace.
    // The area-to-solid-angle weight remains dA * emitterCosine / distance^2.
    for (int sampleId = 0; sampleId < axisSamples * axisSamples; ++sampleId)
    {
        vec3 ray = normal;
        float extent = length(Parameters.BoundsMaximum.xyz - Parameters.BoundsMinimum.xyz), measure = 1.0;
        if (!sun)
        {
            vec2 uv = ((vec2(sampleId % axisSamples, sampleId / axisSamples) + StratumCenter) / float(axisSamples) -
                       StratumCenter) *
                      light.RectangleExtent.xy;
            vec3 delta = light.PositionKind.xyz + axisU * uv.x + axisV * uv.y - world;
            ray = DirectionOr(delta, area ? -normal : normal);
            extent = length(delta);
            measure =
                (LightRangeWindow(delta, light.RectangleExtent.z) *
                 SpotConeWindow(light.PositionKind.w, light.DirectionStrength.xyz, delta, light.RectangleExtent.xy)) /
                max(dot(delta, delta), SmallSquaredLightDistance);
            if (area)
            {
                measure *= light.RectangleExtent.x * light.RectangleExtent.y * clamp(dot(normal, -ray), 0.0, 1.0) /
                           float(axisSamples * axisSamples);
            }
        }
        result += measure * PhaseProbability(ray, cameraRay) * IncidentTransmission(world, ray, extent);
    }
    return result;
}
vec3 ScatteringSource(vec3 world, vec3 cameraRay)
{
    vec3 irradiance = Parameters.AmbientRadiance.rgb;
    if (Parameters.IntensityBias.x > 0.0)
    {
        float primaryVisibility = Parameters.LightControl.y == 0u ? 1.0 : OpaqueVisibility(world);
        for (uint index = 0u; index < Parameters.LightControl.x; ++index)
        {
            LightRecord light;
            if (Parameters.IntensityBias.z != 0.0)
            {
                light = VolumeSceneLights[index];
            }
            else
            {
                light = Parameters.SceneLights[index];
            }
            vec3 radiance = min(light.ColorCastsShadow.rgb, vec3(HalfFloatCeiling)) *
                            min(light.DirectionStrength.w, HalfFloatCeiling);
            if (!any(greaterThan(radiance, vec3(0.0))))
            {
                continue;
            }
            vec3 rayToward =
                uint(light.PositionKind.w) == 0u ? light.DirectionStrength.xyz : light.PositionKind.xyz - world;
            float visibility =
                Parameters.LightControl.y != 0u && index == Parameters.LightControl.z
                    ? (ShadowRayEnabled() ? ShadowRayVisibility(world, vec3(0.0), rayToward) : primaryVisibility)
                    : 1.0;
            if (light.ColorCastsShadow.w > 1.5)
            {
                visibility = AtlasVisibility(PrimaryShadowDepth, light.ColorCastsShadow.w, world, 0.0001);
            }
            if (visibility <= 0.0)
            {
                continue;
            }
            irradiance += Parameters.IntensityBias.x * radiance * EmitterIntegral(light, world, cameraRay) * visibility;
        }
    }
    return Parameters.EmissionFrequency.rgb + Parameters.ScatteringModulation.rgb * irradiance;
}
vec3 SourceIntegral(vec3 extinction, float distance)
{
    const float SeriesThreshold = 1.0e-3, SafeDivision = 1.0e-20;
    const float QuadraticDenominator = 6.0;
    vec3 tau = extinction * distance;
    vec3 series = distance * (1.0 - tau * 0.5 + tau * tau / QuadraticDenominator);
    vec3 analytic = (1.0 - exp(-min(tau, vec3(OpticalDepthCeiling)))) / max(extinction, vec3(SafeDivision));
    return mix(analytic, series, lessThan(tau, vec3(SeriesThreshold)));
}
vec4 LocalSegment(ivec2 pixel)
{
    int columns = int(Parameters.ViewportCells.z), rows = int(Parameters.ViewportCells.w), slice = pixel.x / columns;
    bool transmissionPlane = pixel.y >= rows;
    vec2 uv = (vec2(pixel.x % columns, pixel.y % rows) + 0.5) / Parameters.ViewportCells.zw;
    vec3 origin = CameraRayPosition(uv, 0.0), ray = CameraRayPosition(uv, 1.0) - origin;
    float rayLength = max(length(ray), SmallRayDistance), extent = min(rayLength, Parameters.DensityHeightRange.w);
    vec3 direction = ray / rayLength;
    vec2 segment = MediumInterval(origin, direction, extent);
    if (Parameters.AmbientRadiance.w > 0.0)
    {
        segment = vec2(0.0, extent);
    }
    float sliceExtent = extent / float(Parameters.MediumControl.y);
    segment.x = max(segment.x, float(slice) * sliceExtent);
    segment.y = min(segment.y, float(slice + 1) * sliceExtent);
    vec3 scattering = vec3(0.0), transmission = vec3(1.0);
    if (segment.y > segment.x)
    {
        float spacing = (segment.y - segment.x) / float(Parameters.MediumControl.z);
        for (uint index = 0u; index < Parameters.MediumControl.z; ++index)
        {
            vec3 world = origin + direction * (segment.x + (float(index) + 0.5) * spacing);
            float density = MediumDensity(world);
            float atmosphere = 0.0;
            if (Parameters.AmbientRadiance.w > 0.0 && Parameters.DensityHeightRange.x > 0.0)
            {
                atmosphere = Parameters.DensityHeightRange.x;
                if (Parameters.AmbientRadiance.w > 1.5 && Parameters.AmbientRadiance.w < 2.5)
                {
                    atmosphere *= exp(-min(
                        Parameters.DensityHeightRange.z * max(world.y - Parameters.DensityHeightRange.y, 0.0), 80.0));
                }
                if (Parameters.AmbientRadiance.w > 2.5)
                {
                    float midpoint = segment.x + (float(index) + 0.5) * spacing;
                    float firstT = max(1.0 - (midpoint - spacing * 0.5) / Parameters.DensityHeightRange.w, 0.00001);
                    float lastT = max(1.0 - (midpoint + spacing * 0.5) / Parameters.DensityHeightRange.w, 0.00001);
                    atmosphere = log(firstT / lastT) / max(spacing, 0.00001);
                }
            }
            density += atmosphere;
            vec3 sigmaT = density * (Parameters.AbsorptionDensity.rgb + Parameters.ScatteringModulation.rgb);
            if (!transmissionPlane && density > 0.0)
            {
                scattering +=
                    transmission * density * ScatteringSource(world, direction) * SourceIntegral(sigmaT, spacing);
            }
            transmission *= exp(-min(sigmaT * spacing, vec3(OpticalDepthCeiling)));
        }
    }
    return vec4(transmissionPlane ? transmission : scattering, 1.0);
}
vec4 PrefixTransport(ivec2 pixel)
{
    int columns = int(Parameters.ViewportCells.z), rows = int(Parameters.ViewportCells.w);
    uint slice = uint(pixel.x / columns), stride = Parameters.LightControl.w;
    vec3 result = texelFetch(PreviousTransport, pixel, 0).rgb;
    if (slice >= stride)
    {
        ivec2 leftPixel = pixel - ivec2(int(stride) * columns, 0);
        vec3 left = texelFetch(PreviousTransport, leftPixel, 0).rgb;
        if (pixel.y >= rows)
        {
            result *= left;
        }
        else
        {
            result = left + texelFetch(PreviousTransport, leftPixel + ivec2(0, rows), 0).rgb * result;
        }
    }
    if (stride * 2u >= Parameters.MediumControl.y)
    {
        result = min(result, vec3(HalfFloatCeiling));
    }
    return vec4(result, 1.0);
}
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    IntegratedTransport = Parameters.LightControl.w == 0u ? LocalSegment(pixel) : PrefixTransport(pixel);
}
#endif

#endif
