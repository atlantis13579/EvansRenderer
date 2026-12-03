#version 450
// Latitude-longitude lookup of a GGX-prefiltered environment. Each image
// level converts the corresponding roughness from the filtered cube, avoiding
// ordinary image-space blur and unequal angular footprints at the poles.
// Original HDR radiance or scene captures supply all data at runtime.
#ifdef EVANS_VERTEX_STAGE
void main()
{
    const vec2 Triangle[3] = vec2[3](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
    gl_Position = vec4(Triangle[gl_VertexIndex], 0, 1);
}
#else
layout(set = 0, binding = 0, std140, row_major) uniform EnvironmentParameters
{
    mat4 InverseCamera;
    vec4 Viewport;   // destination size, reciprocal size
    vec4 Reflection; // intensity, highest image mip, reserved
    uvec4 PhaseAndModel;
    vec4 ReceiverPlane, ReceiverMinimum, ReceiverMaximum;
    uvec4 ProbeControl;
    vec4 ProbeMinimum[4], ProbeMaximum[4], ProbePosition[4];
}
Parameters;
layout(location = 0) out vec4 Color;

#if defined(EVANS_ENVIRONMENT_CONVERSION) || defined(EVANS_ENVIRONMENT_MIP)
layout(set = 0, binding = 9) uniform sampler CubeFilter;
layout(set = 0, binding = 10) uniform textureCube SceneFaces;
void main()
{
    const float Pi = 3.14159265358979323846;
    const float FullTurn = 2.0 * Pi;
    const float LongitudeCenter = 0.5;
    vec2 uv = gl_FragCoord.xy * Parameters.Viewport.zw;
    float longitude = (uv.x - LongitudeCenter) * FullTurn;
    float colatitude = uv.y * Pi;
    float radial = sin(colatitude);
    // Vulkan's positive-height viewport puts north at image V=0. Convert world
    // Z to native cube Z only here; later 2D lookup uses world directions.
    vec3 cubeRay = vec3(radial * cos(longitude), cos(colatitude), -radial * sin(longitude));
    Color =
        vec4(max(textureLod(samplerCube(SceneFaces, CubeFilter), cubeRay, Parameters.Reflection.y).rgb, vec3(0)), 1);
}
#else
layout(set = 0, binding = 1) uniform texture2D SceneRadiance;
layout(set = 0, binding = 2) uniform texture2D MainDepth;
layout(set = 0, binding = 3) uniform texture2D NormalRoughness;
layout(set = 0, binding = 4) uniform texture2D SpecularShininess;
layout(set = 0, binding = 5) uniform texture2D DiffuseOpacity;
layout(set = 0, binding = 6) uniform texture2D AmbientMetallic;
layout(set = 0, binding = 7) uniform texture2D ReflectedRadiance;
layout(set = 0, binding = 8) uniform sampler PointFilter;
layout(set = 0, binding = 12) uniform sampler LongitudeFilter; // Wrap U, clamp V/W.
layout(set = 0, binding = 13) uniform texture2D SphericalRadiance;

const uint CompositePhase = 1u;
const uint PbrModel = 3u;
const float Pi = 3.14159265358979323846;
const float FullTurn = 2.0 * Pi;
const float LongitudeCenter = 0.5;
const float ClearedDepth = 1.0;
const float FiniteInteriorDepth = 0.5;
const float HomogeneousEpsilon = 1e-7;
const float DirectionSquaredEpsilon = 1e-12;
const float DielectricF0 = 0.04;
const float FresnelExponent = 5.0;
const float MaximumHalfRadiance = 65504.0;
const float HalfRoundingGuard = 32.0;

bool NormalizeRay(inout vec3 ray)
{
    float squared = dot(ray, ray);
    if (any(isnan(ray)) || any(isinf(ray)) || squared <= DirectionSquaredEpsilon)
    {
        return false;
    }
    ray *= inversesqrt(squared);
    return true;
}
bool Unproject(float depth, out vec3 world)
{
    // Undo Vulkan raster Y adaptation. CPU projection depth remains [0,1].
    vec2 ndc = gl_FragCoord.xy * Parameters.Viewport.zw * vec2(2, -2) + vec2(-1, 1);
    vec4 h = Parameters.InverseCamera * vec4(ndc, depth, 1);
    world = vec3(0);
    if (abs(h.w) < HomogeneousEpsilon)
    {
        return false;
    }
    world = h.xyz / h.w;
    return !any(isnan(world)) && !any(isinf(world));
}
// Smooth box influence is normalized across overlaps; the global environment
// receives the unoccupied fraction. Box projection intersects the reflection ray
// with the probe's capture volume before changing its lookup origin.
layout(set = 0, binding = 15) uniform texture2D CoatSheenImage;
layout(set = 0, binding = 16) uniform texture2D AnisotropyImage;
#include "MaterialTangent.glsl"

layout(set = 0, binding = 17, std140) uniform LTCLookup
{
    vec4 LTCValues[864];
};
#include "LayeredMaterial.glsl"
// Balance-heuristic mixture of cosine, anisotropic GGX and coat GGX proposals.
// Sampling the original radiance avoids filtering the BRDF twice.
#include "MaterialEnvironmentSampling.glsl"

float LocalProbeWeight(vec3 world)
{
    float sum = 0.0, coverage = 0.0, selected = 0.0;
    for (uint i = 0u; i < min(Parameters.ProbeControl.y, 4u); ++i)
    {
        vec3 edge = min(world - Parameters.ProbeMinimum[i].xyz, Parameters.ProbeMaximum[i].xyz - world);
        float w = clamp(min(edge.x, min(edge.y, edge.z)) / max(Parameters.ProbeMinimum[i].w, 0.001), 0.0, 1.0);
        w = w * w * (3.0 - 2.0 * w);
        sum += w;
        coverage = max(coverage, w);
        if (Parameters.ProbeControl.x == i + 1u)
        {
            selected = w * Parameters.ProbePosition[i].w;
        }
    }
    return Parameters.ProbeControl.x == 0u ? 1.0 - coverage : selected * coverage / max(sum, 1.0e-6);
}
vec3 LocalProbeDirection(vec3 world, vec3 direction)
{
    if (Parameters.ProbeControl.x == 0u)
    {
        return direction;
    }
    uint index = min(Parameters.ProbeControl.x - 1u, 3u);
    if (Parameters.ProbeMaximum[index].w < 0.5)
    {
        return direction;
    }
    float distance = 1.0e20;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (abs(direction[axis]) < 1.0e-8)
        {
            continue;
        }
        float boundary =
            direction[axis] > 0.0 ? Parameters.ProbeMaximum[index][axis] : Parameters.ProbeMinimum[index][axis];
        distance = min(distance, (boundary - world[axis]) / direction[axis]);
    }
    return world + direction * max(distance, 0.0) - Parameters.ProbePosition[index].xyz;
}

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    if (Parameters.PhaseAndModel.x == CompositePhase)
    {
        Color = vec4(texelFetch(sampler2D(ReflectedRadiance, PointFilter), pixel, 0).rgb, 0);
        return;
    }
    Color = vec4(0);
    float probeDepth = texelFetch(sampler2D(MainDepth, PointFilter), pixel, 0).r;
    vec3 probeWorld = vec3(0, 0, 0);
    if (probeDepth < 1.0 && !Unproject(probeDepth, probeWorld))
    {
        return;
    }
    if (Parameters.ProbeControl.x > 0u && probeDepth >= 1.0)
    {
        return;
    }
    float probeWeight = LocalProbeWeight(probeWorld);
    vec4 receiverCoat = texelFetch(sampler2D(CoatSheenImage, PointFilter), pixel, 0),
         receiverAnisotropy = texelFetch(sampler2D(AnisotropyImage, PointFilter), pixel, 0);
    bool layeredEnvironment = (Parameters.PhaseAndModel.y == PbrModel) &&
                              (receiverCoat.x > 0.0 || receiverCoat.z > 0.0 || abs(receiverAnisotropy.x) > 0.0001);

    vec4 material = texelFetch(sampler2D(NormalRoughness, PointFilter), pixel, 0);
    vec3 normal = material.xyz;
    if (Parameters.Reflection.x <= 0 || material.a < 0 || !NormalizeRay(normal) ||
        texelFetch(sampler2D(MainDepth, PointFilter), pixel, 0).r >= ClearedDepth)
    {
        return;
    }
    vec3 nearPoint, interiorPoint;
    if (Parameters.PhaseAndModel.w != 0u)
    {
        vec3 receiver;
        float depth = texelFetch(sampler2D(MainDepth, PointFilter), pixel, 0).r;
        bool onPlane = Unproject(depth, receiver) &&
                       abs(dot(Parameters.ReceiverPlane.xyz, receiver) + Parameters.ReceiverPlane.w) <=
                           Parameters.ReceiverMinimum.w &&
                       abs(dot(normal, Parameters.ReceiverPlane.xyz)) >= Parameters.ReceiverMaximum.w;
        const uint FiniteReceiver = 2u;
        bool inside = Parameters.PhaseAndModel.w != FiniteReceiver ||
                      (all(greaterThanEqual(receiver, Parameters.ReceiverMinimum.xyz)) &&
                       all(lessThanEqual(receiver, Parameters.ReceiverMaximum.xyz)));
        if (onPlane && inside)
        {
            return;
        }
    }
    if (!Unproject(0.0, nearPoint) || !Unproject(FiniteInteriorDepth, interiorPoint))
    {
        return;
    }
    vec3 viewRay = interiorPoint - nearPoint;
    if (!NormalizeRay(viewRay))
    {
        return;
    }
    vec3 direction = reflect(viewRay, normal);
    float longitude = dot(direction.xz, direction.xz) > DirectionSquaredEpsilon ? atan(direction.z, direction.x) : 0.0;
    vec2 uv = vec2(longitude / FullTurn + LongitudeCenter, acos(clamp(direction.y, -1.0, 1.0)) / Pi);
    float lod = clamp(material.a, 0.0, 1.0) * Parameters.Reflection.y;
    vec3 radiance = max(textureLod(sampler2D(SphericalRadiance, LongitudeFilter), uv, lod).rgb, vec3(0));
    radiance *= probeWeight;

    vec3 f0 = clamp(texelFetch(sampler2D(SpecularShininess, PointFilter), pixel, 0).rgb, 0.0, 1.0);
    if (Parameters.PhaseAndModel.y == PbrModel)
    {
        vec3 base = clamp(texelFetch(sampler2D(DiffuseOpacity, PointFilter), pixel, 0).rgb, 0.0, 1.0);
        float metal = clamp(texelFetch(sampler2D(AmbientMetallic, PointFilter), pixel, 0).a, 0.0, 1.0);
        f0 = mix(f0, base, metal);
    }
    float cosine = clamp(dot(normal, -viewRay), 0.0, 1.0);
    // Analytic split-sum BRDF fit: Karis, Physically Based Shading on Mobile (2014).
    // https://www.unrealengine.com/blog/physically-based-shading-on-mobile
    // Rough diffuse surfaces must not become mirrors at grazing incidence.
    vec4 brdfFit = clamp(material.a, 0.0, 1.0) * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
    float grazing = min(brdfFit.x * brdfFit.x, exp2(-9.28 * cosine)) * brdfFit.x + brdfFit.y;
    vec2 integrated = vec2(-1.04, 1.04) * grazing + brdfFit.zw;
    vec3 fresnel = Parameters.PhaseAndModel.y == PbrModel
                       ? clamp(f0 * integrated.x + integrated.y, 0.0, 1.0) *
                             (1.0 + f0 * (1.0 / clamp(integrated.x + integrated.y, 0.05, 1.0) - 1.0))
                       : f0 + (1.0 - f0) * pow(1.0 - cosine, FresnelExponent);
    if (layeredEnvironment)
    {
        vec3 lobeView = -viewRay, lobeAlbedo = texelFetch(sampler2D(DiffuseOpacity, PointFilter), pixel, 0).rgb,
             lobeF0 = f0, lobeSum = vec3(0, 0, 0);
        float lobeMetal = clamp(texelFetch(sampler2D(AmbientMetallic, PointFilter), pixel, 0).a, 0.0, 1.0);
        for (int lobeSample = 0; lobeSample < 48; ++lobeSample)
        {
            vec3 lobeDirection = LobeEnvironmentDirection(lobeSample, false, normal, lobeView, material.a, receiverCoat,
                                                          receiverAnisotropy);
            float lobeCosine = max(dot(normal, lobeDirection), 0.0);
            if (lobeCosine <= 0.0)
            {
                continue;
            }
            vec2 lobeUV = vec2(atan(lobeDirection.z, lobeDirection.x) * 0.159154943091895 + 0.5,
                               acos(clamp(lobeDirection.y, -1.0, 1.0)) * 0.318309886183791);
            LobeResponse layers = EvaluateSurfaceLobes(normal, lobeView, lobeDirection, lobeAlbedo, lobeF0, material.a,
                                                       lobeMetal, receiverCoat, receiverAnisotropy);
            lobeSum +=
                max(textureLod(sampler2D(SphericalRadiance, LongitudeFilter), lobeUV, 0.0).rgb, vec3(0, 0, 0)) *
                (layers.Specular * lobeCosine /
                 max(LobeEnvironmentPdf(normal, lobeView, lobeDirection, material.a, receiverCoat, receiverAnisotropy),
                     1.0e-12) /
                 48.0);
        }
        radiance = lobeSum * probeWeight;
        fresnel = vec3(1, 1, 1);
    }

    vec3 available = max(vec3(MaximumHalfRadiance - HalfRoundingGuard) -
                             texelFetch(sampler2D(SceneRadiance, PointFilter), pixel, 0).rgb,
                         vec3(0));
    Color = vec4(min(Parameters.Reflection.x * radiance * fresnel, available), 0);
}
#endif
#endif
