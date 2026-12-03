#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp samplerCube;

// Latitude-longitude lookup of a GGX-prefiltered environment. Each image
// level converts the corresponding roughness from the filtered cube, avoiding
// ordinary image-space blur and unequal angular footprints at the poles.
// Original HDR radiance or scene captures supply all data at runtime.
#ifdef EVANS_VERTEX_STAGE
void main()
{
    const vec2 Triangle[3] = vec2[3](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
    gl_Position = vec4(Triangle[gl_VertexID], 0, 1);
}
#else
uniform vec4 Viewport;
out vec4 OutColor;
const float Pi = 3.14159265358979323846;
const float FullTurn = 2.0 * Pi;
const float LongitudeCenter = 0.5;

#ifdef EVANS_ENVIRONMENT_CONVERSION
uniform samplerCube CapturedFaces;
uniform float SourceMip;
void main()
{
    // Texture V=0 stores north even though native framebuffer Y grows upward.
    // Conversion and lookup use the same storage coordinates, without a V flip.
    vec2 uv = gl_FragCoord.xy * Viewport.zw;
    float longitude = (uv.x - LongitudeCenter) * FullTurn;
    float colatitude = uv.y * Pi;
    float radial = sin(colatitude);
    vec3 cubeDirection = vec3(radial * cos(longitude), cos(colatitude), -radial * sin(longitude));
    OutColor = vec4(max(textureLod(CapturedFaces, cubeDirection, SourceMip).rgb, vec3(0)), 1);
}
#else
uniform mat4 InverseViewProjection;
uniform vec4 Sampling; // intensity, last image mip, reserved
uniform uvec4 Options; // phase, surface model, reserved
uniform vec4 ReceiverPlane, ReceiverMinimum, ReceiverMaximum;
uniform uvec4 ProbeControl;
uniform vec4 ProbeMinimum[4], ProbeMaximum[4], ProbePosition[4];

uniform sampler2D SceneColor;
uniform sampler2D SceneDepth;
uniform sampler2D NormalRoughness;
uniform sampler2D SpecularShininess;
uniform sampler2D DiffuseOpacity;
uniform sampler2D AmbientMetallic;
uniform sampler2D ReflectionRadiance;
uniform sampler2D EnvironmentImage; // Repeat S, clamp T, trilinear.

const uint CompositePhase = 1u;
const uint PbrModel = 3u;
const float ClearDepth = 1.0;
const float InteriorDepth = 0.5;
const float MinimumHomogeneousW = 1e-7;
const float MinimumDirectionSquared = 1e-12;
const float DielectricReflectance = 0.04;
const float SchlickExponent = 5.0;
const float HalfFloatMaximum = 65504.0;
const float HalfFloatRoundingGuard = 32.0;

bool UnitDirection(inout vec3 direction)
{
    float squared = dot(direction, direction);
    if (any(isnan(direction)) || any(isinf(direction)) || squared <= MinimumDirectionSquared)
    {
        return false;
    }
    direction *= inversesqrt(squared);
    return true;
}
bool WorldPosition(vec2 ndc, float depth, out vec3 world)
{
    // The CPU projection uses [0,1] depth; GL window depth already matches it.
    vec4 homogeneous = InverseViewProjection * vec4(ndc, depth, 1);
    world = vec3(0);
    if (abs(homogeneous.w) < MinimumHomogeneousW)
    {
        return false;
    }
    world = homogeneous.xyz / homogeneous.w;
    return !any(isnan(world)) && !any(isinf(world));
}
// Smooth box influence is normalized across overlaps; the global environment
// receives the unoccupied fraction. Box projection intersects the reflection ray
// with the probe's capture volume before changing its lookup origin.
uniform highp sampler2D CoatSheenImage, AnisotropyImage;
#include "MaterialTangent.glsl"

layout(std140) uniform LTCLookup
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
    for (uint i = 0u; i < min(ProbeControl.y, 4u); ++i)
    {
        vec3 edge = min(world - ProbeMinimum[i].xyz, ProbeMaximum[i].xyz - world);
        float w = clamp(min(edge.x, min(edge.y, edge.z)) / max(ProbeMinimum[i].w, 0.001), 0.0, 1.0);
        w = w * w * (3.0 - 2.0 * w);
        sum += w;
        coverage = max(coverage, w);
        if (ProbeControl.x == i + 1u)
        {
            selected = w * ProbePosition[i].w;
        }
    }
    return ProbeControl.x == 0u ? 1.0 - coverage : selected * coverage / max(sum, 1.0e-6);
}
vec3 LocalProbeDirection(vec3 world, vec3 direction)
{
    if (ProbeControl.x == 0u)
    {
        return direction;
    }
    uint index = min(ProbeControl.x - 1u, 3u);
    if (ProbeMaximum[index].w < 0.5)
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
        float boundary = direction[axis] > 0.0 ? ProbeMaximum[index][axis] : ProbeMinimum[index][axis];
        distance = min(distance, (boundary - world[axis]) / direction[axis]);
    }
    return world + direction * max(distance, 0.0) - ProbePosition[index].xyz;
}

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    if (Options.x == CompositePhase)
    {
        OutColor = vec4(texelFetch(ReflectionRadiance, pixel, 0).rgb, 0);
        return;
    }
    OutColor = vec4(0);
    float probeDepth = texelFetch(SceneDepth, pixel, 0).r;
    vec3 probeWorld = vec3(0, 0, 0);
    if (probeDepth < 1.0 && !WorldPosition(gl_FragCoord.xy * Viewport.zw * 2.0 - 1.0, probeDepth, probeWorld))
    {
        return;
    }
    if (ProbeControl.x > 0u && probeDepth >= 1.0)
    {
        return;
    }
    float probeWeight = LocalProbeWeight(probeWorld);
    vec4 receiverCoat = texelFetch(CoatSheenImage, pixel, 0),
         receiverAnisotropy = texelFetch(AnisotropyImage, pixel, 0);
    bool layeredEnvironment =
        (Options.y == PbrModel) && (receiverCoat.x > 0.0 || receiverCoat.z > 0.0 || abs(receiverAnisotropy.x) > 0.0001);

    vec4 surface = texelFetch(NormalRoughness, pixel, 0);
    vec3 normal = surface.xyz;
    if (Sampling.x <= 0.0 || surface.a < 0.0 || texelFetch(SceneDepth, pixel, 0).r >= ClearDepth ||
        !UnitDirection(normal))
    {
        return;
    }
    vec2 ndc = gl_FragCoord.xy * Viewport.zw * 2.0 - 1.0;
    if (Options.w != 0u)
    {
        vec3 receiver;
        bool onMirror = WorldPosition(ndc, texelFetch(SceneDepth, pixel, 0).r, receiver) &&
                        abs(dot(ReceiverPlane, vec4(receiver, 1.0))) <= ReceiverMinimum.w &&
                        abs(dot(normal, ReceiverPlane.xyz)) >= ReceiverMaximum.w;
        const uint BoundedMirror = 2u;
        bool inside = Options.w != BoundedMirror || (all(greaterThanEqual(receiver, ReceiverMinimum.xyz)) &&
                                                     all(lessThanEqual(receiver, ReceiverMaximum.xyz)));
        if (onMirror && inside)
        {
            return;
        }
    }
    vec3 nearWorld, interiorWorld;
    if (!WorldPosition(ndc, 0.0, nearWorld) || !WorldPosition(ndc, InteriorDepth, interiorWorld))
    {
        return;
    }
    // Two finite positions support orthographic cameras and infinite far planes.
    vec3 eyeRay = interiorWorld - nearWorld;
    if (!UnitDirection(eyeRay))
    {
        return;
    }
    vec3 direction = reflect(eyeRay, normal);
    float longitude = dot(direction.xz, direction.xz) > MinimumDirectionSquared ? atan(direction.z, direction.x) : 0.0;
    vec2 address = vec2(longitude / FullTurn + LongitudeCenter, acos(clamp(direction.y, -1.0, 1.0)) / Pi);
    float mip = clamp(surface.a, 0.0, 1.0) * Sampling.y;
    vec3 radiance = max(textureLod(EnvironmentImage, address, mip).rgb, vec3(0));
    radiance *= probeWeight;

    vec3 f0 = clamp(texelFetch(SpecularShininess, pixel, 0).rgb, 0.0, 1.0);
    if (Options.y == PbrModel)
    {
        vec3 albedo = clamp(texelFetch(DiffuseOpacity, pixel, 0).rgb, 0.0, 1.0);
        float metallic = clamp(texelFetch(AmbientMetallic, pixel, 0).a, 0.0, 1.0);
        f0 = mix(f0, albedo, metallic);
    }
    float cosine = clamp(dot(normal, -eyeRay), 0.0, 1.0);
    // Analytic split-sum BRDF fit: Karis, Physically Based Shading on Mobile (2014).
    // https://www.unrealengine.com/blog/physically-based-shading-on-mobile
    // Rough diffuse surfaces must not become mirrors at grazing incidence.
    vec4 brdfFit = clamp(surface.a, 0.0, 1.0) * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
    float grazing = min(brdfFit.x * brdfFit.x, exp2(-9.28 * cosine)) * brdfFit.x + brdfFit.y;
    vec2 integrated = vec2(-1.04, 1.04) * grazing + brdfFit.zw;
    vec3 fresnel = Options.y == PbrModel ? clamp(f0 * integrated.x + integrated.y, 0.0, 1.0) *
                                               (1.0 + f0 * (1.0 / clamp(integrated.x + integrated.y, 0.05, 1.0) - 1.0))
                                         : f0 + (1.0 - f0) * pow(1.0 - cosine, SchlickExponent);
    if (layeredEnvironment)
    {
        vec3 lobeView = -eyeRay, lobeAlbedo = texelFetch(DiffuseOpacity, pixel, 0).rgb, lobeF0 = f0,
             lobeSum = vec3(0, 0, 0);
        float lobeMetal = clamp(texelFetch(AmbientMetallic, pixel, 0).a, 0.0, 1.0);
        for (int lobeSample = 0; lobeSample < 48; ++lobeSample)
        {
            vec3 lobeDirection = LobeEnvironmentDirection(lobeSample, false, normal, lobeView, surface.a, receiverCoat,
                                                          receiverAnisotropy);
            float lobeCosine = max(dot(normal, lobeDirection), 0.0);
            if (lobeCosine <= 0.0)
            {
                continue;
            }
            vec2 lobeUV = vec2(atan(lobeDirection.z, lobeDirection.x) * 0.159154943091895 + 0.5,
                               acos(clamp(lobeDirection.y, -1.0, 1.0)) * 0.318309886183791);
            LobeResponse layers = EvaluateSurfaceLobes(normal, lobeView, lobeDirection, lobeAlbedo, lobeF0, surface.a,
                                                       lobeMetal, receiverCoat, receiverAnisotropy);
            lobeSum +=
                max(textureLod(EnvironmentImage, lobeUV, 0.0).rgb, vec3(0, 0, 0)) *
                (layers.Specular * lobeCosine /
                 max(LobeEnvironmentPdf(normal, lobeView, lobeDirection, surface.a, receiverCoat, receiverAnisotropy),
                     1.0e-12) /
                 48.0);
        }
        radiance = lobeSum * probeWeight;
        fresnel = vec3(1, 1, 1);
    }

    vec3 headroom =
        max(vec3(HalfFloatMaximum - HalfFloatRoundingGuard) - texelFetch(SceneColor, pixel, 0).rgb, vec3(0));
    OutColor = vec4(min(Sampling.x * radiance * fresnel, headroom), 0);
}
#endif
#endif
