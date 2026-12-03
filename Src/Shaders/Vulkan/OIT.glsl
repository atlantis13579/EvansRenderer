#version 450

#include "TextureSampling.glsl"

#if defined(EVANS_PPLL_GATHER) || defined(EVANS_PPLL_FALLBACK)
#define EVANS_OIT_CAPTURE 1
#endif
#ifndef EVANS_VERTEX_STAGE
#if defined(EVANS_PPLL_GATHER) || defined(EVANS_PPLL_CLEAR)
layout(set = 0, binding = 10, std430) buffer PixelListStorage
{
    uint PPLLWords[];
};
#elif defined(EVANS_PPLL_SELECT) || defined(EVANS_PPLL_FALLBACK)
layout(set = 0, binding = 10, std430) readonly buffer PixelListStorage
{
    uint PPLLWords[];
};
#endif
#endif
// Vulkan GLSL stays readable source and compiles in memory at runtime. Capture
// uses native [0,1] depth and reverses clip Y to match this renderer's raster ABI.
// One front layer per iteration, with a final capture-only overflow probe.
// Everitt (2001), Interactive Order-Independent Transparency; Bavoil/Myers (2008):
// https://developer.download.nvidia.com/SDK/10/opengl/src/dual_depth_peeling/doc/DualDepthPeeling.pdf
layout(set = 0, binding = 0, std140, row_major) uniform PeelingUniforms
{
    mat4 World, ViewProjection;
    vec4 Material, Viewport;
    uvec4 Options;
    uvec4 PixelLists;
};
const float ClearDepth = 1.0, HalfFloatLimit = 65504.0;
const vec3 OverflowColor = vec3(1.0, 0.0, 1.0);
const float DiagnosticCoverage = 0.75;

#if defined(EVANS_VERTEX_STAGE)
// Depth capture and material replay require identical raster positions.
invariant gl_Position;
precise gl_Position;
#if defined(EVANS_OIT_CAPTURE)
layout(location = 0) in vec3 Position;
layout(location = 1) in vec3 Normal;
layout(location = 2) in vec4 VertexColor;
layout(location = 3) in vec2 Coordinates;
layout(location = 0) out float Opacity;
layout(location = 1) out vec2 UV;
void main()
{
    vec4 world = World * vec4(Position, 1.0);
    gl_Position = ViewProjection * world;
    gl_Position.y = -gl_Position.y;
    Opacity = VertexColor.a;
    UV = vec2(Coordinates.x, 1.0 - Coordinates.y);
}
#else
void main()
{
    vec2 triangle = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(triangle * 2.0 - 1.0, 0.0, 1.0);
}
#endif
#else
layout(set = 0, binding = 1) uniform sampler MaterialSampler;
#if defined(EVANS_OIT_CAPTURE)
layout(set = 0, binding = 2) uniform texture2D OpaqueDepth;
layout(set = 0, binding = 3) uniform texture2D PreviousDepth;
layout(set = 0, binding = 4) uniform texture2D DiffuseMap;
layout(set = 0, binding = 5) uniform texture2D OpacityMap;
layout(location = 0) in float Opacity;
layout(location = 1) in vec2 UV;
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = gl_FragCoord.z;
    if (depth >= texelFetch(sampler2D(OpaqueDepth, MaterialSampler), pixel, 0).r)
    {
        discard;
    }
#ifndef EVANS_PPLL_GATHER
    if (Options.x == 0u && depth <= texelFetch(sampler2D(PreviousDepth, MaterialSampler), pixel, 0).r)
    {
        discard;
    }
#endif
#ifdef EVANS_PPLL_FALLBACK
    uint listPixel = uint(pixel.x) + uint(pixel.y) * uint(Viewport.x);
    if (PPLLWords[1u + PixelLists.x + listPixel] == 0u)
    {
        discard;
    }
#endif
    float coverage = Opacity * Material.x;
    if (Options.y != 0u)
    {
        coverage *= EVSampleSeparate(DiffuseMap, MaterialSampler, UV, float(Options.y)).a;
    }
    if (Options.z != 0u)
    {
        coverage *= EVSampleSeparate(OpacityMap, MaterialSampler, UV, float(Options.z)).r;
    }
    if (isnan(coverage) || isinf(coverage))
    {
        discard;
    }
    coverage = clamp(coverage, 0.0, 1.0);
    if (coverage <= 0.0 || coverage < Material.y)
    {
        discard;
    }
#ifdef EVANS_PPLL_GATHER
    uint listPixel = uint(pixel.x) + uint(pixel.y) * uint(Viewport.x), node = atomicAdd(PPLLWords[0], 1u);
    if (node >= PixelLists.y)
    {
        atomicOr(PPLLWords[1u + PixelLists.x + listPixel], 1u);
        return;
    }
    uint previous = atomicExchange(PPLLWords[1u + listPixel], node);
    PPLLWords[PixelLists.z + node * 2u] = floatBitsToUint(depth);
    PPLLWords[PixelLists.z + node * 2u + 1u] = previous;
#endif
}
#else
#if defined(EVANS_PPLL_SELECT)
layout(set = 0, binding = 3) uniform texture2D PreviousDepth;
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    uint address = uint(pixel.x) + uint(pixel.y) * uint(Viewport.x);
    if (PPLLWords[1u + PixelLists.x + address] != 0u)
    {
        gl_FragDepth = 1.0;
        return;
    }
    float lower = Options.x != 0u ? -1.0 : texelFetch(sampler2D(PreviousDepth, MaterialSampler), pixel, 0).r,
          depth = 1.0;
    uint node = PPLLWords[1u + address], visited = 0u;
    while (node != 0xffffffffu && node < PixelLists.y && visited++ < PixelLists.y)
    {
        float value = uintBitsToFloat(PPLLWords[PixelLists.z + node * 2u]);
        if (value > lower)
        {
            depth = min(depth, value);
        }
        node = PPLLWords[PixelLists.z + node * 2u + 1u];
    }
    gl_FragDepth = depth;
}
#elif defined(EVANS_PPLL_CLEAR)
void main()
{
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    uint address = pixel.x + pixel.y * uint(Viewport.x);
    PPLLWords[1u + address] = 0xffffffffu;
    PPLLWords[1u + PixelLists.x + address] = 0u;
    if (address == 0u)
    {
        PPLLWords[0] = 0u;
    }
}
#else
layout(set = 0, binding = 6) uniform texture2D LayerColor;
layout(set = 0, binding = 7) uniform texture2D PreviousAccumulation;
layout(set = 0, binding = 8) uniform texture2D SceneColor;
layout(set = 0, binding = 9) uniform texture2D CapturedDepth;
layout(location = 0) out vec4 Result;
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 previous = texelFetch(sampler2D(PreviousAccumulation, MaterialSampler), pixel, 0);
#if defined(EVANS_OIT_ACCUMULATE)
    if (texelFetch(sampler2D(CapturedDepth, MaterialSampler), pixel, 0).r >= ClearDepth)
    {
        Result = previous;
        return;
    }
    vec4 layer = texelFetch(sampler2D(LayerColor, MaterialSampler), pixel, 0);
    float transmittance = clamp(previous.a, 0.0, 1.0);
    Result = vec4(previous.rgb + transmittance * layer.rgb, transmittance * (1.0 - clamp(layer.a, 0.0, 1.0)));
#else
    vec4 background = texelFetch(sampler2D(SceneColor, MaterialSampler), pixel, 0);
    float transmittance = clamp(previous.a, 0.0, 1.0);
    vec3 radiance = previous.rgb + transmittance * background.rgb;
    if (Options.w != 0u && texelFetch(sampler2D(CapturedDepth, MaterialSampler), pixel, 0).r < ClearDepth)
    {
        radiance = mix(radiance, OverflowColor, DiagnosticCoverage);
    }
    Result =
        vec4(clamp(radiance, 0.0, HalfFloatLimit), 1.0 - transmittance + transmittance * clamp(background.a, 0.0, 1.0));
#endif
}
#endif
#endif
#endif
