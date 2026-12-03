#include <metal_stdlib>
using namespace metal;
struct DenoiserPixel
{
    float4 Radiance, Moments, Normal;
};
struct DenoiserFrame
{
    float4 Inverse[4], PreviousInverse[4];
    float4 PreviousPlane;
    uint4 Extent;
    float4 Temporal, Jitter, Filter;
};
#define CTX                                                                                                            \
    , constant DenoiserFrame &F, texture2d<float, access::read> Source, depth2d<float, access::read> Depth,            \
        texture2d<float, access::read> Normals, texture2d<float, access::read> Motion,                                 \
        device const DenoiserPixel *History
#define ARGS , F, Source, Depth, Normals, Motion, History
#define MUL(m, v) float4(dot(m[0], v), dot(m[1], v), dot(m[2], v), dot(m[3], v))
#define READ_SOURCE(p) Source.read(p)
#define READ_NORMAL(p) Normals.read(p)
#define READ_MOTION(p) Motion.read(p)
#define READ_DEPTH(p) Depth.read(p)

float GuideDepth(uint2 p CTX)
{
    return F.Filter.w > 0.0 ? READ_NORMAL(p).w : READ_DEPTH(p);
}
float4 GuideNormal(uint2 p CTX)
{
    float4 n = READ_NORMAL(p);
    if (F.Filter.w > 0.0)
    {
        n.w = READ_SOURCE(p).a;
    }
    return n;
}
// SVGF-style temporal moments and variance-guided a-trous reconstruction.
// Histories contain unfiltered temporal estimates; spatial passes never extend history age.
float Luma(float3 rgb)
{
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}
bool Finite4(float4 v)
{
    return !any(isnan(v)) && !any(isinf(v));
}
float4 ClipPosition(float2 center, float depth CTX)
{
    float2 uv = center / float2(F.Extent.xy);
    return float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), depth, 1.0f);
}
float PreviousDistance(float2 center, float depth CTX)
{
    float4 clip = ClipPosition(center, depth ARGS), h = MUL(F.PreviousInverse, clip);
    if (!Finite4(h) || abs(h.w) < 1e-7)
    {
        return -1.0f;
    }
    return dot(F.PreviousPlane, float4(h.xyz / h.w, 1.0f));
}
float3 Position(float2 center, float depth CTX)
{
    float4 clip = ClipPosition(center, depth ARGS), h = MUL(F.Inverse, clip);
    return h.xyz / (abs(h.w) > 1e-7 ? h.w : 1e-7);
}
float Kernel(int offset)
{
    return offset == 0 ? 0.375f : (abs(offset) == 1 ? 0.25f : 0.0625f);
}
DenoiserPixel ResolvePixel(uint index CTX)
{
    uint2 pixel = uint2(index % F.Extent.x, index / F.Extent.x);
    DenoiserPixel result;
    result.Radiance = float4(0.0f);
    result.Moments = float4(0.0f, 0.0f, 0.0f, 1.0f);
    result.Normal = float4(0.0f);
    if (F.Filter.x > 0.0f)
    {
        DenoiserPixel center = History[index];
        result = center;
        if (center.Radiance.w <= 0.0f || center.Moments.w >= 1.0f)
        {
            return result;
        }
        float variance = 0.0f, varianceWeight = 0.0f;
        for (int y = -1; y <= 1; ++y)
        {
            for (int x = -1; x <= 1; ++x)
            {
                int2 q = clamp(int2(pixel) + int2(x, y), int2(0), int2(F.Extent.xy) - 1);
                DenoiserPixel tap = History[uint(q.y) * F.Extent.x + uint(q.x)];
                float w = (x == 0 ? 2.0f : 1.0f) * (y == 0 ? 2.0f : 1.0f);
                if (tap.Radiance.w > 0.0f && dot(tap.Normal.xyz, center.Normal.xyz) > F.Temporal.z)
                {
                    variance += max(tap.Moments.z, 0.0f) * w;
                    varianceWeight += w;
                }
            }
        }
        float sigma = F.Filter.y * sqrt(max(variance / max(varianceWeight, 1e-8), 1e-8));
        float3 position = Position(float2(pixel) + 0.5f, center.Moments.w ARGS);
        uint2 adjacent = uint2(min(pixel.x + 1u, F.Extent.x - 1u), pixel.y);
        float3 adjacentPosition = Position(float2(adjacent) + 0.5f, center.Moments.w ARGS);
        float footprint = max(length(adjacentPosition - position), 0.001f);
        float3 color = float3(0.0f);
        float sum = 0.0f, varianceSum = 0.0f;
        for (int y = -2; y <= 2; ++y)
        {
            for (int x = -2; x <= 2; ++x)
            {
                int2 q = int2(pixel) + int2(x, y) * int(F.Filter.x);
                if (any(q < int2(0)) || any(q >= int2(F.Extent.xy)))
                {
                    continue;
                }
                DenoiserPixel tap = History[uint(q.y) * F.Extent.x + uint(q.x)];
                if (tap.Radiance.w <= 0.0f)
                {
                    continue;
                }
                float3 p = Position(float2(q) + 0.5f, tap.Moments.w ARGS);
                float plane = abs(dot(p - position, center.Normal.xyz));
                float w = Kernel(x) * Kernel(y) * pow(max(dot(center.Normal.xyz, tap.Normal.xyz), 0.0f), F.Filter.z);
                w *= exp(-plane / (footprint * F.Filter.x + 0.001f));
                w *= exp(-abs(Luma(center.Radiance.rgb) - Luma(tap.Radiance.rgb)) / max(sigma, 0.0001f));
                w *= exp(-abs(center.Normal.w - tap.Normal.w) * 16.0f);
                color += tap.Radiance.rgb * w;
                varianceSum += tap.Moments.z * w * w;
                sum += w;
            }
        }
        if (sum > 1e-8)
        {
            result.Radiance.rgb = color / sum;
            result.Moments.z = varianceSum / (sum * sum);
        }
        return result;
    }
    float depth = GuideDepth(pixel ARGS);
    float4 normal = GuideNormal(pixel ARGS), current = READ_SOURCE(pixel);
    if (Finite4(current))
    {
        result.Radiance = float4(current.rgb, 1.0f);
        result.Normal.w = current.a;
    }
    if (depth < 0.0f || depth >= 1.0f || normal.w < 0.0f || !Finite4(normal) || !Finite4(current) ||
        dot(normal.xyz, normal.xyz) < 1e-12)
    {
        return result;
    }
    normal.xyz = normalize(normal.xyz);
    current.rgb = clamp(current.rgb, float3(0.0f), float3(65504.0f));
    float luminance = Luma(current.rgb);
    result.Radiance = float4(current.rgb, 1.0f);
    result.Normal = normal;
    result.Moments = float4(luminance, luminance * luminance, 0.0f, depth);
    float3 low = current.rgb, high = current.rgb, position = Position(float2(pixel) + 0.5f, depth ARGS);
    float mean = 0.0f, second = 0.0f, neighbors = 0.0f;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            uint2 q = uint2(clamp(int2(pixel) + int2(x, y), int2(0), int2(F.Extent.xy) - 1));
            float4 value = READ_SOURCE(q), n = GuideNormal(q ARGS);
            float d = GuideDepth(q ARGS);
            if (!Finite4(value) || d >= 1.0f || dot(n.xyz, normal.xyz) < F.Temporal.z)
            {
                continue;
            }
            float3 p = Position(float2(q) + 0.5f, d ARGS);
            if (abs(dot(p - position, normal.xyz)) > max(0.01f, length(p - position) * 0.1f))
            {
                continue;
            }
            float l = Luma(max(value.rgb, float3(0.0f)));
            mean += l;
            second += l * l;
            neighbors += 1.0f;
            low = min(low, value.rgb);
            high = max(high, value.rgb);
        }
    }
    mean /= max(neighbors, 1.0f);
    second /= max(neighbors, 1.0f);
    result.Moments.z = max(second - mean * mean, 0.0f);
    if (F.Jitter.z <= 0.0f)
    {
        result.Radiance.w = 1.0 / 16.0;
        return result;
    }
    float4 motion = READ_MOTION(pixel);
    if (!Finite4(motion) || motion.w <= 0.0f)
    {
        result.Radiance.w = 3.0 / 16.0;
        return result;
    }
    float2 previous = float2(pixel) + 0.5f - motion.xy - F.Jitter.xy;
    if (any(previous < float2(0.5f)) || any(previous > float2(F.Extent.xy) - 0.5f))
    {
        result.Radiance.w = 4.0 / 16.0;
        return result;
    }
    float expected = PreviousDistance(previous, 1.0f - motion.z ARGS);
    if (expected < 0.0f || isnan(expected) || isinf(expected))
    {
        result.Radiance.w = 5.0 / 16.0;
        return result;
    }
    int2 base = int2(floor(previous - 0.5f));
    float2 fraction = fract(previous - 0.5f);
    float4 color = float4(0.0f);
    float2 moments = float2(0.0f);
    float rejection = 7.0;
    float weight = 0.0f;
    for (uint tap = 0u; tap < 4u; ++tap)
    {
        int2 corner = int2(tap & 1u, tap >> 1u), q = base + corner;
        if (any(q < int2(0)) || any(q >= int2(F.Extent.xy)))
        {
            continue;
        }
        DenoiserPixel old = History[uint(q.y) * F.Extent.x + uint(q.x)];
        // A rejected valid receiver starts the next frame with one sample.
        if (old.Radiance.w > 0.0 && old.Radiance.w < 1.0)
        {
            old.Radiance.w = 1.0;
        }
        if (old.Radiance.w < 1.0f || old.Radiance.w > F.Temporal.w || !Finite4(old.Radiance) || !Finite4(old.Moments))
        {
            continue;
        }
        if (dot(old.Normal.xyz, normal.xyz) < F.Temporal.z || abs(old.Normal.w - normal.w) > 0.15f)
        {
            rejection = min(rejection, 6.0f);
            continue;
        }
        float optical = PreviousDistance(float2(q) + 0.5f, old.Moments.w ARGS);
        if (optical < 0.0f || abs(optical - expected) > max(0.001f, abs(expected) * F.Temporal.y))
        {
            rejection = 5.0;
            continue;
        }
        float w = (corner.x != 0 ? fraction.x : 1.0f - fraction.x) * (corner.y != 0 ? fraction.y : 1.0f - fraction.y);
        color += old.Radiance * w;
        moments += old.Moments.xy * w;
        weight += w;
    }
    if (weight <= 1e-8)
    {
        result.Radiance.w = rejection / 16.0;
        return result;
    }
    color /= weight;
    moments /= weight;
    float3 allowance = (high - low) * 0.5f + float3(sqrt(max(result.Moments.z, 0.0f)) * 0.1f + 0.001f);
    color.rgb = clamp(color.rgb, low - allowance, high + allowance);
    float samples = min(color.w + 1.0f, F.Temporal.w), blend = min(F.Temporal.x, 1.0f - 1.0f / samples);
    result.Radiance = float4(mix(current.rgb, color.rgb, blend), samples);
    result.Moments.xy = mix(result.Moments.xy, moments, blend);
    float temporalVariance = max(result.Moments.y - result.Moments.x * result.Moments.x, 0.0f);
    result.Moments.z = mix(result.Moments.z, temporalVariance, clamp((samples - 1.0f) / 3.0f, 0.0f, 1.0f)) / samples;
    return result;
}
kernel void CSMain(constant DenoiserFrame& F [[buffer(0)]], device const DenoiserPixel* History [[buffer(1)]],
                   device DenoiserPixel* Output [[buffer(2)]], texture2d<float, access::read> Source [[texture(0)]],
                   depth2d<float, access::read> Depth [[texture(1)]],
                   texture2d<float, access::read> Normals [[texture(2)]],
                   texture2d<float, access::read> Motion [[texture(3)]], uint2 dispatch [[thread_position_in_grid]])
{
    uint index = dispatch.x + dispatch.y * F.Extent.w;
    if (index < F.Extent.z)
    {
        Output[index] = ResolvePixel(index ARGS);
    }
}
struct Vertex
{
    float4 Position [[position]];
};
vertex Vertex VSMain(uint id [[vertex_id]])
{
    float2 p = float2((id << 1) & 2, id & 2);
    return {float4(p * 2.0f - 1.0f, 0, 1)};
}
fragment float4 PSMain(Vertex input [[stage_in]], constant DenoiserFrame& F [[buffer(0)]],
                       device const DenoiserPixel* History [[buffer(1)]])
{
    uint2 p = uint2(input.Position.xy);
    DenoiserPixel v = History[p.y * F.Extent.x + p.x];
    return float4(v.Radiance.rgb, F.Filter.w > 0.0f ? v.Normal.w : (v.Radiance.w > 0.0f ? 1.0f : 0.0f));
}
