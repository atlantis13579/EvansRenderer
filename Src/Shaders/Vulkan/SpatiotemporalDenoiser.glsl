#version 450
struct DenoiserPixel
{
    vec4 Radiance, Moments, Normal;
};
struct DenoiserFrame
{
    mat4 Inverse, PreviousInverse;
    vec4 PreviousPlane;
    uvec4 Extent;
    vec4 Temporal, Jitter, Filter;
};
layout(std140, row_major, set = 0, binding = 0) uniform Parameters
{
    DenoiserFrame F;
};
layout(std430, set = 0, binding = 5) readonly buffer OldData
{
    DenoiserPixel Pixels[];
}
Old;
#define History Old.Pixels
#define CTX
#define ARGS
#define MUL(m, v) ((m) * (v))
ivec2 Address(uvec2 p)
{
    return ivec2(p);
}
#if defined(EVANS_DENOISE_COMPOSITE)
#ifdef EVANS_VERTEX_STAGE
void main()
{
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0, 1);
}
#else
layout(location = 0) out vec4 Color;
void main()
{
    uvec2 p = uvec2(gl_FragCoord.xy);
    DenoiserPixel v = History[p.y * F.Extent.x + p.x];
    Color = vec4(v.Radiance.rgb, F.Filter.w > 0.0 ? v.Normal.w : (v.Radiance.w > 0.0 ? 1.0 : 0.0));
}
#endif
#else
layout(set = 0, binding = 1) uniform highp sampler2D Source;
layout(set = 0, binding = 2) uniform highp sampler2D Depth;
layout(set = 0, binding = 3) uniform highp sampler2D Normals;
layout(set = 0, binding = 4) uniform highp sampler2D Motion;
layout(std430, set = 0, binding = 6) writeonly buffer NewData
{
    DenoiserPixel Pixels[];
}
New;
#define READ_SOURCE(p) texelFetch(Source, Address(p), 0)
#define READ_NORMAL(p) texelFetch(Normals, Address(p), 0)
#define READ_MOTION(p) texelFetch(Motion, Address(p), 0)
#define READ_DEPTH(p) texelFetch(Depth, Address(p), 0).r

float GuideDepth(uvec2 p CTX)
{
    return F.Filter.w > 0.0 ? READ_NORMAL(p).w : READ_DEPTH(p);
}
vec4 GuideNormal(uvec2 p CTX)
{
    vec4 n = READ_NORMAL(p);
    if (F.Filter.w > 0.0)
    {
        n.w = READ_SOURCE(p).a;
    }
    return n;
}
// SVGF-style temporal moments and variance-guided a-trous reconstruction.
// Histories contain unfiltered temporal estimates; spatial passes never extend history age.
float Luma(vec3 rgb)
{
    return dot(rgb, vec3(0.2126, 0.7152, 0.0722));
}
bool Finite4(vec4 v)
{
    return !any(isnan(v)) && !any(isinf(v));
}
vec4 ClipPosition(vec2 center, float depth CTX)
{
    vec2 uv = center / vec2(F.Extent.xy);
    return vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), depth, 1.0);
}
float PreviousDistance(vec2 center, float depth CTX)
{
    vec4 clip = ClipPosition(center, depth ARGS), h = MUL(F.PreviousInverse, clip);
    if (!Finite4(h) || abs(h.w) < 1e-7)
    {
        return -1.0;
    }
    return dot(F.PreviousPlane, vec4(h.xyz / h.w, 1.0));
}
vec3 Position(vec2 center, float depth CTX)
{
    vec4 clip = ClipPosition(center, depth ARGS), h = MUL(F.Inverse, clip);
    return h.xyz / (abs(h.w) > 1e-7 ? h.w : 1e-7);
}
float Kernel(int offset)
{
    return offset == 0 ? 0.375 : (abs(offset) == 1 ? 0.25 : 0.0625);
}
DenoiserPixel ResolvePixel(uint index CTX)
{
    uvec2 pixel = uvec2(index % F.Extent.x, index / F.Extent.x);
    DenoiserPixel result;
    result.Radiance = vec4(0.0);
    result.Moments = vec4(0.0, 0.0, 0.0, 1.0);
    result.Normal = vec4(0.0);
    if (F.Filter.x > 0.0)
    {
        DenoiserPixel center = History[index];
        result = center;
        if (center.Radiance.w <= 0.0 || center.Moments.w >= 1.0)
        {
            return result;
        }
        float variance = 0.0, varianceWeight = 0.0;
        for (int y = -1; y <= 1; ++y)
        {
            for (int x = -1; x <= 1; ++x)
            {
                ivec2 q = clamp(ivec2(pixel) + ivec2(x, y), ivec2(0), ivec2(F.Extent.xy) - 1);
                DenoiserPixel tap = History[uint(q.y) * F.Extent.x + uint(q.x)];
                float w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
                if (tap.Radiance.w > 0.0 && dot(tap.Normal.xyz, center.Normal.xyz) > F.Temporal.z)
                {
                    variance += max(tap.Moments.z, 0.0) * w;
                    varianceWeight += w;
                }
            }
        }
        float sigma = F.Filter.y * sqrt(max(variance / max(varianceWeight, 1e-8), 1e-8));
        vec3 position = Position(vec2(pixel) + 0.5, center.Moments.w ARGS);
        uvec2 adjacent = uvec2(min(pixel.x + 1u, F.Extent.x - 1u), pixel.y);
        vec3 adjacentPosition = Position(vec2(adjacent) + 0.5, center.Moments.w ARGS);
        float footprint = max(length(adjacentPosition - position), 0.001);
        vec3 color = vec3(0.0);
        float sum = 0.0, varianceSum = 0.0;
        for (int y = -2; y <= 2; ++y)
        {
            for (int x = -2; x <= 2; ++x)
            {
                ivec2 q = ivec2(pixel) + ivec2(x, y) * int(F.Filter.x);
                if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, ivec2(F.Extent.xy))))
                {
                    continue;
                }
                DenoiserPixel tap = History[uint(q.y) * F.Extent.x + uint(q.x)];
                if (tap.Radiance.w <= 0.0)
                {
                    continue;
                }
                vec3 p = Position(vec2(q) + 0.5, tap.Moments.w ARGS);
                float plane = abs(dot(p - position, center.Normal.xyz));
                float w = Kernel(x) * Kernel(y) * pow(max(dot(center.Normal.xyz, tap.Normal.xyz), 0.0), F.Filter.z);
                w *= exp(-plane / (footprint * F.Filter.x + 0.001));
                w *= exp(-abs(Luma(center.Radiance.rgb) - Luma(tap.Radiance.rgb)) / max(sigma, 0.0001));
                w *= exp(-abs(center.Normal.w - tap.Normal.w) * 16.0);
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
    vec4 normal = GuideNormal(pixel ARGS), current = READ_SOURCE(pixel);
    if (Finite4(current))
    {
        result.Radiance = vec4(current.rgb, 1.0);
        result.Normal.w = current.a;
    }
    if (depth < 0.0 || depth >= 1.0 || normal.w < 0.0 || !Finite4(normal) || !Finite4(current) ||
        dot(normal.xyz, normal.xyz) < 1e-12)
    {
        return result;
    }
    normal.xyz = normalize(normal.xyz);
    current.rgb = clamp(current.rgb, vec3(0.0), vec3(65504.0));
    float luminance = Luma(current.rgb);
    result.Radiance = vec4(current.rgb, 1.0);
    result.Normal = normal;
    result.Moments = vec4(luminance, luminance * luminance, 0.0, depth);
    vec3 low = current.rgb, high = current.rgb, position = Position(vec2(pixel) + 0.5, depth ARGS);
    float mean = 0.0, second = 0.0, neighbors = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            uvec2 q = uvec2(clamp(ivec2(pixel) + ivec2(x, y), ivec2(0), ivec2(F.Extent.xy) - 1));
            vec4 value = READ_SOURCE(q), n = GuideNormal(q ARGS);
            float d = GuideDepth(q ARGS);
            if (!Finite4(value) || d >= 1.0 || dot(n.xyz, normal.xyz) < F.Temporal.z)
            {
                continue;
            }
            vec3 p = Position(vec2(q) + 0.5, d ARGS);
            if (abs(dot(p - position, normal.xyz)) > max(0.01, length(p - position) * 0.1))
            {
                continue;
            }
            float l = Luma(max(value.rgb, vec3(0.0)));
            mean += l;
            second += l * l;
            neighbors += 1.0;
            low = min(low, value.rgb);
            high = max(high, value.rgb);
        }
    }
    mean /= max(neighbors, 1.0);
    second /= max(neighbors, 1.0);
    result.Moments.z = max(second - mean * mean, 0.0);
    if (F.Jitter.z <= 0.0)
    {
        result.Radiance.w = 1.0 / 16.0;
        return result;
    }
    vec4 motion = READ_MOTION(pixel);
    if (!Finite4(motion) || motion.w <= 0.0)
    {
        result.Radiance.w = 3.0 / 16.0;
        return result;
    }
    vec2 previous = vec2(pixel) + 0.5 - motion.xy - F.Jitter.xy;
    if (any(lessThan(previous, vec2(0.5))) || any(greaterThan(previous, vec2(F.Extent.xy) - 0.5)))
    {
        result.Radiance.w = 4.0 / 16.0;
        return result;
    }
    float expected = PreviousDistance(previous, 1.0 - motion.z ARGS);
    if (expected < 0.0 || isnan(expected) || isinf(expected))
    {
        result.Radiance.w = 5.0 / 16.0;
        return result;
    }
    ivec2 base = ivec2(floor(previous - 0.5));
    vec2 fraction = fract(previous - 0.5);
    vec4 color = vec4(0.0);
    vec2 moments = vec2(0.0);
    float rejection = 7.0;
    float weight = 0.0;
    for (uint tap = 0u; tap < 4u; ++tap)
    {
        ivec2 corner = ivec2(tap & 1u, tap >> 1u), q = base + corner;
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, ivec2(F.Extent.xy))))
        {
            continue;
        }
        DenoiserPixel old = History[uint(q.y) * F.Extent.x + uint(q.x)];
        // A rejected valid receiver starts the next frame with one sample.
        if (old.Radiance.w > 0.0 && old.Radiance.w < 1.0)
        {
            old.Radiance.w = 1.0;
        }
        if (old.Radiance.w < 1.0 || old.Radiance.w > F.Temporal.w || !Finite4(old.Radiance) || !Finite4(old.Moments))
        {
            continue;
        }
        if (dot(old.Normal.xyz, normal.xyz) < F.Temporal.z || abs(old.Normal.w - normal.w) > 0.15)
        {
            rejection = min(rejection, 6.0);
            continue;
        }
        float optical = PreviousDistance(vec2(q) + 0.5, old.Moments.w ARGS);
        if (optical < 0.0 || abs(optical - expected) > max(0.001, abs(expected) * F.Temporal.y))
        {
            rejection = 5.0;
            continue;
        }
        float w = (corner.x != 0 ? fraction.x : 1.0 - fraction.x) * (corner.y != 0 ? fraction.y : 1.0 - fraction.y);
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
    vec3 allowance = (high - low) * 0.5 + vec3(sqrt(max(result.Moments.z, 0.0)) * 0.1 + 0.001);
    color.rgb = clamp(color.rgb, low - allowance, high + allowance);
    float samples = min(color.w + 1.0, F.Temporal.w), blend = min(F.Temporal.x, 1.0 - 1.0 / samples);
    result.Radiance = vec4(mix(current.rgb, color.rgb, blend), samples);
    result.Moments.xy = mix(result.Moments.xy, moments, blend);
    float temporalVariance = max(result.Moments.y - result.Moments.x * result.Moments.x, 0.0);
    result.Moments.z = mix(result.Moments.z, temporalVariance, clamp((samples - 1.0) / 3.0, 0.0, 1.0)) / samples;
    return result;
}
layout(local_size_x = 64) in;
void main()
{
    uint index = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * F.Extent.w;
    if (index < F.Extent.z)
    {
        New.Pixels[index] = ResolvePixel(index);
    }
}
#endif
