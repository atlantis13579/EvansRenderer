struct DenoiserPixel
{
    float4 Radiance, Moments, Normal;
};
struct DenoiserFrame
{
    row_major float4x4 Inverse, PreviousInverse;
    float4 PreviousPlane;
    uint4 Extent;
    float4 Temporal, Jitter, Filter;
};
cbuffer Parameters : register(b0)
{
    DenoiserFrame F;
};
StructuredBuffer<DenoiserPixel> History : register(t4);
#define CTX
#define ARGS
#define MUL(m, v) mul(m, v)
#if defined(EVANS_DENOISE_COMPOSITE)
struct Vertex
{
    float4 Position : SV_POSITION;
};
Vertex VSMain(uint id : SV_VertexID)
{
    Vertex v;
    float2 p = float2((id << 1) & 2, id & 2);
    v.Position = float4(p * 2.0 - 1.0, 0, 1);
    return v;
}
float4 PSMain(Vertex input) : SV_TARGET
{
    uint2 p = uint2(input.Position.xy);
    DenoiserPixel v = History[p.y * F.Extent.x + p.x];
    return float4(v.Radiance.rgb, F.Filter.w > 0 ? v.Normal.w : (v.Radiance.w > 0 ? 1 : 0));
}
#else
Texture2D<float4> Source : register(t0), Normals : register(t2), Motion : register(t3);
Texture2D<float> Depth : register(t1);
RWStructuredBuffer<DenoiserPixel> Output : register(u0);
#define READ_SOURCE(p) Source.Load(int3(p, 0))
#define READ_NORMAL(p) Normals.Load(int3(p, 0))
#define READ_MOTION(p) Motion.Load(int3(p, 0))
#define READ_DEPTH(p) Depth.Load(int3(p, 0))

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
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
}
bool Finite4(float4 v)
{
    return all((asuint(v) & 0x7f800000u) != 0x7f800000u);
}
float4 ClipPosition(float2 center, float depth CTX)
{
    float2 uv = center / float2(F.Extent.xy);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), depth, 1.0);
}
float PreviousDistance(float2 center, float depth CTX)
{
    float4 clip = ClipPosition(center, depth ARGS), h = MUL(F.PreviousInverse, clip);
    if (!Finite4(h) || abs(h.w) < 1e-7)
    {
        return -1.0;
    }
    return dot(F.PreviousPlane, float4(h.xyz / h.w, 1.0));
}
float3 Position(float2 center, float depth CTX)
{
    float4 clip = ClipPosition(center, depth ARGS), h = MUL(F.Inverse, clip);
    return h.xyz / (abs(h.w) > 1e-7 ? h.w : 1e-7);
}
float Kernel(int offset)
{
    return offset == 0 ? 0.375 : (abs(offset) == 1 ? 0.25 : 0.0625);
}
DenoiserPixel SpatialPixel(uint index)
{
    uint2 pixel = uint2(index % F.Extent.x, index / F.Extent.x);
    DenoiserPixel result = (DenoiserPixel)0;
    DenoiserPixel center = History[index];
    result = center;
    if (center.Radiance.w <= 0.0 || center.Moments.w >= 1.0)
    {
        return result;
    }
    float variance = 0.0, varianceWeight = 0.0;
    [loop] for (int varianceY = -1; varianceY <= 1; ++varianceY) for (int varianceX = -1; varianceX <= 1; ++varianceX)
    {
        int2 q = clamp(int2(pixel) + int2(varianceX, varianceY), (int2)(0), int2(F.Extent.xy) - 1);
        DenoiserPixel tap = History[uint(q.y) * F.Extent.x + uint(q.x)];
        float w = (varianceX == 0 ? 2.0 : 1.0) * (varianceY == 0 ? 2.0 : 1.0);
        if (tap.Radiance.w > 0.0 && dot(tap.Normal.xyz, center.Normal.xyz) > F.Temporal.z)
        {
            variance += max(tap.Moments.z, 0.0) * w;
            varianceWeight += w;
        }
    }
    float sigma = F.Filter.y * sqrt(max(variance / max(varianceWeight, 1e-8), 1e-8));
    float3 position = Position(float2(pixel) + 0.5, center.Moments.w ARGS);
    uint2 adjacent = uint2(min(pixel.x + 1u, F.Extent.x - 1u), pixel.y);
    float3 adjacentPosition = Position(float2(adjacent) + 0.5, center.Moments.w ARGS);
    float footprint = max(length(adjacentPosition - position), 0.001);
    float3 color = (float3)(0.0);
    float sum = 0.0, varianceSum = 0.0;
    [loop] for (int y = -2; y <= 2; ++y) for (int x = -2; x <= 2; ++x)
    {
        int2 q = int2(pixel) + int2(x, y) * int(F.Filter.x);
        if (any(q < (int2)(0)) || any(q >= int2(F.Extent.xy)))
        {
            continue;
        }
        DenoiserPixel tap = History[uint(q.y) * F.Extent.x + uint(q.x)];
        if (tap.Radiance.w <= 0.0)
        {
            continue;
        }
        float3 p = Position(float2(q) + 0.5, tap.Moments.w ARGS);
        float plane = abs(dot(p - position, center.Normal.xyz));
        float w = Kernel(x) * Kernel(y) * pow(max(dot(center.Normal.xyz, tap.Normal.xyz), 0.0), F.Filter.z);
        w *= exp(-plane / (footprint * F.Filter.x + 0.001));
        w *= exp(-abs(Luma(center.Radiance.rgb) - Luma(tap.Radiance.rgb)) / max(sigma, 0.0001));
        w *= exp(-abs(center.Normal.w - tap.Normal.w) * 16.0);
        color += tap.Radiance.rgb * w;
        varianceSum += tap.Moments.z * w * w;
        sum += w;
    }
    if (sum > 1e-8)
    {
        result.Radiance.rgb = color / sum;
        result.Moments.z = varianceSum / (sum * sum);
    }
    return result;
}
DenoiserPixel TemporalPixel(uint index CTX)
{
    uint2 pixel = uint2(index % F.Extent.x, index / F.Extent.x);
    DenoiserPixel result;
    result.Radiance = (float4)(0.0);
    result.Moments = float4(0.0, 0.0, 0.0, 1.0);
    result.Normal = (float4)(0.0);

    float depth = GuideDepth(pixel ARGS);
    float4 normal = GuideNormal(pixel ARGS), current = READ_SOURCE(pixel);
    if (Finite4(current))
    {
        result.Radiance = float4(current.rgb, 1.0);
        result.Normal.w = current.a;
    }
    if (depth < 0.0 || depth >= 1.0 || normal.w < 0.0 || !Finite4(normal) || !Finite4(current) ||
        dot(normal.xyz, normal.xyz) < 1e-12)
    {
        return result;
    }
    normal.xyz = normalize(normal.xyz);
    current.rgb = clamp(current.rgb, (float3)(0.0), (float3)(65504.0));
    float luminance = Luma(current.rgb);
    result.Radiance = float4(current.rgb, 1.0);
    result.Normal = normal;
    result.Moments = float4(luminance, luminance * luminance, 0.0, depth);
    float3 low = current.rgb, high = current.rgb, position = Position(float2(pixel) + 0.5, depth ARGS);
    float mean = 0.0, second = 0.0, neighbors = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            uint2 q = uint2(clamp(int2(pixel) + int2(x, y), (int2)(0), int2(F.Extent.xy) - 1));
            float4 value = READ_SOURCE(q), n = GuideNormal(q ARGS);
            float d = GuideDepth(q ARGS);
            if (!Finite4(value) || d >= 1.0 || dot(n.xyz, normal.xyz) < F.Temporal.z)
            {
                continue;
            }
            float3 p = Position(float2(q) + 0.5, d ARGS);
            if (abs(dot(p - position, normal.xyz)) > max(0.01, length(p - position) * 0.1))
            {
                continue;
            }
            float l = Luma(max(value.rgb, (float3)(0.0)));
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
    float4 motion = READ_MOTION(pixel);
    if (!Finite4(motion) || motion.w <= 0.0)
    {
        result.Radiance.w = 3.0 / 16.0;
        return result;
    }
    float2 previous = float2(pixel) + 0.5 - motion.xy - F.Jitter.xy;
    if (any(previous < (float2)(0.5)) || any(previous > float2(F.Extent.xy) - 0.5))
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
    int2 base = int2(floor(previous - 0.5));
    float2 fraction = frac(previous - 0.5);
    float4 color = (float4)(0.0);
    float2 moments = (float2)(0.0);
    float rejection = 7.0;
    float weight = 0.0;
    for (uint tap = 0u; tap < 4u; ++tap)
    {
        int2 corner = int2(tap & 1u, tap >> 1u), q = base + corner;
        if (any(q < (int2)(0)) || any(q >= int2(F.Extent.xy)))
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
        float optical = PreviousDistance(float2(q) + 0.5, old.Moments.w ARGS);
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
    float3 allowance = (high - low) * 0.5 + (sqrt(max(result.Moments.z, 0.0)) * 0.1 + 0.001);
    color.rgb = clamp(color.rgb, low - allowance, high + allowance);
    float samples = min(color.w + 1.0, F.Temporal.w), blend = min(F.Temporal.x, 1.0 - 1.0 / samples);
    result.Radiance = float4(lerp(current.rgb, color.rgb, blend), samples);
    result.Moments.xy = lerp(result.Moments.xy, moments, blend);
    float temporalVariance = max(result.Moments.y - result.Moments.x * result.Moments.x, 0.0);
    result.Moments.z = lerp(result.Moments.z, temporalVariance, clamp((samples - 1.0) / 3.0, 0.0, 1.0)) / samples;
    return result;
}
[numthreads(64, 1, 1)] void CSMain(uint3 dispatch : SV_DispatchThreadID)
{
    uint index = dispatch.x + dispatch.y * F.Extent.w;
    if (index < F.Extent.z)
    {
        [branch] if (F.Filter.x > 0.0) Output[index] = SpatialPixel(index);
        else Output[index] = TemporalPixel(index);
    }
}
#endif
