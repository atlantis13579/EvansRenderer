#include <metal_stdlib>
using namespace metal;
struct PostConstants
{
    float4 InverseExtentStrengths;
    uint4 GrainSeedReserved;
};
struct PostVertex
{
    float4 Position [[position]];
};
vertex PostVertex PostVertexMain(uint id [[vertex_id]])
{
    return {float4(id == 0 ? float2(-1, -1) : id == 1 ? float2(3, -1) : float2(-1, 3), 0, 1)};
}
#define CTX texture2d<float> scene, constant PostConstants &constants,
#define ARGS scene, constants,
#define EXTENT (1.0f / constants.InverseExtentStrengths.xy)
constexpr sampler ColorSampler(coord::normalized, address::clamp_to_edge, filter::linear);
#define READ_COLOR(p) scene.sample(ColorSampler, ((p) + 0.5f) * constants.InverseExtentStrengths.xy, level(0.0f))

// SMAA 1x: Jimenez et al., Computer Graphics Forum (2012).
// https://www.iryoku.com/smaa/
// Edge, pattern and neighborhood stages are fused. Pixel-square clipping
// evaluates coverage analytically instead of sampling an external area table.
// This variant prioritizes a portable asset-free path over LUT search speed.
float SmaaLuma(CTX float2 p)
{
    float3 c = READ_COLOR(p).rgb;
    float3 power =
        1.055f * pow(max(c, float3(0.0f, 0.0f, 0.0f)), float3(1.0f / 2.4f, 1.0f / 2.4f, 1.0f / 2.4f)) - 0.055f;
    c = float3(c.x <= 0.0031308f ? 12.92f * c.x : power.x, c.y <= 0.0031308f ? 12.92f * c.y : power.y,
               c.z <= 0.0031308f ? 12.92f * c.z : power.z);
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}
float SmaaEdge(CTX float2 p, float2 n)
{
    if (p.x < 0.0f || p.y < 0.0f || p.x >= EXTENT.x || p.y >= EXTENT.y || p.x + n.x < 0.0f || p.y + n.y < 0.0f ||
        p.x + n.x >= EXTENT.x || p.y + n.y >= EXTENT.y)
    {
        return 0.0f;
    }
    float a = SmaaLuma(ARGS p), b = SmaaLuma(ARGS p + n), delta = abs(a - b);
    if (delta < 0.1f)
    {
        return 0.0f;
    }
    float2 t = float2(-n.y, n.x);
    float contrast = max(delta, abs(a - SmaaLuma(ARGS p - n)));
    contrast = max(contrast, abs(b - SmaaLuma(ARGS p + 2.0f * n)));
    contrast = max(contrast, max(abs(a - SmaaLuma(ARGS p + t)), abs(a - SmaaLuma(ARGS p - t))));
    contrast = max(contrast, max(abs(b - SmaaLuma(ARGS p + n + t)), abs(b - SmaaLuma(ARGS p + n - t))));
    return delta >= 0.5f * contrast ? 1.0f : 0.0f;
}
// Integral of the positive part of a linear function over a unit interval.
float SmaaPositiveIntegral(float a, float b)
{
    if (min(a, b) >= 0.0f)
    {
        return (a + b) * 0.5f;
    }
    if (max(a, b) <= 0.0f)
    {
        return 0.0f;
    }
    float positive = max(a, b);
    return positive * positive / (2.0f * abs(b - a));
}
float SmaaOrthogonal(CTX float2 p, float2 n)
{
    float2 t = float2(-n.y, n.x);
    float2 distances = float2(0.0f, 0.0f), heights = float2(0.0f, 0.0f), corners = float2(0.0f, 0.0f);
    for (int side = 0; side < 2; ++side)
    {
        float2 step = t * (side == 0 ? -1.0f : 1.0f), q = p;
        for (int i = 0; i < 32; ++i)
        {
            float first = SmaaEdge(ARGS q, step), second = SmaaEdge(ARGS q + n, step);
            if (first + second > 0.0f)
            {
                // Crossing edges locate the two endpoint half-pixel offsets.
                heights[side] = 0.5f * (second - first);
                corners[side] = max(first * SmaaEdge(ARGS q - n, step), second * SmaaEdge(ARGS q + 2.0f * n, step));
                break;
            }
            if (SmaaEdge(ARGS q + step, n) == 0.0f)
            {
                break;
            }
            q += step;
            distances[side] += 1.0f;
        }
    }
    float span = distances.x + distances.y + 1.0f;
    float a = mix(heights.x, heights.y, distances.x / span);
    float b = mix(heights.x, heights.y, (distances.x + 1.0f) / span);
    float coverage = SmaaPositiveIntegral(-a, -b);
    // Two-pixel crossing edges identify geometric corners, rather than stairs.
    float corner = distances.x < distances.y ? corners.x : corners.y;
    return coverage * (1.0f - 0.75f * corner);
}
// Clip the current pixel against the reconstructed diagonal half-plane.
float SmaaPolygonArea(float2 a, float2 b, float2 toward)
{
    float2 normal = float2(-(b - a).y, (b - a).x);
    if (dot(normal, toward - a) < 0.0f)
    {
        normal = -normal;
    }
    float2 vertices[5];
    vertices[0] = float2(-0.5f, -0.5f);
    vertices[1] = float2(0.5f, -0.5f);
    vertices[2] = float2(0.5f, 0.5f);
    vertices[3] = float2(-0.5f, 0.5f);
    float2 polygon[8];
    int count = 0;
    for (int i = 0; i < 4; ++i)
    {
        float2 u = vertices[i], v = vertices[(i + 1) % 4];
        float du = dot(normal, u - a), dv = dot(normal, v - a);
        if (du >= 0.0f)
        {
            polygon[count] = u;
            ++count;
        }
        if ((du < 0.0f) != (dv < 0.0f))
        {
            polygon[count] = u + (v - u) * (du / (du - dv));
            ++count;
        }
    }
    if (count < 3)
    {
        return 0.0f;
    }
    float area = 0.0f;
    for (int i = 0; i < count; ++i)
    {
        float2 u = polygon[i], v = polygon[(i + 1) % count];
        area += u.x * v.y - u.y * v.x;
    }
    return min(abs(area) * 0.5f, 0.5f);
}
float SmaaDiagonal(CTX float2 p, float2 n)
{
    float2 t = float2(-n.y, n.x);
    float best = -1.0f, bestLength = 0.0f;
    for (int orientation = 0; orientation < 2; ++orientation)
    {
        float slope = orientation == 0 ? -1.0f : 1.0f;
        float2 direction = t + slope * n;
        float2 distance = float2(0.0f, 0.0f);
        for (int side = 0; side < 2; ++side)
        {
            float sign = side == 0 ? -1.0f : 1.0f;
            float2 q = p;
            for (int i = 0; i < 16; ++i)
            {
                // A diagonal step contains both the orthogonal crossing and
                // the next parallel edge; disconnected contrast is rejected.
                float2 crossing = q + (sign * slope > 0.0f ? n : float2(0.0f, 0.0f));
                if (SmaaEdge(ARGS crossing, sign * t) == 0.0f || SmaaEdge(ARGS q + sign * direction, n) == 0.0f)
                {
                    break;
                }
                q += sign * direction;
                distance[side] += 1.0f;
            }
        }
        float span = distance.x + distance.y;
        if (span > bestLength && span >= 2.0f)
        {
            float2 a = -distance.x * direction + 0.5f * n, b = distance.y * direction + 0.5f * n;
            best = SmaaPolygonArea(a, b, n);
            bestLength = span;
        }
    }
    return best;
}
float SmaaWeight(CTX float2 p, float2 n)
{
    if (SmaaEdge(ARGS p, n) == 0.0f)
    {
        return 0.0f;
    }
    float diagonal = SmaaDiagonal(ARGS p, n);
    return diagonal >= 0.0f ? diagonal : SmaaOrthogonal(ARGS p, n);
}
float4 SmaaResolve(CTX float2 p)
{
    float4 center = READ_COLOR(p);
    float4 weights = float4(SmaaWeight(ARGS p, float2(-1.0f, 0.0f)), SmaaWeight(ARGS p, float2(1.0f, 0.0f)),
                            SmaaWeight(ARGS p, float2(0.0f, -1.0f)), SmaaWeight(ARGS p, float2(0.0f, 1.0f)));
    // Select the dominant contour orientation to avoid crossing-edge blurring.
    if (max(weights.x, weights.y) > max(weights.z, weights.w))
    {
        weights.zw = float2(0.0f, 0.0f);
    }
    else
    {
        weights.xy = float2(0.0f, 0.0f);
    }
    float sum = dot(weights, float4(1.0f, 1.0f, 1.0f, 1.0f));
    if (sum <= 0.0f)
    {
        return center;
    }
    float3 color = center.rgb * (1.0f - sum);
    if (weights.x > 0.0f)
    {
        color += weights.x * READ_COLOR(p + float2(-1.0f, 0.0f)).rgb;
    }
    if (weights.y > 0.0f)
    {
        color += weights.y * READ_COLOR(p + float2(1.0f, 0.0f)).rgb;
    }
    if (weights.z > 0.0f)
    {
        color += weights.z * READ_COLOR(p + float2(0.0f, -1.0f)).rgb;
    }
    if (weights.w > 0.0f)
    {
        color += weights.w * READ_COLOR(p + float2(0.0f, 1.0f)).rgb;
    }
    return float4(color, center.a);
}

fragment float4 PostFragmentMain(PostVertex input [[stage_in]], constant PostConstants& constants [[buffer(0)]],
                                 texture2d<float> scene [[texture(0)]])
{
    return SmaaResolve(scene, constants, floor(input.Position.xy));
}
