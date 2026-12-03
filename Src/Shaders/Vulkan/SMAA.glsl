#version 450
#ifdef EVANS_VERTEX_STAGE
void main()
{
    vec2 p = gl_VertexIndex == 0 ? vec2(-1.0, -1.0) : gl_VertexIndex == 1 ? vec2(3.0, -1.0) : vec2(-1.0, 3.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
#else
layout(set = 0, binding = 0, std140) uniform PostConstants
{
    vec4 InverseExtentStrengths;
    uvec4 GrainSeedReserved;
}
Post;
layout(set = 0, binding = 2) uniform texture2D SceneColor;
layout(set = 0, binding = 5) uniform sampler ColorSampler;
layout(location = 0) out vec4 OutputColor;
#define PIXEL_SIZE Post.InverseExtentStrengths.xy
#define COLOR_IMAGE sampler2D(SceneColor, ColorSampler)
#define CTX
#define ARGS
#define EXTENT (1.0 / PIXEL_SIZE)
#define READ_COLOR(p)                                                                                                  \
    textureLod(COLOR_IMAGE, clamp(((p) + 0.5) * PIXEL_SIZE, 0.5 * PIXEL_SIZE, 1.0 - 0.5 * PIXEL_SIZE), 0.0)

// SMAA 1x: Jimenez et al., Computer Graphics Forum (2012).
// https://www.iryoku.com/smaa/
// Edge, pattern and neighborhood stages are fused. Pixel-square clipping
// evaluates coverage analytically instead of sampling an external area table.
// This variant prioritizes a portable asset-free path over LUT search speed.
float SmaaLuma(CTX vec2 p)
{
    vec3 c = READ_COLOR(p).rgb;
    vec3 power = 1.055 * pow(max(c, vec3(0.0, 0.0, 0.0)), vec3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    c = vec3(c.x <= 0.0031308 ? 12.92 * c.x : power.x, c.y <= 0.0031308 ? 12.92 * c.y : power.y,
             c.z <= 0.0031308 ? 12.92 * c.z : power.z);
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}
float SmaaEdge(CTX vec2 p, vec2 n)
{
    if (p.x < 0.0 || p.y < 0.0 || p.x >= EXTENT.x || p.y >= EXTENT.y || p.x + n.x < 0.0 || p.y + n.y < 0.0 ||
        p.x + n.x >= EXTENT.x || p.y + n.y >= EXTENT.y)
    {
        return 0.0;
    }
    float a = SmaaLuma(ARGS p), b = SmaaLuma(ARGS p + n), delta = abs(a - b);
    if (delta < 0.1)
    {
        return 0.0;
    }
    vec2 t = vec2(-n.y, n.x);
    float contrast = max(delta, abs(a - SmaaLuma(ARGS p - n)));
    contrast = max(contrast, abs(b - SmaaLuma(ARGS p + 2.0 * n)));
    contrast = max(contrast, max(abs(a - SmaaLuma(ARGS p + t)), abs(a - SmaaLuma(ARGS p - t))));
    contrast = max(contrast, max(abs(b - SmaaLuma(ARGS p + n + t)), abs(b - SmaaLuma(ARGS p + n - t))));
    return delta >= 0.5 * contrast ? 1.0 : 0.0;
}
// Integral of the positive part of a linear function over a unit interval.
float SmaaPositiveIntegral(float a, float b)
{
    if (min(a, b) >= 0.0)
    {
        return (a + b) * 0.5;
    }
    if (max(a, b) <= 0.0)
    {
        return 0.0;
    }
    float positive = max(a, b);
    return positive * positive / (2.0 * abs(b - a));
}
float SmaaOrthogonal(CTX vec2 p, vec2 n)
{
    vec2 t = vec2(-n.y, n.x);
    vec2 distances = vec2(0.0, 0.0), heights = vec2(0.0, 0.0), corners = vec2(0.0, 0.0);
    for (int side = 0; side < 2; ++side)
    {
        vec2 step = t * (side == 0 ? -1.0 : 1.0), q = p;
        for (int i = 0; i < 32; ++i)
        {
            float first = SmaaEdge(ARGS q, step), second = SmaaEdge(ARGS q + n, step);
            if (first + second > 0.0)
            {
                // Crossing edges locate the two endpoint half-pixel offsets.
                heights[side] = 0.5 * (second - first);
                corners[side] = max(first * SmaaEdge(ARGS q - n, step), second * SmaaEdge(ARGS q + 2.0 * n, step));
                break;
            }
            if (SmaaEdge(ARGS q + step, n) == 0.0)
            {
                break;
            }
            q += step;
            distances[side] += 1.0;
        }
    }
    float span = distances.x + distances.y + 1.0;
    float a = mix(heights.x, heights.y, distances.x / span);
    float b = mix(heights.x, heights.y, (distances.x + 1.0) / span);
    float coverage = SmaaPositiveIntegral(-a, -b);
    // Two-pixel crossing edges identify geometric corners, rather than stairs.
    float corner = distances.x < distances.y ? corners.x : corners.y;
    return coverage * (1.0 - 0.75 * corner);
}
// Clip the current pixel against the reconstructed diagonal half-plane.
float SmaaPolygonArea(vec2 a, vec2 b, vec2 toward)
{
    vec2 normal = vec2(-(b - a).y, (b - a).x);
    if (dot(normal, toward - a) < 0.0)
    {
        normal = -normal;
    }
    vec2 vertices[5];
    vertices[0] = vec2(-0.5, -0.5);
    vertices[1] = vec2(0.5, -0.5);
    vertices[2] = vec2(0.5, 0.5);
    vertices[3] = vec2(-0.5, 0.5);
    vec2 polygon[8];
    int count = 0;
    for (int i = 0; i < 4; ++i)
    {
        vec2 u = vertices[i], v = vertices[(i + 1) % 4];
        float du = dot(normal, u - a), dv = dot(normal, v - a);
        if (du >= 0.0)
        {
            polygon[count] = u;
            ++count;
        }
        if ((du < 0.0) != (dv < 0.0))
        {
            polygon[count] = u + (v - u) * (du / (du - dv));
            ++count;
        }
    }
    if (count < 3)
    {
        return 0.0;
    }
    float area = 0.0;
    for (int i = 0; i < count; ++i)
    {
        vec2 u = polygon[i], v = polygon[(i + 1) % count];
        area += u.x * v.y - u.y * v.x;
    }
    return min(abs(area) * 0.5, 0.5);
}
float SmaaDiagonal(CTX vec2 p, vec2 n)
{
    vec2 t = vec2(-n.y, n.x);
    float best = -1.0, bestLength = 0.0;
    for (int orientation = 0; orientation < 2; ++orientation)
    {
        float slope = orientation == 0 ? -1.0 : 1.0;
        vec2 direction = t + slope * n;
        vec2 distance = vec2(0.0, 0.0);
        for (int side = 0; side < 2; ++side)
        {
            float sign = side == 0 ? -1.0 : 1.0;
            vec2 q = p;
            for (int i = 0; i < 16; ++i)
            {
                // A diagonal step contains both the orthogonal crossing and
                // the next parallel edge; disconnected contrast is rejected.
                vec2 crossing = q + (sign * slope > 0.0 ? n : vec2(0.0, 0.0));
                if (SmaaEdge(ARGS crossing, sign * t) == 0.0 || SmaaEdge(ARGS q + sign * direction, n) == 0.0)
                {
                    break;
                }
                q += sign * direction;
                distance[side] += 1.0;
            }
        }
        float span = distance.x + distance.y;
        if (span > bestLength && span >= 2.0)
        {
            vec2 a = -distance.x * direction + 0.5 * n, b = distance.y * direction + 0.5 * n;
            best = SmaaPolygonArea(a, b, n);
            bestLength = span;
        }
    }
    return best;
}
float SmaaWeight(CTX vec2 p, vec2 n)
{
    if (SmaaEdge(ARGS p, n) == 0.0)
    {
        return 0.0;
    }
    float diagonal = SmaaDiagonal(ARGS p, n);
    return diagonal >= 0.0 ? diagonal : SmaaOrthogonal(ARGS p, n);
}
vec4 SmaaResolve(CTX vec2 p)
{
    vec4 center = READ_COLOR(p);
    vec4 weights = vec4(SmaaWeight(ARGS p, vec2(-1.0, 0.0)), SmaaWeight(ARGS p, vec2(1.0, 0.0)),
                        SmaaWeight(ARGS p, vec2(0.0, -1.0)), SmaaWeight(ARGS p, vec2(0.0, 1.0)));
    // Select the dominant contour orientation to avoid crossing-edge blurring.
    if (max(weights.x, weights.y) > max(weights.z, weights.w))
    {
        weights.zw = vec2(0.0, 0.0);
    }
    else
    {
        weights.xy = vec2(0.0, 0.0);
    }
    float sum = dot(weights, vec4(1.0, 1.0, 1.0, 1.0));
    if (sum <= 0.0)
    {
        return center;
    }
    vec3 color = center.rgb * (1.0 - sum);
    if (weights.x > 0.0)
    {
        color += weights.x * READ_COLOR(p + vec2(-1.0, 0.0)).rgb;
    }
    if (weights.y > 0.0)
    {
        color += weights.y * READ_COLOR(p + vec2(1.0, 0.0)).rgb;
    }
    if (weights.z > 0.0)
    {
        color += weights.z * READ_COLOR(p + vec2(0.0, -1.0)).rgb;
    }
    if (weights.w > 0.0)
    {
        color += weights.w * READ_COLOR(p + vec2(0.0, 1.0)).rgb;
    }
    return vec4(color, center.a);
}

void main()
{
    OutputColor = SmaaResolve(floor(gl_FragCoord.xy));
}
#endif
