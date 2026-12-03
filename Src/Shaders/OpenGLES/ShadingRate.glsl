#version 300 es
precision highp float;
precision highp int;
#ifdef EVANS_VERTEX_STAGE
void main()
{
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
#else
layout(std140) uniform RateFrame
{
    mat4 InverseViewProjection;
    vec4 Camera;
    uvec4 Extent;
    vec4 Thresholds, Focus;
};
uniform highp sampler2D Diffuse;
uniform highp sampler2D Normal;
uniform highp sampler2D Specular;
uniform highp sampler2D Ambient;
uniform highp sampler2D Emission;
uniform highp sampler2D Coat;
uniform highp sampler2D Anisotropy;
uniform highp sampler2D Depth;
uniform highp sampler2D Scene;
uniform highp sampler2D Rates;
float EyeDepth(uvec2 pixel, float depth)
{
    vec2 uv = (vec2(pixel) + 0.5) / vec2(Extent.xy);
    vec4 world = InverseViewProjection * vec4(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    return length(world.xyz / max(abs(world.w), 1.0e-12) - Camera.xyz);
}
float Difference(vec4 a, vec4 b)
{
    vec4 value = abs(a - b);
    return max(max(value.x, value.y), max(value.z, value.w));
}
float Classify(uvec2 cell)
{
    uvec2 anchor = cell * 4u;
    vec2 center = (vec2(anchor) + 2.0) / vec2(Extent.xy);
    if (Focus.w > 0.5 &&
        length((vec2(center.x, 1.0 - center.y) - Focus.xy) * vec2(float(Extent.x) / float(Extent.y), 1)) < Focus.z)
    {
        return 1.0;
    }
    float firstDepth = texelFetch(Depth, ivec2(anchor), 0).r, distance = EyeDepth(anchor, firstDepth);
    vec4 base = texelFetch(Diffuse, ivec2(anchor), 0), normal = texelFetch(Normal, ivec2(anchor), 0);
    vec4 specular = texelFetch(Specular, ivec2(anchor), 0), ambient = texelFetch(Ambient, ivec2(anchor), 0);
    vec4 emission = texelFetch(Emission, ivec2(anchor), 0), coat = texelFetch(Coat, ivec2(anchor), 0),
         shape = texelFetch(Anisotropy, ivec2(anchor), 0);
    float change = 0.0;
    for (uint y = 0u; y < 4u; ++y)
    {
        for (uint x = 0u; x < 4u; ++x)
        {
            uvec2 p = anchor + uvec2(x, y);
            if (any(greaterThanEqual(p, Extent.xy)))
            {
                continue;
            }
            float depth = texelFetch(Depth, ivec2(p), 0).r;
            if ((depth >= 1.0) != (firstDepth >= 1.0))
            {
                return 1.0;
            }
            if (depth >= 1.0)
            {
                continue;
            }
            vec4 n = texelFetch(Normal, ivec2(p), 0), c = texelFetch(Coat, ivec2(p), 0),
                 a = texelFetch(Anisotropy, ivec2(p), 0);
            if (n.w < Thresholds.w || (c.x > 0.01 && c.y < Thresholds.w) || abs(a.x) > 0.8)
            {
                return 1.0;
            }
            float normalChange = (1.0 - clamp(dot(n.xyz, normal.xyz), -1.0, 1.0)) / max(1.0 - Thresholds.y, 1.0e-6);
            float depthChange = abs(EyeDepth(p, depth) - distance) / max(distance * Thresholds.x, 0.0001);
            float material = max(Difference(texelFetch(Diffuse, ivec2(p), 0), base),
                                 max(Difference(texelFetch(Specular, ivec2(p), 0), specular),
                                     max(Difference(texelFetch(Ambient, ivec2(p), 0), ambient),
                                         Difference(texelFetch(Emission, ivec2(p), 0), emission))));
            material =
                max(material, max(max(Difference(c, coat), Difference(a, shape)), abs(n.w - normal.w))) / Thresholds.z;
            change = max(change, max(normalChange, max(depthChange, material)));
            if (change > 1.0)
            {
                return 1.0;
            }
        }
    }
    return change > 0.5 ? 2.0 : float(Extent.z);
}
layout(location = 0) out vec4 Result;
void main()
{
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    if (Extent.w == 0u)
    {
        Result = vec4(Classify(pixel), 0.0, 0.0, 1.0);
        return;
    }
    uint rate = uint(clamp(round(texelFetch(Rates, ivec2(pixel / 4u), 0).x), 1.0, 4.0));
    Result = texelFetch(Scene, ivec2((pixel / rate) * rate), 0);
}
#endif
