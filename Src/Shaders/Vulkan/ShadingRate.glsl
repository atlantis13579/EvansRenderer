#version 450
#ifdef EVANS_VERTEX_STAGE
void main()
{
    vec2 corner = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
#else
layout(set = 0, binding = 0, std140, row_major) uniform RateFrame
{
    mat4 InverseViewProjection;
    vec4 Camera;
    uvec4 Extent;
    vec4 Thresholds, Focus;
};
layout(set = 0, binding = 1) uniform texture2D Diffuse;
layout(set = 0, binding = 2) uniform texture2D Normal;
layout(set = 0, binding = 3) uniform texture2D Specular;
layout(set = 0, binding = 4) uniform texture2D Ambient;
layout(set = 0, binding = 5) uniform texture2D Emission;
layout(set = 0, binding = 6) uniform texture2D Coat;
layout(set = 0, binding = 7) uniform texture2D Anisotropy;
layout(set = 0, binding = 8) uniform texture2D Depth;
layout(set = 0, binding = 9) uniform texture2D Scene;
layout(set = 0, binding = 10) uniform texture2D Rates;
layout(set = 0, binding = 11) uniform sampler RateSampler;
float EyeDepth(uvec2 pixel, float depth)
{
    vec2 uv = (vec2(pixel) + 0.5) / vec2(Extent.xy);
    vec4 world = InverseViewProjection * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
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
    if (Focus.w > 0.5 && length((center - Focus.xy) * vec2(float(Extent.x) / float(Extent.y), 1)) < Focus.z)
    {
        return 1.0;
    }
    float firstDepth = texelFetch(sampler2D(Depth, RateSampler), ivec2(anchor), 0).r,
          distance = EyeDepth(anchor, firstDepth);
    vec4 base = texelFetch(sampler2D(Diffuse, RateSampler), ivec2(anchor), 0),
         normal = texelFetch(sampler2D(Normal, RateSampler), ivec2(anchor), 0);
    vec4 specular = texelFetch(sampler2D(Specular, RateSampler), ivec2(anchor), 0),
         ambient = texelFetch(sampler2D(Ambient, RateSampler), ivec2(anchor), 0);
    vec4 emission = texelFetch(sampler2D(Emission, RateSampler), ivec2(anchor), 0),
         coat = texelFetch(sampler2D(Coat, RateSampler), ivec2(anchor), 0),
         shape = texelFetch(sampler2D(Anisotropy, RateSampler), ivec2(anchor), 0);
    float change = 0.0;
    for (uint y = 0; y < 4u; ++y)
    {
        for (uint x = 0; x < 4u; ++x)
        {
            uvec2 p = anchor + uvec2(x, y);
            if (any(greaterThanEqual(p, Extent.xy)))
            {
                continue;
            }
            float depth = texelFetch(sampler2D(Depth, RateSampler), ivec2(p), 0).r;
            if ((depth >= 1.0) != (firstDepth >= 1.0))
            {
                return 1.0;
            }
            if (depth >= 1.0)
            {
                continue;
            }
            vec4 n = texelFetch(sampler2D(Normal, RateSampler), ivec2(p), 0),
                 c = texelFetch(sampler2D(Coat, RateSampler), ivec2(p), 0),
                 a = texelFetch(sampler2D(Anisotropy, RateSampler), ivec2(p), 0);
            if (n.w < Thresholds.w || (c.x > 0.01 && c.y < Thresholds.w) || abs(a.x) > 0.8)
            {
                return 1.0;
            }
            float normalChange = (1 - clamp(dot(n.xyz, normal.xyz), -1.0, 1.0)) / max(1.0 - Thresholds.y, 1.0e-6);
            float depthChange = abs(EyeDepth(p, depth) - distance) / max(distance * Thresholds.x, 0.0001);
            float material =
                max(Difference(texelFetch(sampler2D(Diffuse, RateSampler), ivec2(p), 0), base),
                    max(Difference(texelFetch(sampler2D(Specular, RateSampler), ivec2(p), 0), specular),
                        max(Difference(texelFetch(sampler2D(Ambient, RateSampler), ivec2(p), 0), ambient),
                            Difference(texelFetch(sampler2D(Emission, RateSampler), ivec2(p), 0), emission))));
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
    uint rate = uint(clamp(round(texelFetch(sampler2D(Rates, RateSampler), ivec2(pixel / 4u), 0).x), 1.0, 4.0));
    Result = texelFetch(sampler2D(Scene, RateSampler), ivec2((pixel / rate) * rate), 0);
}
#endif
