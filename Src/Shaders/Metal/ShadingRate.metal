#include <metal_stdlib>
using namespace metal;
struct RateFrame
{
    float4 InverseRows[4];
    float4 Camera;
    uint4 Extent;
    float4 Thresholds, Focus;
};
struct ScreenVertex
{
    float4 Position [[position]];
};
vertex ScreenVertex VSMain(uint index [[vertex_id]])
{
    ScreenVertex output;
    output.Position = float4(float2((index << 1) & 2, index & 2) * 2 - 1, 0, 1);
    return output;
}
float EyeDepth(uint2 pixel, float depth, constant RateFrame& frame)
{
    float2 uv = (float2(pixel) + 0.5) / float2(frame.Extent.xy);
    float4 clip = float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1);
    float4 world = float4(dot(frame.InverseRows[0], clip), dot(frame.InverseRows[1], clip),
                          dot(frame.InverseRows[2], clip), dot(frame.InverseRows[3], clip));
    return length(world.xyz / max(abs(world.w), 1.0e-12) - frame.Camera.xyz);
}
float Difference(float4 a, float4 b)
{
    float4 value = abs(a - b);
    return max(max(value.x, value.y), max(value.z, value.w));
}
float Classify(uint2 cell, constant RateFrame& frame, texture2d<float> Diffuse, texture2d<float> Normal,
               texture2d<float> Specular, texture2d<float> Ambient, texture2d<float> Emission, texture2d<float> Coat,
               texture2d<float> Anisotropy, texture2d<float> Depth)
{
    uint2 anchor = cell * 4u;
    float2 center = (float2(anchor) + 2.0) / float2(frame.Extent.xy);
    if (frame.Focus.w > 0.5 &&
        length((center - frame.Focus.xy) * float2(float(frame.Extent.x) / float(frame.Extent.y), 1)) < frame.Focus.z)
    {
        return 1;
    }
    float firstDepth = Depth.read(anchor).r, distance = EyeDepth(anchor, firstDepth, frame);
    float4 base = Diffuse.read(anchor), normal = Normal.read(anchor);
    float4 specular = Specular.read(anchor), ambient = Ambient.read(anchor);
    float4 emission = Emission.read(anchor), coat = Coat.read(anchor), shape = Anisotropy.read(anchor);
    float change = 0;
    for (uint y = 0; y < 4u; ++y)
    {
        for (uint x = 0; x < 4u; ++x)
        {
            uint2 p = anchor + uint2(x, y);
            if (any(p >= frame.Extent.xy))
            {
                continue;
            }
            float depth = Depth.read(p).r;
            if ((depth >= 1) != (firstDepth >= 1))
            {
                return 1;
            }
            if (depth >= 1)
            {
                continue;
            }
            float4 n = Normal.read(p), c = Coat.read(p), a = Anisotropy.read(p);
            if (n.w < frame.Thresholds.w || (c.x > 0.01 && c.y < frame.Thresholds.w) || abs(a.x) > 0.8)
            {
                return 1;
            }
            float normalChange = (1 - clamp(dot(n.xyz, normal.xyz), -1.0, 1.0)) / max(1 - frame.Thresholds.y, 1.0e-6);
            float depthChange = abs(EyeDepth(p, depth, frame) - distance) / max(distance * frame.Thresholds.x, 0.0001);
            float material =
                max(Difference(Diffuse.read(p), base),
                    max(Difference(Specular.read(p), specular),
                        max(Difference(Ambient.read(p), ambient), Difference(Emission.read(p), emission))));
            material = max(material, max(max(Difference(c, coat), Difference(a, shape)), abs(n.w - normal.w))) /
                       frame.Thresholds.z;
            change = max(change, max(normalChange, max(depthChange, material)));
            if (change > 1)
            {
                return 1;
            }
        }
    }
    return change > 0.5 ? 2.0 : float(frame.Extent.z);
}
fragment float4 PSMain(ScreenVertex input [[stage_in]], constant RateFrame& frame [[buffer(0)]],
                       texture2d<float> Diffuse [[texture(0)]], texture2d<float> Normal [[texture(1)]],
                       texture2d<float> Specular [[texture(2)]], texture2d<float> Ambient [[texture(3)]],
                       texture2d<float> Emission [[texture(4)]], texture2d<float> Coat [[texture(5)]],
                       texture2d<float> Anisotropy [[texture(6)]], texture2d<float> Depth [[texture(7)]],
                       texture2d<float> Scene [[texture(8)]], texture2d<float> Rates [[texture(9)]])
{
    uint2 pixel = uint2(input.Position.xy);
    if (frame.Extent.w == 0u)
    {
        return float4(Classify(pixel, frame, Diffuse, Normal, Specular, Ambient, Emission, Coat, Anisotropy, Depth), 0,
                      0, 1);
    }
    uint rate = uint(clamp(round(Rates.read(pixel / 4u).x), 1.0, 4.0));
    return Scene.read((pixel / rate) * rate);
}
