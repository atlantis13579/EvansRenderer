// Material-aware coarse lighting. Classification is one fragment per 4x4
// group; edge, glossy, high-contrast and central-focus groups retain full rate.
cbuffer RateFrame : register(b0)
{
    row_major float4x4 InverseViewProjection;
    float4 Camera;
    uint4 Extent;
    float4 Thresholds, Focus;
};
Texture2D<float4> Diffuse : register(t0), Normal : register(t1), Specular : register(t2), Ambient : register(t3);
Texture2D<float4> Emission : register(t4), Coat : register(t5), Anisotropy : register(t6);
Texture2D<float> Depth : register(t7);
Texture2D<float4> Scene : register(t8), Rates : register(t9);
struct ScreenVertex
{
    float4 Position : SV_POSITION;
};
ScreenVertex VSMain(uint index : SV_VertexID)
{
    ScreenVertex output;
    output.Position = float4(float2((index << 1) & 2, index & 2) * 2 - 1, 0, 1);
    return output;
}
float EyeDepth(uint2 pixel, float depth)
{
    float2 uv = (float2(pixel) + 0.5) / float2(Extent.xy);
    float4 world = mul(InverseViewProjection, float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1));
    return length(world.xyz / max(abs(world.w), 1.0e-12) - Camera.xyz);
}
float Difference(float4 a, float4 b)
{
    float4 value = abs(a - b);
    return max(max(value.x, value.y), max(value.z, value.w));
}
float Classify(uint2 cell)
{
    uint2 anchor = cell * 4u;
    float2 center = (float2(anchor) + 2.0) / float2(Extent.xy);
    if (Focus.w > 0.5 && length((center - Focus.xy) * float2(float(Extent.x) / float(Extent.y), 1)) < Focus.z)
    {
        return 1;
    }
    float firstDepth = Depth.Load(int3(anchor, 0)), distance = EyeDepth(anchor, firstDepth);
    float4 base = Diffuse.Load(int3(anchor, 0)), normal = Normal.Load(int3(anchor, 0));
    float4 specular = Specular.Load(int3(anchor, 0)), ambient = Ambient.Load(int3(anchor, 0));
    float4 emission = Emission.Load(int3(anchor, 0)), coat = Coat.Load(int3(anchor, 0)),
           shape = Anisotropy.Load(int3(anchor, 0));
    float change = 0;
    [unroll] for (uint y = 0; y < 4u; ++y)[unroll] for (uint x = 0; x < 4u; ++x)
    {
        uint2 p = anchor + uint2(x, y);
        if (any(p >= Extent.xy))
        {
            continue;
        }
        float depth = Depth.Load(int3(p, 0));
        if ((depth >= 1) != (firstDepth >= 1))
        {
            return 1;
        }
        if (depth >= 1)
        {
            continue;
        }
        float4 n = Normal.Load(int3(p, 0)), c = Coat.Load(int3(p, 0)), a = Anisotropy.Load(int3(p, 0));
        if (n.w < Thresholds.w || (c.x > 0.01 && c.y < Thresholds.w) || abs(a.x) > 0.8)
        {
            return 1;
        }
        float normalChange = (1 - clamp(dot(n.xyz, normal.xyz), -1, 1)) / max(1 - Thresholds.y, 1.0e-6);
        float depthChange = abs(EyeDepth(p, depth) - distance) / max(distance * Thresholds.x, 0.0001);
        float material = max(
            Difference(Diffuse.Load(int3(p, 0)), base),
            max(Difference(Specular.Load(int3(p, 0)), specular),
                max(Difference(Ambient.Load(int3(p, 0)), ambient), Difference(Emission.Load(int3(p, 0)), emission))));
        material =
            max(material, max(max(Difference(c, coat), Difference(a, shape)), abs(n.w - normal.w))) / Thresholds.z;
        change = max(change, max(normalChange, max(depthChange, material)));
        if (change > 1)
        {
            return 1;
        }
    }
    return change > 0.5 ? 2.0 : float(Extent.z);
}
float4 PSMain(ScreenVertex input) : SV_TARGET
{
    uint2 pixel = uint2(input.Position.xy);
    if (Extent.w == 0u)
    {
        return float4(Classify(pixel), 0, 0, 1);
    }
    uint rate = uint(clamp(round(Rates.Load(int3(pixel / 4u, 0)).x), 1, 4));
    uint2 source = (pixel / rate) * rate;
    return Scene.Load(int3(source, 0));
}
