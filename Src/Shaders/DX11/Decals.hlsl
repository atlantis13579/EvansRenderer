// Ordered projected decals update native material attachments before lighting.
// Decal shapes are analytic, so the pass has no imported texture dependency.
struct DecalLayer
{
    row_major float4x4 WorldToDecal;
    float4 Color, NormalRoughness, EmissionMetallic, Controls, AxisX, AxisY, AxisZ;
};
struct DecalFrame
{
    row_major float4x4 InverseViewProjection;
    float4 Viewport, Ambient;
    uint4 Control;
    DecalLayer Layers[16];
};
cbuffer DecalConstants : register(b0)
{
    DecalFrame Frame;
};
#if defined(EVANS_MULTISAMPLE)
Texture2DMS<float4> Material0 : register(t0);
Texture2DMS<float4> Material1 : register(t1);
Texture2DMS<float4> Material2 : register(t2);
Texture2DMS<float4> Material3 : register(t3);
Texture2DMS<float4> Material4 : register(t4);
Texture2DMS<float4> Material5 : register(t5);
Texture2DMS<float4> Material6 : register(t6);
Texture2DMS<float> SceneDepth : register(t7);
#else
Texture2D<float4> Material0 : register(t0);
Texture2D<float4> Material1 : register(t1);
Texture2D<float4> Material2 : register(t2);
Texture2D<float4> Material3 : register(t3);
Texture2D<float4> Material4 : register(t4);
Texture2D<float4> Material5 : register(t5);
Texture2D<float4> Material6 : register(t6);
Texture2D<float> SceneDepth : register(t7);
#endif
struct VertexOutput
{
    float4 Position : SV_POSITION;
};
VertexOutput VSMain(uint id : SV_VertexID)
{
    VertexOutput output;
    float2 uv = float2((id << 1) & 2, id & 2);
    output.Position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return output;
}
struct PixelOutput
{
    float4 Material0 : SV_Target0;
    float4 Material1 : SV_Target1;
    float4 Material2 : SV_Target2;
    float4 Material3 : SV_Target3;
    float4 Material4 : SV_Target4;
    float4 Material5 : SV_Target5;
    float4 Material6 : SV_Target6;
};
float3 DecalUnit(float3 value, float3 fallback)
{
    float square = dot(value, value);
    return square > 1.0e-12 ? value / sqrt(square) : fallback;
}
float3 DecalOctDecode(float2 value)
{
    float3 normal = float3(value, 1.0 - abs(value.x) - abs(value.y));
    float fold = max(-normal.z, 0.0);
    normal.x += normal.x >= 0.0 ? -fold : fold;
    normal.y += normal.y >= 0.0 ? -fold : fold;
    return DecalUnit(normal, float3(1, 0, 0));
}
float2 DecalOctEncode(float3 value)
{
    value /= max(abs(value.x) + abs(value.y) + abs(value.z), 1.0e-12);
    float2 signXY = float2(value.x >= 0.0 ? 1.0 : -1.0, value.y >= 0.0 ? 1.0 : -1.0);
    return value.z >= 0.0 ? value.xy : (1.0 - abs(value.yx)) * signXY;
}
void ApplyDecalLayers(float3 world, inout float4 material[7])
{
    float3 normal = DecalUnit(material[1].xyz, float3(0, 1, 0));
    float3 tangent = DecalOctDecode(material[6].yz);
    for (uint index = 0u; index < Frame.Control.x; ++index)
    {
        DecalLayer decal = Frame.Layers[index];
        float3 local = mul(decal.WorldToDecal, float4(world, 1)).xyz;
        float edge = decal.Controls.w == 1.0 ? 1.0 - length(local.xz) : 1.0 - max(abs(local.x), abs(local.z));
        // Evaluate derivatives before rejecting the box to keep quad derivatives defined.
        float feather = max(decal.Controls.x, max(fwidth(edge), 1.0e-5));
        float thickness = max(decal.Controls.x, max(fwidth(local.y), 1.0e-5));
        float phase = local.x * decal.AxisX.w * 3.141592653589793;
        float stripe = 0.5 + 0.5 * sin(phase) * max(0.0, 1.0 - fwidth(phase) * 0.318309886183791);
        float coverage = smoothstep(0.0, feather, edge) * smoothstep(0.0, thickness, 1.0 - abs(local.y));
        coverage *=
            clamp((dot(normal, decal.AxisY.xyz) - decal.Controls.z) / max(1.0 - decal.Controls.z, 0.001), 0.0, 1.0);
        if (decal.Controls.w == 2.0)
        {
            coverage *= stripe;
        }
        float alpha = clamp(coverage * decal.Color.w, 0.0, 1.0);
        if (alpha <= 0.0)
        {
            continue;
        }
        material[0].xyz = lerp(material[0].xyz, decal.Color.xyz, alpha);
        material[3].xyz = lerp(material[3].xyz, decal.Color.xyz * Frame.Ambient.xyz, alpha);
        float weight = alpha * decal.Controls.y;
        material[1].w = lerp(material[1].w, decal.NormalRoughness.w, weight);
        material[3].w = lerp(material[3].w, decal.EmissionMetallic.w, weight);
        material[4].xyz = min(material[4].xyz + decal.EmissionMetallic.xyz * alpha, float3(65000, 65000, 65000));
        if (Frame.Control.y == 3u)
        {
            material[2].xyz = lerp(float3(0.04, 0.04, 0.04), material[0].xyz, material[3].w);
        }
        material[2].w = lerp(material[2].w, clamp(2.0 / pow(decal.NormalRoughness.w, 4.0) - 2.0, 1.0, 512.0), weight);
        float3 detail = decal.AxisX.xyz * decal.NormalRoughness.x + decal.AxisZ.xyz * decal.NormalRoughness.y;
        detail -= normal * dot(normal, detail);
        float3 mapped = DecalUnit(
            normal * sqrt(max(1.0 - dot(decal.NormalRoughness.xy, decal.NormalRoughness.xy), 0.001)) + detail, normal);
        normal = DecalUnit(lerp(normal, mapped, alpha * decal.NormalRoughness.z), normal);
    }
    material[1].xyz = normal;
    float3 helper = abs(normal.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0);
    tangent = DecalUnit(tangent - normal * dot(normal, tangent), DecalUnit(cross(helper, normal), float3(1, 0, 0)));
    material[6].yz = DecalOctEncode(tangent);
}
#if defined(EVANS_MULTISAMPLE)
PixelOutput PSMain(VertexOutput input, uint sampleIndex : SV_SampleIndex)
#else
PixelOutput PSMain(VertexOutput input)
#endif
{
    int2 pixel = int2(input.Position.xy);
    float4 materials[7];
#if defined(EVANS_MULTISAMPLE)
    materials[0] = Material0.Load(pixel, sampleIndex);
    materials[1] = Material1.Load(pixel, sampleIndex);
    materials[2] = Material2.Load(pixel, sampleIndex);
    materials[3] = Material3.Load(pixel, sampleIndex);
    materials[4] = Material4.Load(pixel, sampleIndex);
    materials[5] = Material5.Load(pixel, sampleIndex);
    materials[6] = Material6.Load(pixel, sampleIndex);
    float depth = SceneDepth.Load(pixel, sampleIndex);
    float2 location = float2(pixel) + 0.5 + SceneDepth.GetSamplePosition(sampleIndex);
#else
    materials[0] = Material0.Load(int3(pixel, 0));
    materials[1] = Material1.Load(int3(pixel, 0));
    materials[2] = Material2.Load(int3(pixel, 0));
    materials[3] = Material3.Load(int3(pixel, 0));
    materials[4] = Material4.Load(int3(pixel, 0));
    materials[5] = Material5.Load(int3(pixel, 0));
    materials[6] = Material6.Load(int3(pixel, 0));
    float depth = SceneDepth.Load(int3(pixel, 0));
    float2 location = float2(pixel) + 0.5;
#endif
    float2 uv = location / Frame.Viewport.xy;
    float4 h = mul(Frame.InverseViewProjection, float4(uv * float2(2, -2) + float2(-1, 1), depth, 1));
    if (depth >= 0 && depth < 1 && materials[1].w >= 0 && abs(h.w) > 1.0e-7)
    {
        ApplyDecalLayers(h.xyz / h.w, materials);
    }
    PixelOutput output;
    output.Material0 = materials[0];
    output.Material1 = materials[1];
    output.Material2 = materials[2];
    output.Material3 = materials[3];
    output.Material4 = materials[4];
    output.Material5 = materials[5];
    output.Material6 = materials[6];
    return output;
}
