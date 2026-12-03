#version 460
// Ordered projected decals update native material attachments before lighting.
// Decal shapes are analytic, so the pass has no imported texture dependency.
struct DecalLayer
{
    mat4 WorldToDecal;
    vec4 Color, NormalRoughness, EmissionMetallic, Controls, AxisX, AxisY, AxisZ;
};
struct DecalFrame
{
    mat4 InverseViewProjection;
    vec4 Viewport, Ambient;
    uvec4 Control;
    DecalLayer Layers[16];
};
layout(std140, row_major, set = 0, binding = 0) uniform DecalConstants
{
    DecalFrame Frame;
};
#ifdef EVANS_VERTEX_STAGE
void main()
{
    int id = gl_VertexIndex;
    vec2 uv = vec2((id << 1) & 2, id & 2);
    gl_Position = vec4(uv * 2.0 - 1.0, 0, 1);
}
#else
#ifdef EVANS_MULTISAMPLE
#define DECAL_SAMPLER sampler2DMS
#else
#define DECAL_SAMPLER sampler2D
#endif
layout(set = 0, binding = 1) uniform highp DECAL_SAMPLER Material0;
layout(set = 0, binding = 2) uniform highp DECAL_SAMPLER Material1;
layout(set = 0, binding = 3) uniform highp DECAL_SAMPLER Material2;
layout(set = 0, binding = 4) uniform highp DECAL_SAMPLER Material3;
layout(set = 0, binding = 5) uniform highp DECAL_SAMPLER Material4;
layout(set = 0, binding = 6) uniform highp DECAL_SAMPLER Material5;
layout(set = 0, binding = 7) uniform highp DECAL_SAMPLER Material6;
layout(set = 0, binding = 8) uniform highp DECAL_SAMPLER SceneDepth;
layout(location = 0) out vec4 Output0;
layout(location = 1) out vec4 Output1;
layout(location = 2) out vec4 Output2;
layout(location = 3) out vec4 Output3;
layout(location = 4) out vec4 Output4;
layout(location = 5) out vec4 Output5;
layout(location = 6) out vec4 Output6;
vec3 DecalUnit(vec3 value, vec3 fallback)
{
    float square = dot(value, value);
    return square > 1.0e-12 ? value / sqrt(square) : fallback;
}
vec3 DecalOctDecode(vec2 value)
{
    vec3 normal = vec3(value, 1.0 - abs(value.x) - abs(value.y));
    float fold = max(-normal.z, 0.0);
    normal.x += normal.x >= 0.0 ? -fold : fold;
    normal.y += normal.y >= 0.0 ? -fold : fold;
    return DecalUnit(normal, vec3(1, 0, 0));
}
vec2 DecalOctEncode(vec3 value)
{
    value /= max(abs(value.x) + abs(value.y) + abs(value.z), 1.0e-12);
    vec2 signXY = vec2(value.x >= 0.0 ? 1.0 : -1.0, value.y >= 0.0 ? 1.0 : -1.0);
    return value.z >= 0.0 ? value.xy : (1.0 - abs(value.yx)) * signXY;
}
void ApplyDecalLayers(vec3 world, inout vec4 material[7])
{
    vec3 normal = DecalUnit(material[1].xyz, vec3(0, 1, 0));
    vec3 tangent = DecalOctDecode(material[6].yz);
    for (uint index = 0u; index < Frame.Control.x; ++index)
    {
        DecalLayer decal = Frame.Layers[index];
        vec3 local = (decal.WorldToDecal * vec4(world, 1)).xyz;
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
        material[0].xyz = mix(material[0].xyz, decal.Color.xyz, alpha);
        material[3].xyz = mix(material[3].xyz, decal.Color.xyz * Frame.Ambient.xyz, alpha);
        float weight = alpha * decal.Controls.y;
        material[1].w = mix(material[1].w, decal.NormalRoughness.w, weight);
        material[3].w = mix(material[3].w, decal.EmissionMetallic.w, weight);
        material[4].xyz = min(material[4].xyz + decal.EmissionMetallic.xyz * alpha, vec3(65000, 65000, 65000));
        if (Frame.Control.y == 3u)
        {
            material[2].xyz = mix(vec3(0.04, 0.04, 0.04), material[0].xyz, material[3].w);
        }
        material[2].w = mix(material[2].w, clamp(2.0 / pow(decal.NormalRoughness.w, 4.0) - 2.0, 1.0, 512.0), weight);
        vec3 detail = decal.AxisX.xyz * decal.NormalRoughness.x + decal.AxisZ.xyz * decal.NormalRoughness.y;
        detail -= normal * dot(normal, detail);
        vec3 mapped = DecalUnit(
            normal * sqrt(max(1.0 - dot(decal.NormalRoughness.xy, decal.NormalRoughness.xy), 0.001)) + detail, normal);
        normal = DecalUnit(mix(normal, mapped, alpha * decal.NormalRoughness.z), normal);
    }
    material[1].xyz = normal;
    vec3 helper = abs(normal.y) < 0.999 ? vec3(0, 1, 0) : vec3(1, 0, 0);
    tangent = DecalUnit(tangent - normal * dot(normal, tangent), DecalUnit(cross(helper, normal), vec3(1, 0, 0)));
    material[6].yz = DecalOctEncode(tangent);
}
void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 materials[7];
#ifdef EVANS_MULTISAMPLE
    int sampleIndex = gl_SampleID;
    vec2 location = vec2(pixel) + gl_SamplePosition;
#else
    int sampleIndex = 0;
    vec2 location = vec2(pixel) + 0.5;
#endif
    materials[0] = texelFetch(Material0, pixel, sampleIndex);
    materials[1] = texelFetch(Material1, pixel, sampleIndex);
    materials[2] = texelFetch(Material2, pixel, sampleIndex);
    materials[3] = texelFetch(Material3, pixel, sampleIndex);
    materials[4] = texelFetch(Material4, pixel, sampleIndex);
    materials[5] = texelFetch(Material5, pixel, sampleIndex);
    materials[6] = texelFetch(Material6, pixel, sampleIndex);
    float depth = texelFetch(SceneDepth, pixel, sampleIndex).x;
    vec2 uv = location / Frame.Viewport.xy;
    vec4 h = Frame.InverseViewProjection * vec4(uv * vec2(2, -2) + vec2(-1, 1), depth, 1);
    if (depth >= 0.0 && depth < 1.0 && materials[1].w >= 0.0 && abs(h.w) > 1.0e-7)
    {
        ApplyDecalLayers(h.xyz / h.w, materials);
    }
    Output0 = materials[0];
    Output1 = materials[1];
    Output2 = materials[2];
    Output3 = materials[3];
    Output4 = materials[4];
    Output5 = materials[5];
    Output6 = materials[6];
}
#endif
