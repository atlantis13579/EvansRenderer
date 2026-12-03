#ifndef EVANS_DX12_MATERIAL_PARAMETERS
#define EVANS_DX12_MATERIAL_PARAMETERS

float2 ReadMaterialParameters(VSOutput input)
{
    float2 roughnessMetallic = ShadingParameters.xy;
    if ((uint(TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= EVSample(OpacityMap, SurfaceSampler, input.TexCoord, TextureFlags.z).gb;
    }
    if (float(TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x, EVSample(NormalMap, SurfaceSampler, input.TexCoord, TextureFlags.y).xyz * 2.0 - 1.0);
    }
    return roughnessMetallic;
}

#endif // EVANS_DX12_MATERIAL_PARAMETERS
