#ifndef EVANS_METAL_MATERIAL_PARAMETERS
#define EVANS_METAL_MATERIAL_PARAMETERS

float2 ReadMaterialParameters(VertexOutput input, constant DrawConstants& constants, texture2d<float> opacityMap,
                              texture2d<float> normalMap, sampler surfaceSampler)
{
    float2 roughnessMetallic = constants.ShadingParameters.xy;
    if ((uint(constants.TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= EVSample(opacityMap, surfaceSampler, input.TexCoord, constants.TextureFlags.z).gb;
    }
    if (float(constants.TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x,
            EVSample(normalMap, surfaceSampler, input.TexCoord, constants.TextureFlags.y).xyz * 2.0 - 1.0);
    }
    return roughnessMetallic;
}

#endif // EVANS_METAL_MATERIAL_PARAMETERS
