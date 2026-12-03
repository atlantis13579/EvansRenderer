#ifndef EVANS_OPENGLES_MATERIAL_PARAMETERS
#define EVANS_OPENGLES_MATERIAL_PARAMETERS

vec2 ReadMaterialParameters()
{
    vec2 roughnessMetallic = ShadingParameters.xy;
    if ((uint(TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= EVSample(OpacityMap, TexCoord, float(TextureFlags.z)).gb;
    }
    if (float(TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x =
            ToksvigRoughness(roughnessMetallic.x, EVSample(NormalMap, TexCoord, float(TextureFlags.y)).xyz * 2.0 - 1.0);
    }
    return roughnessMetallic;
}

#endif // EVANS_OPENGLES_MATERIAL_PARAMETERS
