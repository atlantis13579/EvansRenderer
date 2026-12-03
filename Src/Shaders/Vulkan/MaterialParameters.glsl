#ifndef EVANS_VULKAN_MATERIAL_PARAMETERS
#define EVANS_VULKAN_MATERIAL_PARAMETERS

vec2 ReadMaterialParameters(vec3 surfaceMap)
{
    vec2 roughnessMetallic = Draw.ShadingParameters.xy;
    if ((uint(Draw.TextureFlags.z) & 2u) != 0u)
    {
        roughnessMetallic *= surfaceMap.gb;
    }
    if (float(Draw.TextureFlags.y) > 0.5)
    {
        roughnessMetallic.x = ToksvigRoughness(
            roughnessMetallic.x,
            EVSampleSeparate(NormalImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.y)).xyz * 2.0 - 1.0);
    }
    return roughnessMetallic;
}

#endif // EVANS_VULKAN_MATERIAL_PARAMETERS
