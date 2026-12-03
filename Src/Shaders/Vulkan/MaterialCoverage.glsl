#ifndef EVANS_VULKAN_MATERIAL_COVERAGE
#define EVANS_VULKAN_MATERIAL_COVERAGE

struct EVMaterialCoverage
{
    vec4 Diffuse;
    vec3 SurfaceMap;
    float Alpha;
};
EVMaterialCoverage ReadMaterialCoverage()
{
    EVMaterialCoverage result;
    result.Diffuse = Draw.TextureFlags.x != 0
                         ? EVSampleSeparate(DiffuseImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.x))
                         : vec4(1.0);
    result.SurfaceMap = Draw.TextureFlags.z != 0
                            ? EVSampleSeparate(OpacityImage, SurfaceSampler, TexCoord, float(Draw.TextureFlags.z)).rgb
                            : vec3(1.0);
    result.Alpha = clamp(VertexColor.a * Draw.MaterialParameters.y * result.Diffuse.a * result.SurfaceMap.r, 0.0, 1.0);
    return result;
}
void ApplyAlphaClip(float alpha)
{
    if (Draw.MaterialParameters.z > 0.0 && alpha < Draw.MaterialParameters.z)
    {
        discard;
    }
}

#endif // EVANS_VULKAN_MATERIAL_COVERAGE
