#ifndef EVANS_OPENGLES_MATERIAL_COVERAGE
#define EVANS_OPENGLES_MATERIAL_COVERAGE

vec4 SampleDiffuse()
{
    return TextureFlags.x > 0.5 ? EVSample(DiffuseMap, TexCoord, float(TextureFlags.x)) : vec4(1.0);
}
float SampleOpacity()
{
    return TextureFlags.z > 0.5 ? EVSample(OpacityMap, TexCoord, float(TextureFlags.z)).r : 1.0;
}
float SurfaceAlpha(vec4 diffuseSample)
{
    return clamp(VertexColor.a * MaterialParameters.y * diffuseSample.a * SampleOpacity(), 0.0, 1.0);
}
void ApplyAlphaClip(float alpha)
{
    if (MaterialParameters.z > 0.0 && alpha < MaterialParameters.z)
    {
        discard;
    }
}

struct EVMaterialCoverage
{
    vec4 Diffuse;
    float Alpha;
};
EVMaterialCoverage ReadMaterialCoverage()
{
    EVMaterialCoverage result;
    result.Diffuse = SampleDiffuse();
    result.Alpha = SurfaceAlpha(result.Diffuse);
    return result;
}

#endif // EVANS_OPENGLES_MATERIAL_COVERAGE
