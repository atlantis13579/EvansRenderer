#ifndef EVANS_DX11_MATERIAL_COVERAGE
#define EVANS_DX11_MATERIAL_COVERAGE

float4 SampleDiffuse(float2 texCoord)
{
    return TextureFlags.x != 0 ? EVSample(DiffuseMap, SurfaceSampler, texCoord, TextureFlags.x)
                               : float4(1.0f, 1.0f, 1.0f, 1.0f);
}

float SampleOpacity(float2 texCoord)
{
    return TextureFlags.z != 0 ? EVSample(OpacityMap, SurfaceSampler, texCoord, TextureFlags.z).r : 1.0f;
}

float SurfaceAlpha(VSOutput input, float4 diffuseSample)
{
    return saturate(input.Color.a * MaterialParameters.y * diffuseSample.a * SampleOpacity(input.TexCoord));
}

void ApplyAlphaClip(float alpha)
{
    if (MaterialParameters.z > 0.0f)
    {
        clip(alpha - MaterialParameters.z);
    }
}

struct EVMaterialCoverage
{
    float4 Diffuse;
    float Alpha;
};
EVMaterialCoverage ReadMaterialCoverage(VSOutput input)
{
    EVMaterialCoverage result;
    result.Diffuse = SampleDiffuse(input.TexCoord);
    result.Alpha = SurfaceAlpha(input, result.Diffuse);
    return result;
}

#endif // EVANS_DX11_MATERIAL_COVERAGE
