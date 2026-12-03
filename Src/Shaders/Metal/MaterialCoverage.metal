#ifndef EVANS_METAL_MATERIAL_COVERAGE
#define EVANS_METAL_MATERIAL_COVERAGE

float4 SampleDiffuse(VertexOutput input, constant DrawConstants& constants, texture2d<float> diffuseMap,
                     sampler surfaceSampler)
{
    return constants.TextureFlags.x != 0
               ? EVSample(diffuseMap, surfaceSampler, input.TexCoord, constants.TextureFlags.x)
               : float4(1.0);
}

float SampleOpacity(VertexOutput input, constant DrawConstants& constants, texture2d<float> opacityMap,
                    sampler surfaceSampler)
{
    return constants.TextureFlags.z != 0
               ? EVSample(opacityMap, surfaceSampler, input.TexCoord, constants.TextureFlags.z).r
               : 1.0;
}

float SurfaceAlpha(VertexOutput input, constant DrawConstants& constants, float4 diffuseSample,
                   texture2d<float> opacityMap, sampler surfaceSampler)
{
    return saturate(input.Color.a * constants.MaterialParameters.y * diffuseSample.a *
                    SampleOpacity(input, constants, opacityMap, surfaceSampler));
}

void ApplyAlphaClip(float alpha, constant DrawConstants& constants)
{
    if (constants.MaterialParameters.z > 0.0 && alpha < constants.MaterialParameters.z)
    {
        discard_fragment();
    }
}

struct EVMaterialCoverage
{
    float4 Diffuse;
    float Alpha;
};
EVMaterialCoverage ReadMaterialCoverage(VertexOutput input, constant DrawConstants& constants,
                                        texture2d<float> diffuseMap, texture2d<float> opacityMap,
                                        sampler surfaceSampler)
{
    EVMaterialCoverage result;
    result.Diffuse = SampleDiffuse(input, constants, diffuseMap, surfaceSampler);
    result.Alpha = SurfaceAlpha(input, constants, result.Diffuse, opacityMap, surfaceSampler);
    return result;
}

#endif // EVANS_METAL_MATERIAL_COVERAGE
