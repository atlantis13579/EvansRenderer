#ifndef EVANS_METAL_MATERIAL_NORMAL
#define EVANS_METAL_MATERIAL_NORMAL

float3 ResolveSurfaceNormal(VertexOutput input, constant DrawConstants& constants, texture2d<float> normalMap,
                            sampler surfaceSampler, bool frontFacing)
{
    float3 normal = NormalizeSafe(input.Normal, float3(0.0, 1.0, 0.0));
    if (!frontFacing)
    {
        normal = -normal;
    }
    if (constants.TextureFlags.y == 0)
    {
        return normal;
    }
    float3 positionDx = dfdx(input.WorldPosition);
    float3 positionDy = dfdy(input.WorldPosition);
    float2 texCoordDx = dfdx(input.TexCoord);
    float2 texCoordDy = dfdy(input.TexCoord);
    float determinant = texCoordDx.x * texCoordDy.y - texCoordDx.y * texCoordDy.x;
    if (abs(determinant) < UvDeterminantEpsilon)
    {
        return normal;
    }
    float inverseDeterminant = 1.0 / determinant;
    float3 tangent = (positionDx * texCoordDy.y - positionDy * texCoordDx.y) * inverseDeterminant;
    float3 sourceBitangent = (-positionDx * texCoordDy.x + positionDy * texCoordDx.x) * inverseDeterminant;
    tangent -= normal * dot(normal, tangent);
    float3 helper = abs(normal.y) < ParallelAxisThreshold ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    tangent = NormalizeSafe(tangent, NormalizeSafe(cross(helper, normal), float3(1.0, 0.0, 0.0)));
    float handedness = dot(cross(normal, tangent), sourceBitangent) < 0.0 ? -1.0 : 1.0;
    float3 bitangent = NormalizeSafe(cross(normal, tangent) * handedness, float3(0.0, 0.0, 1.0));
    float3 tangentNormal =
        EVSample(normalMap, surfaceSampler, input.TexCoord, constants.TextureFlags.y).xyz * 2.0 - 1.0;
    return NormalizeSafe(tangent * tangentNormal.x + bitangent * tangentNormal.y + normal * tangentNormal.z, normal);
}

#endif // EVANS_METAL_MATERIAL_NORMAL
