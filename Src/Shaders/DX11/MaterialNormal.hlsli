#ifndef EVANS_DX11_MATERIAL_NORMAL
#define EVANS_DX11_MATERIAL_NORMAL

float3 ResolveSurfaceNormal(VSOutput input, bool isFrontFace)
{
    float3 normal = NormalizeSafe(input.Normal, float3(0.0f, 1.0f, 0.0f));
    if (!isFrontFace)
    {
        normal = -normal;
    }
    if (TextureFlags.y == 0)
    {
        return normal;
    }

    float3 positionDx = ddx(input.WorldPosition);
    float3 positionDy = ddy(input.WorldPosition);
    float2 texCoordDx = ddx(input.TexCoord);
    float2 texCoordDy = ddy(input.TexCoord);
    float determinant = texCoordDx.x * texCoordDy.y - texCoordDx.y * texCoordDy.x;
    if (abs(determinant) < TangentDeterminantEpsilon)
    {
        return normal;
    }

    float inverseDeterminant = rcp(determinant);
    float3 tangent = (positionDx * texCoordDy.y - positionDy * texCoordDx.y) * inverseDeterminant;
    float3 sourceBitangent = (-positionDx * texCoordDy.x + positionDy * texCoordDx.x) * inverseDeterminant;
    tangent = tangent - normal * dot(normal, tangent);
    float3 tangentHelper = abs(normal.y) < ParallelAxisLimit ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 tangentFallback = NormalizeSafe(cross(tangentHelper, normal), float3(1.0f, 0.0f, 0.0f));
    tangent = NormalizeSafe(tangent, tangentFallback);
    float handedness = dot(cross(normal, tangent), sourceBitangent) < 0.0f ? -1.0f : 1.0f;
    float3 bitangent = NormalizeSafe(cross(normal, tangent) * handedness, float3(0.0f, 0.0f, 1.0f));
    float3 tangentNormal = EVSample(NormalMap, SurfaceSampler, input.TexCoord, TextureFlags.y).xyz * 2.0f - 1.0f;
    return NormalizeSafe(tangent * tangentNormal.x + bitangent * tangentNormal.y + normal * tangentNormal.z, normal);
}

#endif // EVANS_DX11_MATERIAL_NORMAL
