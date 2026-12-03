#ifndef EVANS_OPENGLES_MATERIAL_NORMAL
#define EVANS_OPENGLES_MATERIAL_NORMAL

vec3 ResolveSurfaceNormal()
{
    vec3 normal = NormalizeSafe(WorldNormal, vec3(0.0, 1.0, 0.0));
    if (!gl_FrontFacing)
    {
        normal = -normal;
    }
    if (TextureFlags.y < 0.5)
    {
        return normal;
    }
    vec3 positionDx = dFdx(WorldPosition);
    vec3 positionDy = dFdy(WorldPosition);
    vec2 texCoordDx = dFdx(TexCoord);
    vec2 texCoordDy = dFdy(TexCoord);
    float determinant = texCoordDx.x * texCoordDy.y - texCoordDx.y * texCoordDy.x;
    if (abs(determinant) < UvDeterminantEpsilon)
    {
        return normal;
    }
    float inverseDeterminant = 1.0 / determinant;
    vec3 tangent = (positionDx * texCoordDy.y - positionDy * texCoordDx.y) * inverseDeterminant;
    vec3 sourceBitangent = (-positionDx * texCoordDy.x + positionDy * texCoordDx.x) * inverseDeterminant;
    tangent -= normal * dot(normal, tangent);
    vec3 helper = abs(normal.y) < ParallelAxisThreshold ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    tangent = NormalizeSafe(tangent, NormalizeSafe(cross(helper, normal), vec3(1.0, 0.0, 0.0)));
    float handedness = dot(cross(normal, tangent), sourceBitangent) < 0.0 ? -1.0 : 1.0;
    vec3 bitangent = NormalizeSafe(cross(normal, tangent) * handedness, vec3(0.0, 0.0, 1.0));
    vec3 tangentNormal = EVSample(NormalMap, TexCoord, float(TextureFlags.y)).xyz * 2.0 - 1.0;
    return NormalizeSafe(tangent * tangentNormal.x + bitangent * tangentNormal.y + normal * tangentNormal.z, normal);
}

#endif // EVANS_OPENGLES_MATERIAL_NORMAL
