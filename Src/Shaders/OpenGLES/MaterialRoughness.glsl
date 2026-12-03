#ifndef EVANS_OPENGLES_MATERIAL_ROUGHNESS
#define EVANS_OPENGLES_MATERIAL_ROUGHNESS

// Toksvig (2005): filtered tangent normals retain their mean-vector length.
// Convert the lost length into microfacet variance before normalizing the map.
float ToksvigRoughness(float roughness, vec3 meanNormal)
{
    float lengthSquared = clamp(dot(meanNormal, meanNormal), 0.0001, 1.0);
    float meanLength = sqrt(lengthSquared);
    float variance = (1.0 - meanLength) / meanLength;
    float alpha = clamp(roughness, 0.0, 1.0);
    alpha *= alpha;
    return sqrt(sqrt(clamp(alpha * alpha + variance, 0.0, 1.0)));
}

#endif // EVANS_OPENGLES_MATERIAL_ROUGHNESS
