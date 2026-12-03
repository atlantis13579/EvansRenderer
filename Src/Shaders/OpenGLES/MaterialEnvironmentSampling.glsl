#ifndef EVANS_OPENGLES_MATERIAL_ENVIRONMENT_SAMPLING
#define EVANS_OPENGLES_MATERIAL_ENVIRONMENT_SAMPLING

vec2 LobeEnvironmentAxes(float roughness, float anisotropy)
{
    float alpha = max(roughness * roughness, 0.0009), aspect = sqrt(1.0 - 0.9 * clamp(abs(anisotropy), 0.0, 0.95));
    vec2 axes = vec2(alpha / aspect, alpha * aspect);
    return anisotropy < 0.0 ? axes.yx : axes;
}
vec3 LobeEnvironmentTangent(vec3 normal, vec4 anisotropy)
{
    vec3 tangent = LobeOctDecode(anisotropy.yz), axis = abs(normal.y) < 0.999 ? vec3(0, 1, 0) : vec3(1, 0, 0);
    return LobeUnit(tangent - normal * dot(tangent, normal), LobeUnit(cross(axis, normal), vec3(1, 0, 0)));
}
float LobeEnvironmentDensity(vec3 h, vec3 n, vec3 t, vec3 b, vec2 alpha)
{
    float x = dot(h, t) / alpha.x, y = dot(h, b) / alpha.y, z = max(dot(h, n), 0.0), q = x * x + y * y + z * z;
    return z / max(3.141592653589793 * alpha.x * alpha.y * q * q, 1.0e-12);
}
float LobeEnvironmentPdf(vec3 normal, vec3 view, vec3 light, float roughness, vec4 coatSheen, vec4 anisotropy)
{
    vec3 tangent = LobeEnvironmentTangent(normal, anisotropy), bitangent = cross(normal, tangent),
         h = LobeUnit(view + light, normal);
    float jacobian = 4.0 * max(dot(view, h), 1.0e-7);
    float base = LobeEnvironmentDensity(h, normal, tangent, bitangent,
                                        LobeEnvironmentAxes(max(roughness, 0.045), anisotropy.x)) /
                 jacobian;
    float coat =
        LobeEnvironmentDensity(h, normal, tangent, bitangent, LobeEnvironmentAxes(max(coatSheen.y, 0.03), 0.0)) /
        jacobian;
    return (max(dot(normal, light), 0.0) * 0.318309886183791 + base + coat) / 3.0;
}
vec3 LobeEnvironmentDirection(int index, bool diffuseOnly, vec3 normal, vec3 view, float roughness, vec4 coatSheen,
                              vec4 anisotropy)
{
    int proposal = diffuseOnly ? 0 : index / 16;
    float u = (float(index % 16) + 0.5) / 16.0, phi = 6.283185307179586 * fract(float(index) * 0.618033988749895);
    vec3 tangent = LobeEnvironmentTangent(normal, anisotropy), bitangent = cross(normal, tangent);
    if (proposal == 0)
    {
        return tangent * (sqrt(u) * cos(phi)) + bitangent * (sqrt(u) * sin(phi)) + normal * sqrt(1.0 - u);
    }
    vec2 alpha = LobeEnvironmentAxes(proposal == 1 ? max(roughness, 0.045) : max(coatSheen.y, 0.03),
                                     proposal == 1 ? anisotropy.x : 0.0);
    float radius = sqrt(u / (1.0 - u));
    vec3 h =
        LobeUnit(tangent * (alpha.x * radius * cos(phi)) + bitangent * (alpha.y * radius * sin(phi)) + normal, normal);
    return dot(view, h) > 0.0 ? reflect(-view, h) : -normal;
}

#endif // EVANS_OPENGLES_MATERIAL_ENVIRONMENT_SAMPLING
