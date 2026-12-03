#ifndef EVANS_METAL_MATERIAL_ENVIRONMENT_SAMPLING
#define EVANS_METAL_MATERIAL_ENVIRONMENT_SAMPLING

float2 LobeEnvironmentAxes(float roughness, float anisotropy)
{
    float alpha = max(roughness * roughness, 0.0009), aspect = sqrt(1.0 - 0.9 * clamp(abs(anisotropy), 0.0, 0.95));
    float2 axes = float2(alpha / aspect, alpha * aspect);
    return anisotropy < 0.0 ? axes.yx : axes;
}
float3 LobeEnvironmentTangent(float3 normal, float4 anisotropy)
{
    float3 tangent = LobeOctDecode(anisotropy.yz), axis = abs(normal.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0);
    return LobeUnit(tangent - normal * dot(tangent, normal), LobeUnit(cross(axis, normal), float3(1, 0, 0)));
}
float LobeEnvironmentDensity(float3 h, float3 n, float3 t, float3 b, float2 alpha)
{
    float x = dot(h, t) / alpha.x, y = dot(h, b) / alpha.y, z = max(dot(h, n), 0.0), q = x * x + y * y + z * z;
    return z / max(3.141592653589793 * alpha.x * alpha.y * q * q, 1.0e-12);
}
float LobeEnvironmentPdf(float3 normal, float3 view, float3 light, float roughness, float4 coatSheen, float4 anisotropy)
{
    float3 tangent = LobeEnvironmentTangent(normal, anisotropy), bitangent = cross(normal, tangent),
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
float3 LobeEnvironmentDirection(int index, bool diffuseOnly, float3 normal, float3 view, float roughness,
                                float4 coatSheen, float4 anisotropy)
{
    int proposal = diffuseOnly ? 0 : index / 16;
    float u = (float(index % 16) + 0.5) / 16.0, phi = 6.283185307179586 * fract(float(index) * 0.618033988749895);
    float3 tangent = LobeEnvironmentTangent(normal, anisotropy), bitangent = cross(normal, tangent);
    if (proposal == 0)
    {
        return tangent * (sqrt(u) * cos(phi)) + bitangent * (sqrt(u) * sin(phi)) + normal * sqrt(1.0 - u);
    }
    float2 alpha = LobeEnvironmentAxes(proposal == 1 ? max(roughness, 0.045) : max(coatSheen.y, 0.03),
                                       proposal == 1 ? anisotropy.x : 0.0);
    float radius = sqrt(u / (1.0 - u));
    float3 h =
        LobeUnit(tangent * (alpha.x * radius * cos(phi)) + bitangent * (alpha.y * radius * sin(phi)) + normal, normal);
    return dot(view, h) > 0.0 ? reflect(-view, h) : -normal;
}

#endif // EVANS_METAL_MATERIAL_ENVIRONMENT_SAMPLING
