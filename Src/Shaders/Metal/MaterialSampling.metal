#ifndef EVANS_METAL_MATERIAL_SAMPLING
#define EVANS_METAL_MATERIAL_SAMPLING

// Three proposals share one density: diffuse/cloth, base VNDF, and coat VNDF.
float3 RayLobeProbabilities(float baseProbability, float4 coatSheen)
{
    float coat = 0.25 * coatSheen.x;
    float base = (1.0 - coat) * baseProbability * (1.0 - 0.5 * coatSheen.z);
    return float3(1.0 - base - coat, base, coat);
}
float2 RayLobeAxes(float roughness, float anisotropy)
{
    float alpha = clamp(roughness, 0.045, 1.0);
    alpha *= alpha;
    float aspect = sqrt(1.0 - 0.9 * clamp(abs(anisotropy), 0.0, 0.95));
    float2 axes = float2(alpha / aspect, alpha * aspect);
    return anisotropy < 0.0 ? axes.yx : axes;
}
float3 RayLobeTangent(float3 normal, float4 anisotropy)
{
    float3 tangent = LobeOctDecode(anisotropy.yz);
    float3 helper = abs(normal.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0);
    return LobeUnit(tangent - normal * dot(normal, tangent), LobeUnit(cross(helper, normal), float3(1, 0, 0)));
}
float RayVisibleDensity(float3 normal, float3 view, float3 halfVector, float3 tangent, float3 bitangent, float2 axes)
{
    float nv = dot(normal, view), nh = dot(normal, halfVector);
    if (nv <= 0.0 || nh <= 0.0 || dot(view, halfVector) <= 0.0)
    {
        return 0.0;
    }
    float hx = dot(halfVector, tangent) / axes.x, hy = dot(halfVector, bitangent) / axes.y;
    float q = hx * hx + hy * hy + nh * nh;
    float d = 1.0 / max(3.141592653589793 * axes.x * axes.y * q * q, 1.0e-12);
    return d * LobeSmith(view, tangent, bitangent, nv, axes) / max(4.0 * nv, 1.0e-7);
}
float RayLobePdf(float3 normal, float3 view, float3 direction, float roughness, float4 coatSheen, float4 anisotropy,
                 float3 probability)
{
    float nl = dot(normal, direction);
    if (nl <= 0.0)
    {
        return 0.0;
    }
    float3 tangent = RayLobeTangent(normal, anisotropy), bitangent = cross(normal, tangent),
           h = LobeUnit(view + direction, normal);
    float coatAlpha = max(coatSheen.y * coatSheen.y, 0.0009);
    return probability.x * nl * 0.318309886183791 +
           probability.y *
               RayVisibleDensity(normal, view, h, tangent, bitangent, RayLobeAxes(roughness, anisotropy.x)) +
           probability.z * RayVisibleDensity(normal, view, h, tangent, bitangent, float2(coatAlpha, coatAlpha));
}
float3 RayVisibleNormal(float3 view, float2 axes, float2 xi)
{
    float3 stretched = LobeUnit(float3(axes * view.xy, view.z), float3(0, 0, 1));
    float square = dot(stretched.xy, stretched.xy);
    float3 t = square > 0.0 ? float3(-stretched.y, stretched.x, 0) / sqrt(square) : float3(1, 0, 0),
           b = cross(stretched, t);
    float radius = sqrt(xi.x), angle = 6.283185307179586 * xi.y, x = radius * cos(angle), y = radius * sin(angle);
    y = mix(sqrt(max(0.0, 1.0 - x * x)), y, (1.0 + stretched.z) * 0.5);
    float3 projected = t * x + b * y + stretched * sqrt(max(0.0, 1.0 - x * x - y * y));
    return LobeUnit(float3(axes * projected.xy, max(projected.z, 0.0)), float3(0, 0, 1));
}
float3 RayLobeSample(float3 normal, float3 view, float roughness, float4 coatSheen, float4 anisotropy,
                     float3 probability, float choice, float2 xi)
{
    float3 tangent = RayLobeTangent(normal, anisotropy), bitangent = cross(normal, tangent);
    if (choice < probability.x)
    {
        float radius = sqrt(xi.x), phi = 6.283185307179586 * xi.y;
        return tangent * (radius * cos(phi)) + bitangent * (radius * sin(phi)) + normal * sqrt(1.0 - xi.x);
    }
    float coatAlpha = max(coatSheen.y * coatSheen.y, 0.0009);
    float2 axes =
        choice < probability.x + probability.y ? RayLobeAxes(roughness, anisotropy.x) : float2(coatAlpha, coatAlpha);
    float3 localView = float3(dot(view, tangent), dot(view, bitangent), dot(view, normal));
    float3 h = RayVisibleNormal(localView, axes, xi);
    return LobeUnit(reflect(-view, tangent * h.x + bitangent * h.y + normal * h.z), normal);
}

#endif // EVANS_METAL_MATERIAL_SAMPLING
