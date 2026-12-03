#ifndef EVANS_METAL_LAYERED_MATERIAL
#define EVANS_METAL_LAYERED_MATERIAL

// Multiple microfacet bounces restore energy lost by single-scattering GGX.
// Kulla and Conty (2017); the Karis split-sum fit estimates directional albedo.
float3 MicrofacetEnergyCompensation(float3 f0, float viewCosine, float roughness)
{
    float4 fit = clamp(roughness, 0.0, 1.0) * float4(-1.0, -0.0275, -0.572, 0.022) + float4(1.0, 0.0425, 1.04, -0.04);
    float grazing = min(fit.x * fit.x, exp2(-9.28 * clamp(viewCosine, 0.0, 1.0))) * fit.x + fit.y;
    float2 integral = float2(-1.04, 1.04) * grazing + fit.zw;
    float directionalAlbedo = clamp(integral.x + integral.y, 0.05, 1.0);
    return float3(1.0, 1.0, 1.0) + clamp(f0, 0.0, 1.0) * (1.0 / directionalAlbedo - 1.0);
}

#ifdef EVANS_RAY_MATERIAL_LOBES
#define EVANS_LOBE_LOOKUP_PARAMETER thread const RayContext& lookup
#else
struct LTCTable
{
    float4 Entries[864];
};
struct LobeMaterial
{
    float4 CoatSheen, Anisotropy;
};
bool UsesSurfaceLobes(LobeMaterial lobes)
{
    return lobes.CoatSheen.x > 0.0 || lobes.CoatSheen.z > 0.0 || abs(lobes.Anisotropy.x) > 0.0001;
}
#define EVANS_LOBE_LOOKUP_PARAMETER constant LTCTable& lookup
#endif

// Layered GGX, Charlie cloth and dielectric clearcoat. Burley (2012),
// Estevez/Kulla (2017), and the Khronos material extension equations.
struct LobeResponse
{
    float3 Diffuse;
    float3 Specular;
};
float SheenCurve(float x, float alpha)
{
    float blend = (1.0 - alpha) * (1.0 - alpha);
    float a = mix(21.5473, 25.3245, blend), b = mix(3.82987, 3.32435, blend);
    float c = mix(0.19823, 0.16801, blend), d = mix(-1.9776, -1.27393, blend), e = mix(-4.32054, -4.85967, blend);
    return a / (1.0 + b * pow(max(x, 0.0), c)) + d * x + e;
}
float SheenMasking(float cosine, float alpha)
{
    float curve =
        cosine < 0.5 ? SheenCurve(cosine, alpha) : 2.0 * SheenCurve(0.5, alpha) - SheenCurve(1.0 - cosine, alpha);
    return exp(curve);
}
float SheenCell(EVANS_LOBE_LOOKUP_PARAMETER, int x, int y)
{
    int cell = y * 16 + x;
#ifdef EVANS_RAY_MATERIAL_LOBES
    return lookup.ColorTexels[cell / 4][cell % 4];
#else
    return lookup.Entries[800 + cell / 4][cell % 4];
#endif
}
float SheenDirectionalAlbedo(EVANS_LOBE_LOOKUP_PARAMETER, float cosine, float roughness)
{
    float2 uv = float2(clamp((roughness - 0.07) / 0.93, 0.0, 1.0), clamp((cosine - 0.01) / 0.99, 0.0, 1.0)) * 15.0;
    int2 lo = int2(floor(uv)), hi = min(lo + int2(1, 1), int2(15, 15));
    float2 w = uv - float2(lo);
    return mix(mix(SheenCell(lookup, lo.x, lo.y), SheenCell(lookup, hi.x, lo.y), w.x),
               mix(SheenCell(lookup, lo.x, hi.y), SheenCell(lookup, hi.x, hi.y), w.x), w.y);
}
float LobeSmith(float3 vector, float3 tangent, float3 bitangent, float cosine, float2 alpha)
{
    float x = alpha.x * dot(vector, tangent), y = alpha.y * dot(vector, bitangent);
    return 2.0 * cosine / max(cosine + sqrt(x * x + y * y + cosine * cosine), 1.0e-7);
}
LobeResponse EvaluateSurfaceLobes(EVANS_LOBE_LOOKUP_PARAMETER, float3 normal, float3 view, float3 light, float3 albedo,
                                  float3 f0, float roughness, float metallic, float4 coatSheen, float4 anisotropy)
{
    LobeResponse result;
    result.Diffuse = float3(0, 0, 0);
    result.Specular = float3(0, 0, 0);
    float nv = clamp(dot(normal, view), 0.0, 1.0), nl = clamp(dot(normal, light), 0.0, 1.0);
    if (nv <= 0.0 || nl <= 0.0)
    {
        return result;
    }
    float3 halfVector = LobeUnit(view + light, normal);
    float nh = clamp(dot(normal, halfVector), 0.0, 1.0), vh = clamp(dot(view, halfVector), 0.0, 1.0);
    float3 tangent = LobeOctDecode(anisotropy.yz);
    float3 helper = abs(normal.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0);
    tangent = LobeUnit(tangent - normal * dot(normal, tangent), LobeUnit(cross(helper, normal), float3(1, 0, 0)));
    float3 bitangent = cross(normal, tangent);
    roughness = clamp(roughness, 0.045, 1.0);
    metallic = clamp(metallic, 0.0, 1.0);
    float alpha = roughness * roughness, aspect = sqrt(1.0 - 0.9 * clamp(abs(anisotropy.x), 0.0, 0.95));
    float2 axes = float2(alpha / aspect, alpha * aspect);
    if (anisotropy.x < 0.0)
    {
        axes = axes.yx;
    }
    float ht = dot(halfVector, tangent) / axes.x, hb = dot(halfVector, bitangent) / axes.y;
    float base = ht * ht + hb * hb + nh * nh;
    float distribution = 1.0 / max(3.141592653589793 * axes.x * axes.y * base * base, 1.0e-12);
    float geometry = LobeSmith(view, tangent, bitangent, nv, axes) * LobeSmith(light, tangent, bitangent, nl, axes);
    float3 fresnel = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
    result.Diffuse = (1.0 - fresnel) * (1.0 - metallic) * 0.318309886183791;
    result.Specular = distribution * geometry * fresnel * MicrofacetEnergyCompensation(f0, nv, roughness) /
                      max(4.0 * nv * nl, 1.0e-7);
    if (coatSheen.z > 0.0)
    {
        float peak = max(max(albedo.x, albedo.y), albedo.z);
        float3 tint = clamp(albedo / max(peak, 1.0e-6), 0.0, 1.0);
        float3 sheenColor = coatSheen.z * mix(float3(1, 1, 1), tint, anisotropy.w);
        float sheenAlpha = max(coatSheen.w * coatSheen.w, 0.0049);
        float sheenD = (2.0 + 1.0 / sheenAlpha) * pow(max(1.0 - nh * nh, 0.0), 0.5 / sheenAlpha) * 0.159154943091895;
        float sheenV =
            1.0 / max(4.0 * nv * nl * (1.0 + SheenMasking(nv, sheenAlpha) + SheenMasking(nl, sheenAlpha)), 1.0e-7);
        float reduction = 1.0 - max(max(sheenColor.x, sheenColor.y), sheenColor.z) *
                                    max(SheenDirectionalAlbedo(lookup, nv, coatSheen.w),
                                        SheenDirectionalAlbedo(lookup, nl, coatSheen.w));
        result.Diffuse *= reduction;
        result.Specular = result.Specular * reduction + sheenColor * sheenD * sheenV;
    }
    if (coatSheen.x > 0.0)
    {
        float coatAlpha = max(coatSheen.y * coatSheen.y, 0.0009), square = coatAlpha * coatAlpha;
        float denominator = nh * nh * (square - 1.0) + 1.0;
        float coatD = square / max(3.141592653589793 * denominator * denominator, 1.0e-12);
        float coatG = LobeSmith(view, tangent, bitangent, nv, float2(coatAlpha, coatAlpha)) *
                      LobeSmith(light, tangent, bitangent, nl, float2(coatAlpha, coatAlpha));
        float coatF = 0.04 + 0.96 * pow(1.0 - vh, 5.0);
        float viewTransmission = 1.0 - coatSheen.x * (0.04 + 0.96 * pow(1.0 - nv, 5.0));
        float lightTransmission = 1.0 - coatSheen.x * (0.04 + 0.96 * pow(1.0 - nl, 5.0));
        result.Diffuse *= viewTransmission * lightTransmission;
        result.Specular = result.Specular * viewTransmission * lightTransmission +
                          coatSheen.x * coatD * coatG * coatF / max(4.0 * nv * nl, 1.0e-7);
    }
    return result;
}

#undef EVANS_LOBE_LOOKUP_PARAMETER

#endif // EVANS_METAL_LAYERED_MATERIAL
