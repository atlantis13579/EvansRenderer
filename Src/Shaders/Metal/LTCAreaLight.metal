#ifndef EVANS_METAL_LTC_AREA_LIGHT
#define EVANS_METAL_LTC_AREA_LIGHT

// Heitz et al. (2016): clip a rectangle to the receiver hemisphere, transform
// its directions by the fitted GGX inverse matrix, then integrate cosine edges.

float3 LTCUnit(float3 value)
{
    return value * rsqrt(max(dot(value, value), 1.0e-30));
}
void LTCClip(thread float3* polygon, thread int& count)
{
    if (count == 0)
    {
        return;
    }
    float3 clipped[8];
    int outputCount = 0;
    float3 previous = polygon[count - 1];
    bool previousInside = previous.z > 0.0;
    for (int i = 0; i < count; ++i)
    {
        float3 current = polygon[i];
        bool inside = current.z > 0.0;
        if (inside != previousInside)
        {
            float fraction = previous.z / (previous.z - current.z);
            clipped[outputCount++] = mix(previous, current, fraction);
        }
        if (inside)
        {
            clipped[outputCount++] = current;
        }
        previous = current;
        previousInside = inside;
    }
    count = outputCount;
    for (int i = 0; i < count; ++i)
    {
        polygon[i] = clipped[i];
    }
}
float LTCRectangle(float3 center, float3 halfU, float3 halfV, float3 tangent, float3 bitangent, float3 normal,
                   float4 inverse)
{
    float3 polygon[8];
    polygon[0] = center - halfU - halfV;
    polygon[1] = center + halfU - halfV;
    polygon[2] = center + halfU + halfV;
    polygon[3] = center - halfU + halfV;
    for (int i = 0; i < 4; ++i)
    {
        float3 p = polygon[i];
        polygon[i] = float3(dot(p, tangent), dot(p, bitangent), dot(p, normal));
    }
    int count = 4;
    LTCClip(polygon, count);
    for (int i = 0; i < count; ++i)
    {
        float3 p = polygon[i];
        polygon[i] = float3(inverse.x * p.x + inverse.z * p.z, inverse.y * p.y, inverse.w * p.x + p.z);
    }
    LTCClip(polygon, count);
    if (count < 3)
    {
        return 0.0;
    }
    for (int i = 0; i < count; ++i)
    {
        polygon[i] = LTCUnit(polygon[i]);
    }
    float integral = 0.0;
    for (int i = 0; i < count; ++i)
    {
        float3 a = polygon[i], b = polygon[(i + 1) % count], edge = cross(a, b);
        float sine = length(edge), cosine = clamp(dot(a, b), -1.0, 1.0);
        integral += edge.z * (sine > 1.0e-7 ? acos(cosine) / sine : 1.0);
    }
    return clamp(abs(integral) * 0.159154943091895, 0.0, 1.0);
}
void LTCCoefficients(float roughness, float viewCosine, thread float4& inverse, thread float2& amplitude,
                     constant LTCTable& ltc)
{
    float2 coordinate = float2(clamp(roughness, 0.045, 1.0), sqrt(1.0 - clamp(viewCosine, 0.05, 1.0))) * 19.0;
    int2 cell = int2(floor(coordinate));
    int2 next = min(cell + int2(1, 1), int2(19, 19));
    float2 blend = coordinate - float2(cell);
    int i00 = (cell.y * 20 + cell.x) * 2, i10 = (cell.y * 20 + next.x) * 2;
    int i01 = (next.y * 20 + cell.x) * 2, i11 = (next.y * 20 + next.x) * 2;
    inverse = mix(mix(ltc.Entries[i00], ltc.Entries[i10], blend.x), mix(ltc.Entries[i01], ltc.Entries[i11], blend.x),
                  blend.y);
    amplitude = mix(mix(ltc.Entries[i00 + 1].xy, ltc.Entries[i10 + 1].xy, blend.x),
                    mix(ltc.Entries[i01 + 1].xy, ltc.Entries[i11 + 1].xy, blend.x), blend.y);
}
void LTCEvaluate(float3 center, float3 emitterNormal, float3 halfU, float3 halfV, float3 normal, float3 view,
                 float roughness, float metallic, float3 f0, thread float3& diffuse, thread float3& specular,
                 constant LTCTable& ltc)
{
    diffuse = float3(0.0, 0.0, 0.0);
    specular = float3(0.0, 0.0, 0.0);
    float noV = dot(normal, view);
    if (noV <= 0.0 || dot(emitterNormal, -center) <= 0.0 || dot(halfU, halfU) * dot(halfV, halfV) <= 1.0e-20)
    {
        return;
    }
    float3 tangent = view - normal * noV;
    if (dot(tangent, tangent) < 1.0e-10)
    {
        tangent = cross(abs(normal.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), normal);
    }
    tangent = LTCUnit(tangent);
    float3 bitangent = cross(normal, tangent);
    float4 inverse;
    float2 amplitude;
    LTCCoefficients(roughness, noV, inverse, amplitude, ltc);
    float specularIntegral = LTCRectangle(center, halfU, halfV, tangent, bitangent, normal, inverse);
    float diffuseIntegral = LTCRectangle(center, halfU, halfV, tangent, bitangent, normal, float4(1.0, 1.0, 0.0, 0.0));
    float3 halfway = LTCUnit(LTCUnit(center) + view);
    float3 fresnel = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(view, halfway), 0.0, 1.0), 5.0);
    diffuse = (1.0 - fresnel) * (1.0 - clamp(metallic, 0.0, 1.0)) * diffuseIntegral;
    specular = (f0 * (amplitude.x - amplitude.y) + amplitude.y) * specularIntegral *
               MicrofacetEnergyCompensation(f0, noV, roughness);
}

#endif // EVANS_METAL_LTC_AREA_LIGHT
