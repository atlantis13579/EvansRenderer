#ifndef EVANS_OPENGLES_LTC_AREA_LIGHT
#define EVANS_OPENGLES_LTC_AREA_LIGHT

// Heitz et al. (2016): clip a rectangle to the receiver hemisphere, transform
// its directions by the fitted GGX inverse matrix, then integrate cosine edges.

vec3 LTCUnit(vec3 value)
{
    return value * inversesqrt(max(dot(value, value), 1.0e-30));
}
void LTCClip(inout vec3 polygon[8], inout int count)
{
    if (count == 0)
    {
        return;
    }
    vec3 clipped[8];
    int outputCount = 0;
    vec3 previous = polygon[count - 1];
    bool previousInside = previous.z > 0.0;
    for (int i = 0; i < count; ++i)
    {
        vec3 current = polygon[i];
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
float LTCRectangle(vec3 center, vec3 halfU, vec3 halfV, vec3 tangent, vec3 bitangent, vec3 normal, vec4 inverse)
{
    vec3 polygon[8];
    polygon[0] = center - halfU - halfV;
    polygon[1] = center + halfU - halfV;
    polygon[2] = center + halfU + halfV;
    polygon[3] = center - halfU + halfV;
    for (int i = 0; i < 4; ++i)
    {
        vec3 p = polygon[i];
        polygon[i] = vec3(dot(p, tangent), dot(p, bitangent), dot(p, normal));
    }
    int count = 4;
    LTCClip(polygon, count);
    for (int i = 0; i < count; ++i)
    {
        vec3 p = polygon[i];
        polygon[i] = vec3(inverse.x * p.x + inverse.z * p.z, inverse.y * p.y, inverse.w * p.x + p.z);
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
        vec3 a = polygon[i], b = polygon[(i + 1) % count], edge = cross(a, b);
        float sine = length(edge), cosine = clamp(dot(a, b), -1.0, 1.0);
        integral += edge.z * (sine > 1.0e-7 ? acos(cosine) / sine : 1.0);
    }
    return clamp(abs(integral) * 0.159154943091895, 0.0, 1.0);
}
void LTCCoefficients(float roughness, float viewCosine, out vec4 inverse, out vec2 amplitude)
{
    vec2 coordinate = vec2(clamp(roughness, 0.045, 1.0), sqrt(1.0 - clamp(viewCosine, 0.05, 1.0))) * 19.0;
    ivec2 cell = ivec2(floor(coordinate));
    ivec2 next = min(cell + ivec2(1, 1), ivec2(19, 19));
    vec2 blend = coordinate - vec2(cell);
    int i00 = (cell.y * 20 + cell.x) * 2, i10 = (cell.y * 20 + next.x) * 2;
    int i01 = (next.y * 20 + cell.x) * 2, i11 = (next.y * 20 + next.x) * 2;
    inverse = mix(mix(LTCValues[i00], LTCValues[i10], blend.x), mix(LTCValues[i01], LTCValues[i11], blend.x), blend.y);
    amplitude = mix(mix(LTCValues[i00 + 1].xy, LTCValues[i10 + 1].xy, blend.x),
                    mix(LTCValues[i01 + 1].xy, LTCValues[i11 + 1].xy, blend.x), blend.y);
}
void LTCEvaluate(vec3 center, vec3 emitterNormal, vec3 halfU, vec3 halfV, vec3 normal, vec3 view, float roughness,
                 float metallic, vec3 f0, out vec3 diffuse, out vec3 specular)
{
    diffuse = vec3(0.0, 0.0, 0.0);
    specular = vec3(0.0, 0.0, 0.0);
    float noV = dot(normal, view);
    if (noV <= 0.0 || dot(emitterNormal, -center) <= 0.0 || dot(halfU, halfU) * dot(halfV, halfV) <= 1.0e-20)
    {
        return;
    }
    vec3 tangent = view - normal * noV;
    if (dot(tangent, tangent) < 1.0e-10)
    {
        tangent = cross(abs(normal.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), normal);
    }
    tangent = LTCUnit(tangent);
    vec3 bitangent = cross(normal, tangent);
    vec4 inverse;
    vec2 amplitude;
    LTCCoefficients(roughness, noV, inverse, amplitude);
    float specularIntegral = LTCRectangle(center, halfU, halfV, tangent, bitangent, normal, inverse);
    float diffuseIntegral = LTCRectangle(center, halfU, halfV, tangent, bitangent, normal, vec4(1.0, 1.0, 0.0, 0.0));
    vec3 halfway = LTCUnit(LTCUnit(center) + view);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(view, halfway), 0.0, 1.0), 5.0);
    diffuse = (1.0 - fresnel) * (1.0 - clamp(metallic, 0.0, 1.0)) * diffuseIntegral;
    specular = (f0 * (amplitude.x - amplitude.y) + amplitude.y) * specularIntegral *
               MicrofacetEnergyCompensation(f0, noV, roughness);
}

#endif // EVANS_OPENGLES_LTC_AREA_LIGHT
