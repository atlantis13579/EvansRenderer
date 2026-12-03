#ifndef EVANS_VULKAN_SHADOW_RAY_QUERY
#define EVANS_VULKAN_SHADOW_RAY_QUERY

// Vulkan world-space shadow queries. Woop, Benthin and Wald, JCGT 2013.
// https://jcgt.org/published/0002/01/05/ . Forward escape links bound traversal;
// independent alpha planes preserve bilinear cutout coverage. The RGBA32UI ABI
// is described in RayTracedShadowScene.h. No screen-space visibility is assumed.
layout(set = 3, binding = 6) uniform usampler2D ShadowRayScene;
const uint ShadowRayCasterFlag = 1u, ShadowRayImageABI = 1u;
const uint ShadowRayCountsHeader = 0u, ShadowRayOffsetsHeader = 1u, ShadowRayTraceHeader = 2u,
           ShadowRayLightHeader = 3u;
const uint ShadowRayNodeSize = 3u, ShadowRayTriangleSize = 6u, ShadowRayMaterialSize = 3u, ShadowRayScalarLanes = 4u;
const uint ShadowRayNodeMaximum = 1u, ShadowRayNodeLinks = 2u;
const uint ShadowRayTriangleUV01 = 3u, ShadowRayTriangleUV2 = 4u, ShadowRayTriangleMetadata = 5u;
const uint ShadowRayMaterialOpacity = 1u, ShadowRayMaterialCoverageWord = 2u;
uvec4 ShadowRayLoad(uint address)
{
    uint width = uint(max(textureSize(ShadowRayScene, 0).x, 1));
    return texelFetch(ShadowRayScene, ivec2(address % width, address / width), 0);
}
struct ShadowRayNode
{
    vec4 Minimum, Maximum;
    uvec4 Links;
};
struct ShadowRayTriangle
{
    vec4 A, B, C, UVAB, UVC;
    uvec4 Metadata;
};
struct ShadowRayMaterial
{
    uvec4 DiffuseAlpha, OpacityRed;
    vec4 Coverage;
};
const float ShadowRayPixelCenter = 0.5;
const float ShadowRayBinary32Epsilon = 1.1920928955078125e-7;
const float ShadowRayEdgeError = 3.0 * ShadowRayBinary32Epsilon / (1.0 - 3.0 * ShadowRayBinary32Epsilon);
ShadowRayNode ShadowRayReadNode(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).x + index * ShadowRayNodeSize;
    ShadowRayNode result;
    result.Minimum = uintBitsToFloat(ShadowRayLoad(base));
    result.Maximum = uintBitsToFloat(ShadowRayLoad(base + 1u));
    result.Links = ShadowRayLoad(base + 2u);
    return result;
}
ShadowRayTriangle ShadowRayReadTriangle(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).y + index * ShadowRayTriangleSize;
    ShadowRayTriangle result;
    result.A = uintBitsToFloat(ShadowRayLoad(base));
    result.B = uintBitsToFloat(ShadowRayLoad(base + 1u));
    result.C = uintBitsToFloat(ShadowRayLoad(base + 2u));
    result.UVAB = uintBitsToFloat(ShadowRayLoad(base + 3u));
    result.UVC = uintBitsToFloat(ShadowRayLoad(base + 4u));
    result.Metadata = ShadowRayLoad(base + 5u);
    return result;
}
ShadowRayMaterial ShadowRayReadMaterial(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).z + index * ShadowRayMaterialSize;
    ShadowRayMaterial result;
    result.DiffuseAlpha = ShadowRayLoad(base);
    result.OpacityRed = ShadowRayLoad(base + 1u);
    result.Coverage = uintBitsToFloat(ShadowRayLoad(base + 2u));
    return result;
}
float ShadowRayScalar(uint index)
{
    uvec4 value = ShadowRayLoad(ShadowRayLoad(ShadowRayOffsetsHeader).w + index / ShadowRayScalarLanes);
    return uintBitsToFloat(value)[index % ShadowRayScalarLanes];
}
float ShadowRaySampleCoverage(uvec4 image, vec2 uv)
{
    if (image.w == 0u)
    {
        return 1.0;
    }
    vec2 texel = fract(vec2(uv.x, -uv.y)) * vec2(image.yz) - ShadowRayPixelCenter;
    uvec2 a =
        uvec2(texel.x < 0.0 ? image.y - 1u : uint(floor(texel.x)), texel.y < 0.0 ? image.z - 1u : uint(floor(texel.y)));
    uvec2 b = uvec2(a.x + 1u == image.y ? 0u : a.x + 1u, a.y + 1u == image.z ? 0u : a.y + 1u);
    float top = mix(ShadowRayScalar(image.x + a.y * image.y + a.x), ShadowRayScalar(image.x + a.y * image.y + b.x),
                    fract(texel.x));
    float bottom = mix(ShadowRayScalar(image.x + b.y * image.y + a.x), ShadowRayScalar(image.x + b.y * image.y + b.x),
                       fract(texel.x));
    return mix(top, bottom, fract(texel.y));
}
bool ShadowRayIntersectsBounds(ShadowRayNode node, vec3 origin, vec3 ray, float radius)
{
    float nearDistance = 0.0, farDistance = radius;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (ray[axis] == 0.0)
        {
            if (origin[axis] < node.Minimum[axis] || origin[axis] > node.Maximum[axis])
            {
                return false;
            }
        }
        else
        {
            float a = (node.Minimum[axis] - origin[axis]) / ray[axis],
                  b = (node.Maximum[axis] - origin[axis]) / ray[axis];
            nearDistance = max(nearDistance, min(a, b));
            farDistance = min(farDistance, max(a, b));
            if (nearDistance > farDistance)
            {
                return false;
            }
        }
    }
    return true;
}
float ShadowRayProjectedEdge(vec2 first, vec2 second)
{
    precise float positive = first.x * second.y, negative = first.y * second.x;
    precise float area = positive - negative;
    return abs(area) <= ShadowRayEdgeError * (abs(positive) + abs(negative)) ? 0.0 : area;
}
bool ShadowRayIntersectsTriangle(ShadowRayTriangle triangle, vec3 origin, vec3 ray, float radius, out vec3 weights)
{
    weights = vec3(0.0);
    int major = abs(ray.x) > abs(ray.y) ? 0 : 1;
    if (abs(ray.z) > abs(ray[major]))
    {
        major = 2;
    }
    int horizontal = (major + 1) % 3, vertical = (horizontal + 1) % 3;
    vec3 a = triangle.A.xyz - origin, b = triangle.B.xyz - origin, c = triangle.C.xyz - origin;
    vec2 shear = vec2(ray[horizontal], ray[vertical]) / ray[major];
    precise vec2 first = vec2(a[horizontal], a[vertical]) - shear * a[major];
    precise vec2 second = vec2(b[horizontal], b[vertical]) - shear * b[major];
    precise vec2 third = vec2(c[horizontal], c[vertical]) - shear * c[major];
    vec3 edges = vec3(ShadowRayProjectedEdge(second, third), ShadowRayProjectedEdge(third, first),
                      ShadowRayProjectedEdge(first, second));
    if (any(lessThan(edges, vec3(0.0))) && any(greaterThan(edges, vec3(0.0))))
    {
        return false;
    }
    float area = edges.x + edges.y + edges.z;
    if (area == 0.0)
    {
        return false;
    }
    float distance = dot(edges, vec3(a[major], b[major], c[major])) / (area * ray[major]);
    if (!(distance > 0.0 && distance <= radius))
    {
        return false;
    }
    weights = edges / area;
    return true;
}
bool ShadowRayTraceOcclusion(vec3 origin, vec3 ray, float radius)
{
    uint current = 0u;
    while (current < ShadowRayLoad(0u).y)
    {
        ShadowRayNode node = ShadowRayReadNode(current);
        if (!ShadowRayIntersectsBounds(node, origin, ray, radius))
        {
            current = node.Links.w;
            continue;
        }
        if (node.Links.z == 0u)
        {
            current = node.Links.x;
            continue;
        }
        for (uint index = 0u; index < node.Links.z; ++index)
        {
            ShadowRayTriangle triangle = ShadowRayReadTriangle(node.Links.y + index);
            if ((triangle.Metadata.w & ShadowRayCasterFlag) == 0u)
            {
                continue;
            }
            vec3 weights;
            if (!ShadowRayIntersectsTriangle(triangle, origin, ray, radius, weights))
            {
                continue;
            }
            ShadowRayMaterial material = ShadowRayReadMaterial(triangle.Metadata.x);
            if (material.Coverage.y <= 0.0)
            {
                return true;
            }
            vec2 uv = triangle.UVAB.xy * weights.x + triangle.UVAB.zw * weights.y + triangle.UVC.xy * weights.z;
            float alpha = dot(weights, vec3(triangle.A.w, triangle.B.w, triangle.C.w)) * material.Coverage.x;
            alpha *=
                ShadowRaySampleCoverage(material.DiffuseAlpha, uv) * ShadowRaySampleCoverage(material.OpacityRed, uv);
            if (clamp(alpha, 0.0, 1.0) >= material.Coverage.y)
            {
                return true;
            }
        }
        current = node.Links.w;
    }
    return false;
}
const float ShadowRayNormalFloor = 1e-12, ShadowRayOriginRoundoff = 8.0 * 1.1920928955078125e-7;
bool ShadowRayEnabled()
{
    return ShadowRayLoad(ShadowRayCountsHeader).x != 0u && ShadowRayLoad(ShadowRayLightHeader).y == ShadowRayImageABI;
}
float ShadowRayVisibility(vec3 position, vec3 normal, vec3 towardLight)
{
    if (!ShadowRayEnabled())
    {
        return 1.0;
    }
    vec4 parameters = uintBitsToFloat(ShadowRayLoad(ShadowRayTraceHeader));
    float scale = max(abs(towardLight.x), max(abs(towardLight.y), abs(towardLight.z)));
    if (!(scale > 0.0) || !(!any(isnan(vec4(position, scale))) && !any(isinf(vec4(position, scale)))))
    {
        return 1.0;
    }
    vec3 scaled = towardLight / scale;
    float magnitude = length(scaled);
    vec3 direction = scaled / magnitude;
    bool finiteEmitter = ShadowRayLoad(ShadowRayLightHeader).x != 0u;
    float limit = finiteEmitter ? min(scale * magnitude, parameters.z) : parameters.z;
    if (!(limit > parameters.y))
    {
        return 1.0;
    }
    float normalSquared = dot(normal, normal);
    vec3 unitNormal = normalSquared > ShadowRayNormalFloor ? normal * inversesqrt(normalSquared) : vec3(0.0);
    float roundoff = ShadowRayOriginRoundoff * max(abs(position.x), max(abs(position.y), abs(position.z)));
    vec3 normalOffset = unitNormal * max(parameters.x, roundoff);
    if (finiteEmitter)
    {
        // Bias the origin while preserving the actual emitter endpoint.
        vec3 endpointVector = towardLight - normalOffset;
        float endpointScale = max(abs(endpointVector.x), max(abs(endpointVector.y), abs(endpointVector.z)));
        if (!(endpointScale > 0.0))
        {
            return 1.0;
        }
        vec3 endpointUnit = endpointVector / endpointScale;
        float endpointMagnitude = length(endpointUnit);
        direction = endpointUnit / endpointMagnitude;
        limit = min(endpointScale * endpointMagnitude, parameters.z);
    }
    vec3 origin = position + normalOffset + direction * parameters.y;
    limit -= parameters.y;
    if (!(limit > 0.0))
    {
        return 1.0;
    }
    if (!(!any(isnan(origin)) && !any(isinf(origin))))
    {
        return 1.0;
    }
    return ShadowRayTraceOcclusion(origin, direction, limit) ? 0.0 : 1.0;
}

#endif // EVANS_VULKAN_SHADOW_RAY_QUERY
