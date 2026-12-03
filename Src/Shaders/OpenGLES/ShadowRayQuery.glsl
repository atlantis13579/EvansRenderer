#ifndef EVANS_OPENGLES_SHADOW_RAY_QUERY
#define EVANS_OPENGLES_SHADOW_RAY_QUERY

// OpenGLES world-space shadow queries. Woop, Benthin and Wald, JCGT 2013.
// https://jcgt.org/published/0002/01/05/ . Forward escape links bound traversal;
// independent alpha planes preserve bilinear cutout coverage. The RGBA32UI ABI
// is described in RayTracedShadowScene.h. No screen-space visibility is assumed.
precision highp float;
precision highp int;
uniform highp usampler2D ShadowRayScene;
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
    vec4 Lower, Upper;
    uvec4 Link;
};
struct ShadowRayTriangle
{
    vec4 A, B, C, UVAB, UVC;
    uvec4 Identity;
};
struct ShadowRayMaterial
{
    uvec4 Diffuse, Opacity;
    vec4 Alpha;
};
const float ShadowRayPixelCenter = 0.5;
const float ShadowRayFloatEpsilon = 1.1920928955078125e-7;
const float ShadowRayEdgeUncertainty = 3.0 * ShadowRayFloatEpsilon / (1.0 - 3.0 * ShadowRayFloatEpsilon);
ShadowRayNode ShadowRayReadNode(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).x + index * ShadowRayNodeSize;
    ShadowRayNode result;
    result.Lower = uintBitsToFloat(ShadowRayLoad(base));
    result.Upper = uintBitsToFloat(ShadowRayLoad(base + 1u));
    result.Link = ShadowRayLoad(base + 2u);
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
    result.Identity = ShadowRayLoad(base + 5u);
    return result;
}
ShadowRayMaterial ShadowRayReadMaterial(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).z + index * ShadowRayMaterialSize;
    ShadowRayMaterial result;
    result.Diffuse = ShadowRayLoad(base);
    result.Opacity = ShadowRayLoad(base + 1u);
    result.Alpha = uintBitsToFloat(ShadowRayLoad(base + 2u));
    return result;
}
float ShadowRayScalar(uint index)
{
    uvec4 value = ShadowRayLoad(ShadowRayLoad(ShadowRayOffsetsHeader).w + index / ShadowRayScalarLanes);
    return uintBitsToFloat(value)[index % ShadowRayScalarLanes];
}
float ShadowRayMaterialCoverage(uvec4 image, vec2 uv)
{
    if (image.w == 0u)
    {
        return 1.0;
    }
    vec2 point = fract(vec2(uv.x, -uv.y)) * vec2(image.yz) - ShadowRayPixelCenter;
    uint x = point.x < 0.0 ? image.y - 1u : uint(floor(point.x));
    uint y = point.y < 0.0 ? image.z - 1u : uint(floor(point.y));
    uint right = x + 1u == image.y ? 0u : x + 1u, bottom = y + 1u == image.z ? 0u : y + 1u;
    float upper =
        mix(ShadowRayScalar(image.x + y * image.y + x), ShadowRayScalar(image.x + y * image.y + right), fract(point.x));
    float lower = mix(ShadowRayScalar(image.x + bottom * image.y + x),
                      ShadowRayScalar(image.x + bottom * image.y + right), fract(point.x));
    return mix(upper, lower, fract(point.y));
}
bool ShadowRayBoundsHit(ShadowRayNode node, vec3 origin, vec3 direction, float radius)
{
    float enter = 0.0, leave = radius;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (direction[axis] == 0.0)
        {
            if (origin[axis] < node.Lower[axis] || origin[axis] > node.Upper[axis])
            {
                return false;
            }
        }
        else
        {
            float first = (node.Lower[axis] - origin[axis]) / direction[axis],
                  last = (node.Upper[axis] - origin[axis]) / direction[axis];
            enter = max(enter, min(first, last));
            leave = min(leave, max(first, last));
            if (enter > leave)
            {
                return false;
            }
        }
    }
    return true;
}
float ShadowRayEdgeValue(vec2 a, vec2 b)
{
    float positive = a.x * b.y, negative = a.y * b.x, value = positive - negative;
    return abs(value) <= ShadowRayEdgeUncertainty * (abs(positive) + abs(negative)) ? 0.0 : value;
}
bool ShadowRayTriangleHit(ShadowRayTriangle triangle, vec3 origin, vec3 direction, float radius, out vec3 weights)
{
    weights = vec3(0.0);
    int major = abs(direction.x) > abs(direction.y) ? 0 : 1;
    if (abs(direction.z) > abs(direction[major]))
    {
        major = 2;
    }
    int horizontal = (major + 1) % 3, vertical = (horizontal + 1) % 3;
    vec3 first = triangle.A.xyz - origin, second = triangle.B.xyz - origin, third = triangle.C.xyz - origin;
    vec2 shear = vec2(direction[horizontal], direction[vertical]) / direction[major];
    vec2 a = vec2(first[horizontal], first[vertical]) - shear * first[major];
    vec2 b = vec2(second[horizontal], second[vertical]) - shear * second[major];
    vec2 c = vec2(third[horizontal], third[vertical]) - shear * third[major];
    vec3 edges = vec3(ShadowRayEdgeValue(b, c), ShadowRayEdgeValue(c, a), ShadowRayEdgeValue(a, b));
    if (any(lessThan(edges, vec3(0.0))) && any(greaterThan(edges, vec3(0.0))))
    {
        return false;
    }
    float area = edges.x + edges.y + edges.z;
    if (area == 0.0)
    {
        return false;
    }
    float distance = dot(edges, vec3(first[major], second[major], third[major])) / (area * direction[major]);
    if (!(distance > 0.0 && distance <= radius))
    {
        return false;
    }
    weights = edges / area;
    return true;
}
bool ShadowRayAnyHit(vec3 origin, vec3 direction, float radius)
{
    uint index = 0u;
    while (index < ShadowRayLoad(0u).y)
    {
        ShadowRayNode node = ShadowRayReadNode(index);
        if (!ShadowRayBoundsHit(node, origin, direction, radius))
        {
            index = node.Link.w;
            continue;
        }
        if (node.Link.z == 0u)
        {
            index = node.Link.x;
            continue;
        }
        for (uint primitive = 0u; primitive < node.Link.z; ++primitive)
        {
            uint triangleIndex = node.Link.y + primitive;
            ShadowRayTriangle triangle = ShadowRayReadTriangle(triangleIndex);
            if ((triangle.Identity.w & ShadowRayCasterFlag) == 0u)
            {
                continue;
            }
            vec3 weights;
            if (!ShadowRayTriangleHit(triangle, origin, direction, radius, weights))
            {
                continue;
            }
            ShadowRayMaterial material = ShadowRayReadMaterial(triangle.Identity.x);
            if (material.Alpha.y <= 0.0)
            {
                return true;
            }
            vec2 uv = triangle.UVAB.xy * weights.x + triangle.UVAB.zw * weights.y + triangle.UVC.xy * weights.z;
            float coverage = dot(weights, vec3(triangle.A.w, triangle.B.w, triangle.C.w)) * material.Alpha.x;
            coverage *=
                ShadowRayMaterialCoverage(material.Diffuse, uv) * ShadowRayMaterialCoverage(material.Opacity, uv);
            if (clamp(coverage, 0.0, 1.0) >= material.Alpha.y)
            {
                return true;
            }
        }
        index = node.Link.w;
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
    return ShadowRayAnyHit(origin, direction, limit) ? 0.0 : 1.0;
}

#endif // EVANS_OPENGLES_SHADOW_RAY_QUERY
