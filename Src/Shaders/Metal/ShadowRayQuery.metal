#ifndef EVANS_METAL_SHADOW_RAY_QUERY
#define EVANS_METAL_SHADOW_RAY_QUERY

// Metal world-space shadow queries. Woop, Benthin and Wald, JCGT 2013.
// https://jcgt.org/published/0002/01/05/ . Forward escape links bound traversal;
// independent alpha planes preserve bilinear cutout coverage. The RGBA32UI ABI
// is described in RayTracedShadowScene.h. No screen-space visibility is assumed.
constant uint ShadowRayCasterFlag = 1u, ShadowRayImageABI = 1u;
constant uint ShadowRayCountsHeader = 0u, ShadowRayOffsetsHeader = 1u, ShadowRayTraceHeader = 2u,
              ShadowRayLightHeader = 3u;
constant uint ShadowRayNodeSize = 3u, ShadowRayTriangleSize = 6u, ShadowRayMaterialSize = 3u, ShadowRayScalarLanes = 4u;
constant uint ShadowRayNodeMaximum = 1u, ShadowRayNodeLinks = 2u;
constant uint ShadowRayTriangleUV01 = 3u, ShadowRayTriangleUV2 = 4u, ShadowRayTriangleMetadata = 5u;
constant uint ShadowRayMaterialOpacity = 1u, ShadowRayMaterialCoverageWord = 2u;
uint4 ShadowRayLoad(texture2d<uint, access::read> storage, uint address)
{
    uint width = max(storage.get_width(), 1u);
    return storage.read(uint2(address % width, address / width));
}
struct ShadowRayNode
{
    float4 Minimum, Maximum;
    uint4 Links;
};
struct ShadowRayTriangle
{
    float4 A, B, C, UVAB, UVC;
    uint4 Metadata;
};
struct ShadowRayMaterial
{
    uint4 DiffuseAlpha, OpacityRed;
    float4 Coverage;
};
constant float ShadowRayPixelCenter = 0.5;
constant float ShadowRayBinary32Epsilon = 1.1920928955078125e-7;
constant float ShadowRayEdgeError = 3 * ShadowRayBinary32Epsilon / (1 - 3 * ShadowRayBinary32Epsilon);
ShadowRayNode ShadowRayReadNode(texture2d<uint, access::read> storage, uint index)
{
    uint base = ShadowRayLoad(storage, ShadowRayOffsetsHeader).x + index * ShadowRayNodeSize;
    ShadowRayNode result;
    result.Minimum = as_type<float4>(ShadowRayLoad(storage, base));
    result.Maximum = as_type<float4>(ShadowRayLoad(storage, base + 1u));
    result.Links = ShadowRayLoad(storage, base + 2u);
    return result;
}
ShadowRayTriangle ShadowRayReadTriangle(texture2d<uint, access::read> storage, uint index)
{
    uint base = ShadowRayLoad(storage, ShadowRayOffsetsHeader).y + index * ShadowRayTriangleSize;
    ShadowRayTriangle result;
    result.A = as_type<float4>(ShadowRayLoad(storage, base));
    result.B = as_type<float4>(ShadowRayLoad(storage, base + 1u));
    result.C = as_type<float4>(ShadowRayLoad(storage, base + 2u));
    result.UVAB = as_type<float4>(ShadowRayLoad(storage, base + 3u));
    result.UVC = as_type<float4>(ShadowRayLoad(storage, base + 4u));
    result.Metadata = ShadowRayLoad(storage, base + 5u);
    return result;
}
ShadowRayMaterial ShadowRayReadMaterial(texture2d<uint, access::read> storage, uint index)
{
    uint base = ShadowRayLoad(storage, ShadowRayOffsetsHeader).z + index * ShadowRayMaterialSize;
    ShadowRayMaterial result;
    result.DiffuseAlpha = ShadowRayLoad(storage, base);
    result.OpacityRed = ShadowRayLoad(storage, base + 1u);
    result.Coverage = as_type<float4>(ShadowRayLoad(storage, base + 2u));
    return result;
}
float ShadowRayScalar(texture2d<uint, access::read> storage, uint index)
{
    uint4 value =
        ShadowRayLoad(storage, ShadowRayLoad(storage, ShadowRayOffsetsHeader).w + index / ShadowRayScalarLanes);
    return as_type<float4>(value)[index % ShadowRayScalarLanes];
}
float ShadowRayCoverage(uint4 image, float2 uv, texture2d<uint, access::read> storage)
{
    if (!image.w)
    {
        return 1;
    }
    float2 texel = fract(float2(uv.x, -uv.y)) * float2(image.yz) - ShadowRayPixelCenter;
    uint x = texel.x < 0 ? image.y - 1 : uint(floor(texel.x)), y = texel.y < 0 ? image.z - 1 : uint(floor(texel.y));
    uint nextX = x + 1 == image.y ? 0 : x + 1, nextY = y + 1 == image.z ? 0 : y + 1;
    float upper = mix(ShadowRayScalar(storage, image.x + y * image.y + x),
                      ShadowRayScalar(storage, image.x + y * image.y + nextX), fract(texel.x));
    float lower = mix(ShadowRayScalar(storage, image.x + nextY * image.y + x),
                      ShadowRayScalar(storage, image.x + nextY * image.y + nextX), fract(texel.x));
    return mix(upper, lower, fract(texel.y));
}
bool ShadowRayBoundsHit(ShadowRayNode node, float3 origin, float3 ray, float radius)
{
    float nearDistance = 0, farDistance = radius;
    for (uint axis = 0; axis < 3; ++axis)
    {
        if (ray[axis] == 0)
        {
            if (origin[axis] < node.Minimum[axis] || origin[axis] > node.Maximum[axis])
            {
                return false;
            }
        }
        else
        {
            float first = (node.Minimum[axis] - origin[axis]) / ray[axis],
                  last = (node.Maximum[axis] - origin[axis]) / ray[axis];
            nearDistance = max(nearDistance, min(first, last));
            farDistance = min(farDistance, max(first, last));
            if (nearDistance > farDistance)
            {
                return false;
            }
        }
    }
    return true;
}
float ShadowRayEdge(float2 first, float2 second)
{
    float positive = first.x * second.y, negative = first.y * second.x, area = positive - negative;
    return abs(area) <= ShadowRayEdgeError * (abs(positive) + abs(negative)) ? 0 : area;
}
bool ShadowRayTriangleHit(ShadowRayTriangle triangle, float3 origin, float3 ray, float radius, thread float3& weights)
{
    weights = 0;
    uint major = abs(ray.x) > abs(ray.y) ? 0 : 1;
    if (abs(ray.z) > abs(ray[major]))
    {
        major = 2;
    }
    uint horizontal = (major + 1) % 3, vertical = (horizontal + 1) % 3;
    float3 a = triangle.A.xyz - origin, b = triangle.B.xyz - origin, c = triangle.C.xyz - origin;
    float2 shear = float2(ray[horizontal], ray[vertical]) / ray[major];
    float2 first = float2(a[horizontal], a[vertical]) - shear * a[major];
    float2 second = float2(b[horizontal], b[vertical]) - shear * b[major];
    float2 third = float2(c[horizontal], c[vertical]) - shear * c[major];
    float3 edges = float3(ShadowRayEdge(second, third), ShadowRayEdge(third, first), ShadowRayEdge(first, second));
    if (any(edges < 0) && any(edges > 0))
    {
        return false;
    }
    float area = edges.x + edges.y + edges.z;
    if (area == 0)
    {
        return false;
    }
    float distance = dot(edges, float3(a[major], b[major], c[major])) / (area * ray[major]);
    if (!(distance > 0 && distance <= radius))
    {
        return false;
    }
    weights = edges / area;
    return true;
}
bool ShadowRayAnyHit(float3 origin, float3 ray, float radius, uint nodeCount, texture2d<uint, access::read> storage)
{
    uint address = 0;
    while (address < nodeCount)
    {
        ShadowRayNode node = ShadowRayReadNode(storage, address);
        if (!ShadowRayBoundsHit(node, origin, ray, radius))
        {
            address = node.Links.w;
            continue;
        }
        if (!node.Links.z)
        {
            address = node.Links.x;
            continue;
        }
        for (uint local = 0; local < node.Links.z; ++local)
        {
            ShadowRayTriangle triangle = ShadowRayReadTriangle(storage, node.Links.y + local);
            if ((triangle.Metadata.w & ShadowRayCasterFlag) == 0u)
            {
                continue;
            }
            float3 weights;
            if (!ShadowRayTriangleHit(triangle, origin, ray, radius, weights))
            {
                continue;
            }
            ShadowRayMaterial material = ShadowRayReadMaterial(storage, triangle.Metadata.x);
            if (material.Coverage.y <= 0)
            {
                return true;
            }
            float2 uv = triangle.UVAB.xy * weights.x + triangle.UVAB.zw * weights.y + triangle.UVC.xy * weights.z;
            float alpha = dot(weights, float3(triangle.A.w, triangle.B.w, triangle.C.w)) * material.Coverage.x;
            alpha *= ShadowRayCoverage(material.DiffuseAlpha, uv, storage) *
                     ShadowRayCoverage(material.OpacityRed, uv, storage);
            if (saturate(alpha) >= material.Coverage.y)
            {
                return true;
            }
        }
        address = node.Links.w;
    }
    return false;
}
constant float ShadowRayNormalFloor = 1e-12, ShadowRayOriginRoundoff = 8.0 * 1.1920928955078125e-7;
bool ShadowRayEnabled(texture2d<uint, access::read> storage)
{
    return ShadowRayLoad(storage, ShadowRayCountsHeader).x != 0u &&
           ShadowRayLoad(storage, ShadowRayLightHeader).y == ShadowRayImageABI;
}
float ShadowRayVisibility(float3 position, float3 normal, float3 towardLight, texture2d<uint, access::read> image)
{
    if (!ShadowRayEnabled(image))
    {
        return 1.0;
    }
    float4 parameters = as_type<float4>(ShadowRayLoad(image, ShadowRayTraceHeader));
    float scale = max(abs(towardLight.x), max(abs(towardLight.y), abs(towardLight.z)));
    if (!(scale > 0.0) || !(all(isfinite(float4(position, scale)))))
    {
        return 1.0;
    }
    float3 scaled = towardLight / scale;
    float magnitude = length(scaled);
    float3 direction = scaled / magnitude;
    bool finiteEmitter = ShadowRayLoad(image, ShadowRayLightHeader).x != 0u;
    float limit = finiteEmitter ? min(scale * magnitude, parameters.z) : parameters.z;
    if (!(limit > parameters.y))
    {
        return 1.0;
    }
    float normalSquared = dot(normal, normal);
    float3 unitNormal = normalSquared > ShadowRayNormalFloor ? normal * rsqrt(normalSquared) : 0.0;
    float roundoff = ShadowRayOriginRoundoff * max(abs(position.x), max(abs(position.y), abs(position.z)));
    float3 normalOffset = unitNormal * max(parameters.x, roundoff);
    if (finiteEmitter)
    {
        // Bias the origin while preserving the actual emitter endpoint.
        float3 endpointVector = towardLight - normalOffset;
        float endpointScale = max(abs(endpointVector.x), max(abs(endpointVector.y), abs(endpointVector.z)));
        if (!(endpointScale > 0.0))
        {
            return 1.0;
        }
        float3 endpointUnit = endpointVector / endpointScale;
        float endpointMagnitude = length(endpointUnit);
        direction = endpointUnit / endpointMagnitude;
        limit = min(endpointScale * endpointMagnitude, parameters.z);
    }
    float3 origin = position + normalOffset + direction * parameters.y;
    limit -= parameters.y;
    if (!(limit > 0.0))
    {
        return 1.0;
    }
    if (!(all(isfinite(origin))))
    {
        return 1.0;
    }
    return ShadowRayAnyHit(origin, direction, limit, ShadowRayLoad(image, ShadowRayCountsHeader).y, image) ? 0.0 : 1.0;
}

#endif // EVANS_METAL_SHADOW_RAY_QUERY
