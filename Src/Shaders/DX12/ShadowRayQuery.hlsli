#ifndef EVANS_DX12_SHADOW_RAY_QUERY
#define EVANS_DX12_SHADOW_RAY_QUERY

// DX12 world-space shadow queries. Woop, Benthin and Wald, JCGT 2013.
// https://jcgt.org/published/0002/01/05/ . Forward escape links bound traversal;
// independent alpha planes preserve bilinear cutout coverage. The RGBA32UI ABI
// is described in RayTracedShadowScene.h. No screen-space visibility is assumed.
Texture2D<uint4> ShadowRayScene : register(t20);
static const uint ShadowRayCasterFlag = 1u, ShadowRayImageABI = 1u;
static const uint ShadowRayCountsHeader = 0u, ShadowRayOffsetsHeader = 1u, ShadowRayTraceHeader = 2u,
                  ShadowRayLightHeader = 3u;
static const uint ShadowRayNodeSize = 3u, ShadowRayTriangleSize = 6u, ShadowRayMaterialSize = 3u,
                  ShadowRayScalarLanes = 4u;
static const uint ShadowRayNodeMaximum = 1u, ShadowRayNodeLinks = 2u;
static const uint ShadowRayTriangleUV01 = 3u, ShadowRayTriangleUV2 = 4u, ShadowRayTriangleMetadata = 5u;
static const uint ShadowRayMaterialOpacity = 1u, ShadowRayMaterialCoverageWord = 2u;
uint4 ShadowRayLoad(uint address)
{
    uint width, height;
    ShadowRayScene.GetDimensions(width, height);
    width = max(width, 1u);
    return ShadowRayScene.Load(int3(address % width, address / width, 0));
}
struct ShadowRayNode
{
    float4 Lower, Upper;
    uint4 Link;
};
struct ShadowRayTriangle
{
    float4 P0, P1, P2, UV01, UV2;
    uint4 Identity;
};
struct ShadowRayMaterial
{
    uint4 Diffuse, Opacity;
    float4 Alpha;
};
static const float ShadowRayHalfPixel = 0.5;
static const float ShadowRayBinary32Epsilon = 1.1920928955078125e-7;
static const float ShadowRayEdgeRoundoff = 3 * ShadowRayBinary32Epsilon / (1 - 3 * ShadowRayBinary32Epsilon);
ShadowRayNode ShadowRayReadNode(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).x + index * ShadowRayNodeSize;
    ShadowRayNode result;
    result.Lower = asfloat(ShadowRayLoad(base));
    result.Upper = asfloat(ShadowRayLoad(base + 1u));
    result.Link = ShadowRayLoad(base + 2u);
    return result;
}
ShadowRayTriangle ShadowRayReadTriangle(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).y + index * ShadowRayTriangleSize;
    ShadowRayTriangle result;
    result.P0 = asfloat(ShadowRayLoad(base));
    result.P1 = asfloat(ShadowRayLoad(base + 1u));
    result.P2 = asfloat(ShadowRayLoad(base + 2u));
    result.UV01 = asfloat(ShadowRayLoad(base + 3u));
    result.UV2 = asfloat(ShadowRayLoad(base + 4u));
    result.Identity = ShadowRayLoad(base + 5u);
    return result;
}
ShadowRayMaterial ShadowRayReadMaterial(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).z + index * ShadowRayMaterialSize;
    ShadowRayMaterial result;
    result.Diffuse = ShadowRayLoad(base);
    result.Opacity = ShadowRayLoad(base + 1u);
    result.Alpha = asfloat(ShadowRayLoad(base + 2u));
    return result;
}
float ShadowRayScalar(uint index)
{
    uint4 value = ShadowRayLoad(ShadowRayLoad(ShadowRayOffsetsHeader).w + index / ShadowRayScalarLanes);
    return asfloat(value)[index % ShadowRayScalarLanes];
}
float ShadowRayReadCoverage(uint4 map, float2 uv)
{
    if (!map.w)
    {
        return 1;
    }
    float2 p = frac(float2(uv.x, -uv.y)) * float2(map.yz) - ShadowRayHalfPixel;
    uint x = p.x < 0 ? map.y - 1 : uint(floor(p.x)), y = p.y < 0 ? map.z - 1 : uint(floor(p.y));
    uint nextX = x + 1 == map.y ? 0 : x + 1, nextY = y + 1 == map.z ? 0 : y + 1;
    float upper = lerp(ShadowRayScalar(map.x + y * map.y + x), ShadowRayScalar(map.x + y * map.y + nextX), frac(p.x));
    float lower =
        lerp(ShadowRayScalar(map.x + nextY * map.y + x), ShadowRayScalar(map.x + nextY * map.y + nextX), frac(p.x));
    return lerp(upper, lower, frac(p.y));
}
bool ShadowRayInBounds(ShadowRayNode node, float3 origin, float3 ray, float limit)
{
    float nearDistance = 0, farDistance = limit;
    [unroll] for (uint dimension = 0; dimension < 3; ++dimension)
    {
        if (ray[dimension] == 0)
        {
            if (origin[dimension] < node.Lower[dimension] || origin[dimension] > node.Upper[dimension])
            {
                return false;
            }
            continue;
        }
        float first = (node.Lower[dimension] - origin[dimension]) / ray[dimension];
        float last = (node.Upper[dimension] - origin[dimension]) / ray[dimension];
        nearDistance = max(nearDistance, min(first, last));
        farDistance = min(farDistance, max(first, last));
        if (nearDistance > farDistance)
        {
            return false;
        }
    }
    return true;
}
float ShadowRayEdgeFunction(float2 first, float2 second)
{
    precise float positive = first.x * second.y, negative = first.y * second.x;
    precise float signedArea = positive - negative;
    return abs(signedArea) <= ShadowRayEdgeRoundoff * (abs(positive) + abs(negative)) ? 0 : signedArea;
}
bool ShadowRayHitTriangle(ShadowRayTriangle primitive, float3 origin, float3 ray, float limit, out float3 barycentric)
{
    barycentric = 0;
    uint major = abs(ray.x) > abs(ray.y) ? 0 : 1;
    if (abs(ray.z) > abs(ray[major]))
    {
        major = 2;
    }
    uint horizontal = (major + 1) % 3, vertical = (horizontal + 1) % 3;
    float3 first = primitive.P0.xyz - origin, second = primitive.P1.xyz - origin, third = primitive.P2.xyz - origin;
    float2 slope = float2(ray[horizontal], ray[vertical]) / ray[major];
    precise float2 a = float2(first[horizontal], first[vertical]) - slope * first[major];
    precise float2 b = float2(second[horizontal], second[vertical]) - slope * second[major];
    precise float2 c = float2(third[horizontal], third[vertical]) - slope * third[major];
    float3 area = float3(ShadowRayEdgeFunction(b, c), ShadowRayEdgeFunction(c, a), ShadowRayEdgeFunction(a, b));
    if (any(area < 0) && any(area > 0))
    {
        return false;
    }
    float determinant = area.x + area.y + area.z;
    if (determinant == 0)
    {
        return false;
    }
    float distance = dot(area, float3(first[major], second[major], third[major])) / (determinant * ray[major]);
    if (!(distance > 0 && distance <= limit))
    {
        return false;
    }
    barycentric = area / determinant;
    return true;
}
bool ShadowRayAnyAcceptedHit(float3 origin, float3 ray, float limit)
{
    bool blocked = false;
    uint address = 0;
    [loop] while (address < ShadowRayLoad(0u).y && !blocked)
    {
        ShadowRayNode node = ShadowRayReadNode(address);
        if (!ShadowRayInBounds(node, origin, ray, limit))
        {
            address = node.Link.w;
            continue;
        }
        if (!node.Link.z)
        {
            address = node.Link.x;
            continue;
        }
        [loop] for (uint local = 0; local < node.Link.z && !blocked; ++local)
        {
            ShadowRayTriangle primitive = ShadowRayReadTriangle(node.Link.y + local);
            if ((primitive.Identity.w & ShadowRayCasterFlag) == 0u)
            {
                continue;
            }
            float3 barycentric;
            if (!ShadowRayHitTriangle(primitive, origin, ray, limit, barycentric))
            {
                continue;
            }
            ShadowRayMaterial material = ShadowRayReadMaterial(primitive.Identity.x);
            if (material.Alpha.y <= 0)
            {
                blocked = true;
                break;
            }
            float2 uv = barycentric.x * primitive.UV01.xy + barycentric.y * primitive.UV01.zw +
                        barycentric.z * primitive.UV2.xy;
            float alpha = dot(barycentric, float3(primitive.P0.w, primitive.P1.w, primitive.P2.w)) * material.Alpha.x;
            alpha *= ShadowRayReadCoverage(material.Diffuse, uv) * ShadowRayReadCoverage(material.Opacity, uv);
            if (saturate(alpha) >= material.Alpha.y)
            {
                blocked = true;
                break;
            }
        }
        address = node.Link.w;
    }
    return blocked;
}
static const float ShadowRayNormalFloor = 1e-12, ShadowRayOriginRoundoff = 8.0 * 1.1920928955078125e-7;
bool ShadowRayEnabled()
{
    return ShadowRayLoad(ShadowRayCountsHeader).x != 0u && ShadowRayLoad(ShadowRayLightHeader).y == ShadowRayImageABI;
}
float ShadowRayVisibility(float3 position, float3 normal, float3 towardLight)
{
    if (!ShadowRayEnabled())
    {
        return 1.0;
    }
    float4 parameters = asfloat(ShadowRayLoad(ShadowRayTraceHeader));
    float scale = max(abs(towardLight.x), max(abs(towardLight.y), abs(towardLight.z)));
    if (!(scale > 0.0) || !(all(isfinite(float4(position, scale)))))
    {
        return 1.0;
    }
    float3 scaled = towardLight / scale;
    float magnitude = length(scaled);
    float3 direction = scaled / magnitude;
    bool finiteEmitter = ShadowRayLoad(ShadowRayLightHeader).x != 0u;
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
    float visibility = 1.0;
    if (ShadowRayAnyAcceptedHit(origin, direction, limit))
    {
        visibility = 0.0;
    }
    return visibility;
}

#endif // EVANS_DX12_SHADOW_RAY_QUERY
