#ifndef EVANS_DX11_SHADOW_RAY_QUERY
#define EVANS_DX11_SHADOW_RAY_QUERY

// DX11 world-space shadow queries. Woop, Benthin and Wald, JCGT 2013.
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
static const float ShadowRayPixelCenter = 0.5;
static const float ShadowRayFloatEpsilon = 1.1920928955078125e-7;
static const float ShadowRayEdgeError = (3 * ShadowRayFloatEpsilon) / (1 - 3 * ShadowRayFloatEpsilon);
ShadowRayNode ShadowRayReadNode(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).x + index * ShadowRayNodeSize;
    ShadowRayNode result;
    result.Minimum = asfloat(ShadowRayLoad(base));
    result.Maximum = asfloat(ShadowRayLoad(base + 1u));
    result.Links = ShadowRayLoad(base + 2u);
    return result;
}
ShadowRayTriangle ShadowRayReadTriangle(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).y + index * ShadowRayTriangleSize;
    ShadowRayTriangle result;
    result.A = asfloat(ShadowRayLoad(base));
    result.B = asfloat(ShadowRayLoad(base + 1u));
    result.C = asfloat(ShadowRayLoad(base + 2u));
    result.UVAB = asfloat(ShadowRayLoad(base + 3u));
    result.UVC = asfloat(ShadowRayLoad(base + 4u));
    result.Metadata = ShadowRayLoad(base + 5u);
    return result;
}
ShadowRayMaterial ShadowRayReadMaterial(uint index)
{
    uint base = ShadowRayLoad(ShadowRayOffsetsHeader).z + index * ShadowRayMaterialSize;
    ShadowRayMaterial result;
    result.DiffuseAlpha = ShadowRayLoad(base);
    result.OpacityRed = ShadowRayLoad(base + 1u);
    result.Coverage = asfloat(ShadowRayLoad(base + 2u));
    return result;
}
float ShadowRayScalar(uint index)
{
    uint4 value = ShadowRayLoad(ShadowRayLoad(ShadowRayOffsetsHeader).w + index / ShadowRayScalarLanes);
    return asfloat(value)[index % ShadowRayScalarLanes];
}
float ShadowRayCoverage(uint4 image, float2 uv)
{
    if (image.w == 0)
    {
        return 1;
    }
    float2 texel = frac(float2(uv.x, -uv.y)) * float2(image.yz) - ShadowRayPixelCenter;
    uint2 a = uint2(texel.x < 0 ? image.y - 1 : uint(floor(texel.x)), texel.y < 0 ? image.z - 1 : uint(floor(texel.y)));
    uint2 b = uint2(a.x + 1 == image.y ? 0 : a.x + 1, a.y + 1 == image.z ? 0 : a.y + 1);
    float2 weight = frac(texel);
    float top =
        lerp(ShadowRayScalar(image.x + a.y * image.y + a.x), ShadowRayScalar(image.x + a.y * image.y + b.x), weight.x);
    float bottom =
        lerp(ShadowRayScalar(image.x + b.y * image.y + a.x), ShadowRayScalar(image.x + b.y * image.y + b.x), weight.x);
    return lerp(top, bottom, weight.y);
}
bool ShadowRayBoxHit(ShadowRayNode node, float3 origin, float3 direction, float radius)
{
    float enter = 0, leave = radius;
    [unroll] for (uint axis = 0; axis < 3; ++axis)
    {
        if (direction[axis] == 0)
        {
            if (origin[axis] < node.Minimum[axis] || origin[axis] > node.Maximum[axis])
            {
                return false;
            }
        }
        else
        {
            float a = (node.Minimum[axis] - origin[axis]) / direction[axis],
                  b = (node.Maximum[axis] - origin[axis]) / direction[axis];
            enter = max(enter, min(a, b));
            leave = min(leave, max(a, b));
            if (enter > leave)
            {
                return false;
            }
        }
    }
    return true;
}
float ShadowRayEdge(float2 a, float2 b)
{
    precise float forward = a.x * b.y, backward = a.y * b.x;
    precise float value = forward - backward;
    return abs(value) <= ShadowRayEdgeError * (abs(forward) + abs(backward)) ? 0 : value;
}
bool ShadowRayTriangleHit(ShadowRayTriangle primitive, float3 origin, float3 direction, float radius,
                          out float3 weights)
{
    weights = 0;
    uint z = abs(direction.x) > abs(direction.y) ? 0 : 1;
    if (abs(direction.z) > abs(direction[z]))
    {
        z = 2;
    }
    uint x = (z + 1) % 3, y = (x + 1) % 3;
    float3 a = primitive.A.xyz - origin, b = primitive.B.xyz - origin, c = primitive.C.xyz - origin;
    float2 shear = float2(direction[x], direction[y]) / direction[z];
    precise float2 pa = float2(a[x], a[y]) - shear * a[z], pb = float2(b[x], b[y]) - shear * b[z],
                   pc = float2(c[x], c[y]) - shear * c[z];
    float3 edges = float3(ShadowRayEdge(pb, pc), ShadowRayEdge(pc, pa), ShadowRayEdge(pa, pb));
    if (any(edges < 0) && any(edges > 0))
    {
        return false;
    }
    float area = edges.x + edges.y + edges.z;
    if (area == 0)
    {
        return false;
    }
    float distance = dot(edges, float3(a[z], b[z], c[z])) / (area * direction[z]);
    if (!(distance > 0 && distance <= radius))
    {
        return false;
    }
    weights = edges / area;
    return true;
}
bool ShadowRayOccluded(float3 origin, float3 direction, float radius)
{
    bool blocked = false;
    uint nodeIndex = 0;
    [loop] while (nodeIndex < ShadowRayLoad(0u).y && !blocked)
    {
        ShadowRayNode node = ShadowRayReadNode(nodeIndex);
        if (!ShadowRayBoxHit(node, origin, direction, radius))
        {
            nodeIndex = node.Links.w;
            continue;
        }
        if (node.Links.z == 0)
        {
            nodeIndex = node.Links.x;
            continue;
        }
        [loop] for (uint index = 0; index < node.Links.z && !blocked; ++index)
        {
            ShadowRayTriangle primitive = ShadowRayReadTriangle(node.Links.y + index);
            if ((primitive.Metadata.w & ShadowRayCasterFlag) == 0u)
            {
                continue;
            }
            float3 weights;
            if (!ShadowRayTriangleHit(primitive, origin, direction, radius, weights))
            {
                continue;
            }
            ShadowRayMaterial material = ShadowRayReadMaterial(primitive.Metadata.x);
            if (material.Coverage.y <= 0)
            {
                blocked = true;
                break;
            }
            float2 uv = primitive.UVAB.xy * weights.x + primitive.UVAB.zw * weights.y + primitive.UVC.xy * weights.z;
            float alpha =
                saturate(dot(weights, float3(primitive.A.w, primitive.B.w, primitive.C.w)) * material.Coverage.x *
                         ShadowRayCoverage(material.DiffuseAlpha, uv) * ShadowRayCoverage(material.OpacityRed, uv));
            if (alpha >= material.Coverage.y)
            {
                blocked = true;
                break;
            }
        }
        nodeIndex = node.Links.w;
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
    if (ShadowRayOccluded(origin, direction, limit))
    {
        visibility = 0.0;
    }
    return visibility;
}

#endif // EVANS_DX11_SHADOW_RAY_QUERY
