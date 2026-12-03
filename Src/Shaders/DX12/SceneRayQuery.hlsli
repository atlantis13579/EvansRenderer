#ifndef EVANS_DX12_SCENE_RAY_QUERY
#define EVANS_DX12_SCENE_RAY_QUERY

bool Box(Node node, float3 origin, float3 ray, float limit)
{
    float nearDistance = 0, farDistance = limit;
    [unroll] for (uint axis = 0; axis < 3; ++axis)
    {
        if (ray[axis] == 0)
        {
            if (origin[axis] < node.Lower[axis] || origin[axis] > node.Upper[axis])
            {
                return false;
            }
        }
        else
        {
            float a = (node.Lower[axis] - origin[axis]) / ray[axis], b = (node.Upper[axis] - origin[axis]) / ray[axis];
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
float Edge(float2 a, float2 b)
{
    precise float x = a.x * b.y, y = a.y * b.x;
    precise float e = x - y;
    return abs(e) <= EdgeError * (abs(x) + abs(y)) ? 0 : e;
}
bool Intersect(Triangle tri, float3 origin, float3 ray, float limit, out float distance, out float3 weights)
{
    distance = 0;
    weights = 0;
    uint z = abs(ray.x) > abs(ray.y) ? 0 : 1;
    if (abs(ray.z) > abs(ray[z]))
    {
        z = 2;
    }
    uint x = (z + 1) % 3, y = (x + 1) % 3;
    float3 a = tri.A.xyz - origin, b = tri.B.xyz - origin, c = tri.C.xyz - origin;
    float2 shear = float2(ray[x], ray[y]) / ray[z];
    precise float2 pa = float2(a[x], a[y]) - shear * a[z], pb = float2(b[x], b[y]) - shear * b[z],
                   pc = float2(c[x], c[y]) - shear * c[z];
    float3 e = float3(Edge(pb, pc), Edge(pc, pa), Edge(pa, pb));
    if (any(e < 0) && any(e > 0))
    {
        return false;
    }
    float determinant = e.x + e.y + e.z;
    if (determinant == 0)
    {
        return false;
    }
    distance = dot(e, float3(a[z], b[z], c[z])) / (determinant * ray[z]);
    if (!(distance > 0 && distance <= limit))
    {
        return false;
    }
    weights = e / determinant;
    return true;
}
struct Hit
{
    uint Index;
    float Distance;
    float3 Weights;
};
bool TraceScene(float3 origin, float3 ray, float limit, bool shadow, out Hit hit)
{
    hit.Index = 0;
    hit.Distance = limit;
    hit.Weights = 0;
    bool found = false;
    uint nodeIndex = 0;
    [loop] while (nodeIndex < SceneCounts.x)
    {
        Node node = Nodes[nodeIndex];
        if (!Box(node, origin, ray, hit.Distance))
        {
            nodeIndex = node.Links.w;
            continue;
        }
        if (!node.Links.z)
        {
            nodeIndex = node.Links.x;
            continue;
        }
        [loop] for (uint offset = 0; offset < node.Links.z; ++offset)
        {
            uint index = node.Links.y + offset;
            Triangle tri = Triangles[index];
            float distance;
            float3 weights;
            if (shadow && !(tri.Metadata.w & ShadowCaster))
            {
                continue;
            }
            if (!Intersect(tri, origin, ray, hit.Distance, distance, weights))
            {
                continue;
            }
            CoverageMaterial material = CoverageMaterials[tri.Metadata.x];
#ifdef EVANS_TRACE_SHADOW_COVERAGE
            if (shadow || material.Alpha.y > 0.0)
#else
            if (material.Alpha.y > 0.0)
#endif
            {
                float2 uv = tri.UVAB.xy * weights.x + tri.UVAB.zw * weights.y + tri.UVC.xy * weights.z;
                float coverage = saturate(dot(weights, float3(tri.A.w, tri.B.w, tri.C.w)) * material.Alpha.x *
                                          Alpha(material.Diffuse, uv) * Alpha(material.Opacity, uv));
#ifdef EVANS_TRACE_SHADOW_COVERAGE
                if (coverage < material.Alpha.y || (shadow && coverage <= 0.0))
                {
                    continue;
                }
#else
                if (coverage < material.Alpha.y)
                {
                    continue;
                }
#endif
            }
            hit.Index = index;
            hit.Distance = distance;
            hit.Weights = weights;
            found = true;
            if (shadow)
            {
                return true;
            }
        }
        nodeIndex = node.Links.w;
    }
    return found;
}

#endif // EVANS_DX12_SCENE_RAY_QUERY
