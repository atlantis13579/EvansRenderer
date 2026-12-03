#ifndef EVANS_METAL_SCENE_RAY_QUERY
#define EVANS_METAL_SCENE_RAY_QUERY

bool IntersectBounds(BvhNode node, float3 origin, float3 direction, float maximum)
{
    float enter = 0, leave = maximum;
    for (uint axis = 0; axis < 3; ++axis)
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
float Edge(float2 a, float2 b)
{
    float forward = a.x * b.y, backward = a.y * b.x, edge = forward - backward;
    return abs(edge) <= EdgeError * (abs(forward) + abs(backward)) ? 0 : edge;
}
bool IntersectTriangle(Triangle triangle, float3 origin, float3 direction, float maximum, thread float& distance,
                       thread float3& weights)
{
    distance = 0;
    weights = 0;
    uint z = abs(direction.x) > abs(direction.y) ? 0 : 1;
    if (abs(direction.z) > abs(direction[z]))
    {
        z = 2;
    }
    uint x = (z + 1) % 3, y = (x + 1) % 3;
    float3 a = triangle.A.xyz - origin, b = triangle.B.xyz - origin, c = triangle.C.xyz - origin;
    float2 shear = float2(direction[x], direction[y]) / direction[z];
    float2 pa = float2(a[x], a[y]) - a[z] * shear, pb = float2(b[x], b[y]) - b[z] * shear,
           pc = float2(c[x], c[y]) - c[z] * shear;
    float3 edges = float3(Edge(pb, pc), Edge(pc, pa), Edge(pa, pb));
    if (any(edges < 0) && any(edges > 0))
    {
        return false;
    }
    float determinant = edges.x + edges.y + edges.z;
    if (determinant == 0)
    {
        return false;
    }
    distance = dot(edges, float3(a[z], b[z], c[z])) / (determinant * direction[z]);
    if (!(distance > 0 && distance <= maximum))
    {
        return false;
    }
    weights = edges / determinant;
    return true;
}
struct Hit
{
    uint Index;
    float Distance;
    float3 Weights;
};
bool TraceScene(float3 origin, float3 direction, float maximum, bool shadow, thread const RayContext& context,
                thread Hit& hit)
{
    hit = {0, maximum, float3(0)};
    uint cursor = 0;
    bool found = false;
    while (cursor < context.Frame->SceneCounts.x)
    {
        BvhNode node = context.Nodes[cursor];
        if (!IntersectBounds(node, origin, direction, hit.Distance))
        {
            cursor = node.Links.w;
            continue;
        }
        if (!node.Links.z)
        {
            cursor = node.Links.x;
            continue;
        }
        for (uint offset = 0; offset < node.Links.z; ++offset)
        {
            uint index = node.Links.y + offset;
            Triangle triangle = context.Triangles[index];
            if (shadow && !(triangle.Metadata.w & CasterFlag))
            {
                continue;
            }
            float distance;
            float3 weights;
            if (!IntersectTriangle(triangle, origin, direction, hit.Distance, distance, weights))
            {
                continue;
            }
            CoverageMaterial material = context.Coverage[triangle.Metadata.x];
#ifdef EVANS_TRACE_SHADOW_COVERAGE
            if (shadow || material.Coverage.y > 0.0)
#else
            if (material.Coverage.y > 0.0)
#endif
            {
                float2 uv = triangle.UVAB.xy * weights.x + triangle.UVAB.zw * weights.y + triangle.UVC.xy * weights.z;
                float alpha =
                    saturate(dot(weights, float3(triangle.A.w, triangle.B.w, triangle.C.w)) * material.Coverage.x *
                             SampleAlpha(material.Diffuse, uv, context) * SampleAlpha(material.Opacity, uv, context));
#ifdef EVANS_TRACE_SHADOW_COVERAGE
                if (alpha < material.Coverage.y || (shadow && alpha <= 0.0))
                {
                    continue;
                }
#else
                if (alpha < material.Coverage.y)
                {
                    continue;
                }
#endif
            }
            hit = {index, distance, weights};
            found = true;
            if (shadow)
            {
                return true;
            }
        }
        cursor = node.Links.w;
    }
    return found;
}

#endif // EVANS_METAL_SCENE_RAY_QUERY
