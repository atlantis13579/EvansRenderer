#ifndef EVANS_OPENGLES_SCENE_RAY_QUERY
#define EVANS_OPENGLES_SCENE_RAY_QUERY

bool IntersectBounds(NodeData node, vec3 origin, vec3 ray, float maximum)
{
    float enter = 0.0, leave = maximum;
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        if (ray[axis] == 0.0)
        {
            if (origin[axis] < node.Lower[axis] || origin[axis] > node.Upper[axis])
            {
                return false;
            }
        }
        else
        {
            float lower = (node.Lower[axis] - origin[axis]) / ray[axis],
                  upper = (node.Upper[axis] - origin[axis]) / ray[axis];
            enter = max(enter, min(lower, upper));
            leave = min(leave, max(lower, upper));
            if (enter > leave)
            {
                return false;
            }
        }
    }
    return true;
}
float Edge(vec2 a, vec2 b)
{
    // ES 3.1 has no core precise qualifier. The conservative band handles the
    // two products' FP32 uncertainty, including drivers that contract them.
    float positive = a.x * b.y, negative = a.y * b.x, edge = positive - negative;
    return abs(edge) <= EdgeError * (abs(positive) + abs(negative)) ? 0.0 : edge;
}
bool IntersectTriangle(PrimitiveData triangle, vec3 origin, vec3 ray, float maximum, out float distance,
                       out vec3 weights)
{
    distance = 0.0;
    weights = vec3(0.0);
    uint z = abs(ray.x) > abs(ray.y) ? 0u : 1u;
    if (abs(ray.z) > abs(ray[z]))
    {
        z = 2u;
    }
    uint x = (z + 1u) % 3u, y = (x + 1u) % 3u;
    vec3 a = triangle.A.xyz - origin, b = triangle.B.xyz - origin, c = triangle.C.xyz - origin;
    vec2 shear = vec2(ray[x], ray[y]) / ray[z];
    vec2 pa = vec2(a[x], a[y]) - shear * a[z], pb = vec2(b[x], b[y]) - shear * b[z],
         pc = vec2(c[x], c[y]) - shear * c[z];
    vec3 edges = vec3(Edge(pb, pc), Edge(pc, pa), Edge(pa, pb));
    if (any(lessThan(edges, vec3(0.0))) && any(greaterThan(edges, vec3(0.0))))
    {
        return false;
    }
    float determinant = edges.x + edges.y + edges.z;
    if (determinant == 0.0)
    {
        return false;
    }
    distance = dot(edges, vec3(a[z], b[z], c[z])) / (determinant * ray[z]);
    if (!(distance > 0.0 && distance <= maximum))
    {
        return false;
    }
    weights = edges / determinant;
    return true;
}
struct RayHit
{
    uint Index;
    float Distance;
    vec3 Weights;
};
bool TraceGeometry(vec3 origin, vec3 ray, float maximum, bool shadow, out RayHit hit)
{
    hit = RayHit(0u, maximum, vec3(0.0));
    uint cursor = 0u;
    bool found = false;
    while (cursor < GeometryCounts.x)
    {
        NodeData node = ReadNode(cursor);
        if (!IntersectBounds(node, origin, ray, hit.Distance))
        {
            cursor = node.Link.w;
            continue;
        }
        if (node.Link.z == 0u)
        {
            cursor = node.Link.x;
            continue;
        }
        for (uint offset = 0u; offset < node.Link.z; ++offset)
        {
            uint index = node.Link.y + offset;
            PrimitiveData triangle = ReadPrimitive(index);
            if (shadow && (triangle.Identity.w & CasterFlag) == 0u)
            {
                continue;
            }
            float distance;
            vec3 weights;
            if (!IntersectTriangle(triangle, origin, ray, hit.Distance, distance, weights))
            {
                continue;
            }
            CoverageData material = ReadCoverage(triangle.Identity.x);
#ifdef EVANS_TRACE_SHADOW_COVERAGE
            if (shadow || material.Factor.y > 0.0)
#else
            if (material.Factor.y > 0.0)
#endif
            {
                vec2 uv = triangle.UVAB.xy * weights.x + triangle.UVAB.zw * weights.y + triangle.UVC.xy * weights.z;
                float alpha = clamp(dot(weights, vec3(triangle.A.w, triangle.B.w, triangle.C.w)) * material.Factor.x *
                                        SampleAlpha(material.Diffuse, uv) * SampleAlpha(material.Opacity, uv),
                                    0.0, 1.0);
#ifdef EVANS_TRACE_SHADOW_COVERAGE
                if (alpha < material.Factor.y || (shadow && alpha <= 0.0))
                {
                    continue;
                }
#else
                if (alpha < material.Factor.y)
                {
                    continue;
                }
#endif
            }
            hit = RayHit(index, distance, weights);
            found = true;
            if (shadow)
            {
                return true;
            }
        }
        cursor = node.Link.w;
    }
    return found;
}

#endif // EVANS_OPENGLES_SCENE_RAY_QUERY
