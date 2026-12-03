#ifndef EVANS_VULKAN_SCENE_RAY_QUERY
#define EVANS_VULKAN_SCENE_RAY_QUERY

bool BoundsHit(BvhNode node, vec3 origin, vec3 direction, float limit)
{
    float enter = 0.0, leave = limit;
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        if (direction[axis] == 0.0)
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
float Edge(vec2 a, vec2 b)
{
    precise float positive = a.x * b.y, negative = a.y * b.x;
    precise float edge = positive - negative;
    return abs(edge) <= EdgeUncertainty * (abs(positive) + abs(negative)) ? 0.0 : edge;
}
bool Intersect(Triangle triangle, vec3 origin, vec3 direction, float limit, out float distance, out vec3 barycentric)
{
    distance = 0.0;
    barycentric = vec3(0.0);
    uint z = abs(direction.x) > abs(direction.y) ? 0u : 1u;
    if (abs(direction.z) > abs(direction[z]))
    {
        z = 2u;
    }
    uint x = (z + 1u) % 3u, y = (x + 1u) % 3u;
    vec3 a = triangle.A.xyz - origin, b = triangle.B.xyz - origin, c = triangle.C.xyz - origin;
    vec2 shear = vec2(direction[x], direction[y]) / direction[z];
    precise vec2 pa = vec2(a[x], a[y]) - a[z] * shear, pb = vec2(b[x], b[y]) - b[z] * shear,
                 pc = vec2(c[x], c[y]) - c[z] * shear;
    vec3 edge = vec3(Edge(pb, pc), Edge(pc, pa), Edge(pa, pb));
    if (any(lessThan(edge, vec3(0.0))) && any(greaterThan(edge, vec3(0.0))))
    {
        return false;
    }
    float area = edge.x + edge.y + edge.z;
    if (area == 0.0)
    {
        return false;
    }
    distance = dot(edge, vec3(a[z], b[z], c[z])) / (area * direction[z]);
    if (!(distance > 0.0 && distance <= limit))
    {
        return false;
    }
    barycentric = edge / area;
    return true;
}
struct Hit
{
    uint Index;
    float Distance;
    vec3 Weights;
};
bool TraceScene(vec3 origin, vec3 direction, float limit, bool shadow, out Hit closest)
{
    closest = Hit(0u, limit, vec3(0.0));
    uint nodeIndex = 0u;
    bool found = false;
    while (nodeIndex < Frame.SceneCounts.x)
    {
        BvhNode node = Nodes[nodeIndex];
        if (!BoundsHit(node, origin, direction, closest.Distance))
        {
            nodeIndex = node.Links.w;
            continue;
        }
        if (node.Links.z == 0u)
        {
            nodeIndex = node.Links.x;
            continue;
        }
        for (uint offset = 0u; offset < node.Links.z; ++offset)
        {
            uint index = node.Links.y + offset;
            Triangle triangle = Triangles[index];
            if (shadow && (triangle.Metadata.w & ShadowCaster) == 0u)
            {
                continue;
            }
            float distance;
            vec3 weights;
            if (!Intersect(triangle, origin, direction, closest.Distance, distance, weights))
            {
                continue;
            }
            CutoutMaterial material = Cutouts[triangle.Metadata.x];
#ifdef EVANS_TRACE_SHADOW_COVERAGE
            if (shadow || material.Coverage.y > 0.0)
#else
            if (material.Coverage.y > 0.0)
#endif
            {
                vec2 uv = triangle.UVAB.xy * weights.x + triangle.UVAB.zw * weights.y + triangle.UVC.xy * weights.z;
                float coverage =
                    clamp(dot(weights, vec3(triangle.A.w, triangle.B.w, triangle.C.w)) * material.Coverage.x *
                              Alpha(material.Diffuse, uv) * Alpha(material.Opacity, uv),
                          0.0, 1.0);
#ifdef EVANS_TRACE_SHADOW_COVERAGE
                if (coverage < material.Coverage.y || (shadow && coverage <= 0.0))
                {
                    continue;
                }
#else
                if (coverage < material.Coverage.y)
                {
                    continue;
                }
#endif
            }
            closest = Hit(index, distance, weights);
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

#endif // EVANS_VULKAN_SCENE_RAY_QUERY
