#version 310 es
precision highp float;
precision highp int;
struct VolumeHistoryPixel
{
    vec4 Radiance, Normal;
};
struct VolumeHistoryFrame
{
    mat4 Inverse, PreviousInverse;
    vec4 PreviousPlane;
    uvec4 Extent;
    vec4 Temporal, Jitter, Filter;
    mat4 PreviousProjection;
};
#define CTX
#define ARGS
#define MUL(m, v) (transpose(m) * (v))
layout(std140, binding = 0) uniform Parameters
{
    VolumeHistoryFrame F;
};
layout(std430, binding = 0) readonly buffer InputHistory
{
    VolumeHistoryPixel History[];
};
vec3 VolumeIntegral(vec3 sigma, float distance)
{
    vec3 integral = (1.0 - exp(-min(sigma * distance, vec3(80.0)))) / max(sigma, vec3(1e-10));
    return vec3(sigma.x > 1e-6 ? integral.x : distance, sigma.y > 1e-6 ? integral.y : distance,
                sigma.z > 1e-6 ? integral.z : distance);
}
#if defined(EVANS_DENOISE_COMPOSITE)
#ifdef EVANS_VERTEX_STAGE
void main()
{
    uint id = uint(gl_VertexID);
    vec2 p = vec2((id << 1u) & 2u, id & 2u);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
#else
layout(location = 0) out vec4 OutColor;
vec4 VolumeOutput(uvec2 p)
{

    uint height = uint(F.Filter.z);
    bool transmission = p.y >= height;
    VolumeHistoryPixel value = History[(p.y % height) * F.Extent.x + p.x];
    vec3 t = exp(-min(value.Normal.rgb * value.Normal.w, vec3(80.0)));
    vec3 s = value.Radiance.rgb * VolumeIntegral(value.Normal.rgb, value.Normal.w);
    return transmission ? vec4(t, 1.0) : vec4(s, F.PreviousPlane.y > 1.0 ? 1.0 : t.x);
}
void main()
{
    uvec2 p = uvec2(gl_FragCoord.xy);
    p.y = (p.y / uint(F.Filter.z)) * uint(F.Filter.z) + uint(F.Filter.z) - 1u - (p.y % uint(F.Filter.z));
    OutColor = VolumeOutput(p);
}
#endif
#else
uniform highp sampler2D Source;
layout(std430, binding = 1) writeonly buffer OutputHistory
{
    VolumeHistoryPixel Output[];
};
ivec2 VolumeAddress(uvec2 p)
{
    return ivec2(p.x, (p.y / uint(F.Filter.z)) * uint(F.Filter.z) + uint(F.Filter.z) - 1u - (p.y % uint(F.Filter.z)));
}
#define READ_SOURCE(p) texelFetch(Source, VolumeAddress(p), 0)

// Reproject local transport coefficients before the front-to-back prefix scan.
// Normalize out slice length so camera motion cannot blend unequal optical paths.
bool VolumeFinite(vec4 value)
{
    return !any(isnan(value)) && !any(isinf(value));
}
vec3 VolumePosition(vec2 uv, float depth, bool previous CTX)
{
    vec4 clip = vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), depth, 1.0);
    vec4 world = previous ? MUL(F.PreviousInverse, clip) : MUL(F.Inverse, clip);
    return world.xyz / (abs(world.w) > 1e-8 ? world.w : 1e-8);
}
VolumeHistoryPixel VolumeCurrent(uvec2 pixel CTX)
{
    uint width = uint(F.Filter.y), height = uint(F.Filter.z);
    vec2 uv = (vec2(pixel.x % width, pixel.y) + 0.5) / F.Filter.yz;
    vec3 a = VolumePosition(uv, 0.0, false ARGS), b = VolumePosition(uv, 1.0, false ARGS);
    float distance = max(min(length(b - a), F.Filter.w) / F.PreviousPlane.x, 1e-6);
    vec4 value = READ_SOURCE(pixel);
    vec3 transmission = F.PreviousPlane.y > 1.0 ? READ_SOURCE(pixel + uvec2(0u, height)).rgb : value.aaa;
    transmission = clamp(transmission, vec3(1e-30), vec3(1.0));
    vec3 sigma = -log(transmission) / distance;
    vec3 source = max(value.rgb, vec3(0.0)) / max(VolumeIntegral(sigma, distance), vec3(1e-10));
    VolumeHistoryPixel result;
    result.Radiance = vec4(min(source, vec3(1e20)), 1.0);
    result.Normal = vec4(sigma, distance);
    return result;
}
VolumeHistoryPixel VolumeResolve(uint index CTX)
{
    uvec2 pixel = uvec2(index % F.Extent.x, index / F.Extent.x);
    VolumeHistoryPixel current = VolumeCurrent(pixel ARGS);
    if (F.Jitter.z <= 0.0 || !VolumeFinite(current.Radiance))
    {
        return current;
    }
    uint width = uint(F.Filter.y), height = uint(F.Filter.z), slice = pixel.x / width;
    vec2 uv = (vec2(pixel.x % width, pixel.y) + 0.5) / F.Filter.yz;
    vec3 start = VolumePosition(uv, 0.0, false ARGS), farPoint = VolumePosition(uv, 1.0, false ARGS);
    vec3 ray = farPoint - start;
    float span = max(length(ray), 1e-8);
    vec3 world = start + ray * (min(span, F.Filter.w) * (float(slice) + 0.5) / (F.PreviousPlane.x * span));
    vec4 clip = MUL(F.PreviousProjection, vec4(world, 1.0));
    if (!VolumeFinite(clip) || clip.w <= 1e-8)
    {
        return current;
    }
    vec2 previousUV = clip.xy / clip.w * vec2(0.5, -0.5) + 0.5;
    if (any(lessThan(previousUV, vec2(0.0))) || any(greaterThan(previousUV, vec2(1.0))))
    {
        return current;
    }
    vec3 previousStart = VolumePosition(previousUV, 0.0, true ARGS),
         previousRay = VolumePosition(previousUV, 1.0, true ARGS) - previousStart;
    float lengthPrevious = max(length(previousRay), 1e-8);
    float distance = dot(world - previousStart, previousRay / lengthPrevious);
    vec3 cell = vec3(previousUV * F.Filter.yz, distance / min(lengthPrevious, F.Filter.w) * F.PreviousPlane.x) - 0.5;
    ivec3 base = ivec3(floor(cell));
    vec3 fracttion = fract(cell);
    vec3 radiance = vec3(0.0), sigma = vec3(0.0);
    float age = 0.0, total = 0.0;
    for (uint tap = 0u; tap < 8u; ++tap)
    {
        uvec3 bit = uvec3(tap & 1u, (tap >> 1u) & 1u, tap >> 2u);
        ivec3 q = base + ivec3(bit);
        if (any(lessThan(q, ivec3(0))) || q.x >= int(width) || q.y >= int(height) || q.z >= int(F.PreviousPlane.x))
        {
            continue;
        }
        VolumeHistoryPixel old = History[uint(q.y) * F.Extent.x + uint(q.z) * width + uint(q.x)];
        if (!VolumeFinite(old.Radiance) || !VolumeFinite(old.Normal) || old.Radiance.w < 1.0 || old.Radiance.w > 32.0)
        {
            continue;
        }
        vec3 w = vec3(bit.x != 0u ? fracttion.x : 1.0 - fracttion.x, bit.y != 0u ? fracttion.y : 1.0 - fracttion.y,
                      bit.z != 0u ? fracttion.z : 1.0 - fracttion.z);
        float difference = length(old.Normal.rgb - current.Normal.rgb) / (0.001 + length(current.Normal.rgb));
        float weight = w.x * w.y * w.z * exp(-4.0 * difference);
        radiance += old.Radiance.rgb * weight;
        sigma += old.Normal.rgb * weight;
        age += old.Radiance.w * weight;
        total += weight;
    }
    if (total < 0.01)
    {
        return current;
    }
    radiance /= total;
    sigma /= total;
    age /= total;
    vec3 low = current.Radiance.rgb, high = low;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            ivec2 cellXY = clamp(ivec2(pixel.x % width, pixel.y) + ivec2(x, y), ivec2(0), ivec2(width, height) - 1);
            VolumeHistoryPixel neighbor = VolumeCurrent(uvec2(uint(cellXY.x) + slice * width, uint(cellXY.y)) ARGS);
            low = min(low, neighbor.Radiance.rgb);
            high = max(high, neighbor.Radiance.rgb);
        }
    }
    vec3 allowance = (high - low) * 0.1 + vec3(0.001);
    float blend = min(F.PreviousPlane.z, 1.0 - 1.0 / (min(age, 31.0) + 1.0)) * min(total, 1.0);
    current.Radiance.rgb = mix(current.Radiance.rgb, clamp(radiance, low - allowance, high + allowance), blend);
    current.Normal.rgb = mix(current.Normal.rgb, sigma, blend);
    current.Radiance.w = min(age + 1.0, 32.0);
    return current;
}
layout(local_size_x = 64) in;
void main()
{
    uint index = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * F.Extent.w;
    if (index < F.Extent.z)
    {
        Output[index] = VolumeResolve(index);
    }
}
#endif
