#include <metal_stdlib>
using namespace metal;
struct VolumeHistoryPixel
{
    float4 Radiance, Normal;
};
struct VolumeHistoryFrame
{
    float4 Inverse[4], PreviousInverse[4];
    float4 PreviousPlane;
    uint4 Extent;
    float4 Temporal, Jitter, Filter;
    float4 PreviousProjection[4];
};

float4 VolumeMultiply(constant float4* m, float4 v)
{
    return float4(dot(m[0], v), dot(m[1], v), dot(m[2], v), dot(m[3], v));
}
#define MUL(m, v) VolumeMultiply(m, v)
#define CTX                                                                                                            \
    , constant VolumeHistoryFrame &F, texture2d<float, access::read> Source, device const VolumeHistoryPixel *History
#define ARGS , F, Source, History
#define READ_SOURCE(p) Source.read(p)
float3 VolumeIntegral(float3 sigma, float distance)
{
    float3 integral = (1.0f - exp(-min(sigma * distance, float3(80.0f)))) / max(sigma, float3(1e-10f));
    return float3(sigma.x > 1e-6f ? integral.x : distance, sigma.y > 1e-6f ? integral.y : distance,
                  sigma.z > 1e-6f ? integral.z : distance);
}

// Reproject local transport coefficients before the front-to-back prefix scan.
// Normalize out slice length so camera motion cannot blend unequal optical paths.
bool VolumeFinite(float4 value)
{
    return !any(isnan(value)) && !any(isinf(value));
}
float3 VolumePosition(float2 uv, float depth, bool previous CTX)
{
    float4 clip = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), depth, 1.0f);
    float4 world = previous ? MUL(F.PreviousInverse, clip) : MUL(F.Inverse, clip);
    return world.xyz / (abs(world.w) > 1e-8f ? world.w : 1e-8f);
}
VolumeHistoryPixel VolumeCurrent(uint2 pixel CTX)
{
    uint width = uint(F.Filter.y), height = uint(F.Filter.z);
    float2 uv = (float2(pixel.x % width, pixel.y) + 0.5f) / F.Filter.yz;
    float3 a = VolumePosition(uv, 0.0f, false ARGS), b = VolumePosition(uv, 1.0f, false ARGS);
    float distance = max(min(length(b - a), F.Filter.w) / F.PreviousPlane.x, 1e-6f);
    float4 value = READ_SOURCE(pixel);
    float3 transmission = F.PreviousPlane.y > 1.0f ? READ_SOURCE(pixel + uint2(0u, height)).rgb : value.aaa;
    transmission = clamp(transmission, float3(1e-30f), float3(1.0f));
    float3 sigma = -log(transmission) / distance;
    float3 source = max(value.rgb, float3(0.0f)) / max(VolumeIntegral(sigma, distance), float3(1e-10f));
    VolumeHistoryPixel result;
    result.Radiance = float4(min(source, float3(1e20f)), 1.0f);
    result.Normal = float4(sigma, distance);
    return result;
}
VolumeHistoryPixel VolumeResolve(uint index CTX)
{
    uint2 pixel = uint2(index % F.Extent.x, index / F.Extent.x);
    VolumeHistoryPixel current = VolumeCurrent(pixel ARGS);
    if (F.Jitter.z <= 0.0f || !VolumeFinite(current.Radiance))
    {
        return current;
    }
    uint width = uint(F.Filter.y), height = uint(F.Filter.z), slice = pixel.x / width;
    float2 uv = (float2(pixel.x % width, pixel.y) + 0.5f) / F.Filter.yz;
    float3 start = VolumePosition(uv, 0.0f, false ARGS), farPoint = VolumePosition(uv, 1.0f, false ARGS);
    float3 ray = farPoint - start;
    float span = max(length(ray), 1e-8f);
    float3 world = start + ray * (min(span, F.Filter.w) * (float(slice) + 0.5f) / (F.PreviousPlane.x * span));
    float4 clip = MUL(F.PreviousProjection, float4(world, 1.0f));
    if (!VolumeFinite(clip) || clip.w <= 1e-8f)
    {
        return current;
    }
    float2 previousUV = clip.xy / clip.w * float2(0.5f, -0.5f) + 0.5f;
    if (any(previousUV < float2(0.0f)) || any(previousUV > float2(1.0f)))
    {
        return current;
    }
    float3 previousStart = VolumePosition(previousUV, 0.0f, true ARGS),
           previousRay = VolumePosition(previousUV, 1.0f, true ARGS) - previousStart;
    float lengthPrevious = max(length(previousRay), 1e-8f);
    float distance = dot(world - previousStart, previousRay / lengthPrevious);
    float3 cell =
        float3(previousUV * F.Filter.yz, distance / min(lengthPrevious, F.Filter.w) * F.PreviousPlane.x) - 0.5f;
    int3 base = int3(floor(cell));
    float3 fracttion = fract(cell);
    float3 radiance = float3(0.0f), sigma = float3(0.0f);
    float age = 0.0f, total = 0.0f;
    for (uint tap = 0u; tap < 8u; ++tap)
    {
        uint3 bit = uint3(tap & 1u, (tap >> 1u) & 1u, tap >> 2u);
        int3 q = base + int3(bit);
        if (any(q < int3(0)) || q.x >= int(width) || q.y >= int(height) || q.z >= int(F.PreviousPlane.x))
        {
            continue;
        }
        VolumeHistoryPixel old = History[uint(q.y) * F.Extent.x + uint(q.z) * width + uint(q.x)];
        if (!VolumeFinite(old.Radiance) || !VolumeFinite(old.Normal) || old.Radiance.w < 1.0f || old.Radiance.w > 32.0f)
        {
            continue;
        }
        float3 w =
            float3(bit.x != 0u ? fracttion.x : 1.0f - fracttion.x, bit.y != 0u ? fracttion.y : 1.0f - fracttion.y,
                   bit.z != 0u ? fracttion.z : 1.0f - fracttion.z);
        float difference = length(old.Normal.rgb - current.Normal.rgb) / (0.001f + length(current.Normal.rgb));
        float weight = w.x * w.y * w.z * exp(-4.0f * difference);
        radiance += old.Radiance.rgb * weight;
        sigma += old.Normal.rgb * weight;
        age += old.Radiance.w * weight;
        total += weight;
    }
    if (total < 0.01f)
    {
        return current;
    }
    radiance /= total;
    sigma /= total;
    age /= total;
    float3 low = current.Radiance.rgb, high = low;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 cellXY = clamp(int2(pixel.x % width, pixel.y) + int2(x, y), int2(0), int2(width, height) - 1);
            VolumeHistoryPixel neighbor = VolumeCurrent(uint2(uint(cellXY.x) + slice * width, uint(cellXY.y)) ARGS);
            low = min(low, neighbor.Radiance.rgb);
            high = max(high, neighbor.Radiance.rgb);
        }
    }
    float3 allowance = (high - low) * 0.1f + float3(0.001f);
    float blend = min(F.PreviousPlane.z, 1.0f - 1.0f / (min(age, 31.0f) + 1.0f)) * min(total, 1.0f);
    current.Radiance.rgb = mix(current.Radiance.rgb, clamp(radiance, low - allowance, high + allowance), blend);
    current.Normal.rgb = mix(current.Normal.rgb, sigma, blend);
    current.Radiance.w = min(age + 1.0f, 32.0f);
    return current;
}

kernel void CSMain(constant VolumeHistoryFrame& F [[buffer(0)]], device const VolumeHistoryPixel* History [[buffer(1)]],
                   device VolumeHistoryPixel* Output [[buffer(2)]],
                   texture2d<float, access::read> Source [[texture(0)]], uint3 id [[thread_position_in_grid]])
{
    uint index = id.x + id.y * F.Extent.w;
    if (index < F.Extent.z)
    {
        Output[index] = VolumeResolve(index, F, Source, History);
    }
}
struct Vertex
{
    float4 Position [[position]];
};
vertex Vertex VSMain(uint id [[vertex_id]])
{
    float2 p = float2((id << 1u) & 2u, id & 2u);
    return {float4(p * 2.0f - 1.0f, 0.0f, 1.0f)};
}
fragment float4 PSMain(Vertex input [[stage_in]], constant VolumeHistoryFrame& F [[buffer(0)]],
                       device const VolumeHistoryPixel* History [[buffer(1)]])
{
    uint2 p = uint2(input.Position.xy);

    uint height = uint(F.Filter.z);
    bool transmission = p.y >= height;
    VolumeHistoryPixel value = History[(p.y % height) * F.Extent.x + p.x];
    float3 t = exp(-min(value.Normal.rgb * value.Normal.w, float3(80.0f)));
    float3 s = value.Radiance.rgb * VolumeIntegral(value.Normal.rgb, value.Normal.w);
    return transmission ? float4(t, 1.0f) : float4(s, F.PreviousPlane.y > 1.0f ? 1.0f : t.x);
}
