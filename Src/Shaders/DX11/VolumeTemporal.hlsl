struct VolumeHistoryPixel
{
    float4 Radiance, Normal;
};
struct VolumeHistoryFrame
{
    row_major float4x4 Inverse, PreviousInverse;
    float4 PreviousPlane;
    uint4 Extent;
    float4 Temporal, Jitter, Filter;
    row_major float4x4 PreviousProjection;
};
cbuffer Parameters : register(b0)
{
    VolumeHistoryFrame F;
};
StructuredBuffer<VolumeHistoryPixel> History : register(t4);
#define CTX
#define ARGS
#define MUL(m, v) mul(m, v)
float3 VolumeIntegral(float3 sigma, float distance)
{
    float3 integral = (1.0 - exp(-min(sigma * distance, (float3)(80.0)))) / max(sigma, (float3)(1e-10));
    return float3(sigma.x > 1e-6 ? integral.x : distance, sigma.y > 1e-6 ? integral.y : distance,
                  sigma.z > 1e-6 ? integral.z : distance);
}
#if defined(EVANS_DENOISE_COMPOSITE)
struct Vertex
{
    float4 Position : SV_POSITION;
};
Vertex VSMain(uint id : SV_VertexID)
{
    Vertex v;
    float2 p = float2((id << 1u) & 2u, id & 2u);
    v.Position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return v;
}
float4 PSMain(Vertex input) : SV_TARGET
{
    uint2 p = uint2(input.Position.xy);

    uint height = uint(F.Filter.z);
    bool transmission = p.y >= height;
    VolumeHistoryPixel value = History[(p.y % height) * F.Extent.x + p.x];
    float3 t = exp(-min(value.Normal.rgb * value.Normal.w, (float3)(80.0)));
    float3 s = value.Radiance.rgb * VolumeIntegral(value.Normal.rgb, value.Normal.w);
    return transmission ? float4(t, 1.0) : float4(s, F.PreviousPlane.y > 1.0 ? 1.0 : t.x);
}
#else
Texture2D<float4> Source : register(t0);
RWStructuredBuffer<VolumeHistoryPixel> Output : register(u0);
#define READ_SOURCE(p) Source.Load(int3(p, 0))

// Reproject local transport coefficients before the front-to-back prefix scan.
// Normalize out slice length so camera motion cannot blend unequal optical paths.
bool VolumeFinite(float4 value)
{
    return all((asuint(value) & 0x7f800000u) != 0x7f800000u);
}
float3 VolumePosition(float2 uv, float depth, bool previous CTX)
{
    float4 clip = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), depth, 1.0);
    float4 world = previous ? MUL(F.PreviousInverse, clip) : MUL(F.Inverse, clip);
    return world.xyz / (abs(world.w) > 1e-8 ? world.w : 1e-8);
}
VolumeHistoryPixel VolumeCurrent(uint2 pixel CTX)
{
    uint width = uint(F.Filter.y), height = uint(F.Filter.z);
    float2 uv = (float2(pixel.x % width, pixel.y) + 0.5) / F.Filter.yz;
    float3 a = VolumePosition(uv, 0.0, false ARGS), b = VolumePosition(uv, 1.0, false ARGS);
    float distance = max(min(length(b - a), F.Filter.w) / F.PreviousPlane.x, 1e-6);
    float4 value = READ_SOURCE(pixel);
    float3 transmission = F.PreviousPlane.y > 1.0 ? READ_SOURCE(pixel + uint2(0u, height)).rgb : value.aaa;
    transmission = clamp(transmission, (float3)(1e-30), (float3)(1.0));
    float3 sigma = -log(transmission) / distance;
    float3 source = max(value.rgb, (float3)(0.0)) / max(VolumeIntegral(sigma, distance), (float3)(1e-10));
    VolumeHistoryPixel result;
    result.Radiance = float4(min(source, (float3)(1e20)), 1.0);
    result.Normal = float4(sigma, distance);
    return result;
}
VolumeHistoryPixel VolumeResolve(uint index CTX)
{
    uint2 pixel = uint2(index % F.Extent.x, index / F.Extent.x);
    VolumeHistoryPixel current = VolumeCurrent(pixel ARGS);
    if (F.Jitter.z <= 0.0 || !VolumeFinite(current.Radiance))
    {
        return current;
    }
    uint width = uint(F.Filter.y), height = uint(F.Filter.z), slice = pixel.x / width;
    float2 uv = (float2(pixel.x % width, pixel.y) + 0.5) / F.Filter.yz;
    float3 start = VolumePosition(uv, 0.0, false ARGS), farPoint = VolumePosition(uv, 1.0, false ARGS);
    float3 ray = farPoint - start;
    float span = max(length(ray), 1e-8);
    float3 world = start + ray * (min(span, F.Filter.w) * (float(slice) + 0.5) / (F.PreviousPlane.x * span));
    float4 clip = MUL(F.PreviousProjection, float4(world, 1.0));
    if (!VolumeFinite(clip) || clip.w <= 1e-8)
    {
        return current;
    }
    float2 previousUV = clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
    if (any(previousUV < (float2)(0.0)) || any(previousUV > (float2)(1.0)))
    {
        return current;
    }
    float3 previousStart = VolumePosition(previousUV, 0.0, true ARGS),
           previousRay = VolumePosition(previousUV, 1.0, true ARGS) - previousStart;
    float lengthPrevious = max(length(previousRay), 1e-8);
    float distance = dot(world - previousStart, previousRay / lengthPrevious);
    float3 cell =
        float3(previousUV * F.Filter.yz, distance / min(lengthPrevious, F.Filter.w) * F.PreviousPlane.x) - 0.5;
    int3 base = int3(floor(cell));
    float3 fraction = frac(cell);
    float3 radiance = (float3)(0.0), sigma = (float3)(0.0);
    float age = 0.0, total = 0.0;
    for (uint tap = 0u; tap < 8u; ++tap)
    {
        uint3 bit = uint3(tap & 1u, (tap >> 1u) & 1u, tap >> 2u);
        int3 q = base + int3(bit);
        if (any(q < (int3)(0)) || q.x >= int(width) || q.y >= int(height) || q.z >= int(F.PreviousPlane.x))
        {
            continue;
        }
        VolumeHistoryPixel old = History[uint(q.y) * F.Extent.x + uint(q.z) * width + uint(q.x)];
        if (!VolumeFinite(old.Radiance) || !VolumeFinite(old.Normal) || old.Radiance.w < 1.0 || old.Radiance.w > 32.0)
        {
            continue;
        }
        float3 w = float3(bit.x != 0u ? fraction.x : 1.0 - fraction.x, bit.y != 0u ? fraction.y : 1.0 - fraction.y,
                          bit.z != 0u ? fraction.z : 1.0 - fraction.z);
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
    float3 low = current.Radiance.rgb, high = low;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 cellXY = clamp(int2(pixel.x % width, pixel.y) + int2(x, y), (int2)(0), int2(width, height) - 1);
            VolumeHistoryPixel neighbor = VolumeCurrent(uint2(uint(cellXY.x) + slice * width, uint(cellXY.y)) ARGS);
            low = min(low, neighbor.Radiance.rgb);
            high = max(high, neighbor.Radiance.rgb);
        }
    }
    float3 allowance = (high - low) * 0.1 + (float3)(0.001);
    float blend = min(F.PreviousPlane.z, 1.0 - 1.0 / (min(age, 31.0) + 1.0)) * min(total, 1.0);
    current.Radiance.rgb = lerp(current.Radiance.rgb, clamp(radiance, low - allowance, high + allowance), blend);
    current.Normal.rgb = lerp(current.Normal.rgb, sigma, blend);
    current.Radiance.w = min(age + 1.0, 32.0);
    return current;
}

[numthreads(64, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint index = id.x + id.y * F.Extent.w;
    if (index < F.Extent.z)
    {
        Output[index] = VolumeResolve(index);
    }
}
#endif
