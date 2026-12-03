#ifndef EVANS_METAL_TEXTURE_SAMPLING
#define EVANS_METAL_TEXTURE_SAMPLING

#ifndef EVANS_VIRTUAL_TEXTURES
#define EVANS_VIRTUAL_TEXTURES 0
#endif

#if EVANS_VIRTUAL_TEXTURES
// Portable virtual material pages: alpha-byte indirection, pinned mip fallback,
// bilinear taps within gutters, trilinear LOD and an eight-tap anisotropic span.
uint EVByte(texture2d<float> image, uint address, uint width)
{
    return uint(round(image.read(uint2(address % width, address / width)).a * 255.0));
}
float4 EVVirtualLevel(texture2d<float> image, float2 uv, float level)
{
    uint aw = image.get_width();
    uint2 size =
        uint2(EVByte(image, 0, aw) + 256u * EVByte(image, 1, aw), EVByte(image, 2, aw) + 256u * EVByte(image, 3, aw));
    uint header = EVByte(image, 4, aw) + 256u * EVByte(image, 5, aw), levels = EVByte(image, 6, aw);
    uint requested = min(uint(max(level, 0.0)), max(levels, 1u) - 1u), first = 0u;
    uv = fract(uv);
    for (uint mip = 0u; mip < 16u; ++mip)
    {
        uint2 pages = (size + 127u) / 128u;
        if (mip >= requested)
        {
            float2 coordinate = uv * float2(size);
            uint2 tile = min(uint2(coordinate) / 128u, pages - 1u);
            uint address = 8u + 4u * (first + tile.y * pages.x + tile.x);
            if (EVByte(image, address + 3u, aw) != 0u)
            {
                uint2 cell = uint2(EVByte(image, address, aw), EVByte(image, address + 1u, aw));
                float2 at = float2(cell * 136u + uint2(4u, header + 4u)) + coordinate - float2(tile * 128u) - 0.5;
                int2 p = int2(floor(at));
                float2 weight = fract(at);
                return mix(mix(image.read(uint2(p)), image.read(uint2(p + int2(1, 0))), weight.x),
                           mix(image.read(uint2(p + int2(0, 1))), image.read(uint2(p + 1)), weight.x), weight.y);
            }
        }
        first += pages.x * pages.y;
        size = max(size / 2u, 1u);
        if (mip + 1u >= levels)
        {
            break;
        }
    }
    return float4(1, 0, 1, 1);
}
float4 EVSampleLevel(texture2d<float> image, sampler filter, float2 uv, float lod, float flags)
{
    if ((uint(flags) & 16u) == 0u)
    {
        return image.sample(filter, uv, level(lod));
    }
    float low = floor(max(lod, 0.0));
    return mix(EVVirtualLevel(image, uv, low), EVVirtualLevel(image, uv, low + 1.0), fract(max(lod, 0.0)));
}
float4 EVSampleGrad(texture2d<float> image, sampler filter, float2 uv, float2 dx, float2 dy, float flags)
{
    if ((uint(flags) & 16u) == 0u)
    {
        return image.sample(filter, uv, gradient2d(dx, dy));
    }
    uint aw = image.get_width();
    float2 size =
        float2(EVByte(image, 0, aw) + 256u * EVByte(image, 1, aw), EVByte(image, 2, aw) + 256u * EVByte(image, 3, aw));
    float2 tx = dx * size, ty = dy * size;
    float a = dot(tx, tx), b = dot(tx, ty), c = dot(ty, ty);
    float delta = sqrt(max((a - c) * (a - c) + 4.0 * b * b, 0.0)), major = sqrt(max((a + c + delta) * 0.5, 1.0e-12));
    float anisotropy = max(float(EVByte(image, 7u, aw)), 1.0);
    float minor = max(sqrt(max((a + c - delta) * 0.5, 0.0)), major / anisotropy);
    float2 axis =
        abs(b) > 1.0e-12 ? normalize(float2(b, (a + c + delta) * 0.5 - a)) : (a >= c ? float2(1, 0) : float2(0, 1));
    float2 span = dx * axis.x + dy * axis.y;
    float lod = log2(max(minor, 1.0));
    uint count = uint(clamp(ceil(major / max(minor, 1.0)), 1.0, anisotropy));
    float4 result = 0;
    for (uint tap = 0u; tap < count; ++tap)
    {
        result += EVSampleLevel(image, filter, uv + span * ((float(tap) + 0.5) / float(count) - 0.5), lod, flags);
    }
    return result / float(count);
}
#define EVSample(image, filter, uv, flags) EVSampleGrad(image, filter, uv, dfdx(uv), dfdy(uv), flags)
#else
// Native variants contain no virtual page lookup or per-sample mode branch.
#define EVSampleLevel(image, filter, uv, lod, flags) image.sample(filter, uv, level(lod))
#define EVSampleGrad(image, filter, uv, dx, dy, flags) image.sample(filter, uv, gradient2d(dx, dy))
#define EVSample(image, filter, uv, flags) image.sample(filter, uv, gradient2d(dfdx(uv), dfdy(uv)))
#endif

#endif // EVANS_METAL_TEXTURE_SAMPLING
