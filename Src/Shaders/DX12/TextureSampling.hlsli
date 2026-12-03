#ifndef EVANS_DX12_TEXTURE_SAMPLING
#define EVANS_DX12_TEXTURE_SAMPLING

#ifndef EVANS_VIRTUAL_TEXTURES
#define EVANS_VIRTUAL_TEXTURES 0
#endif

#if EVANS_VIRTUAL_TEXTURES
// Portable virtual material pages: alpha-byte indirection, pinned mip fallback,
// bilinear taps within gutters, trilinear LOD and an eight-tap anisotropic span.
uint EVByte(Texture2D<float4> image, uint address, uint width)
{
    return uint(round(image.Load(int3(address % width, address / width, 0)).a * 255.0));
}
float4 EVVirtualLevel(Texture2D<float4> image, float2 uv, float level)
{
    uint aw, ah;
    image.GetDimensions(aw, ah);
    uint2 size =
        uint2(EVByte(image, 0, aw) + 256u * EVByte(image, 1, aw), EVByte(image, 2, aw) + 256u * EVByte(image, 3, aw));
    uint header = EVByte(image, 4, aw) + 256u * EVByte(image, 5, aw), levels = EVByte(image, 6, aw);
    uint requested = min(uint(max(level, 0.0)), max(levels, 1u) - 1u), first = 0u;
    uv = frac(uv);
    [loop] for (uint mip = 0u; mip < 16u; ++mip)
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
                float2 weight = frac(at);
                return lerp(lerp(image.Load(int3(p, 0)), image.Load(int3(p + int2(1, 0), 0)), weight.x),
                            lerp(image.Load(int3(p + int2(0, 1), 0)), image.Load(int3(p + 1, 0)), weight.x), weight.y);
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
float4 EVVirtualTrilinear(Texture2D<float4> image, float2 uv, float lod, uint flags)
{
    float4 output = 0;
    [branch] if ((flags & 16u) != 0u)
    {
        float low = floor(max(lod, 0.0)), weight = frac(max(lod, 0.0));
        float4 result = 0;
        // Keep one page-walk body in DXBC. Duplicating it in a lerp makes FXC's
        // optimization time grow sharply across nested material samples.
        [loop] for (uint layer = 0; layer < 2u; ++layer) result +=
            EVVirtualLevel(image, uv, low + float(layer)) * (layer == 0u ? 1.0 - weight : weight);
        output = result;
    }
    return output;
}
float4 EVVirtualGrad(Texture2D<float4> image, float2 uv, float2 dx, float2 dy, uint flags)
{
    float4 output = 0;
    [branch] if ((flags & 16u) != 0u)
    {
        uint aw, ah;
        image.GetDimensions(aw, ah);
        float2 size = float2(EVByte(image, 0, aw) + 256u * EVByte(image, 1, aw),
                             EVByte(image, 2, aw) + 256u * EVByte(image, 3, aw));
        float2 tx = dx * size, ty = dy * size;
        float a = dot(tx, tx), b = dot(tx, ty), c = dot(ty, ty);
        float delta = sqrt(max((a - c) * (a - c) + 4.0 * b * b, 0.0)),
              major = sqrt(max((a + c + delta) * 0.5, 1.0e-12));
        float anisotropy = max(float(EVByte(image, 7u, aw)), 1.0);
        float minor = max(sqrt(max((a + c - delta) * 0.5, 0.0)), major / anisotropy);
        float2 axis =
            abs(b) > 1.0e-12 ? normalize(float2(b, (a + c + delta) * 0.5 - a)) : (a >= c ? float2(1, 0) : float2(0, 1));
        float2 span = dx * axis.x + dy * axis.y;
        float lod = log2(max(minor, 1.0));
        uint count = uint(clamp(ceil(major / max(minor, 1.0)), 1.0, anisotropy));
        float4 result = 0;
        [loop] for (uint tap = 0u; tap < count; ++tap) result +=
            EVVirtualTrilinear(image, uv + span * ((float(tap) + 0.5) / float(count) - 0.5), lod, 16u);
        output = result / float(count);
    }
    return output;
}
// FXC evaluates both operands of a ternary; virtual helpers guard their work.
#define EVSampleLevel(image, filter, uv, lod, flags)                                                                   \
    (((uint(flags) & 16u) == 0u) ? image.SampleLevel(filter, uv, lod) : EVVirtualTrilinear(image, uv, lod, uint(flags)))
#define EVSampleGrad(image, filter, uv, dx, dy, flags)                                                                 \
    (((uint(flags) & 16u) == 0u) ? image.SampleGrad(filter, uv, dx, dy) : EVVirtualGrad(image, uv, dx, dy, uint(flags)))
#define EVSample(image, filter, uv, flags) EVSampleGrad(image, filter, uv, ddx(uv), ddy(uv), flags)
#else
// Native variants contain no virtual page lookup or per-sample mode branch.
#define EVSampleLevel(image, filter, uv, lod, flags) image.SampleLevel(filter, uv, lod)
#define EVSampleGrad(image, filter, uv, dx, dy, flags) image.SampleGrad(filter, uv, dx, dy)
#define EVSample(image, filter, uv, flags) image.SampleGrad(filter, uv, ddx(uv), ddy(uv))
#endif

#endif // EVANS_DX12_TEXTURE_SAMPLING
