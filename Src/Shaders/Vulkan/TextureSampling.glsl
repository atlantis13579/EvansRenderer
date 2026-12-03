#ifndef EVANS_VULKAN_TEXTURE_SAMPLING
#define EVANS_VULKAN_TEXTURE_SAMPLING

#ifndef EVANS_VIRTUAL_TEXTURES
#define EVANS_VIRTUAL_TEXTURES 0
#endif

#if EVANS_VIRTUAL_TEXTURES
// Portable virtual material pages: alpha-byte indirection, pinned mip fallback,
// bilinear taps within gutters, trilinear LOD and an eight-tap anisotropic span.
uint EVByte(sampler2D image, uint address, uint width)
{
    return uint(round(texelFetch(image, ivec2(address % width, address / width), 0).a * 255.0));
}
vec4 EVVirtualLevel(sampler2D image, vec2 uv, float level)
{
    uvec2 extent = uvec2(textureSize(image, 0));
    uint aw = extent.x;
    uvec2 size = uvec2(EVByte(image, 0u, aw) + 256u * EVByte(image, 1u, aw),
                       EVByte(image, 2u, aw) + 256u * EVByte(image, 3u, aw));
    uint header = EVByte(image, 4u, aw) + 256u * EVByte(image, 5u, aw), levels = EVByte(image, 6u, aw);
    uint requested = min(uint(max(level, 0.0)), max(levels, 1u) - 1u), first = 0u;
    uv = fract(uv);
    for (uint mip = 0u; mip < 16u; ++mip)
    {
        uvec2 pages = (size + 127u) / 128u;
        if (mip >= requested)
        {
            vec2 coordinate = uv * vec2(size);
            uvec2 tile = min(uvec2(coordinate) / 128u, pages - 1u);
            uint address = 8u + 4u * (first + tile.y * pages.x + tile.x);
            if (EVByte(image, address + 3u, aw) != 0u)
            {
                uvec2 cell = uvec2(EVByte(image, address, aw), EVByte(image, address + 1u, aw));
                vec2 at = vec2(cell * 136u + uvec2(4u, header + 4u)) + coordinate - vec2(tile * 128u) - 0.5;
                ivec2 p = ivec2(floor(at));
                vec2 weight = fract(at);
                return mix(mix(texelFetch(image, p, 0), texelFetch(image, p + ivec2(1, 0), 0), weight.x),
                           mix(texelFetch(image, p + ivec2(0, 1), 0), texelFetch(image, p + ivec2(1), 0), weight.x),
                           weight.y);
            }
        }
        first += pages.x * pages.y;
        size = max(size / 2u, 1u);
        if (mip + 1u >= levels)
        {
            break;
        }
    }
    return vec4(1, 0, 1, 1);
}
vec4 EVSampleLevel(sampler2D image, vec2 uv, float lod, float flags)
{
    if ((uint(flags) & 16u) == 0u)
    {
        return textureLod(image, uv, lod);
    }
    float low = floor(max(lod, 0.0));
    return mix(EVVirtualLevel(image, uv, low), EVVirtualLevel(image, uv, low + 1.0), fract(max(lod, 0.0)));
}
vec4 EVSampleGrad(sampler2D image, vec2 uv, vec2 dx, vec2 dy, float flags)
{
    if ((uint(flags) & 16u) == 0u)
    {
        return textureGrad(image, uv, dx, dy);
    }
    uvec2 extent = uvec2(textureSize(image, 0));
    uint aw = extent.x;
    vec2 size = vec2(EVByte(image, 0u, aw) + 256u * EVByte(image, 1u, aw),
                     EVByte(image, 2u, aw) + 256u * EVByte(image, 3u, aw));
    vec2 tx = dx * size, ty = dy * size;
    float a = dot(tx, tx), b = dot(tx, ty), c = dot(ty, ty);
    float delta = sqrt(max((a - c) * (a - c) + 4.0 * b * b, 0.0)), major = sqrt(max((a + c + delta) * 0.5, 1.0e-12));
    float anisotropy = max(float(EVByte(image, 7u, aw)), 1.0);
    float minor = max(sqrt(max((a + c - delta) * 0.5, 0.0)), major / anisotropy);
    vec2 axis = abs(b) > 1.0e-12 ? normalize(vec2(b, (a + c + delta) * 0.5 - a)) : (a >= c ? vec2(1, 0) : vec2(0, 1));
    vec2 span = dx * axis.x + dy * axis.y;
    float lod = log2(max(minor, 1.0));
    uint count = uint(clamp(ceil(major / max(minor, 1.0)), 1.0, anisotropy));
    vec4 result = vec4(0);
    for (uint tap = 0u; tap < count; ++tap)
    {
        result += EVSampleLevel(image, uv + span * ((float(tap) + 0.5) / float(count) - 0.5), lod, flags);
    }
    return result / float(count);
}
#define EVSample(image, uv, flags) EVSampleGrad(image, uv, dFdx(uv), dFdy(uv), flags)

uint EVByteSeparate(texture2D image, sampler imageSampler, uint address, uint width)
{
    return uint(
        round(texelFetch(sampler2D(image, imageSampler), ivec2(address % width, address / width), 0).a * 255.0));
}
vec4 EVVirtualLevelSeparate(texture2D image, sampler imageSampler, vec2 uv, float level)
{
    uvec2 extent = uvec2(textureSize(sampler2D(image, imageSampler), 0));
    uint aw = extent.x;
    uvec2 size =
        uvec2(EVByteSeparate(image, imageSampler, 0u, aw) + 256u * EVByteSeparate(image, imageSampler, 1u, aw),
              EVByteSeparate(image, imageSampler, 2u, aw) + 256u * EVByteSeparate(image, imageSampler, 3u, aw));
    uint header = EVByteSeparate(image, imageSampler, 4u, aw) + 256u * EVByteSeparate(image, imageSampler, 5u, aw),
         levels = EVByteSeparate(image, imageSampler, 6u, aw);
    uint requested = min(uint(max(level, 0.0)), max(levels, 1u) - 1u), first = 0u;
    uv = fract(uv);
    for (uint mip = 0u; mip < 16u; ++mip)
    {
        uvec2 pages = (size + 127u) / 128u;
        if (mip >= requested)
        {
            vec2 coordinate = uv * vec2(size);
            uvec2 tile = min(uvec2(coordinate) / 128u, pages - 1u);
            uint address = 8u + 4u * (first + tile.y * pages.x + tile.x);
            if (EVByteSeparate(image, imageSampler, address + 3u, aw) != 0u)
            {
                uvec2 cell = uvec2(EVByteSeparate(image, imageSampler, address, aw),
                                   EVByteSeparate(image, imageSampler, address + 1u, aw));
                vec2 at = vec2(cell * 136u + uvec2(4u, header + 4u)) + coordinate - vec2(tile * 128u) - 0.5;
                ivec2 p = ivec2(floor(at));
                vec2 weight = fract(at);
                return mix(mix(texelFetch(sampler2D(image, imageSampler), p, 0),
                               texelFetch(sampler2D(image, imageSampler), p + ivec2(1, 0), 0), weight.x),
                           mix(texelFetch(sampler2D(image, imageSampler), p + ivec2(0, 1), 0),
                               texelFetch(sampler2D(image, imageSampler), p + ivec2(1), 0), weight.x),
                           weight.y);
            }
        }
        first += pages.x * pages.y;
        size = max(size / 2u, 1u);
        if (mip + 1u >= levels)
        {
            break;
        }
    }
    return vec4(1, 0, 1, 1);
}
vec4 EVSampleLevelSeparate(texture2D image, sampler imageSampler, vec2 uv, float lod, float flags)
{
    if ((uint(flags) & 16u) == 0u)
    {
        return textureLod(sampler2D(image, imageSampler), uv, lod);
    }
    float low = floor(max(lod, 0.0));
    return mix(EVVirtualLevelSeparate(image, imageSampler, uv, low),
               EVVirtualLevelSeparate(image, imageSampler, uv, low + 1.0), fract(max(lod, 0.0)));
}
vec4 EVSampleGradSeparate(texture2D image, sampler imageSampler, vec2 uv, vec2 dx, vec2 dy, float flags)
{
    if ((uint(flags) & 16u) == 0u)
    {
        return textureGrad(sampler2D(image, imageSampler), uv, dx, dy);
    }
    uvec2 extent = uvec2(textureSize(sampler2D(image, imageSampler), 0));
    uint aw = extent.x;
    vec2 size = vec2(EVByteSeparate(image, imageSampler, 0u, aw) + 256u * EVByteSeparate(image, imageSampler, 1u, aw),
                     EVByteSeparate(image, imageSampler, 2u, aw) + 256u * EVByteSeparate(image, imageSampler, 3u, aw));
    vec2 tx = dx * size, ty = dy * size;
    float a = dot(tx, tx), b = dot(tx, ty), c = dot(ty, ty);
    float delta = sqrt(max((a - c) * (a - c) + 4.0 * b * b, 0.0)), major = sqrt(max((a + c + delta) * 0.5, 1.0e-12));
    float anisotropy = max(float(EVByteSeparate(image, imageSampler, 7u, aw)), 1.0);
    float minor = max(sqrt(max((a + c - delta) * 0.5, 0.0)), major / anisotropy);
    vec2 axis = abs(b) > 1.0e-12 ? normalize(vec2(b, (a + c + delta) * 0.5 - a)) : (a >= c ? vec2(1, 0) : vec2(0, 1));
    vec2 span = dx * axis.x + dy * axis.y;
    float lod = log2(max(minor, 1.0));
    uint count = uint(clamp(ceil(major / max(minor, 1.0)), 1.0, anisotropy));
    vec4 result = vec4(0);
    for (uint tap = 0u; tap < count; ++tap)
    {
        result += EVSampleLevelSeparate(image, imageSampler, uv + span * ((float(tap) + 0.5) / float(count) - 0.5), lod,
                                        flags);
    }
    return result / float(count);
}
#define EVSampleSeparate(image, imageSampler, uv, flags)                                                               \
    EVSampleGradSeparate(image, imageSampler, uv, dFdx(uv), dFdy(uv), flags)
#else
// Native variants contain no virtual page lookup or per-sample mode branch.
#define EVSampleLevel(image, uv, lod, flags) textureLod(image, uv, lod)
#define EVSampleGrad(image, uv, dx, dy, flags) textureGrad(image, uv, dx, dy)
#define EVSample(image, uv, flags) textureGrad(image, uv, dFdx(uv), dFdy(uv))
#define EVSampleLevelSeparate(image, imageSampler, uv, lod, flags) textureLod(sampler2D(image, imageSampler), uv, lod)
#define EVSampleGradSeparate(image, imageSampler, uv, dx, dy, flags)                                                   \
    textureGrad(sampler2D(image, imageSampler), uv, dx, dy)
#define EVSampleSeparate(image, imageSampler, uv, flags)                                                               \
    textureGrad(sampler2D(image, imageSampler), uv, dFdx(uv), dFdy(uv))
#endif

#endif // EVANS_VULKAN_TEXTURE_SAMPLING
