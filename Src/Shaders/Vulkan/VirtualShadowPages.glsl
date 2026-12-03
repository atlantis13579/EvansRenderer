#ifndef EVANS_VULKAN_VIRTUAL_SHADOW_PAGES
#define EVANS_VULKAN_VIRTUAL_SHADOW_PAGES

const uint VirtualPageGutter = 1u;
const float VirtualTexelOrigin = 0.5;
vec2 VirtualDepthAt(vec2 coordinate, uint firstLevel)
{
    uvec4 hierarchy = uvec4(EV_VIRTUAL_HIERARCHY), atlas = uvec4(EV_VIRTUAL_LAYOUT);
    uint pages = hierarchy.x / hierarchy.y, start = 0u;
    for (uint level = 0u; level < hierarchy.z; ++level)
    {
        if (level >= firstLevel)
        {
            uint resolution = pages * hierarchy.y;
            uvec2 pixel = min(uvec2(coordinate * float(resolution)), uvec2(resolution - 1u));
            uvec2 page = pixel / hierarchy.y;
            uint index = start + page.y * pages + page.x;
            ivec2 directoryPixel = ivec2(index % hierarchy.w, index / hierarchy.w);
            uint resident = uint(round(texelFetch(EV_VIRTUAL_DIRECTORY, directoryPixel, 0).r * float(atlas.w)));
            if (resident > 0u)
            {
                uint slot = resident - 1u;
                uvec2 tile = uvec2(slot % atlas.z, slot / atlas.z) * (hierarchy.y + 2u * VirtualPageGutter);
                ivec2 source = ivec2(tile + VirtualPageGutter + pixel % hierarchy.y);
                return vec2(texelFetch(EV_VIRTUAL_ATLAS, source, 0).r, float(level));
            }
        }
        start += pages * pages;
        pages /= 2u;
    }
    return vec2(1.0, float(hierarchy.z - 1u));
}

#endif // EVANS_VULKAN_VIRTUAL_SHADOW_PAGES
