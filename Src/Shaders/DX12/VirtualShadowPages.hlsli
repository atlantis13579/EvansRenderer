#ifndef EVANS_DX12_VIRTUAL_SHADOW_PAGES
#define EVANS_DX12_VIRTUAL_SHADOW_PAGES

static const uint VirtualGutter = 1;
static const float VirtualPixelCenter = 0.5f;
float2 VirtualStoredDepth(float2 coordinate, uint minimumLevel)
{
    uint4 hierarchy = uint4(EV_VIRTUAL_HIERARCHY), atlas = uint4(EV_VIRTUAL_LAYOUT);
    uint rowPages = hierarchy.x / hierarchy.y, levelOffset = 0;
    [loop] for (uint level = 0; level < hierarchy.z; ++level)
    {
        if (level >= minimumLevel)
        {
            uint resolution = rowPages * hierarchy.y;
            uint2 texel = min(uint2(coordinate * resolution), resolution - 1);
            uint2 page = texel / hierarchy.y;
            uint entryIndex = levelOffset + page.x + page.y * rowPages;
            int2 tablePixel = int2(entryIndex % hierarchy.w, entryIndex / hierarchy.w);
            uint encodedSlot = uint(round(EV_VIRTUAL_DIRECTORY.Load(int3(tablePixel, 0)).x * atlas.w));
            if (encodedSlot > 0)
            {
                uint slot = encodedSlot - 1;
                uint2 origin = uint2(slot % atlas.z, slot / atlas.z) * (hierarchy.y + 2 * VirtualGutter);
                uint2 location = origin + VirtualGutter + texel % hierarchy.y;
                return float2(EV_VIRTUAL_ATLAS.Load(int3(location, 0)).x, level);
            }
        }
        levelOffset += rowPages * rowPages;
        rowPages /= 2;
    }
    return float2(1, hierarchy.z - 1);
}

#endif // EVANS_DX12_VIRTUAL_SHADOW_PAGES
