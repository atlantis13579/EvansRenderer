#ifndef EVANS_DX11_VIRTUAL_SHADOW_PAGES
#define EVANS_DX11_VIRTUAL_SHADOW_PAGES

static const uint VirtualPageBorder = 1;
static const float VirtualTexelCenter = 0.5f;
float2 VirtualDepth(float2 uv, uint requestedMip)
{
    uint4 logical = uint4(EV_VIRTUAL_HIERARCHY), physical = uint4(EV_VIRTUAL_LAYOUT);
    uint side = logical.x / logical.y, base = 0;
    [loop] for (uint mip = 0; mip < logical.z; ++mip)
    {
        if (mip >= requestedMip)
        {
            uint2 pixel = min(uint2(uv * (side * logical.y)), side * logical.y - 1);
            uint2 page = pixel / logical.y;
            uint address = base + page.y * side + page.x;
            uint entry = uint(
                round(EV_VIRTUAL_DIRECTORY.Load(int3(address % logical.w, address / logical.w, 0)).x * physical.w));
            if (entry != 0)
            {
                uint slot = entry - 1, stride = logical.y + VirtualPageBorder * 2;
                uint2 tile = uint2(slot % physical.z, slot / physical.z) * stride;
                return float2(EV_VIRTUAL_ATLAS.Load(int3(tile + VirtualPageBorder + pixel % logical.y, 0)).x, mip);
            }
        }
        base += side * side;
        side /= 2;
    }
    return float2(1, logical.z - 1);
}

#endif // EVANS_DX11_VIRTUAL_SHADOW_PAGES
