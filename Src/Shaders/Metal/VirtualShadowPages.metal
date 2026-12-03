#ifndef EVANS_METAL_VIRTUAL_SHADOW_PAGES
#define EVANS_METAL_VIRTUAL_SHADOW_PAGES

constant uint VirtualTileBorder = 1;
constant float VirtualSampleCenter = 0.5;
float2 VirtualDepth(float2 uv, uint firstMip, constant EV_VIRTUAL_FRAME& frame, EV_VIRTUAL_TEXTURE atlas,
                    EV_VIRTUAL_TEXTURE directory)
{
    const float4 farDepths = EV_VIRTUAL_HIERARCHY(frame);
    const float4 blendDepths = EV_VIRTUAL_LAYOUT(frame);
    uint4 layout = uint4(farDepths.x, farDepths.y, farDepths.z, farDepths.w);
    uint4 physical = uint4(blendDepths.x, blendDepths.y, blendDepths.z, blendDepths.w);
    uint side = layout.x / layout.y, offset = 0;
    for (uint mip = 0; mip < layout.z; ++mip)
    {
        if (mip >= firstMip)
        {
            uint resolution = side * layout.y;
            uint2 pixel = min(uint2(uv * resolution), uint2(resolution - 1)), page = pixel / layout.y;
            uint address = offset + page.y * side + page.x;
            uint entry = uint(
                round(EV_VIRTUAL_DEPTH_READ(directory, uint2(address % layout.w, address / layout.w)) * physical.w));
            if (entry != 0)
            {
                uint slot = entry - 1;
                uint2 tile(slot % physical.z, slot / physical.z);
                uint2 at = tile * (layout.y + 2 * VirtualTileBorder) + VirtualTileBorder + pixel % layout.y;
                return float2(EV_VIRTUAL_DEPTH_READ(atlas, at), float(mip));
            }
        }
        offset += side * side;
        side /= 2;
    }
    return float2(1, layout.z - 1);
}

#endif // EVANS_METAL_VIRTUAL_SHADOW_PAGES
