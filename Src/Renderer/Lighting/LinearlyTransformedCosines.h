#pragma once
#include "Renderer/Types.h"

namespace Evans::Renderer
{
    inline constexpr unsigned LTCSide = 20, LTCEntryCount = LTCSide * LTCSide;
    inline constexpr unsigned SheenAlbedoSide = 16, SheenAlbedoOffset = LTCEntryCount * 2;
    inline constexpr unsigned LightingLookupFloat4Count = SheenAlbedoOffset + SheenAlbedoSide * SheenAlbedoSide / 4;
    // Four inverse-transform coefficients and GGX/Fresnel directional albedos.
    // A compact constant buffer fits the minimum 16 KB uniform-block capacity.
    struct alignas(16) LTCTable
    {
        std::array<Float4, LightingLookupFloat4Count> Entries;
    };
    static_assert(sizeof(LTCTable) == 13824, "Native LTC lookup uniform ABI changed");
    // Sheen-only consumers do not need the expensive GGX area-light fit.
    const LTCTable& GetLTCTable(bool fitAreaLights = true);
} // namespace Evans::Renderer
