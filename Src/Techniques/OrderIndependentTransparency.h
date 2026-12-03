#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Evans::Techniques
{
    inline constexpr std::uint32_t MinimumPeelingLayers = 1, MaximumPeelingLayers = 32;

    // A layer is one distinct raster depth, not one mesh or fragment. Coincident
    // fragments share a layer and retain a canonical source-over draw order.
    struct OrderIndependentTransparencySettings
    {
        std::uint32_t LayerCount = 8;
        bool ShowOverflow = false;
        bool PerPixelLists = false;
        std::uint32_t AverageListSize = 8, MaximumListMegabytes = 128;
    };

    inline OrderIndependentTransparencySettings SanitizeOrderIndependentTransparencySettings(
        OrderIndependentTransparencySettings value) noexcept
    {
        value.LayerCount = std::clamp(value.LayerCount, MinimumPeelingLayers, MaximumPeelingLayers);
        value.AverageListSize = std::clamp(value.AverageListSize, 1u, 32u);
        value.MaximumListMegabytes = std::clamp(value.MaximumListMegabytes, 16u, 256u);
        return value;
    }

    inline bool operator==(const OrderIndependentTransparencySettings& a,
                           const OrderIndependentTransparencySettings& b) noexcept
    {
        return a.LayerCount == b.LayerCount && a.ShowOverflow == b.ShowOverflow && a.PerPixelLists == b.PerPixelLists &&
               a.AverageListSize == b.AverageListSize && a.MaximumListMegabytes == b.MaximumListMegabytes;
    }
} // namespace Evans::Techniques
