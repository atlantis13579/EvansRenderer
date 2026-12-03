#pragma once

#include "Renderer/Transparency/DepthPeelingContract.h"
#include <limits>

namespace Evans::Renderer
{
    // The list stores raster fragment depths; existing material replay supplies
    // lighting and canonical coplanar ordering. Overflow pixels use ordinary
    // depth peeling, preserving coverage even if the shared node pool is full.
    // One allocator word, pixel heads, pixel overflow flags, then (depth,next).
    struct PerPixelListLayout
    {
        ShaderUInt4 Constants{};
        std::uint32_t Bytes = 0;
    };
    inline PerPixelListLayout BuildPerPixelListLayout(int width, int height,
                                                      Techniques::OrderIndependentTransparencySettings settings,
                                                      std::uint64_t deviceLimit = 256ull * 1024 * 1024)
    {
        if (width <= 0 || height <= 0 || !settings.PerPixelLists)
        {
            return {};
        }
        settings = Techniques::SanitizeOrderIndependentTransparencySettings(settings);
        const std::uint64_t pixels = std::uint64_t(width) * unsigned(height), header = 1 + 2 * pixels;
        const std::uint64_t budget = std::min(deviceLimit, std::uint64_t(settings.MaximumListMegabytes) * 1024 * 1024);
        if (header >= budget / 4 || pixels > UINT32_MAX)
        {
            return {};
        }
        const unsigned long long nodes = std::min(pixels * settings.AverageListSize, (budget / 4 - header) / 2);
        if (!nodes || nodes >= 0xffffffffu || (header + 2 * nodes) * 4 > UINT32_MAX)
        {
            return {};
        }
        return {{std::uint32_t(pixels), std::uint32_t(nodes), std::uint32_t(header), 1},
                std::uint32_t((header + 2 * nodes) * 4)};
    }
} // namespace Evans::Renderer
