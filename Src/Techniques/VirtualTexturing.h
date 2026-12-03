#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Evans::Techniques
{
    struct VirtualTexturingSettings
    {
        bool Enabled = false;
        std::uint32_t PoolMegabytes = 128, PagesPerTexture = 128, UploadsPerFrame = 32, MinimumDimension = 512;
        float MipBias = 0;
    };
    inline VirtualTexturingSettings SanitizeVirtualTexturingSettings(VirtualTexturingSettings s) noexcept
    {
        s.PoolMegabytes = std::clamp(s.PoolMegabytes, 16u, 1024u);
        s.PagesPerTexture = std::clamp(s.PagesPerTexture, 16u, 196u);
        s.UploadsPerFrame = std::clamp(s.UploadsPerFrame, 1u, 256u);
        s.MinimumDimension = std::clamp(s.MinimumDimension, 256u, 4096u);
        s.MipBias = std::clamp(std::isfinite(s.MipBias) ? s.MipBias : 0.0f, -2.0f, 4.0f);
        return s;
    }
    inline bool operator==(const VirtualTexturingSettings& a, const VirtualTexturingSettings& b) noexcept
    {
        return a.Enabled == b.Enabled && a.PoolMegabytes == b.PoolMegabytes && a.PagesPerTexture == b.PagesPerTexture &&
               a.UploadsPerFrame == b.UploadsPerFrame && a.MinimumDimension == b.MinimumDimension &&
               a.MipBias == b.MipBias;
    }
} // namespace Evans::Techniques
