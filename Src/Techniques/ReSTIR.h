#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Evans::Techniques
{
    enum class ReSTIRMode : std::uint32_t
    {
        Disabled,
        Direct,
        Indirect,
        Path
    };
    struct ReSTIRSettings
    {
        ReSTIRMode Mode = ReSTIRMode::Disabled;
        std::uint32_t Candidates = 4, SpatialNeighbors = 4, HistoryLimit = 32;
        float SpatialRadius = 12;
        bool Temporal = true;
    };
    inline ReSTIRSettings SanitizeReSTIRSettings(ReSTIRSettings s) noexcept
    {
        if (s.Mode > ReSTIRMode::Path)
        {
            s.Mode = ReSTIRMode::Disabled;
        }
        s.Candidates = std::clamp(s.Candidates, 1u, 32u);
        s.SpatialNeighbors = std::clamp(s.SpatialNeighbors, 0u, 8u);
        s.HistoryLimit = std::clamp(s.HistoryLimit, 1u, 256u);
        s.SpatialRadius = std::clamp(std::isfinite(s.SpatialRadius) ? s.SpatialRadius : 12.0f, 1.0f, 64.0f);
        return s;
    }
    inline bool operator==(const ReSTIRSettings& a, const ReSTIRSettings& b) noexcept
    {
        return a.Mode == b.Mode && a.Candidates == b.Candidates && a.SpatialNeighbors == b.SpatialNeighbors &&
               a.HistoryLimit == b.HistoryLimit && a.SpatialRadius == b.SpatialRadius && a.Temporal == b.Temporal;
    }
} // namespace Evans::Techniques
