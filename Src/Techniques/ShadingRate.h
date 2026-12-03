#pragma once
#include <type_traits>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace Evans::Techniques
{
    // Portable adaptive coarse shading reuses one lighting evaluation across
    // a smooth 2x2 or 4x4 material region; discontinuities retain full rate.
    struct ShadingRateSettings
    {
        bool Enabled = false, Foveated = false;
        std::uint32_t MaximumRate = 2;
        float RelativeDepthThreshold = 0.005f, NormalCosine = 0.995f, MaterialThreshold = 0.03f,
              MinimumRoughness = 0.25f;
        std::array<float, 2> Focus{0.5f, 0.5f};
        float FullRateRadius = 0.2f;
    };
    inline ShadingRateSettings SanitizeShadingRateSettings(ShadingRateSettings s) noexcept
    {
        std::add_pointer_t<float(float, float, float, float)> value = [](float x, float fallback, float lo, float hi)
        {
            return std::clamp(std::isfinite(x) ? x : fallback, lo, hi);
        };
        s.MaximumRate = s.MaximumRate >= 4 ? 4 : 2;
        s.RelativeDepthThreshold = value(s.RelativeDepthThreshold, 0.005f, 0.00001f, 0.1f);
        s.NormalCosine = value(s.NormalCosine, 0.995f, 0.9f, 0.99999f);
        s.MaterialThreshold = value(s.MaterialThreshold, 0.03f, 0.001f, 0.25f);
        s.MinimumRoughness = value(s.MinimumRoughness, 0.25f, 0.05f, 1.0f);
        s.FullRateRadius = value(s.FullRateRadius, 0.2f, 0.01f, 1.0f);
        for (float& center : s.Focus)
        {
            center = value(center, 0.5f, 0.0f, 1.0f);
        }
        return s;
    }
    inline bool operator==(const ShadingRateSettings& a, const ShadingRateSettings& b) noexcept
    {
        return a.Enabled == b.Enabled && a.Foveated == b.Foveated && a.MaximumRate == b.MaximumRate &&
               a.RelativeDepthThreshold == b.RelativeDepthThreshold && a.NormalCosine == b.NormalCosine &&
               a.MaterialThreshold == b.MaterialThreshold && a.MinimumRoughness == b.MinimumRoughness &&
               a.Focus == b.Focus && a.FullRateRadius == b.FullRateRadius;
    }
} // namespace Evans::Techniques
