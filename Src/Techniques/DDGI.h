#pragma once
#include <type_traits>

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Evans::Techniques
{
    // Independent dynamic irradiance field; no baked probe asset is required.
    struct DDGISettings
    {
        std::array<float, 3> Center{0, 2, 0};
        std::array<float, 3> Spacing{2, 2, 2};
        std::array<float, 3> Environment{0.03f, 0.03f, 0.03f};
        std::uint32_t CountX = 8, CountY = 4, CountZ = 8;
        std::uint32_t RaysPerProbe = 128, ProbesPerFrame = 64;
        float Hysteresis = 0.95f, DistanceExponent = 32, ViewBias = 0.05f;
        float BackfaceThreshold = 0.25f, MinimumFrontfaceDistance = 0.1f;
        bool Relocation = true;
    };
    inline bool operator==(const DDGISettings& a, const DDGISettings& b) noexcept
    {
        return a.Center == b.Center && a.Spacing == b.Spacing && a.Environment == b.Environment &&
               a.CountX == b.CountX && a.CountY == b.CountY && a.CountZ == b.CountZ &&
               a.RaysPerProbe == b.RaysPerProbe && a.ProbesPerFrame == b.ProbesPerFrame &&
               a.Hysteresis == b.Hysteresis && a.DistanceExponent == b.DistanceExponent && a.ViewBias == b.ViewBias &&
               a.BackfaceThreshold == b.BackfaceThreshold && a.MinimumFrontfaceDistance == b.MinimumFrontfaceDistance &&
               a.Relocation == b.Relocation;
    }
    inline DDGISettings SanitizeDDGISettings(DDGISettings s) noexcept
    {
        const std::add_pointer_t<float(float, float, float, float)> finite =
            [](float x, float fallback, float low, float high)
        {
            return std::clamp(std::isfinite(x) ? x : fallback, low, high);
        };
        for (unsigned i = 0; i < 3; ++i)
        {
            s.Center[i] = finite(s.Center[i], 0, -1e6f, 1e6f);
            s.Spacing[i] = finite(s.Spacing[i], 2, 0.01f, 10000);
            s.Environment[i] = finite(s.Environment[i], 0.03f, 0, 1000);
        }
        s.CountX = std::clamp(s.CountX, 2u, 32u);
        s.CountY = std::clamp(s.CountY, 2u, 8u);
        s.CountZ = std::clamp(s.CountZ, 2u, 32u);
        s.RaysPerProbe = std::clamp(s.RaysPerProbe, 64u, 256u);
        s.ProbesPerFrame = std::clamp(s.ProbesPerFrame, 1u, std::min(2048u, s.CountX * s.CountY * s.CountZ));
        s.Hysteresis = finite(s.Hysteresis, 0.95f, 0, 0.99f);
        s.DistanceExponent = finite(s.DistanceExponent, 32, 1, 128);
        s.ViewBias = finite(s.ViewBias, 0.05f, 0, 100);
        s.BackfaceThreshold = finite(s.BackfaceThreshold, 0.25f, 0.01f, 0.9f);
        s.MinimumFrontfaceDistance = finite(s.MinimumFrontfaceDistance, 0.1f, 0, 100);
        return s;
    }
} // namespace Evans::Techniques
