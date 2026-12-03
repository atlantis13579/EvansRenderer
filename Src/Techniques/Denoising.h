#pragma once
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Evans::Techniques
{
    struct DenoisingSettings
    {
        bool Enabled = false;
        std::uint32_t Iterations = 4, MaximumFrames = 32;
        float HistoryWeight = 0.95f, DepthTolerance = 0.01f, NormalThreshold = 0.9f;
        float LuminanceSigma = 4.0f, NormalPower = 32.0f;
        bool operator==(const DenoisingSettings& b) const noexcept
        {
            return Enabled == b.Enabled && Iterations == b.Iterations && MaximumFrames == b.MaximumFrames &&
                   HistoryWeight == b.HistoryWeight && DepthTolerance == b.DepthTolerance &&
                   NormalThreshold == b.NormalThreshold && LuminanceSigma == b.LuminanceSigma &&
                   NormalPower == b.NormalPower;
        }
    };
    inline DenoisingSettings SanitizeDenoisingSettings(DenoisingSettings value) noexcept
    {
        const std::add_pointer_t<float(float, float, float, float)> bounded =
            [](float x, float fallback, float low, float high)
        {
            return std::isfinite(x) ? std::clamp(x, low, high) : fallback;
        };
        value.Iterations = std::clamp(value.Iterations, 1u, 5u);
        value.MaximumFrames = std::clamp(value.MaximumFrames, 1u, 64u);
        value.HistoryWeight = bounded(value.HistoryWeight, 0.95f, 0, 0.98f);
        value.DepthTolerance = bounded(value.DepthTolerance, 0.01f, 0.0001f, 0.2f);
        value.NormalThreshold = bounded(value.NormalThreshold, 0.9f, 0, 1);
        value.LuminanceSigma = bounded(value.LuminanceSigma, 4, 0.1f, 32);
        value.NormalPower = bounded(value.NormalPower, 32, 1, 128);
        return value;
    }
} // namespace Evans::Techniques
