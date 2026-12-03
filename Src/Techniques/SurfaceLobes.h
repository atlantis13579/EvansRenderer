#pragma once
#include <type_traits>
#include <algorithm>
#include <cmath>

namespace Evans::Techniques
{
    // Burley (2012) artist controls with GGX clearcoat and a Charlie cloth lobe.
    // Zero weights preserve the base metallic/roughness material.
    struct SurfaceLobesSettings
    {
        float Clearcoat = 0.0f, ClearcoatRoughness = 0.1f;
        float Sheen = 0.0f, SheenRoughness = 0.5f, SheenTint = 0.5f;
        float Anisotropy = 0.0f, AnisotropyRotation = 0.0f; // Signed stretch, radians.
    };
    inline bool operator==(const SurfaceLobesSettings& a, const SurfaceLobesSettings& b) noexcept
    {
        return a.Clearcoat == b.Clearcoat && a.ClearcoatRoughness == b.ClearcoatRoughness && a.Sheen == b.Sheen &&
               a.SheenRoughness == b.SheenRoughness && a.SheenTint == b.SheenTint && a.Anisotropy == b.Anisotropy &&
               a.AnisotropyRotation == b.AnisotropyRotation;
    }
    inline SurfaceLobesSettings SanitizeSurfaceLobesSettings(SurfaceLobesSettings value) noexcept
    {
        const std::add_pointer_t<float(float, float, float, float)> bounded =
            [](float v, float low, float high, float fallback)
        {
            return std::clamp(std::isfinite(v) ? v : fallback, low, high);
        };
        value.Clearcoat = bounded(value.Clearcoat, 0, 1, 0);
        value.ClearcoatRoughness = bounded(value.ClearcoatRoughness, 0.03f, 1, 0.1f);
        value.Sheen = bounded(value.Sheen, 0, 1, 0);
        value.SheenRoughness = bounded(value.SheenRoughness, 0.07f, 1, 0.5f);
        value.SheenTint = bounded(value.SheenTint, 0, 1, 0.5f);
        value.Anisotropy = bounded(value.Anisotropy, -0.95f, 0.95f, 0);
        value.AnisotropyRotation =
            std::isfinite(value.AnisotropyRotation) ? std::remainder(value.AnisotropyRotation, 6.283185307179586f) : 0;
        return value;
    }
} // namespace Evans::Techniques
