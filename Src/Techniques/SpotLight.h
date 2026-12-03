#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace Evans::Techniques
{
    // Cone angles are half angles in degrees. The light direction points from
    // the emitter into the scene. Squared cosine interpolation follows the
    // punctual-light attenuation model used by glTF and Filament.
    inline std::array<float, 2> CanonicalSpotAngles(float inner, float outer) noexcept
    {
        outer = std::clamp(std::isfinite(outer) ? outer : 30.0f, 0.1f, 89.0f);
        inner = std::clamp(std::isfinite(inner) ? inner : 20.0f, 0.0f, outer);
        return {inner, outer};
    }

    inline std::array<float, 2> SpotConeCosines(float inner, float outer) noexcept
    {
        const std::array<float, 2> angles = CanonicalSpotAngles(inner, outer);
        constexpr float RadiansPerDegree = 0.01745329251994329577f;
        return {std::cos(angles[0] * RadiansPerDegree), std::cos(angles[1] * RadiansPerDegree)};
    }

    inline float SpotConeWindow(float toLightX, float toLightY, float toLightZ, float directionX, float directionY,
                                float directionZ, float inner, float outer) noexcept
    {
        const double distance = std::hypot(double(toLightX), double(toLightY), double(toLightZ));
        const double directionLength = std::hypot(double(directionX), double(directionY), double(directionZ));
        if (!(distance > 0) || !(directionLength > 0))
        {
            return 0;
        }
        const std::array<float, 2> cone = SpotConeCosines(inner, outer);
        const float cosine =
            float(-(double(toLightX) * directionX + double(toLightY) * directionY + double(toLightZ) * directionZ) /
                  (distance * directionLength));
        if (cone[0] == cone[1])
        {
            return cosine >= cone[1] ? 1.0f : 0.0f;
        }
        const float weight = std::clamp((cosine - cone[1]) / (cone[0] - cone[1]), 0.0f, 1.0f);
        return weight * weight;
    }
} // namespace Evans::Techniques
