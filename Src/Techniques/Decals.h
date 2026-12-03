#pragma once
#include <type_traits>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace Evans::Techniques
{
    inline constexpr unsigned MaximumDecals = 16;
    enum class DecalShape : std::uint32_t
    {
        Rectangle,
        Ellipse,
        Stripes
    };
    struct Decal
    {
        std::array<float, 3> Center{0, 0, 0}, HalfExtent{1, 0.1f, 1}, RotationDegrees{};
        std::array<float, 4> Color{0.8f, 0.1f, 0.05f, 0.75f};
        std::array<float, 3> Emission{};
        std::array<float, 2> Normal{};
        float NormalStrength = 0, Roughness = 0.5f, Metallic = 0, MaterialWeight = 1;
        float Feather = 0.05f, MinimumNormalCosine = 0.3f, Frequency = 8;
        DecalShape Shape = DecalShape::Ellipse;
    };
    inline bool operator==(const Decal& a, const Decal& b) noexcept
    {
        return a.Center == b.Center && a.HalfExtent == b.HalfExtent && a.RotationDegrees == b.RotationDegrees &&
               a.Color == b.Color && a.Emission == b.Emission && a.Normal == b.Normal &&
               a.NormalStrength == b.NormalStrength && a.Roughness == b.Roughness && a.Metallic == b.Metallic &&
               a.MaterialWeight == b.MaterialWeight && a.Feather == b.Feather &&
               a.MinimumNormalCosine == b.MinimumNormalCosine && a.Frequency == b.Frequency && a.Shape == b.Shape;
    }
    struct DecalSettings
    {
        bool Enabled = false;
        unsigned Count = 1;
        std::array<Decal, MaximumDecals> Layers{}; // Stable source-over order; later entries cover earlier entries.
    };
    inline bool operator==(const DecalSettings& a, const DecalSettings& b) noexcept
    {
        return a.Enabled == b.Enabled && a.Count == b.Count && a.Layers == b.Layers;
    }
    inline DecalSettings SanitizeDecalSettings(DecalSettings value) noexcept
    {
        const std::add_pointer_t<float(float, float, float, float)> finite =
            [](float x, float fallback, float low, float high)
        {
            return std::clamp(std::isfinite(x) ? x : fallback, low, high);
        };
        value.Count = std::min(value.Count, MaximumDecals);
        for (Evans::Techniques::Decal& decal : value.Layers)
        {
            for (float& x : decal.Center)
            {
                x = finite(x, 0, -1.0e7f, 1.0e7f);
            }
            for (float& x : decal.HalfExtent)
            {
                x = finite(x, 1, 0.0001f, 1.0e6f);
            }
            for (float& x : decal.RotationDegrees)
            {
                x = std::remainder(std::isfinite(x) ? x : 0, 360.0f);
            }
            for (float& x : decal.Color)
            {
                x = finite(x, 1, 0, 1);
            }
            for (float& x : decal.Emission)
            {
                x = finite(x, 0, 0, 65000);
            }
            for (float& x : decal.Normal)
            {
                x = finite(x, 0, -0.99f, 0.99f);
            }
            const float length = std::hypot(decal.Normal[0], decal.Normal[1]);
            if (length > 0.99f)
            {
                for (float& x : decal.Normal)
                {
                    x *= 0.99f / length;
                }
            }
            decal.NormalStrength = finite(decal.NormalStrength, 0, 0, 1);
            decal.Roughness = finite(decal.Roughness, 0.5f, 0.045f, 1);
            decal.Metallic = finite(decal.Metallic, 0, 0, 1);
            decal.MaterialWeight = finite(decal.MaterialWeight, 1, 0, 1);
            decal.Feather = finite(decal.Feather, 0.05f, 0, 1);
            decal.MinimumNormalCosine = finite(decal.MinimumNormalCosine, 0.3f, -1, 0.999f);
            decal.Frequency = finite(decal.Frequency, 8, 1, 128);
            if (unsigned(decal.Shape) > unsigned(DecalShape::Stripes))
            {
                decal.Shape = DecalShape::Ellipse;
            }
        }
        return value;
    }
    inline bool UsesDecals(const DecalSettings& settings) noexcept
    {
        return settings.Enabled && settings.Count > 0;
    }
} // namespace Evans::Techniques
