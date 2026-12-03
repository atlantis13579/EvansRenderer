#include <functional>
#include "Renderer/Shadows/ShadowAtlas.h"
#include "Renderer/Shadows/ShadowProjection.h"
#include "Maths/Matrix4.h"

#include <cmath>
#include <limits>

namespace Evans::Renderer
{
    namespace
    {
        using Vector = Maths::Vector3;
        Vector Expand(Float3 value)
        {
            return {value.X, value.Y, value.Z};
        }
        Matrix4 Native(const Maths::Matrix4& matrix)
        {
            Matrix4 result;
            std::copy(matrix.Data(), matrix.Data() + 16, result.Values.begin());
            return result;
        }
        Vector Unit(Vector value, Vector fallback)
        {
            return value.LengthSquared() > 1.0e-12f ? value.Normalized() : fallback;
        }
        Maths::Matrix4 View(Vector position, Vector direction)
        {
            const Vector up = std::abs(direction.y) > 0.99f ? Vector{0, 0, 1} : Vector{0, 1, 0};
            return Maths::Matrix4::LookAtRH(position, position + direction, up);
        }
        std::vector<Vector> Corners(const std::vector<ShadowCasterBounds>& bounds)
        {
            std::vector<Vector> result;
            result.reserve(bounds.size() * 8);
            for (const Evans::Renderer::ShadowCasterBounds& box : bounds)
            {
                for (unsigned corner = 0; corner < 8; ++corner)
                {
                    result.push_back({corner & 1 ? box.Maximum.X : box.Minimum.X,
                                      corner & 2 ? box.Maximum.Y : box.Minimum.Y,
                                      corner & 4 ? box.Maximum.Z : box.Minimum.Z});
                }
            }
            return result;
        }
        Matrix4 DirectionalProjection(Vector direction, const std::vector<Vector>& corners)
        {
            const float infinity = std::numeric_limits<float>::infinity();
            Vector low{infinity, infinity, infinity}, high{-infinity, -infinity, -infinity};
            const Evans::Maths::Matrix4 view = View({0, 0, 0}, direction);
            for (const Evans::Maths::Vector3& corner : corners)
            {
                const Evans::Maths::Vector3 p = view.TransformPoint(corner);
                low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
                high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
            }
            const Vector span = high - low;
            const float padding = std::max({span.x, span.y, span.z, 0.01f}) * 0.01f;
            low = low - Vector{padding, padding, padding};
            high = high + Vector{padding, padding, padding};
            Evans::Maths::Matrix4 projection = Maths::Matrix4::Identity();
            projection(0, 0) = 2 / (high.x - low.x);
            projection(0, 3) = -(high.x + low.x) / (high.x - low.x);
            projection(1, 1) = 2 / (high.y - low.y);
            projection(1, 3) = -(high.y + low.y) / (high.y - low.y);
            projection(2, 2) = -1 / (high.z - low.z);
            projection(2, 3) = high.z / (high.z - low.z);
            return Native(projection * view);
        }
    } // namespace
    bool BuildShadowAtlasFrame(const std::vector<SceneLight>& lights, int primaryLight, bool primaryCascaded,
                               const Matrix4& primaryProjection, const std::vector<ShadowCasterBounds>& bounds,
                               unsigned requestedResolution, unsigned maximumTextureSide, unsigned guardPixels,
                               ShadowAtlasFrame& output, std::string& error)
    {
        ShadowAtlasFrame frame;
        error.clear();
        frame.Border = std::max(ShadowAtlasBorder, guardPixels);
        if (bounds.empty() || lights.empty())
        {
            output = frame;
            return true;
        }
        std::vector<unsigned> selected;
        const std::function<void(unsigned int)> select = [&](unsigned index)
        {
            if (index >= lights.size() || !lights[index].CastShadows || selected.size() >= ShadowAtlasMaximumLights ||
                (primaryCascaded && int(index) == primaryLight && lights[index].Type == LightType::Directional))
            {
                return;
            }
            selected.push_back(index);
        };
        if (primaryLight >= 0)
        {
            select(unsigned(primaryLight));
        }
        for (unsigned index = 0; index < lights.size(); ++index)
        {
            if (int(index) != primaryLight)
            {
                select(index);
            }
        }
        // A lone primary directional light already has a dedicated map and
        // optimized receiver. Reserve atlas projection/filtering for local or
        // additional lights; this also preserves the original primary footprint.
        if (selected.size() == 1 && int(selected.front()) == primaryLight &&
            lights[selected.front()].Type == LightType::Directional)
        {
            output = frame;
            return true;
        }
        unsigned viewCount = 0;
        for (unsigned int index : selected)
        {
            viewCount += (lights[index].Type == LightType::Point || lights[index].Type == LightType::RectArea) ? 6 : 1;
        }
        if (!viewCount)
        {
            output = frame;
            return true;
        }
        frame.Columns = unsigned(std::ceil(std::sqrt(double(viewCount))));
        const unsigned rows = (viewCount + frame.Columns - 1) / frame.Columns;
        const unsigned side = std::min(maximumTextureSide, ShadowAtlasMaximumSide);
        if (side / frame.Columns <= 2 * frame.Border + 16)
        {
            error = "Shadow atlas requires room for guarded depth tiles";
            return false;
        }
        const unsigned interior = std::max(16u, std::min(requestedResolution, side / frame.Columns - 2 * frame.Border));
        frame.TileSide = interior + 2 * frame.Border;
        frame.Width = frame.TileSide * frame.Columns;
        frame.Height = frame.TileSide * rows;
        frame.Constants.Control = {unsigned(selected.size()), viewCount, 0, 0};
        frame.Constants.Texel = {1.0f / frame.Width, 1.0f / frame.Height, 0.0001f, 1};
        const std::vector<Evans::Maths::Vector3> corners = Corners(bounds);
        constexpr Vector directions[]{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
        const float guardScale = float(interior) / frame.TileSide;
        unsigned first = 0;
        for (unsigned slot = 0; slot < selected.size(); ++slot)
        {
            const unsigned index = selected[slot];
            const Evans::Renderer::SceneLight& light = lights[index];
            const Evans::Maths::Vector3 position = Expand(light.Position);
            const bool cube = light.Type == LightType::Point || light.Type == LightType::RectArea;
            const unsigned count = cube ? 6 : 1;
            frame.Constants.Lights[slot] = {{light.Position.X, light.Position.Y, light.Position.Z, float(first)},
                                            {count, index, unsigned(light.Type), 0}};
            float farPlane = 0.1f;
            for (const Evans::Maths::Vector3& corner : corners)
            {
                farPlane = std::max(farPlane, (corner - position).Length() * 1.01f);
            }
            if (light.Range > 0)
            {
                farPlane = std::min(farPlane, light.Range);
            }
            farPlane = std::max(farPlane, 0.001f);
            const float nearPlane = std::max(std::min(0.01f, farPlane * 0.001f), 1.0e-6f);
            for (unsigned face = 0; face < count; ++face)
            {
                Evans::Renderer::ShadowAtlasView& entry = frame.Constants.Views[first + face];
                if (light.Type == LightType::Directional)
                {
                    entry.ViewProjection =
                        int(index) == primaryLight
                            ? primaryProjection
                            : DirectionalProjection(Unit(Expand(light.Direction) * -1, {0, -1, 0}), corners);
                }
                else
                {
                    const Evans::Maths::Vector3 direction =
                        cube ? directions[face] : Unit(Expand(light.Direction), {0, -1, 0});
                    const float angle =
                        cube ? 1.570796326794897f : std::clamp(light.SpotAngles.Y * 0.034906585039887f, 0.001f, 3.13f);
                    entry.ViewProjection = Native(Maths::Matrix4::PerspectiveRH(angle, 1, nearPlane, farPlane) *
                                                  View(position, direction));
                }
                // Rasterize the neighboring directions into a guard band; PCF
                // taps never cross into a different light's allocation.
                for (unsigned column = 0; column < 4; ++column)
                {
                    entry.ViewProjection.Values[column] *= guardScale;
                    entry.ViewProjection.Values[4 + column] *= guardScale;
                }
                ShadowProjection projection;
                if (!BuildShadowProjection(entry.ViewProjection, projection, error))
                {
                    return false;
                }
                entry.Projection = {float(projection.NearDistance), float(projection.FarDistance),
                                    float(projection.Width), float(projection.Height)};
                const unsigned tile = first + face;
                entry.Rectangle = {float(frame.TileSide) / frame.Width, float(frame.TileSide) / frame.Height,
                                   float((tile % frame.Columns) * frame.TileSide) / frame.Width,
                                   float((tile / frame.Columns) * frame.TileSide) / frame.Height};
            }
            first += count;
        }
        output = std::move(frame);
        return true;
    }
} // namespace Evans::Renderer
