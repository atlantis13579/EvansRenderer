#pragma once

#include "Maths/Matrix4.h"
#include "Renderer/RealtimeShaderContract.h"
#include "Techniques/ShadingRate.h"

namespace Evans::Renderer
{
    struct ShadingRateFrame
    {
        Matrix4 InverseViewProjection;
        Float4 Camera;
        ShaderUInt4 Extent;
        Float4 Thresholds, Focus;
    };
    static_assert(sizeof(ShadingRateFrame) == 128, "Shading-rate native layout changed");
    inline bool BuildShadingRateFrame(const Matrix4& camera, const Float3& position,
                                      Techniques::ShadingRateSettings settings, unsigned width, unsigned height,
                                      ShadingRateFrame& output)
    {
        Maths::Matrix4 inverse;
        if (!width || !height || !Maths::Matrix4(camera.Values).Inverse(inverse))
        {
            return false;
        }
        settings = Techniques::SanitizeShadingRateSettings(settings);
        ShadingRateFrame frame{};
        std::copy(inverse.Data(), inverse.Data() + 16, frame.InverseViewProjection.Values.begin());
        frame.Camera = {position.X, position.Y, position.Z, 0};
        frame.Extent = {width, height, settings.MaximumRate, 0};
        frame.Thresholds = {settings.RelativeDepthThreshold, settings.NormalCosine, settings.MaterialThreshold,
                            settings.MinimumRoughness};
        frame.Focus = {settings.Focus[0], settings.Focus[1], settings.FullRateRadius, settings.Foveated ? 1.0f : 0.0f};
        output = frame;
        return true;
    }
} // namespace Evans::Renderer
