#pragma once

#include "Renderer/Shadows/CascadedShadowMap.h"
#include "Renderer/RealtimeShaderContract.h"

namespace Evans::Renderer
{
    inline constexpr unsigned ShadowAtlasMaximumLights = 16, ShadowAtlasMaximumViews = ShadowAtlasMaximumLights * 6;
    inline constexpr unsigned ShadowAtlasBorder = 16, ShadowAtlasMaximumSide = 4096;
    struct alignas(16) ShadowAtlasView
    {
        Matrix4 ViewProjection;
        Float4 Rectangle;  // Normalized full-tile scale and offset, including the guard band.
        Float4 Projection; // Near, far, near-plane width, near-plane height. Near zero denotes orthographic.
    };
    struct alignas(16) ShadowAtlasLight
    {
        Float4 PositionFirst; // World light position, first view.
        ShaderUInt4 Metadata; // View count, scene light index, light type, reserved.
    };
    struct alignas(16) ShadowAtlasConstants
    {
        std::array<ShadowAtlasView, ShadowAtlasMaximumViews> Views;
        std::array<ShadowAtlasLight, ShadowAtlasMaximumLights> Lights;
        ShaderUInt4 Control; // Light count, view count, filter mode, moment representation.
        Float4 Texel;        // Reciprocal atlas extent, comparison bias, PCF radius.
        Float4 Softness;     // Blocker samples, filter samples, emitter radius, maximum search radius.
        Float4 Emitter;      // Directional tangent half-angle, filter radius cap, guard pixels, reserved.
        Float4 Moments;      // Minimum variance, bleeding reduction, depth bias, exponential warp.
    };
    static_assert(sizeof(ShadowAtlasView) == 96 && sizeof(ShadowAtlasLight) == 32 &&
                      sizeof(ShadowAtlasConstants) == 9808,
                  "Shadow atlas uniform ABI changed");
    struct ShadowAtlasFrame
    {
        ShadowAtlasConstants Constants;
        unsigned Width = 0, Height = 0, TileSide = 0, Columns = 0, Border = ShadowAtlasBorder;
        TextureHandle Map;
        bool Active() const noexcept
        {
            return Constants.Control.X != 0;
        }
    };
    // Select shadow casters in stable scene order, prioritizing the explicit key
    // light. Point and rectangular emitters use six guarded perspective views.
    // A cascaded directional key light keeps its independent cascade maps.
    bool BuildShadowAtlasFrame(const std::vector<SceneLight>& lights, int primaryLight, bool primaryCascaded,
                               const Matrix4& primaryProjection, const std::vector<ShadowCasterBounds>& bounds,
                               unsigned requestedResolution, unsigned maximumTextureSide, unsigned guardPixels,
                               ShadowAtlasFrame& output, std::string& error);
} // namespace Evans::Renderer
