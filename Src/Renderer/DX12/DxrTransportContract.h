#pragma once

#include "Renderer/RayTracing/PathTracingContract.h"

namespace Evans::RayTracing
{
    enum class DxrTransportPass : std::uint32_t
    {
        ReservoirInitial,
        ReservoirSpatial,
        Trace,
        Temporal,
        AtrousFirst,
        AtrousSecond,
        AtrousThird,
        AtrousFourth,
        AtrousFifth,
        Compose,
        ProbeTrace,
        ProbeIntegrate
    };
    struct alignas(16) DxrTransportConstants
    {
        Renderer::PathTracingConstants Path;
        Renderer::Float4 CameraPosition, CameraForward, CameraRight, CameraUp;
        Renderer::ShaderUInt4 Stage; // Pass, valid temporal history, sRGB output, DDGI mode.
        Renderer::Float4 Denoising, Filtering;
        Renderer::Float4 DDGIOrigin, DDGISpacing, DDGIEnvironment, DDGIRelocation;
        Renderer::ShaderUInt4 DDGIGrid, DDGIUpdate, DDGIAtlas;
        Renderer::Float4 BackgroundBottom;
    };
    struct alignas(16) DxrTransportPixel
    {
        Renderer::Float4 Mean, NormalDepth, Position, History, Moments;
    };
    static_assert(sizeof(DxrTransportConstants) == 624, "DXR transport constants changed");
    static_assert(sizeof(DxrTransportPixel) == 80, "DXR denoising pixel layout changed");
} // namespace Evans::RayTracing
