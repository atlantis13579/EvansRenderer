#pragma once

#include "Renderer/RayTracing/RayTracedGIContract.h"

// https://jcgt.org/published/0008/02/01/
namespace Evans::Renderer
{
    inline constexpr std::array<Techniques::RayGIPass, 4> DDGIPasses{
        Techniques::RayGIPass::ProbeTrace, Techniques::RayGIPass::ProbeIntegrate, Techniques::RayGIPass::ProbeGather,
        Techniques::RayGIPass::Composite};
    struct DDGIExtent
    {
        unsigned Width = 0, Height = 0;
    };
    inline std::array<DDGIExtent, 3> DDGIExtents(Techniques::DDGISettings s)
    {
        s = Techniques::SanitizeDDGISettings(s);
        const unsigned count = s.CountX * s.CountY * s.CountZ, columns = unsigned(std::ceil(std::sqrt(double(count))));
        const unsigned width = columns * 10, halfHeight = ((count + columns - 1) / columns) * 10;
        const DDGIExtent atlas{width, halfHeight * 2 + (count + width - 1) / width};
        return {DDGIExtent{s.RaysPerProbe, s.ProbesPerFrame}, atlas, atlas};
    }
    // The cache read index advances only after a successfully submitted frame.
    // Atlas coordinates and probe ray sequences are independent of the camera.
    struct DDGIHistory
    {
        Techniques::DDGISettings Settings, PendingSettings;
        RayRadianceFrame Scene, PendingScene;
        unsigned Read = 0, Cursor = 0, Sequence = 0, PendingCursor = 0;
        bool Valid = false, Pending = false;
        float Distance = 0, PendingDistance = 0;
        bool Prepare(RayTracedGIConstants& c, const Techniques::DDGISettings& input, const RayRadianceFrame& frame)
        {
            if (Pending)
            {
                return false;
            }
            PendingSettings = Techniques::SanitizeDDGISettings(input);
            PendingScene = frame;
            const Evans::Techniques::DDGISettings& s = PendingSettings;
            const unsigned count = s.CountX * s.CountY * s.CountZ;
            const std::array<Evans::Renderer::DDGIExtent, 3> extents = DDGIExtents(s);
            const unsigned halfHeight = (extents[1].Height - (count + extents[1].Width - 1) / extents[1].Width) / 2;
            PendingDistance = c.Trace.X;
            const bool reuse = Valid && Settings == s && Distance == PendingDistance;
            const unsigned cursor = reuse ? Cursor % count : 0;
            float hysteresis = reuse ? s.Hysteresis : 0;
            if (Scene.Geometry != frame.Geometry || Scene.Shading != frame.Shading || Scene.Lights != frame.Lights)
            {
                hysteresis = std::min(hysteresis, 0.6f);
            }
            c.DDGIOrigin = {s.Center[0] - s.Spacing[0] * (s.CountX - 1) * 0.5f,
                            s.Center[1] - s.Spacing[1] * (s.CountY - 1) * 0.5f,
                            s.Center[2] - s.Spacing[2] * (s.CountZ - 1) * 0.5f, hysteresis};
            c.DDGISpacing = {s.Spacing[0], s.Spacing[1], s.Spacing[2], s.DistanceExponent};
            c.DDGIEnvironment = {s.Environment[0], s.Environment[1], s.Environment[2], s.ViewBias};
            c.DDGIRelocation = {s.MinimumFrontfaceDistance, s.BackfaceThreshold, s.Relocation ? 1.0f : 0.0f,
                                reuse ? 1.0f : 0.0f};
            c.DDGIGrid = {s.CountX, s.CountY, s.CountZ, count};
            c.DDGIUpdate = {cursor, s.ProbesPerFrame, s.RaysPerProbe, Sequence};
            c.DDGIAtlas = {extents[1].Width, halfHeight, (count + extents[1].Width - 1) / extents[1].Width, 1};
            PendingCursor = (cursor + s.ProbesPerFrame) % count;
            Pending = true;
            return true;
        }
        void Finish(bool publish)
        {
            if (publish)
            {
                Valid = Pending;
                if (Pending)
                {
                    Read = 1 - Read;
                    Cursor = PendingCursor;
                    ++Sequence;
                    Settings = PendingSettings;
                    Scene = PendingScene;
                    Distance = PendingDistance;
                }
            }
            Pending = false;
            PendingScene = {};
        }
    };
} // namespace Evans::Renderer
