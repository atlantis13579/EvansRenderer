#pragma once

#include "Renderer/RayTracing/PathTracingContract.h"

// https://research.nvidia.com/labs/rtr/publication/bitterli2020spatiotemporal/
namespace Evans::Renderer
{
    // A reservoir stores a canonical random seed, normalized weight, sample
    // count and selected target density in one RGBA32F texel. Replaying the
    // random dimensions is an identity shift in primary sample space (Jacobian
    // one); every reused path is retraced against current geometry and lights.
    // This supports delta paths without approximate surface reconnection.
    // It trades tracing cost for a compact, API-independent implementation.
    struct ReSTIRHistory
    {
        Matrix4 Projection, PendingProjection;
        unsigned Read = 0, Sequence = 0;
        int Width = 0, Height = 0, PendingWidth = 0, PendingHeight = 0;
        bool Valid = false, Pending = false;
        bool Prepare(PathTracingConstants& c, Techniques::ReSTIRSettings settings)
        {
            settings = Techniques::SanitizeReSTIRSettings(settings);
            c.ReservoirControl = {};
            c.ReservoirSampling = {};
            if (settings.Mode == Techniques::ReSTIRMode::Disabled || !c.Sampling.Y)
            {
                return false;
            }
            PendingProjection = c.ViewProjection;
            PendingWidth = int(c.Viewport.X);
            PendingHeight = int(c.Viewport.Y);
            const bool reuse = Valid && settings.Temporal && Width == PendingWidth && Height == PendingHeight;
            c.ReservoirPreviousViewProjection = reuse ? Projection : c.ViewProjection;
            c.ReservoirControl = {unsigned(settings.Mode), settings.Candidates, settings.SpatialNeighbors,
                                  reuse ? 1u : 0u};
            c.ReservoirSampling = {float(settings.HistoryLimit * settings.Candidates), settings.SpatialRadius,
                                   float(Sequence % 16777216u), 0.0001f};
            Pending = true;
            return true;
        }
        void Finish(bool publish)
        {
            if (publish && Pending)
            {
                Read = 1 - Read;
                ++Sequence;
                Projection = PendingProjection;
                Width = PendingWidth;
                Height = PendingHeight;
                Valid = true;
            }
            Pending = false;
        }
    };
} // namespace Evans::Renderer
