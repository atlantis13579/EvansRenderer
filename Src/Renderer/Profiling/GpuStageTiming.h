#pragma once

#include "Renderer/Types.h"
#include <array>
#include <cmath>
#include <cstring>

namespace Evans::Renderer
{
    struct GpuStageList
    {
        static constexpr unsigned Capacity = 48;
        static constexpr unsigned QueryCount = 2 + Capacity * 2;
        unsigned Count = 0;
        std::array<const char*, Capacity> Names{};

        int Add(const char* name)
        {
            if (Count == Capacity)
            {
                return -1;
            }
            Names[Count] = name;
            return int(Count++);
        }

        void Publish(unsigned slot, double milliseconds, FrameStatistics& stats, std::uint64_t frame) const
        {
            if (!std::isfinite(milliseconds) || milliseconds < 0)
            {
                return;
            }
            if (stats.GpuStageFrame != frame)
            {
                stats.GpuStageTimes.clear();
                stats.GpuStageFrame = frame;
            }
            for (GpuStageTime& stage : stats.GpuStageTimes)
            {
                if (std::strcmp(stage.Name, Names[slot]) == 0)
                {
                    stage.Milliseconds += milliseconds;
                    return;
                }
            }
            stats.GpuStageTimes.push_back({Names[slot], milliseconds});
        }
    };

    template <class Backend> class GpuStageScope
    {
      public:
        GpuStageScope(Backend& backend, const char* name) : Device(backend), Slot(backend.BeginGpuStage(name)) {}
        ~GpuStageScope()
        {
            if (Slot >= 0)
            {
                Device.EndGpuStage(unsigned(Slot));
            }
        }
        GpuStageScope(const GpuStageScope&) = delete;
        GpuStageScope& operator=(const GpuStageScope&) = delete;
      private:
        Backend& Device;
        int Slot;
    };

    inline const char* GpuStageName(Techniques::RayGIPass pass)
    {
        constexpr const char* names[]{"Ray GI trace", "Ray GI horizontal filter", "Ray GI vertical filter",
            "Ray GI composite", "DDGI probe trace", "DDGI probe integration", "DDGI gather"};
        return names[unsigned(pass)];
    }
    inline const char* GpuStageName(Techniques::VoxelGIPass pass)
    {
        constexpr const char* names[]{"Voxel cone trace", "Voxel horizontal filter", "Voxel vertical filter", "Voxel composite"};
        return names[unsigned(pass)];
    }
    inline const char* GpuStageName(Techniques::GlobalIlluminationPassKind pass)
    {
        constexpr const char* names[]{"SSGI trace", "SSGI spatial filter", "SSGI temporal resolve", "SSGI composite"};
        return names[unsigned(pass)];
    }
    inline const char* GpuStageName(Techniques::RayReflectionPass pass)
    {
        constexpr const char* names[]{"Reflection trace", "Reflection horizontal filter", "Reflection vertical filter",
                                      "Reflection composite"};
        return names[unsigned(pass)];
    }
    inline const char* GpuStageName(Techniques::HybridRenderingPass pass)
    {
        constexpr const char* names[]{"Hybrid reflection trace", "Hybrid horizontal filter", "Hybrid vertical filter",
                                      "Hybrid reflection composite"};
        return names[unsigned(pass)];
    }
} // namespace Evans::Renderer
