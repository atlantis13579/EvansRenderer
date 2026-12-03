#pragma once
#include "Renderer/Profiling/GpuStageTiming.h"

namespace Evans::Renderer
{
    class MetalStageTimer
    {
      public:
        void Reset();
        void BeginFrame();
        int Begin(void* device, void* commands, const char* name);
        void End(void* commands, unsigned slot);
        void Collect(void* device, FrameStatistics& stats);
      private:
        bool Stamp(void* commands, unsigned index);
        void* Samples = nullptr;
        bool Checked = false, StageBoundary = false;
        std::uint64_t CpuStart = 0, GpuStart = 0;
        GpuStageList Stages;
        std::array<bool, GpuStageList::Capacity> Ended{};
    };
}
