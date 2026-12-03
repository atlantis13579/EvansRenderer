#include "Renderer/Profiling/Metal/MetalStageTimer.h"
#import <Metal/Metal.h>
#include <mach/mach_time.h>

namespace Evans::Renderer
{
    void MetalStageTimer::Reset()
    {
        [(id)Samples release];
        Samples = nullptr;
        Checked = false;
        BeginFrame();
    }
    void MetalStageTimer::BeginFrame()
    {
        Stages.Count = 0;
        Ended.fill(false);
    }
    int MetalStageTimer::Begin(void* device, void* commands, const char* name)
    {
        if (@available(macOS 11.0, *))
        {
            id<MTLDevice> gpu = (id<MTLDevice>)device;
            if (!Checked)
            {
                Checked = true;
                StageBoundary = [gpu supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
                if (StageBoundary || [gpu supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary])
                {
                    for (id<MTLCounterSet> counters in gpu.counterSets)
                    {
                        if ([counters.name isEqualToString:MTLCommonCounterSetTimestamp])
                        {
                            MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
                            desc.counterSet = counters;
                            desc.storageMode = MTLStorageModeShared;
                            desc.sampleCount = 2 * GpuStageList::Capacity;
                            Samples = [gpu newCounterSampleBufferWithDescriptor:desc error:nullptr];
                            [desc release];
                            break;
                        }
                    }
                }
            }
            if (Samples && Stages.Count < GpuStageList::Capacity)
            {
                if (!Stages.Count)
                {
                    [gpu sampleTimestamps:&CpuStart gpuTimestamp:&GpuStart];
                }
                if (Stamp(commands, 2 * Stages.Count))
                {
                    return Stages.Add(name);
                }
            }
        }
        return -1;
    }
    bool MetalStageTimer::Stamp(void* commands, unsigned index)
    {
        if (@available(macOS 11.0, *))
        {
            id<MTLCommandBuffer> commandBuffer = (id<MTLCommandBuffer>)commands;
            id<MTLBlitCommandEncoder> encoder = nil;
            if (StageBoundary)
            {
                MTLBlitPassDescriptor* pass = [MTLBlitPassDescriptor blitPassDescriptor];
                MTLBlitPassSampleBufferAttachmentDescriptor* attachment = pass.sampleBufferAttachments[0];
                attachment.sampleBuffer = (id<MTLCounterSampleBuffer>)Samples;
                attachment.startOfEncoderSampleIndex = MTLCounterDontSample;
                attachment.endOfEncoderSampleIndex = index;
                encoder = [commandBuffer blitCommandEncoderWithDescriptor:pass];
            }
            else
            {
                encoder = [commandBuffer blitCommandEncoder];
                [encoder sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)Samples atSampleIndex:index withBarrier:YES];
            }
            [encoder endEncoding];
            return encoder != nil;
        }
        return false;
    }
    void MetalStageTimer::End(void* commands, unsigned slot)
    {
        Ended[slot] = Stamp(commands, 2 * slot + 1);
    }
    void MetalStageTimer::Collect(void* device, FrameStatistics& stats)
    {
        if (@available(macOS 11.0, *))
        {
            if (!Stages.Count)
            {
                return;
            }
            MTLTimestamp cpu = 0, gpu = 0;
            [(id<MTLDevice>)device sampleTimestamps:&cpu gpuTimestamp:&gpu];
            mach_timebase_info_data_t scale{};
            if (cpu <= CpuStart || gpu <= GpuStart || mach_timebase_info(&scale) != KERN_SUCCESS || !scale.denom)
            {
                return;
            }
            const double msPerTick = double(cpu - CpuStart) / double(gpu - GpuStart) *
                                     double(scale.numer) / double(scale.denom) * 1.0e-6;
            NSData* data = [(id<MTLCounterSampleBuffer>)Samples resolveCounterRange:NSMakeRange(0, 2 * Stages.Count)];
            if (data.length < sizeof(MTLCounterResultTimestamp) * 2 * Stages.Count)
            {
                return;
            }
            const MTLCounterResultTimestamp* ticks = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            for (unsigned i = 0; i < Stages.Count; ++i)
            {
                const std::uint64_t begin = ticks[2 * i].timestamp, end = ticks[2 * i + 1].timestamp;
                if (Ended[i] && begin != MTLCounterErrorValue && end != MTLCounterErrorValue && end >= begin)
                {
                    Stages.Publish(i, double(end - begin) * msPerTick, stats, stats.FrameNumber);
                }
            }
        }
    }
}
