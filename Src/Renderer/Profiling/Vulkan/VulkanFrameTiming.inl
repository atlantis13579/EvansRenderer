// TOP/BOTTOM timestamps bracket this queue's complete frame command buffer,
// including transfers. Read only after its existing completion fence; no extra
// submission or blocking query wait is introduced. Mask the advertised counter
// width before converting ticks with timestampPeriod (nanoseconds per tick).
// https://docs.vulkan.org/spec/latest/chapters/queries.html
VkQueryPool FrameTimeQueries = 0;
unsigned FrameTimeBits = 0;
bool FrameTimeChecked = false, FrameTimeActive = false;
PFN_vkCreateQueryPool TimeCreatePool = nullptr;
PFN_vkDestroyQueryPool TimeDestroyPool = nullptr;
PFN_vkCmdResetQueryPool TimeReset = nullptr;
PFN_vkCmdWriteTimestamp TimeStamp = nullptr;
PFN_vkGetQueryPoolResults TimeResults = nullptr;
bool ProfileStages = false;
GpuStageList TimedStages;
int BeginGpuStage(const char* name)
{
    const int slot = ProfileStages && FrameOpen && FrameTimeActive ? TimedStages.Add(name) : -1;
    if (slot >= 0)
    {
        TimeStamp(CommandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, FrameTimeQueries, 2 + 2 * slot);
    }
    return slot;
}
void EndGpuStage(unsigned slot)
{
    TimeStamp(CommandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, FrameTimeQueries, 3 + 2 * slot);
}
void DestroyFrameTiming()
{
    if (FrameTimeQueries && TimeDestroyPool)
    {
        TimeDestroyPool(Device, FrameTimeQueries, nullptr);
    }
    FrameTimeQueries = 0;
    FrameTimeChecked = FrameTimeActive = false;
    TimeCreatePool = nullptr;
    TimeDestroyPool = nullptr;
    TimeReset = nullptr;
    TimeStamp = nullptr;
    TimeResults = nullptr;
}
void BeginFrameTiming()
{
    TimedStages.Count = 0;
    if (!ProfileStages)
    {
        FrameTimeActive = false;
        return;
    }
    if (!FrameTimeChecked)
    {
        FrameTimeChecked = true;
        TimeCreatePool = reinterpret_cast<PFN_vkCreateQueryPool>(GetDeviceProcAddress(Device, "vkCreateQueryPool"));
        TimeDestroyPool = reinterpret_cast<PFN_vkDestroyQueryPool>(GetDeviceProcAddress(Device, "vkDestroyQueryPool"));
        TimeReset = reinterpret_cast<PFN_vkCmdResetQueryPool>(GetDeviceProcAddress(Device, "vkCmdResetQueryPool"));
        TimeStamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(GetDeviceProcAddress(Device, "vkCmdWriteTimestamp"));
        TimeResults =
            reinterpret_cast<PFN_vkGetQueryPoolResults>(GetDeviceProcAddress(Device, "vkGetQueryPoolResults"));
        if (FrameTimeBits && FrameTimeBits <= 64 && std::isfinite(DeviceLimits.timestampPeriod) &&
            DeviceLimits.timestampPeriod > 0 && TimeCreatePool && TimeDestroyPool && TimeReset && TimeStamp &&
            TimeResults)
        {
            VkQueryPoolCreateInfo create{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            create.queryType = VK_QUERY_TYPE_TIMESTAMP;
            create.queryCount = GpuStageList::QueryCount;
            if (TimeCreatePool(Device, &create, nullptr, &FrameTimeQueries) != VK_SUCCESS)
            {
                FrameTimeQueries = 0;
            }
        }
    }
    FrameTimeActive = FrameTimeQueries != 0;
    if (!FrameTimeActive)
    {
        return;
    }
    TimeReset(CommandBuffer, FrameTimeQueries, 0, GpuStageList::QueryCount);
    TimeStamp(CommandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, FrameTimeQueries, 0);
}
void EndFrameTiming()
{
    if (FrameTimeActive)
    {
        TimeStamp(CommandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, FrameTimeQueries, 1);
    }
}
void ReadFrameTiming()
{
    if (!FrameTimeActive)
    {
        return;
    }
    std::uint64_t ticks[GpuStageList::QueryCount]{};
    if (TimeResults(Device, FrameTimeQueries, 0, 2 + 2 * TimedStages.Count, sizeof(ticks), ticks, sizeof(ticks[0]), VK_QUERY_RESULT_64_BIT) !=
        VK_SUCCESS)
    {
        return;
    }
    const unsigned long long mask = FrameTimeBits == 64 ? UINT64_MAX : (std::uint64_t{1} << FrameTimeBits) - 1;
    constexpr double NanosecondsToMilliseconds = 1.0 / 1000000;
    for (unsigned i = 0; i < TimedStages.Count; ++i)
    {
        const std::uint64_t delta = (ticks[3 + i * 2] - ticks[2 + i * 2]) & mask;
        TimedStages.Publish(i, double(delta) * DeviceLimits.timestampPeriod * NanosecondsToMilliseconds,
                            PendingFrame.Statistics, PendingFrame.Statistics.FrameNumber);
    }
    const double elapsed =
        double((ticks[1] - ticks[0]) & mask) * double(DeviceLimits.timestampPeriod) * NanosecondsToMilliseconds;
    if (std::isfinite(elapsed) && elapsed >= 0)
    {
        PendingFrame.Statistics.GpuFrameMilliseconds = elapsed;
        PendingFrame.Statistics.GpuFrameTimingAvailable = true;
    }
}
