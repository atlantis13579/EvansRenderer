struct FrameTimingQueries
{
    ComPtr<ID3D11Query> Disjoint, Begin, End;
    GpuStageList Stages;
    std::array<ComPtr<ID3D11Query>, 2 * GpuStageList::Capacity> StageQueries;
    bool Pending = false, Valid = false;
    std::uint64_t Frame = 0;
};
std::array<FrameTimingQueries, 4> FrameTimings;
int ActiveFrameTiming = -1;
bool ProfileStages = false;
int BeginGpuStage(const char* name)
{
    if (!ProfileStages || !FrameOpen || ActiveFrameTiming < 0)
    {
        return -1;
    }
    FrameTimingQueries& timing = FrameTimings[unsigned(ActiveFrameTiming)];
    const unsigned slot = timing.Stages.Count;
    if (slot == GpuStageList::Capacity)
    {
        return -1;
    }
    const D3D11_QUERY_DESC desc{D3D11_QUERY_TIMESTAMP, 0};
    for (unsigned i = slot * 2; i < slot * 2 + 2; ++i)
    {
        if (!timing.StageQueries[i] && FAILED(Device->CreateQuery(&desc, timing.StageQueries[i].GetAddressOf())))
        {
            return -1;
        }
    }
    Context->End(timing.StageQueries[slot * 2].Get());
    return timing.Stages.Add(name);
}
void EndGpuStage(unsigned slot)
{
    Context->End(FrameTimings[unsigned(ActiveFrameTiming)].StageQueries[slot * 2 + 1].Get());
}
void BeginFrameTiming()
{
    if (!ProfileStages)
    {
        ActiveFrameTiming = -1;
        return;
    }
    for (unsigned index = 0; index < FrameTimings.size(); ++index)
    {
        Evans::Renderer::DX11RHI::Impl::FrameTimingQueries& timing = FrameTimings[index];
        if (timing.Pending)
        {
            continue;
        }
        D3D11_QUERY_DESC desc{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        if (!timing.Disjoint && FAILED(Device->CreateQuery(&desc, &timing.Disjoint)))
        {
            return;
        }
        desc.Query = D3D11_QUERY_TIMESTAMP;
        if (!timing.Begin && FAILED(Device->CreateQuery(&desc, &timing.Begin)))
        {
            return;
        }
        if (!timing.End && FAILED(Device->CreateQuery(&desc, &timing.End)))
        {
            return;
        }
        timing.Frame = PendingFrame.Statistics.FrameNumber;
        timing.Stages.Count = 0;
        Context->Begin(timing.Disjoint.Get());
        Context->End(timing.Begin.Get());
        ActiveFrameTiming = int(index);
        return;
    }
}
void EndFrameTiming(bool valid)
{
    if (ActiveFrameTiming < 0)
    {
        return;
    }
    Evans::Renderer::DX11RHI::Impl::FrameTimingQueries& timing = FrameTimings[unsigned(ActiveFrameTiming)];
    Context->End(timing.End.Get());
    Context->End(timing.Disjoint.Get());
    timing.Pending = true;
    timing.Valid = valid;
    ActiveFrameTiming = -1;
}
void CollectFrameTiming()
{
    // Readback frames complete these queries before collection. Presentation
    // frames can report a recent completed interval without stalling the GPU.
    std::uint64_t newest = 0;
    for (Evans::Renderer::DX11RHI::Impl::FrameTimingQueries& timing : FrameTimings)
    {
        if (!timing.Pending)
        {
            continue;
        }
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT clock{};
        UINT64 begin = 0, end = 0;
        if (Context->GetData(timing.Disjoint.Get(), &clock, sizeof(clock), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK ||
            Context->GetData(timing.Begin.Get(), &begin, sizeof(begin), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK ||
            Context->GetData(timing.End.Get(), &end, sizeof(end), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK)
        {
            continue;
        }
        timing.Pending = false;
        if (timing.Valid && !clock.Disjoint && clock.Frequency && end >= begin && timing.Frame >= newest)
        {
            newest = timing.Frame;
            PendingFrame.Statistics.GpuFrameMilliseconds = double(end - begin) * 1000.0 / double(clock.Frequency);
            PendingFrame.Statistics.GpuFrameTimingAvailable = true;
            PendingFrame.Statistics.GpuStageTimes.clear();
            for (unsigned i = 0; i < timing.Stages.Count; ++i)
            {
                UINT64 start = 0, finish = 0;
                if (Context->GetData(timing.StageQueries[i * 2].Get(), &start, sizeof(start),
                                     D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                    Context->GetData(timing.StageQueries[i * 2 + 1].Get(), &finish, sizeof(finish),
                                     D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK && finish >= start)
                {
                    timing.Stages.Publish(i, double(finish - start) * 1000 / double(clock.Frequency),
                                          PendingFrame.Statistics, timing.Frame);
                }
            }
        }
    }
}
