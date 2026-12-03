// Native argument storage is retained by frame command ownership. Logical draw
// batches expire together at presentation/abort; geometry is locked meanwhile.
struct NaniteDrawRecord
{
    std::shared_ptr<const std::vector<NaniteClusterDraw>> Draws;
    std::shared_ptr<NaniteFrameBuffer> Ranges, Arguments, SourceIndices;
    std::unique_ptr<NaniteBinLayout> Binning;
    std::vector<bool> Submitted;
    std::uint64_t Visibility = 0;
    NaniteVisibilityPhase Phase = NaniteVisibilityPhase::Main;
};
std::unordered_map<std::uint64_t, std::shared_ptr<NaniteDrawRecord>> NaniteDrawBatches;
NaniteDrawRecord* ActiveNaniteDraw = nullptr;
unsigned ActiveNaniteQuery = 0, ActiveNaniteBin = 0;
std::vector<BufferHandle> NaniteCopyLocks;
unsigned NaniteArgumentOffset() const
{
    return unsigned((ActiveNaniteDraw->Binning
                         ? ActiveNaniteDraw->Binning->Constants.Source.W + ActiveNaniteBin * NaniteDrawArgumentWords
                         : ActiveNaniteQuery * NaniteDrawArgumentWords) *
                    sizeof(unsigned));
}
std::size_t NaniteDrawBytes = 0;
void FinishNaniteDraws()
{
    ActiveNaniteDraw = nullptr;
    NaniteDrawBatches.clear();
    NaniteDrawBytes = 0;
    NaniteCopyLocks.clear();
    // Published decisions support diagnostic reads, never another frame's draw
    // preparation. Release CPU descriptors and queries after their last consumer.
    for (std::pair<const unsigned long long, std::shared_ptr<Evans::Renderer::VulkanRHI::Impl::NaniteVisibilityRecord>>&
             item : NaniteDecisions)
    {
        if (item.second->Info.Published)
        {
            item.second->QueryRecords.reset();
            item.second->Draws.reset();
            item.second->Queries.reset();
        }
    }
}
bool NaniteBufferLocked(BufferHandle buffer) const
{
    if (std::find(NaniteCopyLocks.begin(), NaniteCopyLocks.end(), buffer) != NaniteCopyLocks.end())
    {
        return true;
    }
    for (const std::pair<const unsigned long long, std::shared_ptr<Evans::Renderer::VulkanRHI::Impl::NaniteDrawRecord>>&
             pair : NaniteDrawBatches)
    {
        for (const Evans::Renderer::NaniteClusterDraw& draw : *pair.second->Draws)
        {
            if (draw.VertexBuffer == buffer || draw.IndexBuffer == buffer)
            {
                return true;
            }
        }
    }
    return false;
}
bool NaniteMainDrawsComplete(const std::shared_ptr<const std::vector<NaniteClusterDraw>>& draws) const
{
    for (const std::pair<const unsigned long long, std::shared_ptr<Evans::Renderer::VulkanRHI::Impl::NaniteDrawRecord>>&
             pair : NaniteDrawBatches)
    {
        if (pair.second->Draws == draws && pair.second->Phase == NaniteVisibilityPhase::Main)
        {
            return std::all_of(pair.second->Submitted.begin(), pair.second->Submitted.end(),
                               [](bool value)
                               {
                                   return value;
                               });
        }
    }
    return false;
}
bool PrepareNaniteBinCommands(NaniteDrawRecord& record, const NaniteVisibilityRecord& visibility)
{
    const Evans::Renderer::NaniteBinLayout& layout = *record.Binning;
    if (!CreateNaniteFrameBuffer(unsigned(layout.Metadata.size()), layout.Metadata.data(), false, record.Ranges) ||
        !CreateNaniteFrameBuffer(layout.SourceIndexWords, nullptr, true, record.SourceIndices) ||
        !CreateNaniteFrameBuffer(layout.OutputWords, nullptr, true, record.Arguments, true, true))
    {
        return false;
    }
    NaniteCopyLocks.reserve(NaniteCopyLocks.size() + layout.Bins.size());
    for (const Evans::Renderer::NaniteDrawBin& bin : layout.Bins)
    {
        NaniteCopyLocks.push_back((*record.Draws)[bin.FirstDraw].IndexBuffer);
    }
    if (!LoadDevice(NaniteCopyBuffer, "vkCmdCopyBuffer"))
    {
        return false;
    }
    std::shared_ptr<Evans::Renderer::VulkanRHI::Impl::NaniteFrameCommandResources> retention =
        std::make_shared<NaniteFrameCommandResources>(*this);
    retention->Buffers = {record.SourceIndices, record.Arguments, record.Ranges, visibility.Data};
    NaniteFrameWork.push_back(retention);
    for (const Evans::Renderer::NaniteDrawBin& bin : layout.Bins)
    {
        const Evans::Renderer::VulkanRHI::Impl::RawBuffer& source =
            Buffers.at((*record.Draws)[bin.FirstDraw].IndexBuffer.Value).Allocation;
        VkBufferMemoryBarrier readable{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        readable.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        readable.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        readable.srcQueueFamilyIndex = readable.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        readable.buffer = source.Buffer;
        readable.size = source.Size;
        CmdPipelineBarrier(CommandBuffer,
                           VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &readable, 0, nullptr);
        const VkBufferCopy region{VkDeviceSize(bin.FirstIndex) * sizeof(unsigned),
                                  VkDeviceSize(bin.OutputIndex) * sizeof(unsigned),
                                  VkDeviceSize(bin.IndexCount) * sizeof(unsigned)};
        NaniteCopyBuffer(CommandBuffer, source.Buffer, record.SourceIndices->Allocation.Buffer, 1, &region);
    }
    VkBufferMemoryBarrier readable{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    readable.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    readable.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    readable.srcQueueFamilyIndex = readable.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readable.buffer = record.SourceIndices->Allocation.Buffer;
    readable.size = record.SourceIndices->Allocation.Size;
    CmdPipelineBarrier(CommandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                       nullptr, 1, &readable, 0, nullptr);
    Evans::Renderer::NaniteVisibilityConstants constants = layout.Constants;
    constants.Counts.W = unsigned(record.Phase);
    const unsigned jobs[]{constants.Counts.Y, constants.Counts.Z, constants.Counts.X};
    for (unsigned pass = 0; pass < 3; ++pass)
    {
        constants.Target.Z = jobs[pass];
        constants.Target.W = std::min(jobs[pass], NaniteDrawDispatchColumns);
        const unsigned rows = (jobs[pass] + constants.Target.W - 1) / constants.Target.W;
        if (!DispatchNaniteFrame(4 + pass, constants, constants.Target.W, rows, record.Ranges, visibility.Data,
                                 record.SourceIndices, record.Arguments, false))
        {
            return false;
        }
    }
    VkBufferMemoryBarrier ready{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
    ready.srcQueueFamilyIndex = ready.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ready.buffer = record.Arguments->Allocation.Buffer;
    ready.size = record.Arguments->Allocation.Size;
    CmdPipelineBarrier(CommandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 1,
                       &ready, 0, nullptr);
    return true;
}
bool PrepareNaniteDraws(NaniteVisibilityHandle visibility, const std::vector<NaniteClusterDraw>& draws,
                        NaniteDrawHandle& output, bool binned = false)
{
    if (!ValidateNaniteRecording() || FrameSampleCount != 1)
    {
        return Fail("Nanite draws require a single-sample frame between passes");
    }
    const auto found = NaniteDecisions.find(visibility.Value);
    if (found == NaniteDecisions.end() || found->second->Info.Published ||
        found->second->Info.Frame != FrameNanite.CurrentFrame() || found->second->Info.QueryCount != draws.size())
    {
        return Fail("Nanite draws require matching current-frame visibility");
    }
    for (const std::pair<const unsigned long long, std::shared_ptr<Evans::Renderer::VulkanRHI::Impl::NaniteDrawRecord>>&
             batch : NaniteDrawBatches)
    {
        if (batch.second->Visibility == visibility.Value)
        {
            return Fail("Nanite visibility already has draw commands");
        }
    }
    const Evans::Renderer::VulkanRHI::Impl::NaniteVisibilityRecord& visibilityRecord = *found->second;
    const bool post = visibilityRecord.Info.Phase == NaniteVisibilityPhase::Post;
    if ((!post && visibilityRecord.Draws) || (post && !visibilityRecord.Draws))
    {
        return Fail("Nanite main descriptors must be prepared once before retesting");
    }
    unsigned long long bytes =
        draws.size() * (sizeof(NaniteClusterDraw) +
                        sizeof(unsigned) * (NaniteDrawRangeWords + NaniteDrawArgumentWords) + sizeof(bool));
    if (NaniteDrawBatches.size() >= NaniteMaximumDrawBatches || bytes > NaniteMaximumDrawBytes - NaniteDrawBytes)
    {
        return Fail("Nanite draw frame budget exceeded");
    }
    std::unique_ptr<NaniteBinLayout> binning;
    if (binned)
    {
        binning = std::make_unique<NaniteBinLayout>();
        if (!BuildNaniteDrawBins(draws, *binning, LastError))
        {
            return false;
        }
        bytes += (binning->Metadata.size() + binning->OutputWords + binning->SourceIndexWords) * sizeof(unsigned);
        if (bytes > NaniteMaximumDrawBytes - NaniteDrawBytes)
        {
            return Fail("Nanite compacted index stream exceeds the frame budget");
        }
    }
    std::vector<unsigned> ranges;
    ranges.reserve(draws.size() * NaniteDrawRangeWords);
    for (unsigned i = 0; i < draws.size(); ++i)
    {
        const Evans::Renderer::NaniteClusterDraw& draw = draws[i];
        if (post && !SameNaniteDraw(draw, (*visibilityRecord.Draws)[i]))
        {
            return Fail("Nanite post draws must preserve main geometry, transforms and materials");
        }
        const auto vertices = Buffers.find(draw.VertexBuffer.Value), indices = Buffers.find(draw.IndexBuffer.Value);
        if (vertices == Buffers.end() || indices == Buffers.end())
        {
            return Fail("Nanite draw geometry handle is invalid");
        }
        if (!post && !ValidateNaniteClusterDraw(draw, (*visibilityRecord.QueryRecords)[i], vertices->second.Description,
                                                vertices->second.Bytes, indices->second.Description,
                                                indices->second.Bytes, LastError))
        {
            return false;
        }
        ranges.push_back(draw.FirstIndex);
        ranges.push_back(draw.IndexCount);
    }
    if (!EnsureNaniteFrameVisibility())
    {
        return false;
    }
    if (!LoadDevice(GpuDrawIndexedIndirect, "vkCmdDrawIndexedIndirect"))
    {
        return false;
    }
    std::shared_ptr<Evans::Renderer::VulkanRHI::Impl::NaniteDrawRecord> record = std::make_shared<NaniteDrawRecord>();
    record->Phase = visibilityRecord.Info.Phase;
    record->Visibility = visibility.Value;
    record->Draws = post ? visibilityRecord.Draws : std::make_shared<const std::vector<NaniteClusterDraw>>(draws);
    record->Submitted.resize(draws.size(), false);
    record->Binning = std::move(binning);
    if (binned)
    {
        if (!PrepareNaniteBinCommands(*record, visibilityRecord))
        {
            return false;
        }
    }
    else
    {
        if (!CreateNaniteFrameBuffer(unsigned(ranges.size()), ranges.data(), false, record->Ranges) ||
            !CreateNaniteFrameBuffer(unsigned(draws.size()) * NaniteDrawArgumentWords, nullptr, true, record->Arguments,
                                     true))
        {
            return false;
        }
        NaniteVisibilityConstants constants{};
        constants.Counts.X = unsigned(draws.size());
        constants.Counts.W = unsigned(record->Phase);
        const unsigned groups = (constants.Counts.X + NaniteVisibilityThreads - 1) / NaniteVisibilityThreads;
        constants.Target.W = std::min(groups, NaniteDrawDispatchColumns);
        const unsigned rows = (groups + constants.Target.W - 1) / constants.Target.W;
        if (!DispatchNaniteFrame(3, constants, constants.Target.W, rows, record->Ranges, visibilityRecord.Data,
                                 NaniteFrameDummy, record->Arguments, false))
        {
            return false;
        }
        VkBufferMemoryBarrier ready{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        ready.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        ready.srcQueueFamilyIndex = ready.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ready.buffer = record->Arguments->Allocation.Buffer;
        ready.size = record->Arguments->Allocation.Size;
        CmdPipelineBarrier(CommandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0,
                           0, nullptr, 1, &ready, 0, nullptr);
    }
    const NaniteDrawHandle handle{NewNaniteVisibilityIdentity()};
    NaniteDrawBatches.emplace(handle.Value, record);
    found->second->Draws = record->Draws;
    NaniteDrawBytes += bytes;
    PendingFrame.Statistics.NaniteDrawDispatchCount += binned ? 3 : 1;
    output = handle;
    return true;
}
