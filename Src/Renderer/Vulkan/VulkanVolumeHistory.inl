struct VolumeHistoryStorage
{
    VolumeHistoryState History;
    std::array<RawBuffer, 2> Buffers;
    VkDescriptorPool Pool = 0;
    std::array<VkDescriptorSet, VolumeHistoryMaximumPasses> Sets{};
};
std::array<VolumeHistoryStorage, 1> VolumeHistories;
VkDescriptorSetLayout VolumeHistorySetLayout = 0;
VkPipelineLayout VolumeHistoryLayout = 0;
VkPipeline VolumeHistoryCompute = 0, VolumeHistoryComposite = 0;
VkSampler VolumeHistorySampler = 0;
std::array<VkShaderModule, 2> VolumeHistoryModules{};
void FinishVolumeHistory(bool publish)
{
    for (Evans::Renderer::VulkanRHI::Impl::VolumeHistoryStorage& state : VolumeHistories)
    {
        state.History.Finish(publish);
    }
}
void DestroyVolumeHistory()
{
    for (Evans::Renderer::VulkanRHI::Impl::VolumeHistoryStorage& state : VolumeHistories)
    {
        for (Evans::Renderer::VulkanRHI::Impl::RawBuffer& buffer : state.Buffers)
        {
            DestroyRawBuffer(buffer);
        }
        if (state.Pool)
        {
            DestroyDescriptorPoolFunction(Device, state.Pool, nullptr);
        }
        state = {};
    }
    if (VolumeHistorySampler)
    {
        DestroySamplerFunction(Device, VolumeHistorySampler, nullptr);
    }
    VolumeHistorySampler = 0;
    if (VolumeHistoryCompute)
    {
        DestroyPipelineFunction(Device, VolumeHistoryCompute, nullptr);
    }
    VolumeHistoryCompute = 0;
    if (VolumeHistoryComposite)
    {
        DestroyPipelineFunction(Device, VolumeHistoryComposite, nullptr);
    }
    VolumeHistoryComposite = 0;
    for (unsigned long long& module : VolumeHistoryModules)
    {
        if (module)
        {
            DestroyShaderModuleFunction(Device, module, nullptr);
        }
        module = 0;
    }
    if (VolumeHistoryLayout)
    {
        DestroyPipelineLayoutFunction(Device, VolumeHistoryLayout, nullptr);
    }
    VolumeHistoryLayout = 0;
    if (VolumeHistorySetLayout)
    {
        DestroyDescriptorSetLayoutFunction(Device, VolumeHistorySetLayout, nullptr);
    }
    VolumeHistorySetLayout = 0;
}
bool EnsureVolumeHistory(VolumeHistoryStorage& state, std::size_t bytes)
{
    if (!GraphicsQueueHasCompute || bytes > DeviceLimits.maxStorageBufferRange ||
        DeviceLimits.maxComputeWorkGroupInvocations < VolumeHistoryThreads)
    {
        return Fail("Vulkan volume history exceeds compute or storage limits");
    }
    if (!LoadDevice(DistanceCreateCompute, "vkCreateComputePipelines") ||
        !LoadDevice(DistanceDispatch, "vkCmdDispatch"))
    {
        return false;
    }
    if (state.Buffers[0].Size != bytes)
    {
        std::array<RawBuffer, 2> buffers;
        for (Evans::Renderer::VulkanRHI::Impl::RawBuffer& buffer : buffers)
        {
            if (!CreateRawBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                 buffer))
            {
                for (Evans::Renderer::VulkanRHI::Impl::RawBuffer& candidate : buffers)
                {
                    DestroyRawBuffer(candidate);
                }
                return false;
            }
        }
        for (Evans::Renderer::VulkanRHI::Impl::RawBuffer& buffer : state.Buffers)
        {
            DestroyRawBuffer(buffer);
        }
        state.Buffers = buffers;
        state.History.Invalidate();
    }
    if (!VolumeHistorySampler)
    {
        VkSamplerCreateInfo create{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        create.magFilter = create.minFilter = VK_FILTER_NEAREST;
        create.addressModeU = create.addressModeV = create.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!Check(CreateSamplerFunction(Device, &create, nullptr, &VolumeHistorySampler),
                   "Create volume history sampler"))
        {
            return false;
        }
    }
    if (!VolumeHistorySetLayout)
    {
        VkDescriptorSetLayoutBinding bindings[7]{};
        for (unsigned slot = 0; slot < std::size(bindings); ++slot)
        {
            const unsigned int stages = VK_SHADER_STAGE_COMPUTE_BIT |
                                        ((slot == 0 || slot == 1 || slot == 5) ? VK_SHADER_STAGE_FRAGMENT_BIT : 0);
            bindings[slot] = {slot,
                              slot == 0  ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                              : slot < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                         : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                              1, stages, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        create.bindingCount = unsigned(std::size(bindings));
        create.pBindings = bindings;
        if (!Check(CreateDescriptorSetLayoutFunction(Device, &create, nullptr, &VolumeHistorySetLayout),
                   "Create volume history descriptors"))
        {
            return false;
        }
    }
    if (!VolumeHistoryLayout)
    {
        VkPipelineLayoutCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        create.setLayoutCount = 1;
        create.pSetLayouts = &VolumeHistorySetLayout;
        if (!Check(CreatePipelineLayoutFunction(Device, &create, nullptr, &VolumeHistoryLayout),
                   "Create volume history pipeline layout"))
        {
            return false;
        }
    }
    if (!state.Pool)
    {
        const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, VolumeHistoryMaximumPasses},
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * VolumeHistoryMaximumPasses},
                                           {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * VolumeHistoryMaximumPasses}};
        VkDescriptorPoolCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        create.maxSets = VolumeHistoryMaximumPasses;
        create.poolSizeCount = unsigned(std::size(sizes));
        create.pPoolSizes = sizes;
        if (!Check(CreateDescriptorPoolFunction(Device, &create, nullptr, &state.Pool),
                   "Create volume history descriptor pool"))
        {
            return false;
        }
    }
    for (unsigned long long& set : state.Sets)
    {
        if (!set)
        {
            VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocate.descriptorPool = state.Pool;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &VolumeHistorySetLayout;
            if (!Check(AllocateDescriptorSets(Device, &allocate, &set), "Allocate volume history descriptors"))
            {
                return false;
            }
        }
    }
    if (!VolumeHistoryCompute)
    {
        constexpr VulkanShaderProgram program{"VolumeTemporal.glsl", VulkanShaderStage::Compute,
                                              "EVANS_DENOISE_COMPUTE=1"};
        VkShaderModule module = 0;
        if (!CreateVulkanShaderModule(Device, CreateShaderModuleFunction, program, module, LastError))
        {
            return false;
        }
        VkComputePipelineCreateInfo create{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        create.layout = VolumeHistoryLayout;
        create.basePipelineIndex = -1;
        create.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        nullptr,
                        0,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        module,
                        "main",
                        nullptr};
        const int status = Evans::Renderer::CreateCachedVulkanComputePipelines(DistanceCreateCompute, Device, 0, 1,
                                                                               &create, nullptr, &VolumeHistoryCompute);
        DestroyShaderModuleFunction(Device, module, nullptr);
        if (!Check(status, "Create volume history compute pipeline"))
        {
            return false;
        }
    }
    constexpr VulkanShaderProgram shaders[]{
        {"VolumeTemporal.glsl", VulkanShaderStage::Vertex, "EVANS_DENOISE_COMPOSITE=1;EVANS_VERTEX_STAGE=1"},
        {"VolumeTemporal.glsl", VulkanShaderStage::Fragment, "EVANS_DENOISE_COMPOSITE=1"}};
    return CreateFullscreenPipeline(shaders, VolumeHistoryModules, VolumeLightRenderPass, VolumeHistoryComposite,
                                    VolumeHistoryLayout);
}
bool ResolveVolumeHistory(const GlobalIlluminationDesc& camera, const VolumeHistoryDesc& volume, RawImage& source,
                          VkFramebuffer framebuffer)
{

    Evans::Renderer::VulkanRHI::Impl::VolumeHistoryStorage& state = VolumeHistories[0];
    if (!EnsureVolumeHistory(state,
                             std::size_t(volume.Grid.AtlasWidth()) * volume.Grid.Height * sizeof(VolumeHistoryPixel)))
    {
        return false;
    }
    VolumeHistoryFrame frame;
    if (!BuildVolumeHistoryFrame(camera, volume, state.History.CanReuse(), frame, LastError))
    {
        return false;
    }

    RawImage* inputs[]{&source, &source, &source, &source};
    VkDescriptorImageInfo images[4]{};
    for (unsigned slot = 0; slot < 4; ++slot)
    {
        TransitionImage(CommandBuffer, *inputs[slot], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        images[slot] = {VolumeHistorySampler, inputs[slot]->View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    for (unsigned pass = 0; pass < 2; ++pass)
    {
        const bool composite = pass == 1;
        const unsigned long long offset = AlignUp(UniformOffset, UniformAlignment);
        if (offset > UniformBufferSize || sizeof(frame) > UniformBufferSize - offset)
        {
            return Fail("VolumeHistory exhausted the uniform arena");
        }
        frame.Filter.X = pass ? float(1u << (pass - 1)) : 0;
        std::memcpy(static_cast<std::uint8_t*>(UniformBuffer.Mapped) + offset, &frame, sizeof(frame));
        UniformOffset = offset + sizeof(frame);
        const VkDescriptorBufferInfo uniform{UniformBuffer.Buffer, 0, sizeof(frame)},
            buffers[]{{state.Buffers[read].Buffer, 0, state.Buffers[read].Size},
                      {state.Buffers[write].Buffer, 0, state.Buffers[write].Size}};
        VkWriteDescriptorSet writes[7]{};
        for (unsigned slot = 0; slot < 7; ++slot)
        {
            Evans::Renderer::VulkanABI::VkWriteDescriptorSet& w = writes[slot];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = state.Sets[pass];
            w.dstBinding = slot;
            w.descriptorCount = 1;
            w.descriptorType = slot == 0  ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                               : slot < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                          : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            if (slot == 0)
            {
                w.pBufferInfo = &uniform;
            }
            else if (slot < 5)
            {
                w.pImageInfo = &images[slot - 1];
            }
            else
            {
                w.pBufferInfo = &buffers[slot - 5];
            }
        }
        UpdateDescriptorSets(Device, 7, writes, 0, nullptr);
        const unsigned int dynamicOffset = std::uint32_t(offset);
        LumenDistanceBarrier(state.Buffers[read], VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             composite ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        if (!composite)
        {
            LumenDistanceBarrier(state.Buffers[write], VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            CmdBindPipeline(CommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, VolumeHistoryCompute);
            CmdBindDescriptorSets(CommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, VolumeHistoryLayout, 0, 1,
                                  &state.Sets[pass], 1, &dynamicOffset);
            const unsigned int groups = (frame.Extent.Z + VolumeHistoryThreads - 1) / VolumeHistoryThreads;
            DistanceDispatch(CommandBuffer, std::min(groups, VolumeHistoryColumns),
                             (groups + VolumeHistoryColumns - 1) / VolumeHistoryColumns, 1);
            read = write;
            write = state.History.ReadIndex();
        }
        else
        {
            Evans::Renderer::VulkanRHI::Impl::RawImage& destination = source;
            TransitionImage(CommandBuffer, destination, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            const VkClearValue clear{};
            VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            begin.renderPass = VolumeLightRenderPass;
            begin.framebuffer = framebuffer;
            begin.renderArea = {{0, 0}, {destination.Width, destination.Height}};
            begin.clearValueCount = 1;
            begin.pClearValues = &clear;
            CmdBeginRenderPass(CommandBuffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
            const VkViewport viewport{0, 0, float(volume.Grid.AtlasWidth()), float(volume.Grid.AtlasHeight()), 0, 1};
            CmdSetViewport(CommandBuffer, 0, 1, &viewport);
            CmdSetScissor(CommandBuffer, 0, 1, &begin.renderArea);
            CmdBindPipeline(CommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, VolumeHistoryComposite);
            CmdBindDescriptorSets(CommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, VolumeHistoryLayout, 0, 1,
                                  &state.Sets[pass], 1, &dynamicOffset);
            CmdDraw(CommandBuffer, 3, 1, 0, 0);
            CmdEndRenderPass(CommandBuffer);
        }
    }
    state.History.Record();
    return true;
}
