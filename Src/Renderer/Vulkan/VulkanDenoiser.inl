struct DenoiserStorage
{
    DenoiserHistory History;
    std::array<RawBuffer, 4> Buffers;
    VkDescriptorPool Pool = 0;
    std::array<VkDescriptorSet, DenoiserMaximumPasses> Sets{};
};
std::array<DenoiserStorage, unsigned(DenoiserSignal::Count)> Denoisers;
VkDescriptorSetLayout DenoiserSetLayout = 0;
VkPipelineLayout DenoiserLayout = 0;
VkPipeline DenoiserCompute = 0, DenoiserComposite = 0;
VkSampler DenoiserSampler = 0;
std::array<VkShaderModule, 2> DenoiserModules{};
void FinishDenoiser(bool publish)
{
    for (Evans::Renderer::VulkanRHI::Impl::DenoiserStorage& state : Denoisers)
    {
        state.History.Finish(publish);
    }
}
void DestroyDenoiser()
{
    for (Evans::Renderer::VulkanRHI::Impl::DenoiserStorage& state : Denoisers)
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
    if (DenoiserSampler)
    {
        DestroySamplerFunction(Device, DenoiserSampler, nullptr);
    }
    DenoiserSampler = 0;
    if (DenoiserCompute)
    {
        DestroyPipelineFunction(Device, DenoiserCompute, nullptr);
    }
    DenoiserCompute = 0;
    if (DenoiserComposite)
    {
        DestroyPipelineFunction(Device, DenoiserComposite, nullptr);
    }
    DenoiserComposite = 0;
    for (unsigned long long& module : DenoiserModules)
    {
        if (module)
        {
            DestroyShaderModuleFunction(Device, module, nullptr);
        }
        module = 0;
    }
    if (DenoiserLayout)
    {
        DestroyPipelineLayoutFunction(Device, DenoiserLayout, nullptr);
    }
    DenoiserLayout = 0;
    if (DenoiserSetLayout)
    {
        DestroyDescriptorSetLayoutFunction(Device, DenoiserSetLayout, nullptr);
    }
    DenoiserSetLayout = 0;
}
bool EnsureDenoiser(DenoiserStorage& state, std::size_t bytes)
{
    if (!GraphicsQueueHasCompute || bytes > DeviceLimits.maxStorageBufferRange ||
        DeviceLimits.maxComputeWorkGroupInvocations < DenoiserThreads)
    {
        return Fail("Vulkan denoiser exceeds compute or storage limits");
    }
    if (!LoadDevice(DistanceCreateCompute, "vkCreateComputePipelines") ||
        !LoadDevice(DistanceDispatch, "vkCmdDispatch"))
    {
        return false;
    }
    if (state.Buffers[0].Size != bytes)
    {
        std::array<RawBuffer, 4> buffers;
        for (Evans::Renderer::VulkanRHI::Impl::RawBuffer& buffer : buffers)
        {
            if (!CreateRawBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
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
    if (!DenoiserSampler)
    {
        VkSamplerCreateInfo create{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        create.magFilter = create.minFilter = VK_FILTER_NEAREST;
        create.addressModeU = create.addressModeV = create.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!Check(CreateSamplerFunction(Device, &create, nullptr, &DenoiserSampler), "Create denoiser sampler"))
        {
            return false;
        }
    }
    if (!DenoiserSetLayout)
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
        if (!Check(CreateDescriptorSetLayoutFunction(Device, &create, nullptr, &DenoiserSetLayout),
                   "Create denoiser descriptors"))
        {
            return false;
        }
    }
    if (!DenoiserLayout)
    {
        VkPipelineLayoutCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        create.setLayoutCount = 1;
        create.pSetLayouts = &DenoiserSetLayout;
        if (!Check(CreatePipelineLayoutFunction(Device, &create, nullptr, &DenoiserLayout),
                   "Create denoiser pipeline layout"))
        {
            return false;
        }
    }
    if (!state.Pool)
    {
        const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, DenoiserMaximumPasses},
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * DenoiserMaximumPasses},
                                           {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * DenoiserMaximumPasses}};
        VkDescriptorPoolCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        create.maxSets = DenoiserMaximumPasses;
        create.poolSizeCount = unsigned(std::size(sizes));
        create.pPoolSizes = sizes;
        if (!Check(CreateDescriptorPoolFunction(Device, &create, nullptr, &state.Pool),
                   "Create denoiser descriptor pool"))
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
            allocate.pSetLayouts = &DenoiserSetLayout;
            if (!Check(AllocateDescriptorSets(Device, &allocate, &set), "Allocate denoiser descriptors"))
            {
                return false;
            }
        }
    }
    if (!DenoiserCompute)
    {
        constexpr VulkanShaderProgram program{"SpatiotemporalDenoiser.glsl", VulkanShaderStage::Compute,
                                              "EVANS_DENOISE_COMPUTE=1"};
        VkShaderModule module = 0;
        if (!CreateVulkanShaderModule(Device, CreateShaderModuleFunction, program, module, LastError))
        {
            return false;
        }
        VkComputePipelineCreateInfo create{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        create.layout = DenoiserLayout;
        create.basePipelineIndex = -1;
        create.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        nullptr,
                        0,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        module,
                        "main",
                        nullptr};
        const int status = Evans::Renderer::CreateCachedVulkanComputePipelines(DistanceCreateCompute, Device, 0, 1,
                                                                               &create, nullptr, &DenoiserCompute);
        DestroyShaderModuleFunction(Device, module, nullptr);
        if (!Check(status, "Create denoiser compute pipeline"))
        {
            return false;
        }
    }
    constexpr VulkanShaderProgram shaders[]{
        {"SpatiotemporalDenoiser.glsl", VulkanShaderStage::Vertex, "EVANS_DENOISE_COMPOSITE=1;EVANS_VERTEX_STAGE=1"},
        {"SpatiotemporalDenoiser.glsl", VulkanShaderStage::Fragment, "EVANS_DENOISE_COMPOSITE=1"}};
    return CreateFullscreenPipeline(shaders, DenoiserModules, HdrRenderPass, DenoiserComposite, DenoiserLayout);
}
bool ResolveDenoiser(const GlobalIlluminationDesc& camera, DenoiserSignal signal, RawImage& source,
                     VkFramebuffer framebuffer, RawImage* guide = nullptr, RawImage* output = nullptr)
{
    const Evans::Techniques::DenoisingSettings settings =
        Techniques::SanitizeDenoisingSettings(FrameRayRadianceSettings.Denoising);
    if (!settings.Enabled)
    {
        return true;
    }
    Evans::Renderer::VulkanRHI::Impl::DenoiserStorage& state = Denoisers[unsigned(signal)];
    if (!EnsureDenoiser(state, std::size_t(CreateInfo.Width) * CreateInfo.Height * sizeof(DenoiserPixel)))
    {
        return false;
    }
    DenoiserFrame frame;
    if (!BuildDenoiserFrame(camera, settings, CreateInfo.Width, CreateInfo.Height, state.History.CanReuse(), frame,
                            LastError))
    {
        return false;
    }
    frame.Filter.W = guide ? 1.0f : 0.0f;
    RawImage* inputs[]{&source, &MainDepth, guide ? guide : &GBufferImages[1],
                       guide ? &source : &MotionImages[MotionVelocity]};
    VkDescriptorImageInfo images[4]{};
    for (unsigned slot = 0; slot < 4; ++slot)
    {
        TransitionImage(CommandBuffer, *inputs[slot], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        images[slot] = {DenoiserSampler, inputs[slot]->View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    for (unsigned pass = 0; pass <= settings.Iterations + 1; ++pass)
    {
        const bool composite = pass == settings.Iterations + 1;
        GpuStageScope timing(*this, composite ? "Denoiser composite" : pass ? "Denoiser a-trous filter" : "Denoiser temporal resolve");
        const unsigned long long offset = AlignUp(UniformOffset, UniformAlignment);
        if (offset > UniformBufferSize || sizeof(frame) > UniformBufferSize - offset)
        {
            return Fail("Denoiser exhausted the uniform arena");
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
            CmdBindPipeline(CommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, DenoiserCompute);
            CmdBindDescriptorSets(CommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, DenoiserLayout, 0, 1,
                                  &state.Sets[pass], 1, &dynamicOffset);
            const unsigned int groups = (frame.Extent.Z + DenoiserThreads - 1) / DenoiserThreads;
            DistanceDispatch(CommandBuffer, std::min(groups, DenoiserColumns),
                             (groups + DenoiserColumns - 1) / DenoiserColumns, 1);
            read = write;
            write = 2 + (pass % 2);
        }
        else
        {
            Evans::Renderer::VulkanRHI::Impl::RawImage& destination = output ? *output : source;
            TransitionImage(CommandBuffer, destination, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            const VkClearValue clear{};
            VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            begin.renderPass = HdrRenderPass;
            begin.framebuffer = framebuffer;
            begin.renderArea = {{0, 0}, {destination.Width, destination.Height}};
            begin.clearValueCount = 1;
            begin.pClearValues = &clear;
            CmdBeginRenderPass(CommandBuffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
            const VkViewport viewport{0, 0, float(CreateInfo.Width), float(CreateInfo.Height), 0, 1};
            CmdSetViewport(CommandBuffer, 0, 1, &viewport);
            CmdSetScissor(CommandBuffer, 0, 1, &begin.renderArea);
            CmdBindPipeline(CommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, DenoiserComposite);
            CmdBindDescriptorSets(CommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, DenoiserLayout, 0, 1,
                                  &state.Sets[pass], 1, &dynamicOffset);
            CmdDraw(CommandBuffer, 3, 1, 0, 0);
            CmdEndRenderPass(CommandBuffer);
        }
    }
    state.History.Record();
    return true;
}
