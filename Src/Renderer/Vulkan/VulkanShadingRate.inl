std::array<RawImage, 2> ShadingRateImages;
std::array<VkFramebuffer, 2> ShadingRateFramebuffers{};
VkDescriptorSetLayout ShadingRateSetLayout = 0;
VkPipelineLayout ShadingRateLayout = 0;
VkDescriptorPool ShadingRatePool = 0;
std::array<VkDescriptorSet, 2> ShadingRateSets{};
VkSampler ShadingRateSampler = 0;
VkPipeline ShadingRatePipeline = 0;
std::array<VkShaderModule, 2> ShadingRateModules{};
bool ShadingRatePrepared = false;
void DestroyShadingRate()
{
    for (unsigned long long& framebuffer : ShadingRateFramebuffers)
    {
        if (framebuffer)
        {
            DestroyFramebufferFunction(Device, framebuffer, nullptr);
        }
        framebuffer = 0;
    }
    for (Evans::Renderer::VulkanRHI::Impl::RawImage& image : ShadingRateImages)
    {
        DestroyRawImage(image);
    }
    if (ShadingRatePipeline)
    {
        DestroyPipelineFunction(Device, ShadingRatePipeline, nullptr);
    }
    ShadingRatePipeline = 0;
    for (unsigned long long& module : ShadingRateModules)
    {
        if (module)
        {
            DestroyShaderModuleFunction(Device, module, nullptr);
        }
        module = 0;
    }
    if (ShadingRatePool)
    {
        DestroyDescriptorPoolFunction(Device, ShadingRatePool, nullptr);
    }
    ShadingRatePool = 0;
    ShadingRateSets = {};
    if (ShadingRateLayout)
    {
        DestroyPipelineLayoutFunction(Device, ShadingRateLayout, nullptr);
    }
    ShadingRateLayout = 0;
    if (ShadingRateSetLayout)
    {
        DestroyDescriptorSetLayoutFunction(Device, ShadingRateSetLayout, nullptr);
    }
    ShadingRateSetLayout = 0;
    if (ShadingRateSampler)
    {
        DestroySamplerFunction(Device, ShadingRateSampler, nullptr);
    }
    ShadingRateSampler = 0;
    ShadingRatePrepared = false;
}
bool EnsureShadingRate()
{
    if (ShadingRateImages[1].Width != unsigned(CreateInfo.Width) ||
        ShadingRateImages[1].Height != unsigned(CreateInfo.Height))
    {
        DestroyShadingRate();
    }
    for (unsigned i = 0; i < 2; ++i)
    {
        if (!ShadingRateFramebuffers[i])
        {
            const int width = i ? CreateInfo.Width : (CreateInfo.Width + 3) / 4,
                      height = i ? CreateInfo.Height : (CreateInfo.Height + 3) / 4;
            if (!CreateRawImage(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                ShadingRateImages[i]))
            {
                return false;
            }
            if (!CreateFramebuffer(HdrRenderPass, &ShadingRateImages[i].View, 1, width, height,
                                   ShadingRateFramebuffers[i]))
            {
                return false;
            }
        }
    }
    if (!ShadingRateSetLayout)
    {
        std::array<VkDescriptorSetLayoutBinding, 12> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        for (unsigned i = 1; i <= 10; ++i)
        {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        }
        bindings[11] = {11, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        create.bindingCount = unsigned(bindings.size());
        create.pBindings = bindings.data();
        if (!Check(CreateDescriptorSetLayoutFunction(Device, &create, nullptr, &ShadingRateSetLayout),
                   "Create shading rate descriptors"))
        {
            return false;
        }
    }
    if (!ShadingRateLayout)
    {
        VkPipelineLayoutCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        create.setLayoutCount = 1;
        create.pSetLayouts = &ShadingRateSetLayout;
        if (!Check(CreatePipelineLayoutFunction(Device, &create, nullptr, &ShadingRateLayout),
                   "Create shading rate layout"))
        {
            return false;
        }
    }
    if (!ShadingRateSampler)
    {
        VkSamplerCreateInfo create{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        create.magFilter = create.minFilter = VK_FILTER_NEAREST;
        create.addressModeU = create.addressModeV = create.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!Check(CreateSamplerFunction(Device, &create, nullptr, &ShadingRateSampler), "Create shading rate sampler"))
        {
            return false;
        }
    }
    if (!ShadingRatePool)
    {
        const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2},
                                           {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 20},
                                           {VK_DESCRIPTOR_TYPE_SAMPLER, 2}};
        VkDescriptorPoolCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        create.maxSets = 2;
        create.poolSizeCount = 3;
        create.pPoolSizes = sizes;
        if (!Check(CreateDescriptorPoolFunction(Device, &create, nullptr, &ShadingRatePool),
                   "Create shading rate pool"))
        {
            return false;
        }
    }
    for (unsigned long long& set : ShadingRateSets)
    {
        if (!set)
        {
            VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocate.descriptorPool = ShadingRatePool;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &ShadingRateSetLayout;
            if (!Check(AllocateDescriptorSets(Device, &allocate, &set), "Allocate shading rate descriptor set"))
            {
                return false;
            }
        }
    }
    const VulkanShaderProgram shaders[]{{"ShadingRate.glsl", VulkanShaderStage::Vertex, "EVANS_VERTEX_STAGE=1"},
                                        {"ShadingRate.glsl", VulkanShaderStage::Fragment, ""}};
    return CreateFullscreenPipeline(shaders, ShadingRateModules, HdrRenderPass, ShadingRatePipeline,
                                    ShadingRateLayout) != 0;
}
bool ProcessRate(const ShadingRateFrame& frame)
{
    const bool resolve = frame.Extent.W != 0;
    if (!DeferredActive || !GBufferWritten || FrameSampleCount != 1 || frame.Extent.X != unsigned(CreateInfo.Width) ||
        frame.Extent.Y != unsigned(CreateInfo.Height) ||
        (resolve ? !ShadingRatePrepared || !DeferredResolved : ShadingRatePrepared || DeferredResolved))
    {
        return Fail("Shading rate requires ordered single-sample material classification and lighting resolve");
    }
    if (!EnsureShadingRate())
    {
        return false;
    }
    const unsigned long long offset = AlignUp(UniformOffset, UniformAlignment);
    if (offset > UniformBufferSize || sizeof(frame) > UniformBufferSize - offset)
    {
        return Fail("Shading rate constants exhausted the frame arena");
    }
    std::memcpy(static_cast<std::uint8_t*>(UniformBuffer.Mapped) + offset, &frame, sizeof(frame));
    UniformOffset = offset + sizeof(frame);
    std::array<RawImage*, 10> inputs{};
    for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
    {
        inputs[i] = &GBufferImages[i];
    }
    inputs[7] = &MainDepth;
    inputs[8] = &HdrImages[0];
    inputs[9] = resolve ? &ShadingRateImages[0] : &MainDepth;
    std::array<VkDescriptorImageInfo, 11> images{};
    for (unsigned i = 0; i < inputs.size(); ++i)
    {
        TransitionImage(CommandBuffer, *inputs[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        images[i] = {0, inputs[i]->View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    images[10].sampler = ShadingRateSampler;
    const unsigned long long set = ShadingRateSets[resolve ? 1 : 0];
    const VkDescriptorBufferInfo uniform{UniformBuffer.Buffer, 0, sizeof(frame)};
    std::array<VkWriteDescriptorSet, 12> writes{};
    for (unsigned i = 0; i < writes.size(); ++i)
    {
        Evans::Renderer::VulkanABI::VkWriteDescriptorSet& write = writes[i];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = i;
        write.descriptorCount = 1;
        write.descriptorType = i == 0    ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                               : i == 11 ? VK_DESCRIPTOR_TYPE_SAMPLER
                                         : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        if (i)
        {
            write.pImageInfo = &images[i - 1];
        }
        else
        {
            write.pBufferInfo = &uniform;
        }
    }
    UpdateDescriptorSets(Device, unsigned(writes.size()), writes.data(), 0, nullptr);
    Evans::Renderer::VulkanRHI::Impl::RawImage& output = ShadingRateImages[resolve ? 1 : 0];
    TransitionImage(CommandBuffer, output, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkClearValue clear{};
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = HdrRenderPass;
    begin.framebuffer = ShadingRateFramebuffers[resolve ? 1 : 0];
    begin.renderArea = {{0, 0}, {output.Width, output.Height}};
    begin.clearValueCount = 1;
    begin.pClearValues = &clear;
    CmdBeginRenderPass(CommandBuffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{0, 0, float(output.Width), float(output.Height), 0, 1};
    CmdSetViewport(CommandBuffer, 0, 1, &viewport);
    CmdSetScissor(CommandBuffer, 0, 1, &begin.renderArea);
    CmdBindPipeline(CommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ShadingRatePipeline);
    const unsigned int dynamicOffset = std::uint32_t(offset);
    CmdBindDescriptorSets(CommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ShadingRateLayout, 0, 1, &set, 1,
                          &dynamicOffset);
    CmdDraw(CommandBuffer, 3, 1, 0, 0);
    CmdEndRenderPass(CommandBuffer);
    if (resolve)
    {
        Evans::Renderer::VulkanRHI::Impl::RawImage& scene = HdrImages[0];
        TransitionImage(CommandBuffer, output, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        TransitionImage(CommandBuffer, scene, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.extent = {output.Width, output.Height, 1};
        CmdCopyImage(CommandBuffer, output.Image, output.Layout, scene.Image, scene.Layout, 1, &copy);
        TransitionImage(CommandBuffer, scene, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    else
    {
        TransitionImage(CommandBuffer, output, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    ShadingRatePrepared = !resolve;
    ++PendingFrame.Statistics.ShadingRatePassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
