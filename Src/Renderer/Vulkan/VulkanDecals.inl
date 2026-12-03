std::array<RawImage, GBufferAttachmentCount> DecalTargets;
VkFramebuffer DecalFramebuffer = 0;
VkRenderPass DecalRenderPass = 0;
VkDescriptorSetLayout DecalSetLayout = 0;
VkPipelineLayout DecalLayout = 0;
VkDescriptorPool DecalPool = 0;
VkDescriptorSet DecalSet = 0;
VkSampler DecalSampler = 0;
VkPipeline DecalPipeline = 0;
std::array<VkShaderModule, 2> DecalModules{};
unsigned DecalSamples = 0;
void DestroyDecals()
{
    if (DecalFramebuffer)
    {
        DestroyFramebufferFunction(Device, DecalFramebuffer, nullptr);
    }
    DecalFramebuffer = 0;
    for (Evans::Renderer::VulkanRHI::Impl::RawImage& target : DecalTargets)
    {
        DestroyRawImage(target);
    }
    if (DecalPipeline)
    {
        DestroyPipelineFunction(Device, DecalPipeline, nullptr);
    }
    DecalPipeline = 0;
    for (unsigned long long& module : DecalModules)
    {
        if (module)
        {
            DestroyShaderModuleFunction(Device, module, nullptr);
        }
        module = 0;
    }
    if (DecalRenderPass)
    {
        DestroyRenderPassFunction(Device, DecalRenderPass, nullptr);
    }
    DecalRenderPass = 0;
    if (DecalPool)
    {
        DestroyDescriptorPoolFunction(Device, DecalPool, nullptr);
    }
    DecalPool = DecalSet = 0;
    if (DecalLayout)
    {
        DestroyPipelineLayoutFunction(Device, DecalLayout, nullptr);
    }
    DecalLayout = 0;
    if (DecalSetLayout)
    {
        DestroyDescriptorSetLayoutFunction(Device, DecalSetLayout, nullptr);
    }
    DecalSetLayout = 0;
    if (DecalSampler)
    {
        DestroySamplerFunction(Device, DecalSampler, nullptr);
    }
    DecalSampler = 0;
    DecalSamples = 0;
}
bool EnsureDecals()
{
    if (DecalSamples != FrameSampleCount || DecalTargets[0].Width != unsigned(CreateInfo.Width) ||
        DecalTargets[0].Height != unsigned(CreateInfo.Height))
    {
        DestroyDecals();
    }
    if (!DecalRenderPass)
    {
        std::array<VkAttachmentDescription, GBufferAttachmentCount> attachments{};
        std::array<VkAttachmentReference, GBufferAttachmentCount> references{};
        for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
        {
            Evans::Renderer::VulkanABI::VkAttachmentDescription& a = attachments[i];
            a.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            a.samples = FrameSampleCount;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            references[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        }
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = GBufferAttachmentCount;
        subpass.pColorAttachments = references.data();
        VkRenderPassCreateInfo create{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        create.attachmentCount = GBufferAttachmentCount;
        create.pAttachments = attachments.data();
        create.subpassCount = 1;
        create.pSubpasses = &subpass;
        if (!Check(CreateRenderPassFunction(Device, &create, nullptr, &DecalRenderPass),
                   "Create decal material render pass"))
        {
            return false;
        }
    }
    if (!DecalFramebuffer)
    {
        std::array<VkImageView, GBufferAttachmentCount> views{};
        for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
        {
            if (!CreateRawImage(CreateInfo.Width, CreateInfo.Height, VK_FORMAT_R16G16B16A16_SFLOAT,
                                VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, DecalTargets[i],
                                1, FrameSampleCount))
            {
                return false;
            }
            views[i] = DecalTargets[i].View;
        }
        if (!CreateFramebuffer(DecalRenderPass, views.data(), unsigned(views.size()), CreateInfo.Width,
                               CreateInfo.Height, DecalFramebuffer))
        {
            return false;
        }
        DecalSamples = FrameSampleCount;
    }
    if (!DecalSetLayout)
    {
        std::array<VkDescriptorSetLayoutBinding, 9> bindings{};
        for (unsigned i = 0; i < bindings.size(); ++i)
        {
            bindings[i] = {i, i ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                           1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        create.bindingCount = unsigned(bindings.size());
        create.pBindings = bindings.data();
        if (!Check(CreateDescriptorSetLayoutFunction(Device, &create, nullptr, &DecalSetLayout),
                   "Create decal descriptors"))
        {
            return false;
        }
    }
    if (!DecalLayout)
    {
        VkPipelineLayoutCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        create.setLayoutCount = 1;
        create.pSetLayouts = &DecalSetLayout;
        if (!Check(CreatePipelineLayoutFunction(Device, &create, nullptr, &DecalLayout),
                   "Create decal pipeline layout"))
        {
            return false;
        }
    }
    if (!DecalSampler)
    {
        VkSamplerCreateInfo create{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        create.magFilter = create.minFilter = VK_FILTER_NEAREST;
        create.addressModeU = create.addressModeV = create.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!Check(CreateSamplerFunction(Device, &create, nullptr, &DecalSampler), "Create decal sampler"))
        {
            return false;
        }
    }
    if (!DecalPool)
    {
        const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8}};
        VkDescriptorPoolCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        create.maxSets = 1;
        create.poolSizeCount = 2;
        create.pPoolSizes = sizes;
        if (!Check(CreateDescriptorPoolFunction(Device, &create, nullptr, &DecalPool), "Create decal descriptor pool"))
        {
            return false;
        }
    }
    if (!DecalSet)
    {
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = DecalPool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &DecalSetLayout;
        if (!Check(AllocateDescriptorSets(Device, &allocate, &DecalSet), "Allocate decal descriptor set"))
        {
            return false;
        }
    }
    const VulkanShaderProgram shaders[]{
        {"Decals.glsl", VulkanShaderStage::Vertex, "EVANS_VERTEX_STAGE=1"},
        {"Decals.glsl", VulkanShaderStage::Fragment, FrameSampleCount > 1 ? "EVANS_MULTISAMPLE=1" : ""}};
    return CreateFullscreenPipeline(shaders, DecalModules, DecalRenderPass, DecalPipeline, DecalLayout,
                                    FullscreenBlend::Replace, false, FrameSampleCount, FrameSampleCount > 1,
                                    GBufferAttachmentCount) != 0;
}
bool ApplyDecalFrame(const DecalFrame& frame)
{
    if (!frame.Control.X)
    {
        return true;
    }
    if (!DeferredActive || !GBufferWritten || DeferredResolved || PendingFrame.Statistics.DecalPassCount)
    {
        return Fail("Decals require material geometry before deferred lighting");
    }
    if (!EnsureDecals())
    {
        return false;
    }
    const unsigned long long offset = AlignUp(UniformOffset, UniformAlignment);
    if (offset > UniformBufferSize || sizeof(frame) > UniformBufferSize - offset)
    {
        return Fail("Decal constants exhausted the frame arena");
    }
    std::memcpy(static_cast<std::uint8_t*>(UniformBuffer.Mapped) + offset, &frame, sizeof(frame));
    UniformOffset = offset + sizeof(frame);
    std::array<RawImage*, 8> inputs{};
    std::array<VkDescriptorImageInfo, 8> images{};
    for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
    {
        inputs[i] = FrameSampleCount > 1 ? &Multisample.Images[SampleMaterialFirst + i] : &GBufferImages[i];
        TransitionImage(CommandBuffer, DecalTargets[i], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    }
    inputs[7] = FrameSampleCount > 1 ? &Multisample.Depth : &MainDepth;
    for (unsigned i = 0; i < inputs.size(); ++i)
    {
        TransitionImage(CommandBuffer, *inputs[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        images[i] = {DecalSampler, inputs[i]->View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    const VkDescriptorBufferInfo uniform{UniformBuffer.Buffer, 0, sizeof(frame)};
    std::array<VkWriteDescriptorSet, 9> writes{};
    for (unsigned i = 0; i < writes.size(); ++i)
    {
        Evans::Renderer::VulkanABI::VkWriteDescriptorSet& write = writes[i];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = DecalSet;
        write.dstBinding = i;
        write.descriptorCount = 1;
        write.descriptorType =
            i ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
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
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = DecalRenderPass;
    begin.framebuffer = DecalFramebuffer;
    begin.renderArea = {{0, 0}, {unsigned(CreateInfo.Width), unsigned(CreateInfo.Height)}};
    CmdBeginRenderPass(CommandBuffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{0, 0, float(CreateInfo.Width), float(CreateInfo.Height), 0, 1};
    CmdSetViewport(CommandBuffer, 0, 1, &viewport);
    CmdSetScissor(CommandBuffer, 0, 1, &begin.renderArea);
    CmdBindPipeline(CommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, DecalPipeline);
    const unsigned int dynamicOffset = std::uint32_t(offset);
    CmdBindDescriptorSets(CommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, DecalLayout, 0, 1, &DecalSet, 1,
                          &dynamicOffset);
    CmdDraw(CommandBuffer, 3, 1, 0, 0);
    CmdEndRenderPass(CommandBuffer);
    for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
    {
        TransitionImage(CommandBuffer, DecalTargets[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        TransitionImage(CommandBuffer, *inputs[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.extent = {unsigned(CreateInfo.Width), unsigned(CreateInfo.Height), 1};
        CmdCopyImage(CommandBuffer, DecalTargets[i].Image, DecalTargets[i].Layout, inputs[i]->Image, inputs[i]->Layout,
                     1, &copy);
        TransitionImage(CommandBuffer, *inputs[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    ++PendingFrame.Statistics.DecalPassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
