std::array<HdrSurface, GBufferAttachmentCount> DecalTargets;
ComPtr<ID3D12RootSignature> DecalRoot;
std::unordered_map<unsigned, ComPtr<ID3D12PipelineState>> DecalPipelines;
void DestroyDecals()
{
    for (Evans::Renderer::DX12RHI::Impl::HdrSurface& target : DecalTargets)
    {
        target = {};
    }
    DecalRoot.Reset();
    DecalPipelines.clear();
}
bool EnsureDecals()
{
    for (Evans::Renderer::DX12RHI::Impl::HdrSurface& target : DecalTargets)
    {
        if (!CreateHdrSurface(target, CreateInfo.Width, CreateInfo.Height, DXGI_FORMAT_R16G16B16A16_FLOAT,
                              FrameSampleCount))
        {
            return false;
        }
    }
    if (!DecalRoot)
    {
        D3D12_DESCRIPTOR_RANGE ranges[8]{};
        D3D12_ROOT_PARAMETER parameters[9]{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        for (UINT i = 0; i < 8; ++i)
        {
            ranges[i] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, i, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            parameters[i + 1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            parameters[i + 1].DescriptorTable = {1, &ranges[i]};
            parameters[i + 1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        }
        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 9;
        desc.pParameters = parameters;
        ComPtr<ID3DBlob> binary, errors;
        long status = SerializeRootSignatureFunction(&desc, D3D_ROOT_SIGNATURE_VERSION_1, binary.GetAddressOf(),
                                                     errors.GetAddressOf());
        if (FAILED(status))
        {
            return FailHRESULT("Serialize decal root", status);
        }
        status = Evans::Renderer::CreateCachedRootSignature(
            Device, 0, binary->GetBufferPointer(), binary->GetBufferSize(), IID_PPV_ARGS(DecalRoot.GetAddressOf()));
        if (FAILED(status))
        {
            return FailHRESULT("Create decal root", status);
        }
    }
    if (DecalPipelines.count(FrameSampleCount))
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX12", "Decals.hlsl", ShaderCode, LastError))
    {
        return false;
    }
    const D3D_SHADER_MACRO macros[]{{"EVANS_MULTISAMPLE", "1"}, {nullptr, nullptr}};
    ComPtr<ID3DBlob> vertex, pixel;
    if (!CompileShader("VSMain", "vs_5_0", vertex, FrameSampleCount > 1 ? macros : nullptr, true) ||
        !CompileShader("PSMain", "ps_5_0", pixel, FrameSampleCount > 1 ? macros : nullptr, true))
    {
        return false;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = DecalRoot.Get();
    desc.VS = {vertex->GetBufferPointer(), vertex->GetBufferSize()};
    desc.PS = {pixel->GetBufferPointer(), pixel->GetBufferSize()};
    D3D12_RENDER_TARGET_BLEND_DESC& blend = desc.BlendState.RenderTarget[0];
    blend.SrcBlend = blend.SrcBlendAlpha = D3D12_BLEND_ONE;
    blend.DestBlend = blend.DestBlendAlpha = D3D12_BLEND_ZERO;
    blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    blend.LogicOp = D3D12_LOGIC_OP_NOOP;
    blend.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    desc.SampleMask = UINT_MAX;
    desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    desc.RasterizerState.DepthClipEnable = TRUE;
    desc.RasterizerState.MultisampleEnable = FrameSampleCount > 1;
    desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    desc.DepthStencilState.StencilReadMask = desc.DepthStencilState.StencilWriteMask = D3D12_DEFAULT_STENCIL_READ_MASK;
    D3D12_DEPTH_STENCILOP_DESC& stencil = desc.DepthStencilState.FrontFace;
    stencil.StencilFailOp = stencil.StencilDepthFailOp = stencil.StencilPassOp = D3D12_STENCIL_OP_KEEP;
    stencil.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    desc.DepthStencilState.BackFace = stencil;
    desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.NumRenderTargets = GBufferAttachmentCount;
    for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
    {
        desc.RTVFormats[i] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    }
    desc.SampleDesc.Count = FrameSampleCount;
    ComPtr<ID3D12PipelineState> pipeline;
    const long status =
        Evans::Renderer::CreateCachedGraphicsPipelineState(Device, &desc, IID_PPV_ARGS(pipeline.GetAddressOf()));
    if (FAILED(status))
    {
        return FailHRESULT("Create decal pipeline", status);
    }
    DecalPipelines.emplace(FrameSampleCount, std::move(pipeline));
    return true;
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
    const unsigned long long offset = AlignUp(ConstantOffset, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    if (offset > ConstantBufferCapacity || sizeof(frame) > ConstantBufferCapacity - offset)
    {
        return Fail("Decal constants exhausted the frame arena");
    }
    std::memcpy(ConstantData + offset, &frame, sizeof(frame));
    ConstantOffset = offset + sizeof(frame);
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    std::array<HdrSurface*, GBufferAttachmentCount> inputs{};
    std::array<D3D12_CPU_DESCRIPTOR_HANDLE, GBufferAttachmentCount> targets{};
    constexpr const D3D12_RESOURCE_STATES sampled = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
    {
        inputs[i] = FrameSampleCount > 1 ? &MultisampleSurfaces[MultisampleMaterialFirst + i] : &GBufferSurfaces[i];
        Transition(inputs[i]->Resource.Get(), inputs[i]->State, sampled);
        Transition(DecalTargets[i].Resource.Get(), DecalTargets[i].State, D3D12_RESOURCE_STATE_RENDER_TARGET);
        targets[i] = RTVArena.Cpu(DecalTargets[i].RTV);
    }
    if (FrameSampleCount > 1)
    {
        Transition(MultisampleDepth.Resource.Get(), MultisampleDepth.State, sampled);
    }
    else
    {
        Transition(MainDepth.Get(), MainDepthState, sampled);
    }
    ID3D12DescriptorHeap* heaps[]{SRVArena.Heap.Get()};
    CommandList->SetDescriptorHeaps(1, heaps);
    CommandList->SetGraphicsRootSignature(DecalRoot.Get());
    CommandList->SetPipelineState(DecalPipelines.at(FrameSampleCount).Get());
    CommandList->SetGraphicsRootConstantBufferView(0, ConstantBuffer->GetGPUVirtualAddress() + offset);
    for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
    {
        CommandList->SetGraphicsRootDescriptorTable(i + 1, SRVArena.Gpu(inputs[i]->SRV));
    }
    CommandList->SetGraphicsRootDescriptorTable(
        8, SRVArena.Gpu(FrameSampleCount > 1 ? MultisampleDepth.SRV : MainDepthSRV));
    CommandList->OMSetRenderTargets(UINT(targets.size()), targets.data(), FALSE, nullptr);
    const D3D12_VIEWPORT viewport{0, 0, float(CreateInfo.Width), float(CreateInfo.Height), 0, 1};
    const D3D12_RECT scissor{0, 0, CreateInfo.Width, CreateInfo.Height};
    CommandList->RSSetViewports(1, &viewport);
    CommandList->RSSetScissorRects(1, &scissor);
    CommandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    CommandList->DrawInstanced(3, 1, 0, 0);
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    for (unsigned i = 0; i < GBufferAttachmentCount; ++i)
    {
        Transition(DecalTargets[i].Resource.Get(), DecalTargets[i].State, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Transition(inputs[i]->Resource.Get(), inputs[i]->State, D3D12_RESOURCE_STATE_COPY_DEST);
        CommandList->CopyResource(inputs[i]->Resource.Get(), DecalTargets[i].Resource.Get());
        Transition(inputs[i]->Resource.Get(), inputs[i]->State, sampled);
    }
    ++PendingFrame.Statistics.DecalPassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
