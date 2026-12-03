// Two coefficient buffers alternate only after successful frame submission.
struct VolumeHistoryStorage
{
    VolumeHistoryState History;
    std::array<ComPtr<ID3D12Resource>, 2> Buffers;
    std::array<D3D12_RESOURCE_STATES, 2> States{}, FrameStates{};
    std::size_t Bytes = 0;
};
std::array<VolumeHistoryStorage, 1> VolumeHistories;
ComPtr<ID3D12RootSignature> VolumeHistoryRoot;
ComPtr<ID3D12PipelineState> VolumeHistoryCompute, VolumeHistoryComposite;
void FinishVolumeHistory(bool publish)
{
    for (Evans::Renderer::DX12RHI::Impl::VolumeHistoryStorage& state : VolumeHistories)
    {
        state.History.Finish(publish);
    }
}
void DestroyVolumeHistory()
{
    VolumeHistories = {};
    VolumeHistoryRoot.Reset();
    VolumeHistoryCompute.Reset();
    VolumeHistoryComposite.Reset();
}
bool EnsureVolumeHistory(VolumeHistoryStorage& state, std::size_t bytes)
{
    if (state.Bytes != bytes)
    {
        VolumeHistoryStorage next;
        for (Microsoft::WRL::ComPtr<ID3D12Resource>& buffer : next.Buffers)
        {
            if (!CreateLumenRadianceOutput(bytes, buffer))
            {
                return false;
            }
        }
        next.Bytes = bytes;
        next.States.fill(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        next.FrameStates = next.States;
        state = std::move(next);
    }
    if (!VolumeHistoryRoot)
    {
        D3D12_ROOT_PARAMETER parameters[7]{};
        D3D12_DESCRIPTOR_RANGE ranges[4]{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        for (UINT slot = 0; slot < std::size(ranges); ++slot)
        {
            ranges[slot] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, slot, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            parameters[slot + 1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            parameters[slot + 1].DescriptorTable = {1, &ranges[slot]};
        }
        parameters[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameters[5].Descriptor = {4, 0};
        parameters[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = UINT(std::size(parameters));
        desc.pParameters = parameters;
        ComPtr<ID3DBlob> binary, errors;
        long status = SerializeRootSignatureFunction(&desc, D3D_ROOT_SIGNATURE_VERSION_1, binary.GetAddressOf(),
                                                     errors.GetAddressOf());
        if (FAILED(status))
        {
            return FailHRESULT("Serialize volume history root", status);
        }
        status =
            Evans::Renderer::CreateCachedRootSignature(Device, 0, binary->GetBufferPointer(), binary->GetBufferSize(),
                                                       IID_PPV_ARGS(VolumeHistoryRoot.GetAddressOf()));
        if (FAILED(status))
        {
            return FailHRESULT("Create volume history root", status);
        }
    }
    if (VolumeHistoryCompute && VolumeHistoryComposite)
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX12", "VolumeTemporal.hlsl", ShaderCode, LastError))
    {
        return false;
    }
    const D3D_SHADER_MACRO compute[]{{"EVANS_DENOISE_COMPUTE", "1"}, {nullptr, nullptr}},
        composite[]{{"EVANS_DENOISE_COMPOSITE", "1"}, {nullptr, nullptr}};
    ComPtr<ID3DBlob> cs, vs, ps;
    if (!CompileShader("CSMain", "cs_5_0", cs, compute, true) ||
        !CompileShader("VSMain", "vs_5_0", vs, composite, true) ||
        !CompileShader("PSMain", "ps_5_0", ps, composite, true))
    {
        return false;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc{};
    computeDesc.pRootSignature = VolumeHistoryRoot.Get();
    computeDesc.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
    long status = Evans::Renderer::CreateCachedComputePipelineState(
        Device, &computeDesc, IID_PPV_ARGS(VolumeHistoryCompute.ReleaseAndGetAddressOf()));
    if (FAILED(status))
    {
        return FailHRESULT("Create volume history compute pipeline", status);
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = VolumeHistoryRoot.Get();
    desc.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    desc.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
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
    desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    desc.DepthStencilState.StencilReadMask = D3D12_DEFAULT_STENCIL_READ_MASK;
    desc.DepthStencilState.StencilWriteMask = D3D12_DEFAULT_STENCIL_WRITE_MASK;
    D3D12_DEPTH_STENCILOP_DESC& stencil = desc.DepthStencilState.FrontFace;
    stencil.StencilFailOp = stencil.StencilDepthFailOp = stencil.StencilPassOp = D3D12_STENCIL_OP_KEEP;
    stencil.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    desc.DepthStencilState.BackFace = stencil;
    desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.NumRenderTargets = 1;
    desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    desc.SampleDesc.Count = 1;
    status = Evans::Renderer::CreateCachedGraphicsPipelineState(
        Device, &desc, IID_PPV_ARGS(VolumeHistoryComposite.ReleaseAndGetAddressOf()));
    return SUCCEEDED(status) || FailHRESULT("Create volume history composite pipeline", status);
}
bool ResolveVolumeHistory(const GlobalIlluminationDesc& camera, const VolumeHistoryDesc& volume, HdrSurface& source)
{

    Evans::Renderer::DX12RHI::Impl::VolumeHistoryStorage& state = VolumeHistories[0];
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

    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    constexpr const D3D12_RESOURCE_STATES computeRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    Transition(source.Resource.Get(), source.State, computeRead);
    ID3D12DescriptorHeap* heaps[]{SRVArena.Heap.Get()};
    CommandList->SetDescriptorHeaps(1, heaps);
    CommandList->SetComputeRootSignature(VolumeHistoryRoot.Get());
    const UINT inputs[]{source.SRV, source.SRV, source.SRV, source.SRV};
    for (UINT slot = 0; slot < 4; ++slot)
    {
        CommandList->SetComputeRootDescriptorTable(slot + 1, SRVArena.Gpu(inputs[slot]));
    }
    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    UINT64 offset = 0;
    for (unsigned pass = 0; pass < 1; ++pass)
    {
        frame.Filter.X = pass ? float(1u << (pass - 1)) : 0;
        offset = AlignUp(ConstantOffset, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
        if (offset > ConstantBufferCapacity || sizeof(frame) > ConstantBufferCapacity - offset)
        {
            return Fail("VolumeHistory exhausted the constant arena");
        }
        std::memcpy(ConstantData + offset, &frame, sizeof(frame));
        ConstantOffset = offset + sizeof(frame);
        Transition(state.Buffers[read].Get(), state.States[read], computeRead);
        Transition(state.Buffers[write].Get(), state.States[write], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        CommandList->SetComputeRootConstantBufferView(0, ConstantBuffer->GetGPUVirtualAddress() + offset);
        CommandList->SetComputeRootShaderResourceView(5, state.Buffers[read]->GetGPUVirtualAddress());
        CommandList->SetComputeRootUnorderedAccessView(6, state.Buffers[write]->GetGPUVirtualAddress());
        CommandList->SetPipelineState(VolumeHistoryCompute.Get());
        const unsigned int groups = (frame.Extent.Z + VolumeHistoryThreads - 1) / VolumeHistoryThreads;
        CommandList->Dispatch(std::min(groups, VolumeHistoryColumns),
                              (groups + VolumeHistoryColumns - 1) / VolumeHistoryColumns, 1);
        read = write;
        write = state.History.ReadIndex();
    }
    Transition(state.Buffers[read].Get(), state.States[read], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Evans::Renderer::DX12RHI::Impl::HdrSurface& destination = source;
    Transition(destination.Resource.Get(), destination.State, D3D12_RESOURCE_STATE_RENDER_TARGET);
    CommandList->SetGraphicsRootSignature(VolumeHistoryRoot.Get());
    CommandList->SetGraphicsRootConstantBufferView(0, ConstantBuffer->GetGPUVirtualAddress() + offset);
    CommandList->SetGraphicsRootShaderResourceView(5, state.Buffers[read]->GetGPUVirtualAddress());
    const D3D12_CPU_DESCRIPTOR_HANDLE target = RTVArena.Cpu(destination.RTV);
    CommandList->OMSetRenderTargets(1, &target, FALSE, nullptr);
    const D3D12_VIEWPORT viewport{0, 0, float(volume.Grid.AtlasWidth()), float(volume.Grid.AtlasHeight()), 0, 1};
    const D3D12_RECT scissor{0, 0, volume.Grid.AtlasWidth(), volume.Grid.AtlasHeight()};
    CommandList->RSSetViewports(1, &viewport);
    CommandList->RSSetScissorRects(1, &scissor);
    CommandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    CommandList->SetPipelineState(VolumeHistoryComposite.Get());
    CommandList->DrawInstanced(3, 1, 0, 0);
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    state.History.Record();
    return true;
}
