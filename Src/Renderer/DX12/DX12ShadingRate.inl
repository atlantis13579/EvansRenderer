HdrSurface ShadingRateMap, ShadingRateOutput;
ComPtr<ID3D12RootSignature> ShadingRateRoot;
ComPtr<ID3D12PipelineState> ShadingRatePipeline;
bool ShadingRatePrepared = false;
void DestroyShadingRate()
{
    for (Evans::Renderer::DX12RHI::Impl::HdrSurface* image : {&ShadingRateMap, &ShadingRateOutput})
    {
        SRVArena.Release(image->SRV);
        RTVArena.Release(image->RTV);
        *image = {};
    }
    ShadingRateRoot.Reset();
    ShadingRatePipeline.Reset();
    ShadingRatePrepared = false;
}
bool EnsureShadingRate()
{
    if (!CreateHdrSurface(ShadingRateMap, (CreateInfo.Width + 3) / 4, (CreateInfo.Height + 3) / 4) ||
        !CreateHdrSurface(ShadingRateOutput, CreateInfo.Width, CreateInfo.Height))
    {
        return false;
    }
    if (!ShadingRateRoot)
    {
        D3D12_DESCRIPTOR_RANGE ranges[10]{};
        D3D12_ROOT_PARAMETER parameters[11]{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        for (UINT i = 0; i < 10; ++i)
        {
            ranges[i] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, i, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            parameters[i + 1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            parameters[i + 1].DescriptorTable = {1, &ranges[i]};
            parameters[i + 1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        }
        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 11;
        desc.pParameters = parameters;
        ComPtr<ID3DBlob> binary, errors;
        long status = SerializeRootSignatureFunction(&desc, D3D_ROOT_SIGNATURE_VERSION_1, binary.GetAddressOf(),
                                                     errors.GetAddressOf());
        if (FAILED(status))
        {
            return FailHRESULT("Serialize shading rate root", status);
        }
        status =
            Evans::Renderer::CreateCachedRootSignature(Device, 0, binary->GetBufferPointer(), binary->GetBufferSize(),
                                                       IID_PPV_ARGS(ShadingRateRoot.GetAddressOf()));
        if (FAILED(status))
        {
            return FailHRESULT("Create shading rate root", status);
        }
    }
    if (ShadingRatePipeline)
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX12", "ShadingRate.hlsl", ShaderCode, LastError))
    {
        return false;
    }
    ComPtr<ID3DBlob> vertex, pixel;
    if (!CompileShader("VSMain", "vs_5_0", vertex) || !CompileShader("PSMain", "ps_5_0", pixel))
    {
        return false;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = ShadingRateRoot.Get();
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
    desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    desc.DepthStencilState.StencilReadMask = desc.DepthStencilState.StencilWriteMask = D3D12_DEFAULT_STENCIL_READ_MASK;
    D3D12_DEPTH_STENCILOP_DESC& stencil = desc.DepthStencilState.FrontFace;
    stencil.StencilFailOp = stencil.StencilDepthFailOp = stencil.StencilPassOp = D3D12_STENCIL_OP_KEEP;
    stencil.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    desc.DepthStencilState.BackFace = stencil;
    desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.NumRenderTargets = 1;
    desc.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    desc.SampleDesc.Count = 1;
    const long status = Evans::Renderer::CreateCachedGraphicsPipelineState(
        Device, &desc, IID_PPV_ARGS(ShadingRatePipeline.GetAddressOf()));
    return SUCCEEDED(status) || FailHRESULT("Create shading rate pipeline", status);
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
    const unsigned long long offset = AlignUp(ConstantOffset, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    if (offset > ConstantBufferCapacity || sizeof(frame) > ConstantBufferCapacity - offset)
    {
        return Fail("Shading rate constants exhausted the frame arena");
    }
    std::memcpy(ConstantData + offset, &frame, sizeof(frame));
    ConstantOffset = offset + sizeof(frame);
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    constexpr const D3D12_RESOURCE_STATES sampled = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    for (Evans::Renderer::DX12RHI::Impl::HdrSurface& image : GBufferSurfaces)
    {
        Transition(image.Resource.Get(), image.State, sampled);
    }
    Transition(MainDepth.Get(), MainDepthState, sampled);
    Transition(HdrSurfaces[HdrScene].Resource.Get(), HdrSurfaces[HdrScene].State, sampled);
    if (resolve)
    {
        Transition(ShadingRateMap.Resource.Get(), ShadingRateMap.State, sampled);
    }
    Evans::Renderer::DX12RHI::Impl::HdrSurface& output = resolve ? ShadingRateOutput : ShadingRateMap;
    Transition(output.Resource.Get(), output.State, D3D12_RESOURCE_STATE_RENDER_TARGET);
    ID3D12DescriptorHeap* heaps[]{SRVArena.Heap.Get()};
    CommandList->SetDescriptorHeaps(1, heaps);
    CommandList->SetGraphicsRootSignature(ShadingRateRoot.Get());
    CommandList->SetPipelineState(ShadingRatePipeline.Get());
    CommandList->SetGraphicsRootConstantBufferView(0, ConstantBuffer->GetGPUVirtualAddress() + offset);
    for (UINT i = 0; i < GBufferAttachmentCount; ++i)
    {
        CommandList->SetGraphicsRootDescriptorTable(i + 1, SRVArena.Gpu(GBufferSurfaces[i].SRV));
    }
    CommandList->SetGraphicsRootDescriptorTable(8, SRVArena.Gpu(MainDepthSRV));
    CommandList->SetGraphicsRootDescriptorTable(9, SRVArena.Gpu(HdrSurfaces[HdrScene].SRV));
    CommandList->SetGraphicsRootDescriptorTable(10, SRVArena.Gpu(resolve ? ShadingRateMap.SRV : MainDepthSRV));
    const D3D12_CPU_DESCRIPTOR_HANDLE target = RTVArena.Cpu(output.RTV);
    CommandList->OMSetRenderTargets(1, &target, FALSE, nullptr);
    const D3D12_VIEWPORT viewport{0, 0, float(output.Width), float(output.Height), 0, 1};
    const D3D12_RECT scissor{0, 0, LONG(output.Width), LONG(output.Height)};
    CommandList->RSSetViewports(1, &viewport);
    CommandList->RSSetScissorRects(1, &scissor);
    CommandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    CommandList->DrawInstanced(3, 1, 0, 0);
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    if (resolve)
    {
        Evans::Renderer::DX12RHI::Impl::HdrSurface& scene = HdrSurfaces[HdrScene];
        Transition(output.Resource.Get(), output.State, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Transition(scene.Resource.Get(), scene.State, D3D12_RESOURCE_STATE_COPY_DEST);
        CommandList->CopyResource(scene.Resource.Get(), output.Resource.Get());
        Transition(scene.Resource.Get(), scene.State, sampled);
    }
    else
    {
        Transition(output.Resource.Get(), output.State, sampled);
    }
    ShadingRatePrepared = !resolve;
    ++PendingFrame.Statistics.ShadingRatePassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
