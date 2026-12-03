DDGIHistory DDGICache;
std::array<HdrSurface, 3> DDGIImages;
// Per-pass CBV slices and persistent SRV slots avoid rewriting descriptors
// referenced by recorded draws. Shared visibility storage remains immutable.
std::array<HdrSurface, 2> RayGIImages;
ComPtr<ID3D12RootSignature> RayGIRoot;
std::array<ComPtr<ID3D12PipelineState>, 2> RayGIPipelines;
static constexpr UINT RayGITextureCount = 8;
static constexpr UINT RayGIInputCount = RayGITextureCount + RaySceneBufferCount + RayRadianceBufferCount;

void DestroyRayGI()
{
    DDGICache = {};
    for (Evans::Renderer::DX12RHI::Impl::HdrSurface& image : DDGIImages)
    {
        SRVArena.Release(image.SRV);
        RTVArena.Release(image.RTV);
        image = {};
    }

    for (Evans::Renderer::DX12RHI::Impl::HdrSurface& image : RayGIImages)
    {
        SRVArena.Release(image.SRV);
        RTVArena.Release(image.RTV);
        image = {};
    }
    RayGIPipelines = {};
    RayGIRoot.Reset();
}

bool EnsureRayGIResources()
{
    if (!EnsureRayRadiance())
    {
        return false;
    }
    if (Techniques::UsesDDGI(FrameGI))
    {
        const std::array<Evans::Renderer::DDGIExtent, 3> sizes = DDGIExtents(FrameGI.DDGI);
        for (unsigned i = 0; i < 3; ++i)
        {
            if (DDGIImages[i].Width != int(sizes[i].Width) || DDGIImages[i].Height != int(sizes[i].Height))
            {
                DDGICache = {};
            }
            if (!CreateHdrSurface(DDGIImages[i], int(sizes[i].Width), int(sizes[i].Height)))
            {
                return false;
            }
        }
    }

    for (Evans::Renderer::DX12RHI::Impl::HdrSurface& image : RayGIImages)
    {
        if (!CreateHdrSurface(image, CreateInfo.Width, CreateInfo.Height))
        {
            return false;
        }
    }
    if (!RayGIRoot)
    {
        std::array<D3D12_DESCRIPTOR_RANGE, RayGIInputCount> ranges{};
        std::array<D3D12_ROOT_PARAMETER, RayGIInputCount + 1> parameters{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        parameters[0].Descriptor.ShaderRegister = 0;
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        for (UINT slot = 0; slot < ranges.size(); ++slot)
        {
            ranges[slot].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
            ranges[slot].NumDescriptors = 1;
            ranges[slot].BaseShaderRegister = slot;
            ranges[slot].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
            D3D12_ROOT_PARAMETER& parameter = parameters[slot + 1];
            parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            parameter.DescriptorTable.NumDescriptorRanges = 1;
            parameter.DescriptorTable.pDescriptorRanges = &ranges[slot];
            parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        }
        D3D12_ROOT_SIGNATURE_DESC signature{};
        signature.NumParameters = static_cast<UINT>(parameters.size());
        signature.pParameters = parameters.data();
        signature.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        ComPtr<ID3DBlob> serialized, errors;
        long result = SerializeRootSignatureFunction(&signature, D3D_ROOT_SIGNATURE_VERSION_1,
                                                     serialized.GetAddressOf(), errors.GetAddressOf());
        if (FAILED(result))
        {
            return FailHRESULT("SerializeRootSignature(ray GI)", result);
        }
        result = Evans::Renderer::CreateCachedRootSignature(Device, 0, serialized->GetBufferPointer(),
                                                            serialized->GetBufferSize(),
                                                            IID_PPV_ARGS(RayGIRoot.GetAddressOf()));
        if (FAILED(result))
        {
            return FailHRESULT("CreateRootSignature(ray GI)", result);
        }
    }
    if (RayGIPipelines[0] && RayGIPipelines[1])
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX12", "RayTracedGI.hlsl", ShaderCode, LastError))
    {
        return false;
    }
    ComPtr<ID3DBlob> vertex, pixel;
    if (!CompileShader("VSMain", "vs_5_0", vertex, nullptr, true) ||
        !CompileShader("PSMain", "ps_5_0", pixel, nullptr, true))
    {
        return false;
    }
    for (std::size_t phase = 0; phase < RayGIPipelines.size(); ++phase)
    {
        if (RayGIPipelines[phase])
        {
            continue;
        }
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pipeline{};
        pipeline.pRootSignature = RayGIRoot.Get();
        pipeline.VS = {vertex->GetBufferPointer(), vertex->GetBufferSize()};
        pipeline.PS = {pixel->GetBufferPointer(), pixel->GetBufferSize()};
        D3D12_RENDER_TARGET_BLEND_DESC& blend = pipeline.BlendState.RenderTarget[0];
        blend.BlendEnable = phase != 0;
        blend.SrcBlend = D3D12_BLEND_ONE;
        blend.DestBlend = phase ? D3D12_BLEND_ONE : D3D12_BLEND_ZERO;
        blend.SrcBlendAlpha = D3D12_BLEND_ZERO;
        blend.DestBlendAlpha = D3D12_BLEND_ONE;
        blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        blend.LogicOp = D3D12_LOGIC_OP_NOOP;
        blend.RenderTargetWriteMask =
            phase ? D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE
                  : D3D12_COLOR_WRITE_ENABLE_ALL;
        pipeline.SampleMask = UINT_MAX;
        pipeline.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pipeline.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pipeline.RasterizerState.DepthClipEnable = TRUE;
        pipeline.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        pipeline.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        pipeline.DepthStencilState.StencilReadMask = D3D12_DEFAULT_STENCIL_READ_MASK;
        pipeline.DepthStencilState.StencilWriteMask = D3D12_DEFAULT_STENCIL_WRITE_MASK;
        pipeline.DepthStencilState.FrontFace.StencilFailOp = pipeline.DepthStencilState.FrontFace.StencilDepthFailOp =
            pipeline.DepthStencilState.FrontFace.StencilPassOp = D3D12_STENCIL_OP_KEEP;
        pipeline.DepthStencilState.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        pipeline.DepthStencilState.BackFace = pipeline.DepthStencilState.FrontFace;
        pipeline.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pipeline.NumRenderTargets = 1;
        pipeline.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        pipeline.SampleDesc.Count = 1;
        const long result = Evans::Renderer::CreateCachedGraphicsPipelineState(
            Device, &pipeline, IID_PPV_ARGS(RayGIPipelines[phase].GetAddressOf()));
        if (FAILED(result))
        {
            return FailHRESULT("CreateGraphicsPipelineState(ray GI)", result);
        }
    }
    return true;
}
bool ApplyRayGI(const GlobalIlluminationDesc& desc)
{
    const Evans::Renderer::RayRadianceFrame& frame = FrameRayRadiance;
    RayTracedGIConstants constants;
    if (!BuildRayTracedGIConstants(desc, FrameRayRadianceSettings, FrameGI.RayTracing, frame, CreateInfo.Width,
                                   CreateInfo.Height, Techniques::RayGIPass::Trace, constants))
    {
        return Fail("DX12 ray GI require finite camera, material and lighting inputs");
    }
    const bool ddgi = Techniques::UsesDDGI(FrameGI);
    if (ddgi && !DDGICache.Prepare(constants, FrameGI.DDGI, frame))
    {
        return Fail("DDGI was already resolved in this frame");
    }
    const std::array<Evans::Techniques::RayGIPass, 4>& passes = ddgi ? DDGIPasses : RayGIPasses;
    const unsigned cacheRead = 1 + DDGICache.Read, cacheWrite = 2 - DDGICache.Read;
    const unsigned long long first = AlignUp(ConstantOffset, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    const unsigned long long stride = AlignUp(sizeof(constants), D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    const unsigned long long required = (RayGIPasses.size() - 1) * stride + sizeof(constants);
    if (first > ConstantBufferCapacity || required > ConstantBufferCapacity - first)
    {
        return Fail("DX12 ray GI constant arena exhausted");
    }
    ConstantOffset = first + required;
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    Transition(MainDepth.Get(), MainDepthState, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    for (Evans::Renderer::DX12RHI::Impl::HdrSurface& image : GBufferSurfaces)
    {
        Transition(image.Resource.Get(), image.State, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
    CommandList->SetGraphicsRootSignature(RayGIRoot.Get());
    CommandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D12_VIEWPORT viewport{0, 0, float(CreateInfo.Width), float(CreateInfo.Height), 0, 1};
    const D3D12_RECT rectangle{0, 0, CreateInfo.Width, CreateInfo.Height};
    CommandList->RSSetViewports(1, &viewport);
    CommandList->RSSetScissorRects(1, &rectangle);
    for (UINT slot = 0; slot < RaySceneBufferCount; ++slot)
    {
        CommandList->SetGraphicsRootDescriptorTable(1 + RayGITextureCount + slot, SRVArena.Gpu(RaySceneViews[slot]));
    }
    for (UINT slot = 0; slot < RayRadianceBufferCount; ++slot)
    {
        CommandList->SetGraphicsRootDescriptorTable(1 + RayGITextureCount + RaySceneBufferCount + slot,
                                                    SRVArena.Gpu(RayRadianceViews[slot]));
    }
    unsigned iteration = 0;
    for (const Evans::Techniques::RayGIPass pass : passes)
    {
        if (!ddgi && FrameRayRadianceSettings.Denoising.Enabled)
        {
            if (pass == Techniques::RayGIPass::Horizontal || pass == Techniques::RayGIPass::Vertical)
            {
                continue;
            }
            if (pass == Techniques::RayGIPass::Composite &&
                !ResolveDenoiser(desc, DenoiserSignal::Diffuse, RayGIImages[0]))
            {
                return false;
            }
        }
        CommandList->SetGraphicsRootSignature(RayGIRoot.Get());
        for (UINT slot = 0; slot < RaySceneBufferCount; ++slot)
        {
            CommandList->SetGraphicsRootDescriptorTable(1 + RayGITextureCount + slot,
                                                        SRVArena.Gpu(RaySceneViews[slot]));
        }
        for (UINT slot = 0; slot < RayRadianceBufferCount; ++slot)
        {
            CommandList->SetGraphicsRootDescriptorTable(1 + RayGITextureCount + RaySceneBufferCount + slot,
                                                        SRVArena.Gpu(RayRadianceViews[slot]));
        }
        Transition(MainDepth.Get(), MainDepthState, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        for (Evans::Renderer::DX12RHI::Impl::HdrSurface& image : GBufferSurfaces)
        {
            Transition(image.Resource.Get(), image.State, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        }

        GpuStageScope timing(*this, GpuStageName(pass));
        const unsigned int index = static_cast<UINT>(pass);
        const bool composite = pass == Techniques::RayGIPass::Composite;
        Evans::Renderer::DX12RHI::Impl::HdrSurface& destination = composite            ? HdrSurfaces[HdrScene]
                                                                  : ddgi && index == 4 ? DDGIImages[0]
                                                                  : ddgi && index == 5 ? DDGIImages[cacheWrite]
                                                                                       : RayGIImages[index % 2];
        Evans::Renderer::DX12RHI::Impl::HdrSurface& previous =
            ddgi ? (composite ? RayGIImages[0] : DDGIImages[index == 6 ? cacheWrite : cacheRead])
                 : RayGIImages[(index + 1) % 2];
        Evans::Renderer::DX12RHI::Impl::HdrSurface& opaque = ddgi && index == 5 ? DDGIImages[0] : HdrSurfaces[HdrScene];
        const D3D12_VIEWPORT targetViewport{0, 0, float(destination.Width), float(destination.Height), 0, 1};
        const D3D12_RECT targetRectangle{0, 0, destination.Width, destination.Height};
        CommandList->RSSetViewports(1, &targetViewport);
        CommandList->RSSetScissorRects(1, &targetRectangle);
        CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
        if (index)
        {
            Transition(previous.Resource.Get(), previous.State, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        }
        if (!composite)
        {
            Transition(opaque.Resource.Get(), opaque.State, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        }
        Transition(destination.Resource.Get(), destination.State, D3D12_RESOURCE_STATE_RENDER_TARGET);
        const std::array<UINT, RayGITextureCount> textures{MainDepthSRV,
                                                           GBufferSurfaces[1].SRV,
                                                           GBufferSurfaces[0].SRV,
                                                           GBufferSurfaces[3].SRV,
                                                           index ? previous.SRV : NullColorSRV,
                                                           composite ? NullColorSRV : opaque.SRV,
                                                           GBufferSurfaces[5].SRV,
                                                           GBufferSurfaces[6].SRV};
        for (UINT slot = 0; slot < textures.size(); ++slot)
        {
            CommandList->SetGraphicsRootDescriptorTable(slot + 1, SRVArena.Gpu(textures[slot]));
        }
        const unsigned long long offset = first + (iteration++) * stride;
        constants.Options.X = index;
        std::memcpy(ConstantData + offset, &constants, sizeof(constants));
        ConstantOffset = std::max(ConstantOffset, offset + sizeof(constants));
        CommandList->SetGraphicsRootConstantBufferView(0, ConstantBuffer->GetGPUVirtualAddress() + offset);
        const D3D12_CPU_DESCRIPTOR_HANDLE target = RTVArena.Cpu(destination.RTV);
        CommandList->OMSetRenderTargets(1, &target, FALSE, nullptr);
        CommandList->SetPipelineState(RayGIPipelines[composite ? 1 : 0].Get());
        CommandList->DrawInstanced(3, 1, 0, 0);
        if (FrameDebugView == Techniques::RenderBuffer::GIRaw && pass == Techniques::RayGIPass::Trace &&
            !QueueDebugRadiance(1, RayGIImages[0]))
        {
            return false;
        }
        PendingFrame.RayGIPasses.push_back(pass);
        ++PendingFrame.Statistics.GlobalIlluminationPassCount;
    }
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    GI.Resolved = true;
    return true;
}
