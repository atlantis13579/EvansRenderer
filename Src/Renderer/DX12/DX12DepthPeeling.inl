#include <type_traits>
#include <functional>
// DX12RHI::Impl members. Resource states are checkpointed before recording and
// restored on abort. Uniform memory is reserved before recording repeated draws.
std::array<HdrSurface, 5> PeelingImages; // D32 pair, RGBA32F pair, RGBA16F shaded layer.
std::array<UINT, 2> PeelingDSV{InvalidDescriptor, InvalidDescriptor};
static constexpr UINT DepthPeelingSamplerRoot = 9;
ComPtr<ID3D12RootSignature> PeelingRoot;
TextureShaderVariants<std::array<ComPtr<ID3D12PipelineState>, 16>> PeelingPipelines;
ComPtr<ID3D12Resource> PeelingListBuffer;
PerPixelListLayout PeelingListLayout;
std::uint32_t PeelingListBytes = 0;
D3D12_RESOURCE_STATES PeelingListState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
D3D12_RESOURCE_STATES PeelingListFrameStartState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
DepthPeelingFrame FramePeeling;
DepthPeelingSequence PeelingSequence;
void ResetPeeling(bool complete = false)
{
    for (Evans::Renderer::DX12RHI::Impl::HdrSurface& image : PeelingImages)
    {
        image.Resource.Reset();
        image.State = image.FrameStartState = D3D12_RESOURCE_STATE_RENDER_TARGET;
    }
    PeelingListBuffer.Reset();
    PeelingListLayout = {};
    PeelingListBytes = 0;
    PeelingListState = PeelingListFrameStartState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    PeelingSequence.Abort();
    FramePeeling = {};
    if (!complete)
    {
        return;
    }
    PeelingImages = {};
    PeelingDSV = {InvalidDescriptor, InvalidDescriptor};
    PeelingRoot.Reset();
    PeelingPipelines.Current() = {};
}

bool EnsurePeelingResources()
{
    if (!ValidateDepthPeelingFrame(FramePeeling, LastError))
    {
        return false;
    }
    if (!HdrSceneActive || FrameSampleCount != 1 || WeightedActive)
    {
        return Fail("Depth peeling requires single-sample HDR without weighted accumulation");
    }
    for (unsigned index = 2; index < PeelingImages.size(); ++index)
    {
        const float clear[4]{0, 0, 0, index == 4 ? 0.0f : 1.0f};
        if (!CreateHdrSurface(PeelingImages[index], CreateInfo.Width, CreateInfo.Height,
                              index == 4 ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT, 1, clear))
        {
            return false;
        }
    }
    for (unsigned index = 0; index < 2; ++index)
    {
        Evans::Renderer::DX12RHI::Impl::HdrSurface& depth = PeelingImages[index];
        if (depth.Resource && depth.Width == CreateInfo.Width && depth.Height == CreateInfo.Height)
        {
            continue;
        }
        if (depth.SRV == InvalidDescriptor)
        {
            depth.SRV = SRVArena.Allocate();
        }
        if (PeelingDSV[index] == InvalidDescriptor)
        {
            PeelingDSV[index] = DSVArena.Allocate();
        }
        if (depth.SRV == InvalidDescriptor || PeelingDSV[index] == InvalidDescriptor)
        {
            return Fail("DX12 OIT depth descriptor exhaustion");
        }
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = CreateInfo.Width;
        desc.Height = CreateInfo.Height;
        desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        const D3D12_HEAP_PROPERTIES heap = HeapProperties(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_CLEAR_VALUE value{};
        value.Format = DXGI_FORMAT_D32_FLOAT;
        value.DepthStencil.Depth = PeelingClearDepth;
        ComPtr<ID3D12Resource> resource;
        const long result =
            Device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                            &value, IID_PPV_ARGS(resource.GetAddressOf()));
        if (FAILED(result))
        {
            return FailHRESULT("CreateCommittedResource(OIT depth)", result);
        }
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
        dsv.Format = DXGI_FORMAT_D32_FLOAT;
        dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        Device->CreateDepthStencilView(resource.Get(), &dsv, DSVArena.Cpu(PeelingDSV[index]));
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = DXGI_FORMAT_R32_FLOAT;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        Device->CreateShaderResourceView(resource.Get(), &srv, SRVArena.Cpu(depth.SRV));
        depth.Resource = std::move(resource);
        depth.Width = CreateInfo.Width;
        depth.Height = CreateInfo.Height;
        depth.State = depth.FrameStartState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    }
    PeelingListLayout = BuildPerPixelListLayout(CreateInfo.Width, CreateInfo.Height, FramePeeling.Settings);
    if (PeelingListLayout.Bytes && PeelingListBytes != PeelingListLayout.Bytes)
    {
        const D3D12_HEAP_PROPERTIES heap = HeapProperties(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = PeelingListLayout.Bytes;
        desc.Height = 1;
        desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> candidate;
        const long result =
            Device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            nullptr, IID_PPV_ARGS(candidate.GetAddressOf()));
        if (FAILED(result))
        {
            return FailHRESULT("CreateCommittedResource(PPLL nodes)", result);
        }
        PeelingListBuffer = std::move(candidate);
        PeelingListBytes = PeelingListLayout.Bytes;
        PeelingListState = PeelingListFrameStartState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    if (!PeelingRoot)
    {
        std::array<D3D12_DESCRIPTOR_RANGE, 8> ranges{};
        std::array<D3D12_ROOT_PARAMETER, DepthPeelingSamplerRoot + 3> parameters{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        parameters[0].Descriptor = {0, 0};
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        for (UINT slot = 0; slot < ranges.size(); ++slot)
        {
            ranges[slot].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
            ranges[slot].NumDescriptors = 1;
            ranges[slot].BaseShaderRegister = slot;
            ranges[slot].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
            parameters[slot + 1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            parameters[slot + 1].DescriptorTable = {1, &ranges[slot]};
            parameters[slot + 1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        }
        D3D12_DESCRIPTOR_RANGE materialSamplerRange{};
        DescribeMaterialSampler(parameters[DepthPeelingSamplerRoot], materialSamplerRange);
        parameters[10].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameters[10].Descriptor = {8, 0};
        parameters[11].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        parameters[11].Descriptor = {0, 0};
        parameters[10].ShaderVisibility = parameters[11].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = UINT(parameters.size());
        desc.pParameters = parameters.data();
        desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        ComPtr<ID3DBlob> code, error;
        long result = SerializeRootSignatureFunction(&desc, D3D_ROOT_SIGNATURE_VERSION_1, code.GetAddressOf(),
                                                     error.GetAddressOf());
        if (FAILED(result))
        {
            return FailHRESULT("SerializeRootSignature(OIT)", result);
        }
        result = Evans::Renderer::CreateCachedRootSignature(Device, 0, code->GetBufferPointer(), code->GetBufferSize(),
                                                            IID_PPV_ARGS(PeelingRoot.GetAddressOf()));
        if (FAILED(result))
        {
            return FailHRESULT("CreateRootSignature(OIT)", result);
        }
    }
    if (!PeelingPipelines.Current()[0] || !PeelingPipelines.Current()[15])
    {
        if (!LoadTechniqueShaderSource("DX12", "OIT.hlsl", ShaderCode, LastError))
        {
            return false;
        }
        std::array<ComPtr<ID3DBlob>, 14> stages;
        const char* names[]{"EVANS_OIT_CAPTURE",  "EVANS_OIT_ACCUMULATE", nullptr,
                            "EVANS_PPLL_GATHER",  "EVANS_PPLL_SELECT",    "EVANS_PPLL_CLEAR",
                            "EVANS_PPLL_FALLBACK"};
        for (unsigned phase = 0; phase < 7; ++phase)
        {
            const D3D_SHADER_MACRO definitions[]{{names[phase], "1"}, {nullptr, nullptr}};
            if (!CompileShader("VSMain", "vs_5_0", stages[phase * 2], names[phase] ? definitions : nullptr, true) ||
                !CompileShader("PSMain", "ps_5_0", stages[phase * 2 + 1], names[phase] ? definitions : nullptr, true))
            {
                return false;
            }
        }
        const D3D12_INPUT_ELEMENT_DESC attributes[]{
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, offsetof(Vertex, Position),
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, offsetof(Vertex, Normal),
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, offsetof(Vertex, Color),
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, offsetof(Vertex, TexCoord),
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0}};
        for (UINT variant = 0; variant < PeelingPipelines.Current().size(); ++variant)
        {
            if (PeelingPipelines.Current()[variant])
            {
                continue;
            }
            const bool composite = variant == 4 || variant == 5;
            const bool mesh = variant < 4 || (variant >= 6 && variant < 14);
            const bool depthWrite = variant < 4 || (variant >= 10 && variant <= 14);
            const UINT rasterVariant = variant < 4 ? variant : variant < 10 ? variant - 6 : variant - 10;
            const unsigned shader = (variant < 4     ? 0
                                     : variant < 6   ? variant - 3
                                     : variant < 10  ? 3
                                     : variant < 14  ? 6
                                     : variant == 14 ? 4
                                                     : 5) *
                                    2;
            D3D12_GRAPHICS_PIPELINE_STATE_DESC pipeline{};
            pipeline.pRootSignature = PeelingRoot.Get();
            pipeline.VS = {stages[shader]->GetBufferPointer(), stages[shader]->GetBufferSize()};
            pipeline.PS = {stages[shader + 1]->GetBufferPointer(), stages[shader + 1]->GetBufferSize()};
            if (mesh)
            {
                pipeline.InputLayout = {attributes, UINT(std::size(attributes))};
            }
            pipeline.NumRenderTargets = composite ? 1 : 0;
            for (UINT index = 0; index < pipeline.NumRenderTargets; ++index)
            {
                pipeline.RTVFormats[index] =
                    variant == 4 ? DXGI_FORMAT_R32G32B32A32_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT;
                D3D12_RENDER_TARGET_BLEND_DESC& blend = pipeline.BlendState.RenderTarget[index];
                blend.SrcBlend = blend.SrcBlendAlpha = D3D12_BLEND_ONE;
                blend.DestBlend = blend.DestBlendAlpha = D3D12_BLEND_ZERO;
                blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                blend.LogicOp = D3D12_LOGIC_OP_NOOP;
                blend.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
            }
            pipeline.SampleMask = UINT_MAX;
            pipeline.SampleDesc.Count = 1;
            pipeline.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            pipeline.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            pipeline.RasterizerState.CullMode =
                mesh && (rasterVariant & 1) ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_NONE;
            pipeline.RasterizerState.FrontCounterClockwise = !mesh || (rasterVariant & 2) == 0;
            pipeline.RasterizerState.DepthClipEnable = TRUE;
            pipeline.DepthStencilState.DepthEnable = depthWrite;
            pipeline.DepthStencilState.DepthWriteMask =
                depthWrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
            pipeline.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
            pipeline.DepthStencilState.StencilReadMask = pipeline.DepthStencilState.StencilWriteMask =
                D3D12_DEFAULT_STENCIL_READ_MASK;
            pipeline.DepthStencilState.FrontFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
                                                    D3D12_COMPARISON_FUNC_ALWAYS};
            pipeline.DepthStencilState.BackFace = pipeline.DepthStencilState.FrontFace;
            pipeline.DSVFormat = composite ? DXGI_FORMAT_UNKNOWN : DXGI_FORMAT_D32_FLOAT;
            const long result = Evans::Renderer::CreateCachedGraphicsPipelineState(
                Device, &pipeline, IID_PPV_ARGS(PeelingPipelines.Current()[variant].GetAddressOf()));
            if (FAILED(result))
            {
                return FailHRESULT("CreateGraphicsPipelineState(OIT)", result);
            }
        }
    }
    // Reserve complete per-layer capture and material uniforms before recording;
    // the ordinary four-megabyte frame allocation must not cap the layer budget.
    const std::add_pointer_t<unsigned long long(unsigned long long)> aligned = [](std::size_t bytes)
    {
        return AlignUp(bytes, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    };
    const std::size_t perDraw = aligned(sizeof(RealtimeDrawConstants)) + aligned(sizeof(DepthPeelingConstants)) +
                                aligned(std::max(sizeof(PCSSConstants), sizeof(VSMConstants))) +
                                aligned(sizeof(CascadedShadowConstants)) + aligned(sizeof(VolumetricFogConstants)) +
                                2 * aligned(sizeof(ShaderUInt4)); // Contact and light-list selection.
    const std::size_t repeats =
        FramePeeling.Settings.LayerCount + 4; // Includes list gathering and fullscreen selection.
    if (FramePeeling.Draws.size() > (SIZE_MAX - DefaultConstantBufferCapacity) / perDraw / repeats - 1)
    {
        return Fail("DX12 OIT uniform reservation overflow");
    }
    const unsigned long long capacity =
        DefaultConstantBufferCapacity + (FramePeeling.Draws.size() + 1) * repeats * perDraw;
    if (capacity > ConstantBufferCapacity)
    {
        ComPtr<ID3D12Resource> resource;
        if (!CreateBufferResource(capacity, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, resource))
        {
            return false;
        }
        void* mapped = nullptr;
        const D3D12_RANGE noRead{0, 0};
        const long result = resource->Map(0, &noRead, &mapped);
        if (FAILED(result))
        {
            return FailHRESULT("Map(OIT frame uniforms)", result);
        }
        if (ConstantBuffer && ConstantData)
        {
            ConstantBuffer->Unmap(0, nullptr);
        }
        ConstantBuffer = std::move(resource);
        ConstantData = static_cast<std::uint8_t*>(mapped);
        ConstantBufferCapacity = capacity;
    }
    return PeelingSequence.Begin(FramePeeling.Settings.LayerCount, LastError);
}

bool BeginPeelingLayer(D3D12_CPU_DESCRIPTOR_HANDLE& color, D3D12_CPU_DESCRIPTOR_HANDLE& depth)
{
    if (!PeelingSequence.Advance(DepthPeelingEvent::BeginShading, LastError))
    {
        return false;
    }
    Evans::Renderer::DX12RHI::Impl::HdrSurface& layer = PeelingImages[4];
    Evans::Renderer::DX12RHI::Impl::HdrSurface& captured = PeelingImages[PeelingSequence.Step().DepthWrite];
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    Transition(layer.Resource.Get(), layer.State, D3D12_RESOURCE_STATE_RENDER_TARGET);
    Transition(captured.Resource.Get(), captured.State, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    color = RTVArena.Cpu(layer.RTV);
    depth = DSVArena.Cpu(PeelingDSV[PeelingSequence.Step().DepthWrite]);
    const float clear[4]{};
    CommandList->ClearRenderTargetView(color, clear, 0, nullptr);
    return true;
}
bool ProcessPeeling(DepthPeelingPass pass)
{
    const Evans::Renderer::DepthPeelingStep step = PeelingSequence.Step();
    DepthPeelingConstants base;
    if (!BuildDepthPeelingConstants(FramePeeling.ViewProjection, CreateInfo.Width, CreateInfo.Height, step.FirstLayer,
                                    FramePeeling.Settings.ShowOverflow, base))
    {
        return Fail("Invalid DX12 OIT frame constants");
    }
    const bool lists = FramePeeling.Settings.PerPixelLists && PeelingListLayout.Bytes != 0;
    base.PixelLists = lists ? PeelingListLayout.Constants : ShaderUInt4{};
    std::function<bool(const Evans::Renderer::DepthPeelingConstants&)> constants =
        [&](const DepthPeelingConstants& value)
    {
        const unsigned long long offset = AlignUp(ConstantOffset, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
        if (offset > ConstantBufferCapacity || sizeof(value) > ConstantBufferCapacity - offset)
        {
            return Fail("DX12 OIT exhausted frame uniforms");
        }
        std::memcpy(ConstantData + offset, &value, sizeof(value));
        ConstantOffset = offset + sizeof(value);
        CommandList->SetGraphicsRootConstantBufferView(0, ConstantBuffer->GetGPUVirtualAddress() + offset);
        return true;
    };
    constexpr const D3D12_RESOURCE_STATES sampled = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    std::function<void(const std::array<unsigned int, 8>&)> bind = [&](const std::array<UINT, 8>& inputs)
    {
        for (UINT slot = 0; slot < inputs.size(); ++slot)
        {
            CommandList->SetGraphicsRootDescriptorTable(slot + 1, SRVArena.Gpu(inputs[slot]));
        }
    };
    std::function<bool(Evans::Renderer::TextureHandle, unsigned int&)> texture =
        [&](TextureHandle handle, UINT& descriptor)
    {
        descriptor = NullColorSRV;
        if (!handle)
        {
            return true;
        }
        const auto found = Textures.find(handle.Value);
        if (found == Textures.end() || found->second.Description.Format != TextureFormat::RGBA8 ||
            !found->second.Resource)
        {
            return Fail("Invalid DX12 OIT material texture");
        }
        Transition(found->second.Resource.Get(), found->second.State, sampled);
        descriptor = found->second.SRV;
        return true;
    };
    const bool capture = pass == DepthPeelingPass::Capture, compose = pass == DepthPeelingPass::Compose;
    if (capture)
    {
        if (!PeelingSequence.Advance(DepthPeelingEvent::BeginCapture, LastError))
        {
            return false;
        }
    }
    else if ((!compose && PeelingSequence.Stage() != DepthPeelingStage::NeedAccumulation) ||
             (compose && PeelingSequence.Stage() != DepthPeelingStage::NeedComposition))
    {
        return Fail("DX12 OIT resolve is out of order");
    }
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    CommandList->SetGraphicsRootSignature(PeelingRoot.Get());
    BindMaterialSampler(DepthPeelingSamplerRoot);
    CommandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D12_VIEWPORT viewport{0, 0, float(CreateInfo.Width), float(CreateInfo.Height), 0, 1};
    const D3D12_RECT scissor{0, 0, CreateInfo.Width, CreateInfo.Height};
    CommandList->RSSetViewports(1, &viewport);
    CommandList->RSSetScissorRects(1, &scissor);
    if (capture)
    {
        if (step.FirstLayer)
        {
            const float initial[4]{0, 0, 0, 1};
            for (unsigned index = 0; index < 2; ++index)
            {
                Evans::Renderer::DX12RHI::Impl::HdrSurface& depth = PeelingImages[index];
                Transition(depth.Resource.Get(), depth.State, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                CommandList->ClearDepthStencilView(DSVArena.Cpu(PeelingDSV[index]), D3D12_CLEAR_FLAG_DEPTH,
                                                   PeelingClearDepth, 0, 0, nullptr);
                Evans::Renderer::DX12RHI::Impl::HdrSurface& accumulated = PeelingImages[index + 2];
                Transition(accumulated.Resource.Get(), accumulated.State, D3D12_RESOURCE_STATE_RENDER_TARGET);
                CommandList->ClearRenderTargetView(RTVArena.Cpu(accumulated.RTV), initial, 0, nullptr);
            }
        }
        Evans::Renderer::DX12RHI::Impl::HdrSurface& previous = PeelingImages[step.DepthRead];
        Evans::Renderer::DX12RHI::Impl::HdrSurface& depth = PeelingImages[step.DepthWrite];
        Transition(MainDepth.Get(), MainDepthState, sampled);
        Transition(previous.Resource.Get(), previous.State, sampled);
        Transition(depth.Resource.Get(), depth.State, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        const D3D12_CPU_DESCRIPTOR_HANDLE target = DSVArena.Cpu(PeelingDSV[step.DepthWrite]);
        CommandList->ClearDepthStencilView(target, D3D12_CLEAR_FLAG_DEPTH, PeelingClearDepth, 0, 0, nullptr);
        CommandList->OMSetRenderTargets(0, nullptr, FALSE, &target);
        std::function<bool(unsigned int)> drawMeshes = [&](UINT pipelineBase) -> bool
        {
            for (const Evans::Renderer::DepthPeelingDraw& draw : FramePeeling.Draws)
            {
                if (!draw.IndexCount)
                {
                    continue;
                }
                const auto vertex = Buffers.find(draw.VertexBuffer.Value), index = Buffers.find(draw.IndexBuffer.Value);
                if (vertex == Buffers.end() || index == Buffers.end())
                {
                    return Fail("Invalid DX12 OIT buffers");
                }
                if (!ValidateDepthPeelingBuffers(draw, vertex->second.Description, index->second.Description,
                                                 vertex->second.Bytes.size(), index->second.Bytes, LastError,
                                                 vertex->second.NaniteGeometry && index->second.NaniteGeometry))
                {
                    return false;
                }
                DepthPeelingConstants value;
                if (!BuildDepthPeelingDrawConstants(base, draw.World, draw.Opacity, draw.AlphaCutoff,
                                                    TextureSamplingFlags(draw.DiffuseTexture),
                                                    TextureSamplingFlags(draw.OpacityTexture), value))
                {
                    return Fail("Invalid DX12 OIT draw constants");
                }
                UINT diffuse, opacity;
                if (!texture(draw.DiffuseTexture, diffuse) || !texture(draw.OpacityTexture, opacity) ||
                    !constants(value))
                {
                    return false;
                }
                bind({MainDepthSRV, previous.SRV, diffuse, opacity, NullColorSRV, NullColorSRV, NullColorSRV,
                      MainDepthSRV});
                Transition(vertex->second.Resource.Get(), vertex->second.State,
                           D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
                Transition(index->second.Resource.Get(), index->second.State, D3D12_RESOURCE_STATE_INDEX_BUFFER);
                CommandList->IASetVertexBuffers(0, 1, &vertex->second.VertexView);
                CommandList->IASetIndexBuffer(&index->second.IndexView);
                CommandList->SetPipelineState(
                    PeelingPipelines
                        .Current()[pipelineBase +
                                   ((draw.BackFaceCulling ? 1u : 0u) | (RealtimeWorldIsMirrored(draw.World) ? 2u : 0u))]
                        .Get());
                CommandList->DrawIndexedInstanced(draw.IndexCount, 1, draw.FirstIndex, draw.BaseVertex, 0);
            }
            return true;
        };
        std::function<bool(unsigned int)> fullscreen = [&](UINT pipeline) -> bool
        {
            if (!constants(base))
            {
                return false;
            }
            bind({MainDepthSRV, previous.SRV, NullColorSRV, NullColorSRV, NullColorSRV, NullColorSRV, NullColorSRV,
                  MainDepthSRV});
            CommandList->SetPipelineState(PeelingPipelines.Current()[pipeline].Get());
            CommandList->DrawInstanced(3, 1, 0, 0);
            return true;
        };
        if (lists)
        {
            if (step.FirstLayer)
            {
                Transition(PeelingListBuffer.Get(), PeelingListState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                CommandList->SetGraphicsRootUnorderedAccessView(11, PeelingListBuffer->GetGPUVirtualAddress());
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                barrier.UAV.pResource = PeelingListBuffer.Get();
                if (!fullscreen(15))
                {
                    return false;
                }
                CommandList->ResourceBarrier(1, &barrier);
                if (!drawMeshes(6))
                {
                    return false;
                }
                CommandList->ResourceBarrier(1, &barrier);
            }
            Transition(PeelingListBuffer.Get(), PeelingListState, sampled);
            CommandList->SetGraphicsRootShaderResourceView(10, PeelingListBuffer->GetGPUVirtualAddress());
            if (!fullscreen(14) || !drawMeshes(10))
            {
                return false;
            }
        }
        else if (!drawMeshes(0))
        {
            return false;
        }
        CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
        return PeelingSequence.Advance(DepthPeelingEvent::EndCapture, LastError);
    }
    Evans::Renderer::DX12RHI::Impl::HdrSurface& layer = PeelingImages[4];
    Evans::Renderer::DX12RHI::Impl::HdrSurface& accumulated = PeelingImages[step.AccumulationRead + 2];
    Evans::Renderer::DX12RHI::Impl::HdrSurface& depth = PeelingImages[step.DepthWrite];
    Evans::Renderer::DX12RHI::Impl::HdrSurface& scene = HdrSurfaces[HdrScene];
    Evans::Renderer::DX12RHI::Impl::HdrSurface& output = compose ? layer : PeelingImages[step.AccumulationWrite + 2];
    Transition(accumulated.Resource.Get(), accumulated.State, sampled);
    Transition(depth.Resource.Get(), depth.State, sampled);
    Transition(scene.Resource.Get(), scene.State, sampled);
    if (!compose)
    {
        Transition(layer.Resource.Get(), layer.State, sampled);
    }
    Transition(output.Resource.Get(), output.State, D3D12_RESOURCE_STATE_RENDER_TARGET);
    const D3D12_CPU_DESCRIPTOR_HANDLE target = RTVArena.Cpu(output.RTV);
    CommandList->OMSetRenderTargets(1, &target, FALSE, nullptr);
    if (!constants(base))
    {
        return false;
    }
    bind({NullColorSRV, NullColorSRV, NullColorSRV, NullColorSRV, compose ? NullColorSRV : layer.SRV, accumulated.SRV,
          scene.SRV, depth.SRV});
    CommandList->SetPipelineState(PeelingPipelines.Current()[compose ? 5 : 4].Get());
    CommandList->DrawInstanced(3, 1, 0, 0);
    CommandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    if (compose)
    {
        Transition(layer.Resource.Get(), layer.State, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Transition(scene.Resource.Get(), scene.State, D3D12_RESOURCE_STATE_COPY_DEST);
        CommandList->CopyResource(scene.Resource.Get(), layer.Resource.Get());
    }
    return PeelingSequence.Advance(compose ? DepthPeelingEvent::Compose : DepthPeelingEvent::Accumulate, LastError);
}
