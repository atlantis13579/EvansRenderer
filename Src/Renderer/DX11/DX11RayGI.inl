DDGIHistory DDGICache;
std::array<HdrSurface, 3> DDGIImages;
// DX11 scene/material buffers are immutable snapshots. Only lighting storage
// changes for a light edit; the shared visibility buffers also serve ray AO.
std::array<HdrSurface, 2> RayGIImages;
int RayGIWidth = 0, RayGIHeight = 0;
ComPtr<ID3D11VertexShader> RayGIVertex;
ComPtr<ID3D11PixelShader> RayGIPixel;
ComPtr<ID3D11Buffer> RayGIConstants;
ComPtr<ID3D11BlendState> RayGIBlend;

void DestroyRayGI()
{
    DDGICache = {};
    DDGIImages = {};

    RayGIImages = {};
    RayGIVertex.Reset();
    RayGIPixel.Reset();
    RayGIConstants.Reset();
    RayGIBlend.Reset();
    RayGIWidth = RayGIHeight = 0;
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

    if (RayGIWidth != CreateInfo.Width || RayGIHeight != CreateInfo.Height)
    {
        RayGIImages = {};
        RayGIWidth = CreateInfo.Width;
        RayGIHeight = CreateInfo.Height;
    }
    for (Evans::Renderer::DX11RHI::Impl::HdrSurface& image : RayGIImages)
    {
        if (!CreateHdrSurface(image, CreateInfo.Width, CreateInfo.Height))
        {
            return false;
        }
    }
    if (RayGIVertex && RayGIPixel && RayGIConstants && RayGIBlend)
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX11", "RayTracedGI.hlsl", ShaderCode, LastError))
    {
        return false;
    }
    ComPtr<ID3DBlob> vertex, pixel;
    if (!CompileShader("VSMain", "vs_5_0", vertex, nullptr, true) ||
        !CompileShader("PSMain", "ps_5_0", pixel, nullptr, true))
    {
        return false;
    }
    long result = Device->CreateVertexShader(vertex->GetBufferPointer(), vertex->GetBufferSize(), nullptr,
                                             RayGIVertex.ReleaseAndGetAddressOf());
    if (FAILED(result))
    {
        return Fail(HResultMessage("CreateVertexShader(ray GI)", result));
    }
    result = Device->CreatePixelShader(pixel->GetBufferPointer(), pixel->GetBufferSize(), nullptr,
                                       RayGIPixel.ReleaseAndGetAddressOf());
    if (FAILED(result))
    {
        return Fail(HResultMessage("CreatePixelShader(ray GI)", result));
    }
    D3D11_BUFFER_DESC buffer{};
    buffer.ByteWidth = sizeof(RayTracedGIConstants);
    buffer.Usage = D3D11_USAGE_DYNAMIC;
    buffer.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    buffer.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    result = Device->CreateBuffer(&buffer, nullptr, RayGIConstants.ReleaseAndGetAddressOf());
    if (FAILED(result))
    {
        return Fail(HResultMessage("CreateBuffer(ray GI constants)", result));
    }
    D3D11_BLEND_DESC blend{};
    D3D11_RENDER_TARGET_BLEND_DESC& color = blend.RenderTarget[0];
    color.BlendEnable = TRUE;
    color.SrcBlend = color.DestBlend = D3D11_BLEND_ONE;
    color.BlendOp = color.BlendOpAlpha = D3D11_BLEND_OP_ADD;
    color.SrcBlendAlpha = D3D11_BLEND_ZERO;
    color.DestBlendAlpha = D3D11_BLEND_ONE;
    color.RenderTargetWriteMask =
        D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;
    result = Device->CreateBlendState(&blend, RayGIBlend.ReleaseAndGetAddressOf());
    return SUCCEEDED(result) || Fail(HResultMessage("CreateBlendState(ray GI)", result));
}
bool ApplyRayGI(const GlobalIlluminationDesc& desc)
{
    const Evans::Renderer::RayRadianceFrame& frame = FrameRayRadiance;
    RayTracedGIConstants constants;
    if (!BuildRayTracedGIConstants(desc, FrameRayRadianceSettings, FrameGI.RayTracing, frame, CreateInfo.Width,
                                   CreateInfo.Height, Techniques::RayGIPass::Trace, constants))
    {
        return Fail("DX11 ray GI require finite camera, material and lighting inputs");
    }
    const bool ddgi = Techniques::UsesDDGI(FrameGI);
    if (ddgi && !DDGICache.Prepare(constants, FrameGI.DDGI, frame))
    {
        return Fail("DDGI was already resolved in this frame");
    }
    const std::array<Evans::Techniques::RayGIPass, 4>& passes = ddgi ? DDGIPasses : RayGIPasses;
    const unsigned cacheRead = 1 + DDGICache.Read, cacheWrite = 2 - DDGICache.Read;
    constexpr UINT TextureCount = 8, InputCount = TextureCount + RaySceneBufferCount + RayRadianceBufferCount;
    ID3D11ShaderResourceView* empty[InputCount]{};
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    Context->PSSetShaderResources(0, InputCount, empty);
    Context->IASetInputLayout(nullptr);
    Context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    Context->VSSetShader(RayGIVertex.Get(), nullptr, 0);
    Context->PSSetShader(RayGIPixel.Get(), nullptr, 0);
    Context->RSSetState(SolidRasterState.Get());
    Context->OMSetDepthStencilState(DepthDisabledState.Get(), 0);
    const D3D11_VIEWPORT viewport{0, 0, float(CreateInfo.Width), float(CreateInfo.Height), 0, 1};
    Context->RSSetViewports(1, &viewport);
    ID3D11Buffer* buffer = RayGIConstants.Get();
    Context->PSSetConstantBuffers(0, 1, &buffer);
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
        Context->VSSetShader(RayGIVertex.Get(), nullptr, 0);
        Context->PSSetShader(RayGIPixel.Get(), nullptr, 0);
        Context->PSSetConstantBuffers(0, 1, &buffer);

        GpuStageScope timing(*this, GpuStageName(pass));
        const unsigned int index = static_cast<UINT>(pass);
        const bool composite = pass == Techniques::RayGIPass::Composite;
        constants.Options.X = index;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const long result = Context->Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped);
        if (FAILED(result))
        {
            return Fail(HResultMessage("Map(ray GI constants)", result));
        }
        std::memcpy(mapped.pData, &constants, sizeof(constants));
        Context->Unmap(buffer, 0);
        Context->PSSetShaderResources(0, InputCount, empty);
        Context->OMSetRenderTargets(0, nullptr, nullptr);
        Evans::Renderer::DX11RHI::Impl::HdrSurface& destination = composite            ? HdrSurfaces[HdrScene]
                                                                  : ddgi && index == 4 ? DDGIImages[0]
                                                                  : ddgi && index == 5 ? DDGIImages[cacheWrite]
                                                                                       : RayGIImages[index % 2];
        const D3D11_VIEWPORT targetViewport{0, 0, float(destination.Width), float(destination.Height), 0, 1};
        Context->RSSetViewports(1, &targetViewport);
        ID3D11RenderTargetView* target = destination.Target.Get();
        Context->OMSetRenderTargets(1, &target, nullptr);
        Context->OMSetBlendState(composite ? RayGIBlend.Get() : nullptr, nullptr, UINT_MAX);
        ID3D11ShaderResourceView* inputs[InputCount]{};
        if (index)
        {
            inputs[4] = ddgi ? (composite ? RayGIImages[0].View.Get()
                                          : DDGIImages[index == 6 ? cacheWrite : cacheRead].View.Get())
                             : RayGIImages[(index - 1) % 2].View.Get();
        }
        if (!composite)
        {
            inputs[0] = DepthShaderView.Get();
            inputs[1] = GBufferSurfaces[1].View.Get();
            inputs[2] = GBufferSurfaces[0].View.Get();
            inputs[3] = GBufferSurfaces[3].View.Get();
            inputs[5] = ddgi && index == 5 ? DDGIImages[0].View.Get() : HdrSurfaces[HdrScene].View.Get();
        }
        if (!composite)
        {
            inputs[6] = GBufferSurfaces[5].View.Get();
            inputs[7] = GBufferSurfaces[6].View.Get();
        }
        for (std::size_t slot = 0; slot < RaySceneBufferCount; ++slot)
        {
            inputs[TextureCount + slot] = RaySceneViews[slot].Get();
        }
        for (std::size_t slot = 0; slot < RayRadianceBufferCount; ++slot)
        {
            inputs[TextureCount + RaySceneBufferCount + slot] = RayRadianceViews[slot].Get();
        }
        Context->PSSetShaderResources(0, InputCount, inputs);
        Context->Draw(3, 0);
        if (FrameDebugView == Techniques::RenderBuffer::GIRaw && pass == Techniques::RayGIPass::Trace &&
            !QueueDebugRadiance(1, RayGIImages[0]))
        {
            return false;
        }
        PendingFrame.RayGIPasses.push_back(pass);
        ++PendingFrame.Statistics.GlobalIlluminationPassCount;
    }
    Context->PSSetShaderResources(0, InputCount, empty);
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    Context->OMSetBlendState(nullptr, nullptr, UINT_MAX);
    GI.Resolved = true;
    return true;
}
