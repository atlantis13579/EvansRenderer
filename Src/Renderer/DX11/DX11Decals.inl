std::array<DX11Multisampling::Surface, GBufferAttachmentCount> DecalTargets;
ComPtr<ID3D11VertexShader> DecalVertex;
std::array<ComPtr<ID3D11PixelShader>, 2> DecalPixels;
unsigned DecalWidth = 0, DecalHeight = 0, DecalSamples = 0;
void DestroyDecals()
{
    for (Evans::Renderer::DX11Multisampling::Surface& target : DecalTargets)
    {
        target = {};
    }
    DecalVertex.Reset();
    for (Microsoft::WRL::ComPtr<ID3D11PixelShader>& pixel : DecalPixels)
    {
        pixel.Reset();
    }
    DecalWidth = DecalHeight = DecalSamples = 0;
}
bool EnsureDecals()
{
    if (DecalWidth != unsigned(CreateInfo.Width) || DecalHeight != unsigned(CreateInfo.Height) ||
        DecalSamples != FrameSampleCount)
    {
        std::array<DX11Multisampling::Surface, GBufferAttachmentCount> candidate;
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = CreateInfo.Width;
        desc.Height = CreateInfo.Height;
        desc.ArraySize = desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        desc.SampleDesc.Count = FrameSampleCount;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET;
        for (Evans::Renderer::DX11Multisampling::Surface& target : candidate)
        {
            long status = Device->CreateTexture2D(&desc, nullptr, target.Texture.GetAddressOf());
            if (FAILED(status))
            {
                return Fail(HResultMessage("Create decal material target", status));
            }
            status = Device->CreateRenderTargetView(target.Texture.Get(), nullptr, target.Target.GetAddressOf());
            if (FAILED(status))
            {
                return Fail(HResultMessage("Create decal material view", status));
            }
        }
        DecalTargets = std::move(candidate);
        DecalWidth = CreateInfo.Width;
        DecalHeight = CreateInfo.Height;
        DecalSamples = FrameSampleCount;
    }
    const unsigned int program = FrameSampleCount > 1 ? 1u : 0u;
    if (DecalVertex && DecalPixels[program])
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX11", "Decals.hlsl", ShaderCode, LastError))
    {
        return false;
    }
    const D3D_SHADER_MACRO macros[]{{"EVANS_MULTISAMPLE", "1"}, {nullptr, nullptr}};
    ComPtr<ID3DBlob> vertex, pixel;
    if (!CompileShader("VSMain", "vs_5_0", vertex, program ? macros : nullptr) ||
        !CompileShader("PSMain", "ps_5_0", pixel, program ? macros : nullptr))
    {
        return false;
    }
    long status = Device->CreateVertexShader(vertex->GetBufferPointer(), vertex->GetBufferSize(), nullptr,
                                             DecalVertex.ReleaseAndGetAddressOf());
    if (FAILED(status))
    {
        return Fail(HResultMessage("Create decal vertex shader", status));
    }
    status = Device->CreatePixelShader(pixel->GetBufferPointer(), pixel->GetBufferSize(), nullptr,
                                       DecalPixels[program].GetAddressOf());
    return SUCCEEDED(status) || Fail(HResultMessage("Create decal material shader", status));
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
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = sizeof(frame);
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    D3D11_SUBRESOURCE_DATA initial{};
    initial.pSysMem = &frame;
    ComPtr<ID3D11Buffer> constants;
    long status = Device->CreateBuffer(&desc, &initial, constants.GetAddressOf());
    if (FAILED(status))
    {
        return Fail(HResultMessage("Create decal frame", status));
    }
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    std::array<ID3D11RenderTargetView*, GBufferAttachmentCount> targets{};
    std::array<ID3D11ShaderResourceView*, GBufferAttachmentCount + 1> inputs{};
    for (unsigned index = 0; index < GBufferAttachmentCount; ++index)
    {
        targets[index] = DecalTargets[index].Target.Get();
        inputs[index] =
            FrameSampleCount > 1 ? Multisampling.Materials[index].View.Get() : GBufferSurfaces[index].View.Get();
    }
    inputs.back() = FrameSampleCount > 1 ? Multisampling.DepthView.Get() : DepthShaderView.Get();
    Context->OMSetRenderTargets(UINT(targets.size()), targets.data(), nullptr);
    Context->PSSetShaderResources(0, UINT(inputs.size()), inputs.data());
    ID3D11Buffer* uniform = constants.Get();
    Context->PSSetConstantBuffers(0, 1, &uniform);
    Context->IASetInputLayout(nullptr);
    Context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    Context->RSSetState(SolidRasterState.Get());
    Context->OMSetDepthStencilState(DepthDisabledState.Get(), 0);
    Context->OMSetBlendState(nullptr, nullptr, UINT_MAX);
    const D3D11_VIEWPORT viewport{0, 0, float(CreateInfo.Width), float(CreateInfo.Height), 0, 1};
    Context->RSSetViewports(1, &viewport);
    Context->VSSetShader(DecalVertex.Get(), nullptr, 0);
    Context->PSSetShader(DecalPixels[FrameSampleCount > 1 ? 1 : 0].Get(), nullptr, 0);
    Context->Draw(3, 0);
    inputs.fill(nullptr);
    Context->PSSetShaderResources(0, UINT(inputs.size()), inputs.data());
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    for (unsigned index = 0; index < GBufferAttachmentCount; ++index)
    {
        Context->CopyResource(FrameSampleCount > 1 ? Multisampling.Materials[index].Texture.Get()
                                                   : GBufferSurfaces[index].Texture.Get(),
                              DecalTargets[index].Texture.Get());
    }
    ++PendingFrame.Statistics.DecalPassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
