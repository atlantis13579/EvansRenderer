HdrSurface ShadingRateMap, ShadingRateOutput;
ComPtr<ID3D11VertexShader> ShadingRateVertex;
ComPtr<ID3D11PixelShader> ShadingRatePixel;
bool ShadingRatePrepared = false;
void DestroyShadingRate()
{
    ShadingRateMap = {};
    ShadingRateOutput = {};
    ShadingRateVertex.Reset();
    ShadingRatePixel.Reset();
    ShadingRatePrepared = false;
}
bool EnsureShadingRate()
{
    if (!CreateHdrSurface(ShadingRateMap, (CreateInfo.Width + 3) / 4, (CreateInfo.Height + 3) / 4) ||
        !CreateHdrSurface(ShadingRateOutput, CreateInfo.Width, CreateInfo.Height))
    {
        return false;
    }
    if (ShadingRateVertex && ShadingRatePixel)
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX11", "ShadingRate.hlsl", ShaderCode, LastError))
    {
        return false;
    }
    ComPtr<ID3DBlob> vertex, pixel;
    if (!CompileShader("VSMain", "vs_5_0", vertex) || !CompileShader("PSMain", "ps_5_0", pixel))
    {
        return false;
    }
    long result = Device->CreateVertexShader(vertex->GetBufferPointer(), vertex->GetBufferSize(), nullptr,
                                             ShadingRateVertex.GetAddressOf());
    if (FAILED(result))
    {
        return Fail(HResultMessage("Create shading rate vertex shader", result));
    }
    result = Device->CreatePixelShader(pixel->GetBufferPointer(), pixel->GetBufferSize(), nullptr,
                                       ShadingRatePixel.GetAddressOf());
    return SUCCEEDED(result) || Fail(HResultMessage("Create shading rate pixel shader", result));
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
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = sizeof(frame);
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    D3D11_SUBRESOURCE_DATA data{};
    data.pSysMem = &frame;
    ComPtr<ID3D11Buffer> buffer;
    const long result = Device->CreateBuffer(&desc, &data, buffer.GetAddressOf());
    if (FAILED(result))
    {
        return Fail(HResultMessage("Create shading rate constants", result));
    }
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    ID3D11ShaderResourceView* empty = nullptr;
    Context->PSSetShaderResources(25, 1, &empty);
    std::array<ID3D11ShaderResourceView*, 10> inputs{};
    for (unsigned index = 0; index < GBufferAttachmentCount; ++index)
    {
        inputs[index] = GBufferSurfaces[index].View.Get();
    }
    inputs[7] = DepthShaderView.Get();
    inputs[8] = HdrSurfaces[HdrScene].View.Get();
    inputs[9] = resolve ? ShadingRateMap.View.Get() : DepthShaderView.Get();
    Evans::Renderer::DX11RHI::Impl::HdrSurface& output = resolve ? ShadingRateOutput : ShadingRateMap;
    ID3D11RenderTargetView* target = output.Target.Get();
    Context->OMSetRenderTargets(1, &target, nullptr);
    Context->PSSetShaderResources(0, UINT(inputs.size()), inputs.data());
    ID3D11Buffer* constants = buffer.Get();
    Context->PSSetConstantBuffers(0, 1, &constants);
    Context->IASetInputLayout(nullptr);
    Context->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    Context->RSSetState(SolidRasterState.Get());
    Context->OMSetDepthStencilState(DepthDisabledState.Get(), 0);
    Context->OMSetBlendState(nullptr, nullptr, UINT_MAX);
    const D3D11_VIEWPORT viewport{0, 0, float(output.Width), float(output.Height), 0, 1};
    Context->RSSetViewports(1, &viewport);
    Context->VSSetShader(ShadingRateVertex.Get(), nullptr, 0);
    Context->PSSetShader(ShadingRatePixel.Get(), nullptr, 0);
    Context->Draw(3, 0);
    inputs.fill(nullptr);
    Context->PSSetShaderResources(0, UINT(inputs.size()), inputs.data());
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    if (resolve)
    {
        Context->CopyResource(HdrSurfaces[HdrScene].Texture.Get(), ShadingRateOutput.Texture.Get());
    }
    ShadingRatePrepared = !resolve;
    ++PendingFrame.Statistics.ShadingRatePassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
