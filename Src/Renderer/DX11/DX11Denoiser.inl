// Each signal owns two committed/pending histories and two a-trous scratch buffers.
struct DenoiserStorage
{
    DenoiserHistory History;
    std::array<ComPtr<ID3D11Buffer>, 4> Buffers;
    std::array<ComPtr<ID3D11ShaderResourceView>, 4> Views;
    std::array<ComPtr<ID3D11UnorderedAccessView>, 4> Targets;
    std::size_t Bytes = 0;
};
std::array<DenoiserStorage, unsigned(DenoiserSignal::Count)> Denoisers;
ComPtr<ID3D11ComputeShader> DenoiserCompute;
ComPtr<ID3D11VertexShader> DenoiserVertex;
ComPtr<ID3D11PixelShader> DenoiserComposite;
void FinishDenoiser(bool publish)
{
    for (Evans::Renderer::DX11RHI::Impl::DenoiserStorage& state : Denoisers)
    {
        state.History.Finish(publish);
    }
}
void DestroyDenoiser()
{
    Denoisers = {};
    DenoiserCompute.Reset();
    DenoiserVertex.Reset();
    DenoiserComposite.Reset();
}
bool EnsureDenoiser(DenoiserStorage& state, std::size_t bytes)
{
    if (state.Bytes != bytes)
    {
        DenoiserStorage next;
        for (unsigned i = 0; i < 4; ++i)
        {
            if (!CreateLumenRadianceBuffer(bytes, sizeof(DenoiserPixel), nullptr, next.Buffers[i], next.Views[i],
                                           &next.Targets[i]))
            {
                return false;
            }
        }
        next.Bytes = bytes;
        state = std::move(next);
    }
    if (DenoiserCompute && DenoiserVertex && DenoiserComposite)
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX11", "SpatiotemporalDenoiser.hlsl", ShaderCode, LastError))
    {
        return false;
    }
    const D3D_SHADER_MACRO macros[]{{"EVANS_DENOISE_COMPOSITE", "1"}, {nullptr, nullptr}};
    ComPtr<ID3DBlob> cs, vs, ps;
    if (!CompileShader("CSMain", "cs_5_0", cs, nullptr, true) || !CompileShader("VSMain", "vs_5_0", vs, macros, true) ||
        !CompileShader("PSMain", "ps_5_0", ps, macros, true))
    {
        return false;
    }
    long status = Device->CreateComputeShader(cs->GetBufferPointer(), cs->GetBufferSize(), nullptr,
                                              DenoiserCompute.ReleaseAndGetAddressOf());
    if (SUCCEEDED(status))
    {
        status = Device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr,
                                            DenoiserVertex.ReleaseAndGetAddressOf());
    }
    if (SUCCEEDED(status))
    {
        status = Device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr,
                                           DenoiserComposite.ReleaseAndGetAddressOf());
    }
    return SUCCEEDED(status) || Fail(HResultMessage("Create denoiser shaders", status));
}
bool ResolveDenoiser(const GlobalIlluminationDesc& camera, DenoiserSignal signal, HdrSurface& source,
                     HdrSurface* guide = nullptr, HdrSurface* output = nullptr)
{
    const Evans::Techniques::DenoisingSettings settings =
        Techniques::SanitizeDenoisingSettings(FrameRayRadianceSettings.Denoising);
    if (!settings.Enabled)
    {
        return true;
    }
    Evans::Renderer::DX11RHI::Impl::DenoiserStorage& state = Denoisers[unsigned(signal)];
    if (!EnsureDenoiser(state, std::size_t(CreateInfo.Width) * CreateInfo.Height * sizeof(DenoiserPixel)))
    {
        return false;
    }
    DenoiserFrame frame;
    if (!BuildDenoiserFrame(camera, settings, CreateInfo.Width, CreateInfo.Height, state.History.CanReuse(), frame,
                            LastError))
    {
        return false;
    }
    frame.Filter.W = guide ? 1.0f : 0.0f;
    ID3D11ShaderResourceView* empty[16]{};
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    Context->PSSetShaderResources(0, 16, empty);
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = sizeof(frame);
    desc.Usage = D3D11_USAGE_DYNAMIC;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ComPtr<ID3D11Buffer> uniform;
    long status = Device->CreateBuffer(&desc, nullptr, uniform.GetAddressOf());
    if (FAILED(status))
    {
        return Fail(HResultMessage("Create denoiser constants", status));
    }
    ID3D11Buffer* constants = uniform.Get();
    Context->CSSetConstantBuffers(0, 1, &constants);
    Context->CSSetShader(DenoiserCompute.Get(), nullptr, 0);
    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    for (unsigned pass = 0; pass <= settings.Iterations; ++pass)
    {
        GpuStageScope timing(*this, pass ? "Denoiser a-trous filter" : "Denoiser temporal resolve");
        frame.Filter.X = pass ? float(1u << (pass - 1)) : 0;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        status = Context->Map(constants, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped);
        if (FAILED(status))
        {
            return Fail(HResultMessage("Map denoiser constants", status));
        }
        std::memcpy(mapped.pData, &frame, sizeof(frame));
        Context->Unmap(constants, 0);
        ID3D11ShaderResourceView* inputs[]{
            source.View.Get(), DepthShaderView.Get(), (guide ? guide->View.Get() : GBufferSurfaces[1].View.Get()),
            (guide ? source.View.Get() : MotionSurfaces[MotionVelocity].View.Get()), state.Views[read].Get()};
        ID3D11UnorderedAccessView* target = state.Targets[write].Get();
        Context->CSSetShaderResources(0, 5, inputs);
        Context->CSSetUnorderedAccessViews(0, 1, &target, nullptr);
        const unsigned int groups = (frame.Extent.Z + DenoiserThreads - 1) / DenoiserThreads;
        Context->Dispatch(std::min(groups, DenoiserColumns), (groups + DenoiserColumns - 1) / DenoiserColumns, 1);
        ID3D11UnorderedAccessView* none = nullptr;
        Context->CSSetUnorderedAccessViews(0, 1, &none, nullptr);
        Context->CSSetShaderResources(0, 5, empty);
        read = write;
        write = 2 + (pass % 2);
    }
    Context->CSSetShader(nullptr, nullptr, 0);
    ID3D11RenderTargetView* target = output ? output->Target.Get() : source.Target.Get();
    Context->OMSetRenderTargets(1, &target, nullptr);
    Context->OMSetBlendState(nullptr, nullptr, UINT_MAX);
    Context->OMSetDepthStencilState(DepthDisabledState.Get(), 0);
    Context->RSSetState(SolidRasterState.Get());
    Context->IASetInputLayout(nullptr);
    Context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D11_VIEWPORT viewport{0, 0, float(CreateInfo.Width), float(CreateInfo.Height), 0, 1};
    Context->RSSetViewports(1, &viewport);
    Context->VSSetShader(DenoiserVertex.Get(), nullptr, 0);
    Context->PSSetShader(DenoiserComposite.Get(), nullptr, 0);
    Context->PSSetConstantBuffers(0, 1, &constants);
    ID3D11ShaderResourceView* filtered = state.Views[read].Get();
    Context->PSSetShaderResources(4, 1, &filtered);
    Context->Draw(3, 0);
    Context->PSSetShaderResources(0, 16, empty);
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    state.History.Record();
    return true;
}
