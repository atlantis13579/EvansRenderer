// Two coefficient buffers alternate only after successful frame submission.
struct VolumeHistoryStorage
{
    VolumeHistoryState History;
    std::array<ComPtr<ID3D11Buffer>, 2> Buffers;
    std::array<ComPtr<ID3D11ShaderResourceView>, 2> Views;
    std::array<ComPtr<ID3D11UnorderedAccessView>, 2> Targets;
    std::size_t Bytes = 0;
};
std::array<VolumeHistoryStorage, 1> VolumeHistories;
ComPtr<ID3D11ComputeShader> VolumeHistoryCompute;
ComPtr<ID3D11VertexShader> VolumeHistoryVertex;
ComPtr<ID3D11PixelShader> VolumeHistoryComposite;
void FinishVolumeHistory(bool publish)
{
    for (Evans::Renderer::DX11RHI::Impl::VolumeHistoryStorage& state : VolumeHistories)
    {
        state.History.Finish(publish);
    }
}
void DestroyVolumeHistory()
{
    VolumeHistories = {};
    VolumeHistoryCompute.Reset();
    VolumeHistoryVertex.Reset();
    VolumeHistoryComposite.Reset();
}
bool EnsureVolumeHistory(VolumeHistoryStorage& state, std::size_t bytes)
{
    if (state.Bytes != bytes)
    {
        VolumeHistoryStorage next;
        for (unsigned i = 0; i < 2; ++i)
        {
            if (!CreateLumenRadianceBuffer(bytes, sizeof(VolumeHistoryPixel), nullptr, next.Buffers[i], next.Views[i],
                                           &next.Targets[i]))
            {
                return false;
            }
        }
        next.Bytes = bytes;
        state = std::move(next);
    }
    if (VolumeHistoryCompute && VolumeHistoryVertex && VolumeHistoryComposite)
    {
        return true;
    }
    if (!LoadTechniqueShaderSource("DX11", "VolumeTemporal.hlsl", ShaderCode, LastError))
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
                                              VolumeHistoryCompute.ReleaseAndGetAddressOf());
    if (SUCCEEDED(status))
    {
        status = Device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr,
                                            VolumeHistoryVertex.ReleaseAndGetAddressOf());
    }
    if (SUCCEEDED(status))
    {
        status = Device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr,
                                           VolumeHistoryComposite.ReleaseAndGetAddressOf());
    }
    return SUCCEEDED(status) || Fail(HResultMessage("Create volume history shaders", status));
}
bool ResolveVolumeHistory(const GlobalIlluminationDesc& camera, const VolumeHistoryDesc& volume, HdrSurface& source)
{

    Evans::Renderer::DX11RHI::Impl::VolumeHistoryStorage& state = VolumeHistories[0];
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
        return Fail(HResultMessage("Create volume history constants", status));
    }
    ID3D11Buffer* constants = uniform.Get();
    Context->CSSetConstantBuffers(0, 1, &constants);
    Context->CSSetShader(VolumeHistoryCompute.Get(), nullptr, 0);
    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    for (unsigned pass = 0; pass < 1; ++pass)
    {
        frame.Filter.X = pass ? float(1u << (pass - 1)) : 0;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        status = Context->Map(constants, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped);
        if (FAILED(status))
        {
            return Fail(HResultMessage("Map volume history constants", status));
        }
        std::memcpy(mapped.pData, &frame, sizeof(frame));
        Context->Unmap(constants, 0);
        ID3D11ShaderResourceView* inputs[]{source.View.Get(), source.View.Get(), source.View.Get(), source.View.Get(),
                                           state.Views[read].Get()};
        ID3D11UnorderedAccessView* target = state.Targets[write].Get();
        Context->CSSetShaderResources(0, 5, inputs);
        Context->CSSetUnorderedAccessViews(0, 1, &target, nullptr);
        const unsigned int groups = (frame.Extent.Z + VolumeHistoryThreads - 1) / VolumeHistoryThreads;
        Context->Dispatch(std::min(groups, VolumeHistoryColumns),
                          (groups + VolumeHistoryColumns - 1) / VolumeHistoryColumns, 1);
        ID3D11UnorderedAccessView* none = nullptr;
        Context->CSSetUnorderedAccessViews(0, 1, &none, nullptr);
        Context->CSSetShaderResources(0, 5, empty);
        read = write;
        write = state.History.ReadIndex();
    }
    Context->CSSetShader(nullptr, nullptr, 0);
    ID3D11RenderTargetView* target = source.Target.Get();
    Context->OMSetRenderTargets(1, &target, nullptr);
    Context->OMSetBlendState(nullptr, nullptr, UINT_MAX);
    Context->OMSetDepthStencilState(DepthDisabledState.Get(), 0);
    Context->RSSetState(SolidRasterState.Get());
    Context->IASetInputLayout(nullptr);
    Context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D11_VIEWPORT viewport{0, 0, float(volume.Grid.AtlasWidth()), float(volume.Grid.AtlasHeight()), 0, 1};
    Context->RSSetViewports(1, &viewport);
    Context->VSSetShader(VolumeHistoryVertex.Get(), nullptr, 0);
    Context->PSSetShader(VolumeHistoryComposite.Get(), nullptr, 0);
    Context->PSSetConstantBuffers(0, 1, &constants);
    ID3D11ShaderResourceView* filtered = state.Views[read].Get();
    Context->PSSetShaderResources(4, 1, &filtered);
    Context->Draw(3, 0);
    Context->PSSetShaderResources(0, 16, empty);
    Context->OMSetRenderTargets(0, nullptr, nullptr);
    state.History.Record();
    return true;
}
