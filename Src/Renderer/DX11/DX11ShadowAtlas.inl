ShadowAtlasFrame FrameShadowAtlas;
ComPtr<ID3D11Buffer> ShadowAtlasBuffer;
void DestroyShadowAtlas()
{
    ShadowAtlasBuffer.Reset();
    FrameShadowAtlas = {};
}
bool UploadShadowAtlas(const ShadowAtlasFrame& frame)
{
    FrameShadowAtlas = frame;
    if (!ShadowAtlasBuffer)
    {
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = sizeof(ShadowAtlasConstants);
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(Device->CreateBuffer(&desc, nullptr, ShadowAtlasBuffer.GetAddressOf())))
        {
            return Fail("DX11 shadow atlas constants allocation failed");
        }
    }
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(Context->Map(ShadowAtlasBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
    {
        return Fail("DX11 shadow atlas upload failed");
    }
    std::memcpy(mapped.pData, &frame.Constants, sizeof(frame.Constants));
    Context->Unmap(ShadowAtlasBuffer.Get(), 0);
    ID3D11Buffer* buffer = ShadowAtlasBuffer.Get();
    Context->PSSetConstantBuffers(11, 1, &buffer);
    Context->VSSetConstantBuffers(11, 1, &buffer);
    return true;
}
