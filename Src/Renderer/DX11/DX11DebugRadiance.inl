Techniques::RenderBuffer FrameDebugView = Techniques::RenderBuffer::Color;
std::array<ComPtr<ID3D11Texture2D>, 2> DebugRadianceCopies;
bool QueueDebugRadiance(unsigned slot, const HdrSurface& image)
{
    D3D11_TEXTURE2D_DESC desc{};
    if (!image.Texture)
    {
        return Fail("Missing HDR diagnostic source");
    }
    image.Texture->GetDesc(&desc);
    D3D11_TEXTURE2D_DESC existing{};
    if (DebugRadianceCopies[slot])
    {
        DebugRadianceCopies[slot]->GetDesc(&existing);
    }
    if (existing.Width != desc.Width || existing.Height != desc.Height || existing.Format != desc.Format)
    {
        desc.BindFlags = desc.MiscFlags = 0;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(Device->CreateTexture2D(&desc, nullptr, DebugRadianceCopies[slot].ReleaseAndGetAddressOf())))
        {
            return Fail("Cannot allocate HDR diagnostic readback");
        }
    }
    Context->CopyResource(DebugRadianceCopies[slot].Get(), image.Texture.Get());
    if (slot == 1)
    {
        PendingFrame.DiagnosticWidth = desc.Width;
        PendingFrame.DiagnosticHeight = desc.Height;
    }
    PendingFrame.DiagnosticRadianceMask |= 1u << slot;
    return true;
}
bool ReadDebugRadiance(unsigned slot, std::vector<Float4>& output)
{
    D3D11_MAPPED_SUBRESOURCE data{};
    ID3D11Texture2D* copy = DebugRadianceCopies[slot].Get();
    if (FAILED(Context->Map(copy, 0, D3D11_MAP_READ, 0, &data)))
    {
        return Fail("Cannot map HDR diagnostic readback");
    }
    D3D11_TEXTURE2D_DESC desc{};
    copy->GetDesc(&desc);
    DecodeRadianceRows(data.pData, data.RowPitch, desc.Width, desc.Height,
                       desc.Format == DXGI_FORMAT_R32G32B32A32_FLOAT, output,
                       desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM || desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ||
                           desc.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS);
    Context->Unmap(copy, 0);
    return true;
}
