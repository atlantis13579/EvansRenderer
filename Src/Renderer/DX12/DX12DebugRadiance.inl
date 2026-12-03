Techniques::RenderBuffer FrameDebugView = Techniques::RenderBuffer::Color;
std::array<ReadbackResource, 2> DebugRadianceCopies;
bool QueueDebugRadiance(unsigned slot, HdrSurface& image)
{
    ReadbackResource& copy = DebugRadianceCopies[slot];
    if (!image.Resource)
    {
        return Fail("Missing HDR diagnostic source");
    }
    if (!copy.Buffer || copy.Footprint.Footprint.Width != unsigned(image.Width) ||
        copy.Footprint.Footprint.Height != unsigned(image.Height) || copy.Footprint.Footprint.Format != image.Format)
    {
        copy = {};
        if (!CreateReadback(image.Resource.Get(), copy))
        {
            return false;
        }
    }
    const D3D12_RESOURCE_STATES previous = image.State;
    Transition(image.Resource.Get(), image.State, D3D12_RESOURCE_STATE_COPY_SOURCE);
    CopyToReadback(image.Resource.Get(), copy);
    Transition(image.Resource.Get(), image.State, previous);
    if (slot == 1)
    {
        PendingFrame.DiagnosticWidth = unsigned(image.Width);
        PendingFrame.DiagnosticHeight = unsigned(image.Height);
    }
    PendingFrame.DiagnosticRadianceMask |= 1u << slot;
    return true;
}
bool ReadDebugRadiance(unsigned slot, std::vector<Float4>& output)
{
    ReadbackResource& copy = DebugRadianceCopies[slot];
    const D3D12_RANGE range{0, SIZE_T(copy.TotalSize)}, noWrite{0, 0};
    void* data = nullptr;
    if (FAILED(copy.Buffer->Map(0, &range, &data)))
    {
        return Fail("Cannot map HDR diagnostic readback");
    }
    const D3D12_SUBRESOURCE_FOOTPRINT& shape = copy.Footprint.Footprint;
    DecodeRadianceRows(static_cast<const std::uint8_t*>(data) + copy.Footprint.Offset, shape.RowPitch, shape.Width,
                       shape.Height, shape.Format == DXGI_FORMAT_R32G32B32A32_FLOAT, output,
                       shape.Format == DXGI_FORMAT_R8G8B8A8_UNORM || shape.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ||
                           shape.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS);
    copy.Buffer->Unmap(0, &noWrite);
    return true;
}
