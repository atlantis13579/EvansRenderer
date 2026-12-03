ShadowAtlasFrame FrameShadowAtlas;
D3D12_GPU_VIRTUAL_ADDRESS ShadowAtlasAddress = 0;
void DestroyShadowAtlas()
{
    ShadowAtlasAddress = 0;
    FrameShadowAtlas = {};
}
bool UploadShadowAtlas(const ShadowAtlasFrame& frame)
{
    FrameShadowAtlas = frame;
    const unsigned long long offset = AlignUp(ConstantOffset, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    if (offset > ConstantBufferCapacity || sizeof(frame.Constants) > ConstantBufferCapacity - offset)
    {
        return Fail("DX12 shadow atlas exhausted the uniform arena");
    }
    std::memcpy(ConstantData + offset, &frame.Constants, sizeof(frame.Constants));
    ConstantOffset = offset + sizeof(frame.Constants);
    ShadowAtlasAddress = ConstantBuffer->GetGPUVirtualAddress() + offset;
    return true;
}
