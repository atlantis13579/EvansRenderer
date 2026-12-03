ComPtr<ID3D12Resource> LTCBuffer;
bool LTCAreaFitted = false;
void DestroyLTC()
{
    LTCAreaFitted = false;
    LTCBuffer.Reset();
}
bool EnsureLTC(bool fitAreaLights = false)
{
    if (LTCBuffer && (!fitAreaLights || LTCAreaFitted))
    {
        return true;
    }
    const Evans::Renderer::LTCTable& table = GetLTCTable(fitAreaLights);
    if (LTCBuffer && !WaitForGPU())
    {
        return false;
    }
    if (!LTCBuffer &&
        !CreateBufferResource(sizeof(table), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, LTCBuffer))
    {
        return false;
    }
    void* mapped = nullptr;
    const D3D12_RANGE noRead{0, 0};
    const long status = LTCBuffer->Map(0, &noRead, &mapped);
    if (FAILED(status))
    {
        LTCBuffer.Reset();
        return FailHRESULT("Map LTC lookup", status);
    }
    std::memcpy(mapped, &table, sizeof(table));
    LTCBuffer->Unmap(0, nullptr);
    LTCAreaFitted = fitAreaLights;
    return true;
}
