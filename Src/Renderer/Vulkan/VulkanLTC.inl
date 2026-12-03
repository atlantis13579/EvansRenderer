RawBuffer LTCBuffer;
bool LTCAreaFitted = false;
void DestroyLTC()
{
    LTCAreaFitted = false;
    DestroyRawBuffer(LTCBuffer);
}
bool EnsureLTC(bool fitAreaLights = false)
{
    if (LTCBuffer.Buffer && (!fitAreaLights || LTCAreaFitted))
    {
        return true;
    }
    const Evans::Renderer::LTCTable& table = GetLTCTable(fitAreaLights);
    if (LTCBuffer.Buffer &&
        !Check(WaitForFences(Device, 1, &FrameFence, VK_TRUE_VALUE, GpuWaitTimeout), "Wait for LTC lookup upload"))
    {
        return false;
    }
    if (!LTCBuffer.Buffer &&
        !CreateRawBuffer(sizeof(table), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, LTCBuffer))
    {
        return false;
    }
    std::memcpy(LTCBuffer.Mapped, &table, sizeof(table));
    LTCAreaFitted = fitAreaLights;
    return true;
}
