ObjCObject LTCBuffer = nullptr;
bool LTCAreaFitted = false;
void DestroyLTC()
{
    LTCAreaFitted = false;
    ReleaseObject(LTCBuffer);
    LTCBuffer = nullptr;
}
bool EnsureLTC(bool fitAreaLights = false)
{
    if (LTCBuffer && (!fitAreaLights || LTCAreaFitted))
    {
        return true;
    }
    const Evans::Renderer::LTCTable& table = GetLTCTable(fitAreaLights);
    ReleaseObject(LTCBuffer);
    LTCBuffer = Send<ObjCObject, const void*, NSUInteger, NSUInteger>(
        Device, "newBufferWithBytes:length:options:", &table, sizeof(table), 0);
    LTCAreaFitted = fitAreaLights;
    return LTCBuffer || Fail("Metal could not allocate the LTC lookup");
}
