GLuint LTCBuffer = 0;
bool LTCAreaFitted = false;
void DestroyLTC()
{
    LTCAreaFitted = false;
    if (LTCBuffer && GlDeleteBuffers)
    {
        GlDeleteBuffers(1, &LTCBuffer);
    }
    LTCBuffer = 0;
}
bool EnsureLTC(bool fitAreaLights = false)
{
    if (LTCBuffer && (!fitAreaLights || LTCAreaFitted))
    {
        return true;
    }
    const Evans::Renderer::LTCTable& table = GetLTCTable(fitAreaLights);
    if (!LTCBuffer)
    {
        GlGenBuffers(1, &LTCBuffer);
    }
    GlBindBuffer(GL_UNIFORM_BUFFER, LTCBuffer);
    GlBufferData(GL_UNIFORM_BUFFER, sizeof(table), &table, GL_STATIC_DRAW);
    GlBindBuffer(GL_UNIFORM_BUFFER, 0);
    if (!CheckGL("Create LTC lookup"))
    {
        DestroyLTC();
        return false;
    }
    LTCAreaFitted = fitAreaLights;
    return true;
}
