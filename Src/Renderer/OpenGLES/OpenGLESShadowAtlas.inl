ShadowAtlasFrame FrameShadowAtlas;
GLuint ShadowAtlasBuffer = 0;
void DestroyShadowAtlas()
{
    if (ShadowAtlasBuffer && GlDeleteBuffers)
    {
        GlDeleteBuffers(1, &ShadowAtlasBuffer);
    }
    ShadowAtlasBuffer = 0;
    FrameShadowAtlas = {};
}
bool UploadShadowAtlas(const ShadowAtlasFrame& frame)
{
    FrameShadowAtlas = frame;
    if (!ShadowAtlasBuffer)
    {
        GlGenBuffers(1, &ShadowAtlasBuffer);
    }
    GlBindBuffer(GL_UNIFORM_BUFFER, ShadowAtlasBuffer);
    GlBufferData(GL_UNIFORM_BUFFER, sizeof(frame.Constants), &frame.Constants, GL_DYNAMIC_DRAW);
    GlBindBufferBase(GL_UNIFORM_BUFFER, 11, ShadowAtlasBuffer);
    GlBindBuffer(GL_UNIFORM_BUFFER, 0);
    return CheckGL("Upload shadow atlas");
}
