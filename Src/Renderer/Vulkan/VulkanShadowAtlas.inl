ShadowAtlasFrame FrameShadowAtlas;
RawBuffer ShadowAtlasBuffer;
void DestroyShadowAtlas()
{
    DestroyRawBuffer(ShadowAtlasBuffer);
    FrameShadowAtlas = {};
}
bool UploadShadowAtlas(const ShadowAtlasFrame& frame)
{
    if (!ShadowAtlasBuffer.Buffer &&
        !CreateRawBuffer(sizeof(frame.Constants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ShadowAtlasBuffer))
    {
        return false;
    }
    std::memcpy(ShadowAtlasBuffer.Mapped, &frame.Constants, sizeof(frame.Constants));
    FrameShadowAtlas = frame;
    return true;
}
