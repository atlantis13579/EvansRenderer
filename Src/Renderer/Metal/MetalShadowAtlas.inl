#include <type_traits>
ShadowAtlasFrame FrameShadowAtlas;
ObjCObject ShadowAtlasBuffer = nullptr;
void DestroyShadowAtlas()
{
    ReleaseObject(ShadowAtlasBuffer);
    ShadowAtlasBuffer = nullptr;
    FrameShadowAtlas = {};
}
bool UploadShadowAtlas(const ShadowAtlasFrame& frame)
{
    const std::add_pointer_t<void> buffer = Send<ObjCObject, const void*, NSUInteger, NSUInteger>(
        Device, "newBufferWithBytes:length:options:", &frame.Constants, sizeof(frame.Constants), 0);
    if (!buffer)
    {
        return Fail("Metal shadow atlas constants allocation failed");
    }
    ReleaseObject(ShadowAtlasBuffer);
    ShadowAtlasBuffer = buffer;
    FrameShadowAtlas = frame;
    return true;
}
void BindShadowAtlas(ObjCObject encoder)
{
    ObjCObject depth = DummyShadowTexture, moments = DummyColorTexture;
    if (FrameShadowAtlas.Active() && CurrentPass.Type == PassType::Color && BoundPipeline.SamplesShadowMap &&
        BoundPipeline.Shading == Techniques::ShadingModel::Gouraud)
    {
        const auto found = Textures.find(FrameShadowAtlas.Map.Value);
        if (found != Textures.end())
        {
            depth = found->second.Texture;
        }
        if (UsesVSM())
        {
            const auto foundMoments = VSMMoments.find(FrameShadowAtlas.Map.Value);
            if (foundMoments != VSMMoments.end())
            {
                moments = foundMoments->second.Images[VSMFiltered];
            }
        }
    }
    Send<void, ObjCObject, NSUInteger>(encoder, "setVertexTexture:atIndex:", depth, 23);
    Send<void, ObjCObject, NSUInteger>(encoder, "setVertexTexture:atIndex:", moments, 24);
    Send<void, ObjCObject, NSUInteger, NSUInteger>(encoder, "setFragmentBuffer:offset:atIndex:", ShadowAtlasBuffer, 0,
                                                   13);
    Send<void, ObjCObject, NSUInteger, NSUInteger>(encoder, "setVertexBuffer:offset:atIndex:", ShadowAtlasBuffer, 0,
                                                   13);
}
