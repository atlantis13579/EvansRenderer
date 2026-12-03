#include <type_traits>
// Immutable shared buffers keep BVH publication independent of command-buffer
// submission. The frame owns its snapshot through completion or cancellation.
std::shared_ptr<const RaySceneUpload> FrameRayScene, UploadedRayScene;
std::array<ObjCObject, RaySceneBufferCount> RaySceneBuffers{};
std::array<ObjCObject, 4> RayAOPipelines{};

void DestroyRayScene()
{
    DestroyRayRadiance();
    for (std::add_pointer_t<void>& buffer : RaySceneBuffers)
    {
        ReleaseObject(buffer);
        buffer = nullptr;
    }
    for (std::add_pointer_t<void>& pipeline : RayAOPipelines)
    {
        ReleaseObject(pipeline);
        pipeline = nullptr;
    }
    FrameRayScene.reset();
    UploadedRayScene.reset();
}

bool EnsureRayScene()
{
    if (!FrameRayScene)
    {
        return Fail("Metal ray AO requires a scene snapshot");
    }
    if (FrameRayScene == UploadedRayScene)
    {
        return true;
    }
    if (!ValidateRaySceneUpload(*FrameRayScene, LastError))
    {
        return false;
    }
    const std::array<Evans::Renderer::RaySceneBufferData, 4> data = GetRaySceneBufferData(*FrameRayScene);
    const std::add_pointer_t<void> selector = Runtime().RegisterSelector("maxBufferLength");
    if (Send<ObjCBool, ObjCSelector>(Device, "respondsToSelector:", selector))
    {
        const unsigned long long limit = Send<NSUInteger>(Device, "maxBufferLength");
        for (const Evans::Renderer::RaySceneBufferData& buffer : data)
        {
            if (buffer.Bytes > limit)
            {
                return Fail("Metal ray scene exceeds maxBufferLength");
            }
        }
    }
    std::array<ObjCObject, RaySceneBufferCount> buffers{};
    for (std::size_t slot = 0; slot < data.size(); ++slot)
    {
        buffers[slot] = Send<ObjCObject, const void*, NSUInteger, NSUInteger>(
            Device, "newBufferWithBytes:length:options:", data[slot].Data, data[slot].Bytes, 0);
        if (!buffers[slot])
        {
            for (std::add_pointer_t<void> buffer : buffers)
            {
                ReleaseObject(buffer);
            }
            return Fail("Metal ray-scene buffer allocation failed");
        }
    }
    for (std::add_pointer_t<void> buffer : RaySceneBuffers)
    {
        ReleaseObject(buffer);
    }
    RaySceneBuffers = buffers;
    UploadedRayScene = FrameRayScene;
    return true;
}
