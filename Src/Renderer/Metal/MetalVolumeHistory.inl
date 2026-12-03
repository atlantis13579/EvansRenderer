#include <type_traits>
struct VolumeHistoryStorage
{
    VolumeHistoryState History;
    std::array<ObjCObject, 2> Buffers{};
    std::size_t Bytes = 0;
};
std::array<VolumeHistoryStorage, 1> VolumeHistories;
ObjCObject VolumeHistoryCompute = nullptr, VolumeHistoryComposite = nullptr;
void FinishVolumeHistory(bool publish)
{
    for (Evans::Renderer::MetalRHI::Impl::VolumeHistoryStorage& state : VolumeHistories)
    {
        state.History.Finish(publish);
    }
}
void DestroyVolumeHistory()
{
    for (Evans::Renderer::MetalRHI::Impl::VolumeHistoryStorage& state : VolumeHistories)
    {
        for (std::add_pointer_t<void> buffer : state.Buffers)
        {
            ReleaseObject(buffer);
        }
        state = {};
    }
    ReleaseObject(VolumeHistoryCompute);
    ReleaseObject(VolumeHistoryComposite);
    VolumeHistoryCompute = VolumeHistoryComposite = nullptr;
}
bool EnsureVolumeHistory(VolumeHistoryStorage& state, std::size_t bytes)
{
    if (state.Bytes != bytes)
    {
        std::array<ObjCObject, 2> buffers{};
        for (std::add_pointer_t<void>& buffer : buffers)
        {
            buffer = Send<ObjCObject, NSUInteger, NSUInteger>(Device, "newBufferWithLength:options:", bytes, 0);
            if (!buffer)
            {
                for (std::add_pointer_t<void> candidate : buffers)
                {
                    ReleaseObject(candidate);
                }
                return Fail("Metal volume history allocation failed");
            }
        }
        for (std::add_pointer_t<void> buffer : state.Buffers)
        {
            ReleaseObject(buffer);
        }
        state.Buffers = buffers;
        state.Bytes = bytes;
        state.History.Invalidate();
    }
    if (!VolumeHistoryComposite)
    {
        VolumeHistoryComposite =
            CreateTechniquePipeline("VolumeTemporal.metal", "VSMain", "PSMain", 1, {PixelFormatRGBA32Float}, false);
    }
    if (!VolumeHistoryComposite)
    {
        return false;
    }
    if (!VolumeHistoryCompute)
    {
        std::string source;
        if (!LoadTechniqueShaderSource("Metal", "VolumeTemporal.metal", source, LastError))
        {
            return false;
        }
        const std::add_pointer_t<void> options = Send<ObjCObject>(GetClass("MTLCompileOptions"), "new");
        Send<void, ObjCBool>(options, "setFastMathEnabled:", ObjCNo);
        ObjCObject error = nullptr;
        const std::add_pointer_t<void> library =
            Evans::Renderer::CompileCachedMetalLibrary(Device, MakeString(source.c_str()), options, &error);
        ReleaseObject(options);
        if (!library)
        {
            return Fail("Metal volume history compilation failed: " + ErrorDescription(error));
        }
        const std::add_pointer_t<void> function =
            Send<ObjCObject, ObjCObject>(library, "newFunctionWithName:", MakeString("CSMain"));
        ReleaseObject(library);
        if (!function)
        {
            return Fail("Metal volume history kernel is unavailable");
        }
        VolumeHistoryCompute = Evans::Renderer::CreateCachedMetalComputePipeline(Device, function, &error);
        ReleaseObject(function);
        if (!VolumeHistoryCompute)
        {
            return Fail("Metal volume history pipeline failed: " + ErrorDescription(error));
        }
    }
    return true;
}
bool ResolveVolumeHistory(const GlobalIlluminationDesc& camera, const VolumeHistoryDesc& volume, ObjCObject source)
{

    Evans::Renderer::MetalRHI::Impl::VolumeHistoryStorage& state = VolumeHistories[0];
    if (!EnsureVolumeHistory(state,
                             std::size_t(volume.Grid.AtlasWidth()) * volume.Grid.Height * sizeof(VolumeHistoryPixel)))
    {
        return false;
    }
    VolumeHistoryFrame frame;
    if (!BuildVolumeHistoryFrame(camera, volume, state.History.CanReuse(), frame, LastError))
    {
        return false;
    }

    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    for (unsigned pass = 0; pass < 1; ++pass)
    {
        frame.Filter.X = pass ? float(1u << (pass - 1)) : 0;
        const std::add_pointer_t<void> compute = Send<ObjCObject>(CommandBuffer, "computeCommandEncoder");
        if (!compute)
        {
            return Fail("Metal volume history encoder is unavailable");
        }
        Send<void, ObjCObject>(compute, "setComputePipelineState:", VolumeHistoryCompute);
        Send<void, const void*, NSUInteger, NSUInteger>(compute, "setBytes:length:atIndex:", &frame, sizeof(frame), 0);
        Send<void, ObjCObject, NSUInteger, NSUInteger>(compute, "setBuffer:offset:atIndex:", state.Buffers[read], 0, 1);
        Send<void, ObjCObject, NSUInteger, NSUInteger>(compute, "setBuffer:offset:atIndex:", state.Buffers[write], 0,
                                                       2);
        const ObjCObject inputs[]{source, source, source, source};
        for (NSUInteger slot = 0; slot < 4; ++slot)
        {
            Send<void, ObjCObject, NSUInteger>(compute, "setTexture:atIndex:", inputs[slot], slot);
        }
        const unsigned int groups = (frame.Extent.Z + VolumeHistoryThreads - 1) / VolumeHistoryThreads;
        const MTLSize grid{std::min(groups, VolumeHistoryColumns),
                           (groups + VolumeHistoryColumns - 1) / VolumeHistoryColumns, 1},
            threads{VolumeHistoryThreads, 1, 1};
        Send<void, MTLSize, MTLSize>(compute, "dispatchThreadgroups:threadsPerThreadgroup:", grid, threads);
        Send<void>(compute, "endEncoding");
        read = write;
        write = state.History.ReadIndex();
    }
    const std::add_pointer_t<void> descriptor =
        Send<ObjCObject>(GetClass("MTLRenderPassDescriptor"), "renderPassDescriptor");
    const std::add_pointer_t<void> attachment =
        Send<ObjCObject, NSUInteger>(Send<ObjCObject>(descriptor, "colorAttachments"), "objectAtIndexedSubscript:", 0);
    Send<void, ObjCObject>(attachment, "setTexture:", source);
    Send<void, NSUInteger>(attachment, "setLoadAction:", LoadActionClear);
    Send<void, NSUInteger>(attachment, "setStoreAction:", StoreActionStore);
    const std::add_pointer_t<void> render =
        Send<ObjCObject, ObjCObject>(CommandBuffer, "renderCommandEncoderWithDescriptor:", descriptor);
    if (!render)
    {
        return Fail("Metal volume history output encoder is unavailable");
    }
    Send<void, ObjCObject>(render, "setRenderPipelineState:", VolumeHistoryComposite);
    Send<void, NSUInteger>(render, "setCullMode:", CullModeNone);
    Send<void, NSUInteger>(render, "setTriangleFillMode:", TriangleFillModeFill);
    Send<void, MTLViewport>(
        render,
        "setViewport:", MTLViewport{0, 0, double(volume.Grid.AtlasWidth()), double(volume.Grid.AtlasHeight()), 0, 1});
    Send<void, const void*, NSUInteger, NSUInteger>(render, "setFragmentBytes:length:atIndex:", &frame, sizeof(frame),
                                                    0);
    Send<void, ObjCObject, NSUInteger, NSUInteger>(render, "setFragmentBuffer:offset:atIndex:", state.Buffers[read], 0,
                                                   1);
    Send<void, NSUInteger, NSUInteger, NSUInteger>(
        render, "drawPrimitives:vertexStart:vertexCount:", PrimitiveTypeTriangle, 0, 3);
    Send<void>(render, "endEncoding");
    state.History.Record();
    return true;
}
