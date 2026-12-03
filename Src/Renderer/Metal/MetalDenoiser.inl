#include <type_traits>
struct DenoiserStorage
{
    DenoiserHistory History;
    std::array<ObjCObject, 4> Buffers{};
    std::size_t Bytes = 0;
};
std::array<DenoiserStorage, unsigned(DenoiserSignal::Count)> Denoisers;
ObjCObject DenoiserCompute = nullptr, DenoiserComposite = nullptr;
void FinishDenoiser(bool publish)
{
    for (Evans::Renderer::MetalRHI::Impl::DenoiserStorage& state : Denoisers)
    {
        state.History.Finish(publish);
    }
}
void DestroyDenoiser()
{
    for (Evans::Renderer::MetalRHI::Impl::DenoiserStorage& state : Denoisers)
    {
        for (std::add_pointer_t<void> buffer : state.Buffers)
        {
            ReleaseObject(buffer);
        }
        state = {};
    }
    ReleaseObject(DenoiserCompute);
    ReleaseObject(DenoiserComposite);
    DenoiserCompute = DenoiserComposite = nullptr;
}
bool EnsureDenoiser(DenoiserStorage& state, std::size_t bytes)
{
    if (state.Bytes != bytes)
    {
        std::array<ObjCObject, 4> buffers{};
        for (std::add_pointer_t<void>& buffer : buffers)
        {
            buffer = Send<ObjCObject, NSUInteger, NSUInteger>(Device, "newBufferWithLength:options:", bytes, 0);
            if (!buffer)
            {
                for (std::add_pointer_t<void> candidate : buffers)
                {
                    ReleaseObject(candidate);
                }
                return Fail("Metal denoiser allocation failed");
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
    if (!DenoiserComposite)
    {
        DenoiserComposite = CreateTechniquePipeline("SpatiotemporalDenoiser.metal", "VSMain", "PSMain", 1,
                                                    {PixelFormatRGBA16Float}, false);
    }
    if (!DenoiserComposite)
    {
        return false;
    }
    if (!DenoiserCompute)
    {
        std::string source;
        if (!LoadTechniqueShaderSource("Metal", "SpatiotemporalDenoiser.metal", source, LastError))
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
            return Fail("Metal denoiser compilation failed: " + ErrorDescription(error));
        }
        const std::add_pointer_t<void> function =
            Send<ObjCObject, ObjCObject>(library, "newFunctionWithName:", MakeString("CSMain"));
        ReleaseObject(library);
        if (!function)
        {
            return Fail("Metal denoiser kernel is unavailable");
        }
        DenoiserCompute = Evans::Renderer::CreateCachedMetalComputePipeline(Device, function, &error);
        ReleaseObject(function);
        if (!DenoiserCompute)
        {
            return Fail("Metal denoiser pipeline failed: " + ErrorDescription(error));
        }
    }
    return true;
}
bool ResolveDenoiser(const GlobalIlluminationDesc& camera, DenoiserSignal signal, ObjCObject source,
                     ObjCObject guide = nullptr, ObjCObject output = nullptr)
{
    const Evans::Techniques::DenoisingSettings settings =
        Techniques::SanitizeDenoisingSettings(FrameRayRadianceSettings.Denoising);
    if (!settings.Enabled)
    {
        return true;
    }
    Evans::Renderer::MetalRHI::Impl::DenoiserStorage& state = Denoisers[unsigned(signal)];
    if (!EnsureDenoiser(state, std::size_t(CreateInfo.Width) * CreateInfo.Height * sizeof(DenoiserPixel)))
    {
        return false;
    }
    DenoiserFrame frame;
    if (!BuildDenoiserFrame(camera, settings, CreateInfo.Width, CreateInfo.Height, state.History.CanReuse(), frame,
                            LastError))
    {
        return false;
    }
    frame.Filter.W = guide ? 1.0f : 0.0f;
    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    for (unsigned pass = 0; pass <= settings.Iterations; ++pass)
    {
        GpuStageScope timing(*this, pass ? "Denoiser a-trous filter" : "Denoiser temporal resolve");
        frame.Filter.X = pass ? float(1u << (pass - 1)) : 0;
        const std::add_pointer_t<void> compute = Send<ObjCObject>(CommandBuffer, "computeCommandEncoder");
        if (!compute)
        {
            return Fail("Metal denoiser encoder is unavailable");
        }
        Send<void, ObjCObject>(compute, "setComputePipelineState:", DenoiserCompute);
        Send<void, const void*, NSUInteger, NSUInteger>(compute, "setBytes:length:atIndex:", &frame, sizeof(frame), 0);
        Send<void, ObjCObject, NSUInteger, NSUInteger>(compute, "setBuffer:offset:atIndex:", state.Buffers[read], 0, 1);
        Send<void, ObjCObject, NSUInteger, NSUInteger>(compute, "setBuffer:offset:atIndex:", state.Buffers[write], 0,
                                                       2);
        const ObjCObject inputs[]{source, DepthTexture, guide ? guide : GBufferTextures[1],
                                  guide ? source : MotionTextures[MotionVelocity]};
        for (NSUInteger slot = 0; slot < 4; ++slot)
        {
            Send<void, ObjCObject, NSUInteger>(compute, "setTexture:atIndex:", inputs[slot], slot);
        }
        const unsigned int groups = (frame.Extent.Z + DenoiserThreads - 1) / DenoiserThreads;
        const MTLSize grid{std::min(groups, DenoiserColumns), (groups + DenoiserColumns - 1) / DenoiserColumns, 1},
            threads{DenoiserThreads, 1, 1};
        Send<void, MTLSize, MTLSize>(compute, "dispatchThreadgroups:threadsPerThreadgroup:", grid, threads);
        Send<void>(compute, "endEncoding");
        read = write;
        write = 2 + (pass % 2);
    }
    const std::add_pointer_t<void> descriptor =
        Send<ObjCObject>(GetClass("MTLRenderPassDescriptor"), "renderPassDescriptor");
    const std::add_pointer_t<void> attachment =
        Send<ObjCObject, NSUInteger>(Send<ObjCObject>(descriptor, "colorAttachments"), "objectAtIndexedSubscript:", 0);
    Send<void, ObjCObject>(attachment, "setTexture:", output ? output : source);
    Send<void, NSUInteger>(attachment, "setLoadAction:", LoadActionClear);
    Send<void, NSUInteger>(attachment, "setStoreAction:", StoreActionStore);
    const std::add_pointer_t<void> render =
        Send<ObjCObject, ObjCObject>(CommandBuffer, "renderCommandEncoderWithDescriptor:", descriptor);
    if (!render)
    {
        return Fail("Metal denoiser output encoder is unavailable");
    }
    Send<void, ObjCObject>(render, "setRenderPipelineState:", DenoiserComposite);
    Send<void, NSUInteger>(render, "setCullMode:", CullModeNone);
    Send<void, NSUInteger>(render, "setTriangleFillMode:", TriangleFillModeFill);
    Send<void, MTLViewport>(
        render, "setViewport:", MTLViewport{0, 0, double(CreateInfo.Width), double(CreateInfo.Height), 0, 1});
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

bool ReadDiagnosticWords(ObjCObject buffer, unsigned count, std::vector<unsigned>& output)
{
    const void* bytes = Send<void*>(buffer, "contents");
    if (!bytes)
    {
        return Fail("Cannot read Metal diagnostic storage buffer");
    }
    output.resize(count);
    std::memcpy(output.data(), bytes, std::size_t(count) * sizeof(unsigned));
    return true;
}
