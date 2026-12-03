#include <type_traits>
ReSTIRHistory ReservoirHistory;
// Metal owns its FP32 accumulation textures and native pipeline states. The
// shared history transaction publishes a new mean only after frame completion.
PathTracingFrameState PathFrame;
std::array<ObjCObject, 2> PathMeans{};
std::array<ObjCObject, 3> ReservoirImages{};
std::array<ObjCObject, 4> PathPipelines{};
ObjCObject PathDepth = nullptr, PathDepthWriteState = nullptr, PathFiltered = nullptr;
int PathWidth = 0, PathHeight = 0;

void DestroyPathTargets()
{
    for (std::add_pointer_t<void> image : ReservoirImages)
    {
        ReleaseObject(image);
    }
    ReservoirImages = {};
    ReservoirHistory = {};
    for (std::add_pointer_t<void>& image : PathMeans)
    {
        ReleaseObject(image);
        image = nullptr;
    }
    ReleaseObject(PathFiltered);
    PathFiltered = nullptr;
    ReleaseObject(PathDepth);
    PathDepth = nullptr;
    PathWidth = PathHeight = 0;
    PathFrame.History.Invalidate();
}
void DestroyPathTracing()
{
    DestroyPathTargets();
    for (std::add_pointer_t<void>& pipeline : PathPipelines)
    {
        ReleaseObject(pipeline);
        pipeline = nullptr;
    }
    ReleaseObject(PathDepthWriteState);
    PathDepthWriteState = nullptr;
    PathFrame = {};
}
bool EnsurePathTracing()
{
    if (!EnsureRayRadiance())
    {
        return false;
    }
    if (PathWidth != CreateInfo.Width || PathHeight != CreateInfo.Height)
    {
        DestroyPathTargets();
        for (std::add_pointer_t<void>& image : PathMeans)
        {
            image = CreateNativeTexture(CreateInfo.Width, CreateInfo.Height, PixelFormatRGBA32Float,
                                        TextureUsageShaderRead | TextureUsageRenderTarget, "Evans path tracing mean");
        }
        PathDepth =
            CreateNativeTexture(CreateInfo.Width, CreateInfo.Height, PixelFormatRGBA32Float,
                                TextureUsageShaderRead | TextureUsageRenderTarget, "Evans path tracing center depth");
        PathFiltered =
            CreateNativeTexture(CreateInfo.Width, CreateInfo.Height, PixelFormatRGBA16Float,
                                TextureUsageShaderRead | TextureUsageRenderTarget, "Evans denoised path display");
        if (!PathMeans[0] || !PathMeans[1] || !PathDepth || !PathFiltered)
        {
            DestroyPathTargets();
            return Fail("Metal path target allocation failed");
        }
        PathWidth = CreateInfo.Width;
        PathHeight = CreateInfo.Height;
    }
    if (FrameRayRadianceSettings.PathTracing.ReSTIR.Mode != Techniques::ReSTIRMode::Disabled)
    {
        for (std::add_pointer_t<void>& image : ReservoirImages)
        {
            if (!image)
            {
                image =
                    CreateNativeTexture(CreateInfo.Width, CreateInfo.Height, PixelFormatRGBA32Float,
                                        TextureUsageShaderRead | TextureUsageRenderTarget, "Evans ReSTIR reservoir");
                if (!image)
                {
                    return Fail("Metal reservoir allocation failed");
                }
            }
        }
    }
    if (!PathDepthWriteState)
    {
        PathDepthWriteState = CreateDepthState(CompareFunctionAlways, true);
    }
    if (!PathDepthWriteState)
    {
        return false;
    }
    if (PathPipelines[0] && PathPipelines[1] && PathPipelines[2] && PathPipelines[3])
    {
        return true;
    }
    std::string source;
    if (!LoadTechniqueShaderSource("Metal", "PathTracing.metal", source, LastError))
    {
        return false;
    }
    ObjCObject options = Send<ObjCObject>(GetClass("MTLCompileOptions"), "new");
    Send<void, ObjCBool>(options, "setFastMathEnabled:", ObjCNo);
    ObjCObject error = nullptr;
    ObjCObject library =
        Evans::Renderer::CompileCachedMetalLibrary(Device, MakeString(source.c_str()), options, &error);
    ReleaseObject(options);
    if (!library)
    {
        return Fail("Metal path tracing compilation failed: " + ErrorDescription(error));
    }
    ObjCObject vertex = Send<ObjCObject, ObjCObject>(library, "newFunctionWithName:", MakeString("VSMain"));
    std::array<ObjCObject, 4> pipelines{};
    if (vertex)
    {
        for (std::size_t phase = 0; phase < pipelines.size(); ++phase)
        {
            ObjCObject fragment = Send<ObjCObject, ObjCObject>(library, "newFunctionWithName:",
                                                               MakeString(phase == 0   ? "PSMain"
                                                                          : phase == 1 ? "PSCompose"
                                                                          : phase == 2 ? "PSReservoirInitial"
                                                                                       : "PSReservoirSpatial"));
            if (!fragment)
            {
                break;
            }
            ObjCObject descriptor = Send<ObjCObject>(GetClass("MTLRenderPipelineDescriptor"), "new");
            Send<void, ObjCObject>(descriptor, "setVertexFunction:", vertex);
            Send<void, ObjCObject>(descriptor, "setFragmentFunction:", fragment);
            ObjCObject attachments = Send<ObjCObject>(descriptor, "colorAttachments");
            const NSUInteger count = phase == 0 ? 2 : 1;
            for (NSUInteger slot = 0; slot < count; ++slot)
            {
                ObjCObject color = Send<ObjCObject, NSUInteger>(attachments, "objectAtIndexedSubscript:", slot);
                Send<void, NSUInteger>(color,
                                       "setPixelFormat:", phase == 1 ? PixelFormatRGBA16Float : PixelFormatRGBA32Float);
                Send<void, NSUInteger>(color, "setWriteMask:", ColorWriteMaskAll);
                Send<void, ObjCBool>(color, "setBlendingEnabled:", ObjCNo);
            }
            if (phase == 1)
            {
                Send<void, NSUInteger>(descriptor, "setDepthAttachmentPixelFormat:", PixelFormatDepth32Float);
            }
            error = nullptr;
            pipelines[phase] = Evans::Renderer::CreateCachedMetalRenderPipeline(Device, descriptor, &error);
            ReleaseObject(descriptor);
            ReleaseObject(fragment);
            if (!pipelines[phase])
            {
                break;
            }
        }
    }
    ReleaseObject(vertex);
    ReleaseObject(library);
    if (!pipelines[0] || !pipelines[1] || !pipelines[2] || !pipelines[3])
    {
        for (std::add_pointer_t<void> pipeline : pipelines)
        {
            ReleaseObject(pipeline);
        }
        return Fail("Metal path tracing pipeline failed: " + ErrorDescription(error));
    }
    for (std::add_pointer_t<void> pipeline : PathPipelines)
    {
        ReleaseObject(pipeline);
    }
    PathPipelines = pipelines;
    return true;
}
bool TracePaths(const PathTracingDesc& desc)
{
    PathTracingConstants constants;
    if (!PathFrame.Prepare(desc, FrameRayRadianceSettings, FrameRayRadiance, CreateInfo.Width, CreateInfo.Height,
                           constants))
    {
        return Fail("Metal path frame requires matched scene inputs and a finite invertible camera");
    }
    const Evans::Renderer::PathTracingSamplePlan plan = PathFrame.History.GetPlan();
    const bool resampling = ReservoirHistory.Prepare(constants, FrameRayRadianceSettings.PathTracing.ReSTIR);
    const unsigned reservoirRead = ReservoirHistory.Read, reservoirWrite = 1 - reservoirRead;
    const MTLViewport viewport{0, 0, double(CreateInfo.Width), double(CreateInfo.Height), 0, 1};
    for (unsigned step = resampling ? 0u : 2u; step < 4; ++step)
    {
        const unsigned phase = step < 2 ? step + 2 : step - 2;
        const bool compose = phase == 1;
        if (compose && FrameRayRadianceSettings.Denoising.Enabled &&
            !ResolveDenoiser(GlobalIlluminationDesc{desc.ViewProjection, desc.ViewProjection, {}},
                             DenoiserSignal::PathTracing, PathMeans[plan.WriteIndex], PathDepth, PathFiltered))
        {
            return false;
        }
        constexpr const char* stages[]{"Path integration", "Path composite", "ReSTIR candidates and temporal reuse",
                                       "ReSTIR spatial reuse"};
        GpuStageScope timing(*this, stages[phase]);

        ObjCObject descriptor = Send<ObjCObject>(GetClass("MTLRenderPassDescriptor"), "renderPassDescriptor");
        ObjCObject attachments = Send<ObjCObject>(descriptor, "colorAttachments");
        const NSUInteger count = phase == 0 ? 2 : 1;
        for (NSUInteger slot = 0; slot < count; ++slot)
        {
            ObjCObject color = Send<ObjCObject, NSUInteger>(attachments, "objectAtIndexedSubscript:", slot);
            Send<void, ObjCObject>(color, "setTexture:",
                                   compose      ? HdrTextures[0]
                                   : phase >= 2 ? ReservoirImages[phase == 2 ? 2 : reservoirWrite]
                                                : (slot ? PathDepth : PathMeans[plan.WriteIndex]));
            Send<void, NSUInteger>(color, "setLoadAction:", LoadActionClear);
            Send<void, NSUInteger>(color, "setStoreAction:", StoreActionStore);
        }
        if (compose)
        {
            ObjCObject depth = Send<ObjCObject>(descriptor, "depthAttachment");
            Send<void, ObjCObject>(depth, "setTexture:", DepthTexture);
            Send<void, NSUInteger>(depth, "setLoadAction:", LoadActionClear);
            Send<void, NSUInteger>(depth, "setStoreAction:", StoreActionStore);
        }
        ObjCObject encoder =
            Send<ObjCObject, ObjCObject>(CommandBuffer, "renderCommandEncoderWithDescriptor:", descriptor);
        if (!encoder)
        {
            return Fail("Metal path tracing encoder allocation failed");
        }
        Send<void, MTLViewport>(encoder, "setViewport:", viewport);
        Send<void, ObjCObject>(encoder, "setRenderPipelineState:", PathPipelines[phase]);
        Send<void, ObjCObject>(encoder, "setDepthStencilState:", compose ? PathDepthWriteState : DepthDisabledState);
        Send<void, NSUInteger>(encoder, "setCullMode:", CullModeNone);
        Send<void, NSUInteger>(encoder, "setTriangleFillMode:", TriangleFillModeFill);
        Send<void, ObjCObject, NSUInteger>(
            encoder, "setFragmentTexture:atIndex:",
            compose ? (FrameRayRadianceSettings.Denoising.Enabled ? PathFiltered : PathMeans[plan.WriteIndex])
                    : (plan.PreviousSamples ? PathMeans[plan.ReadIndex] : DummyColorTexture),
            0);
        Send<void, ObjCObject, NSUInteger>(encoder,
                                           "setFragmentTexture:atIndex:", compose ? PathDepth : DummyColorTexture, 1);
        Send<void, ObjCObject, NSUInteger>(encoder, "setFragmentTexture:atIndex:",
                                           resampling && !compose ? ReservoirImages[phase == 2   ? reservoirRead
                                                                                    : phase == 3 ? 2
                                                                                                 : reservoirWrite]
                                                                  : DummyColorTexture,
                                           2);
        for (std::size_t slot = 0; slot < RaySceneBufferCount; ++slot)
        {
            Send<void, ObjCObject, NSUInteger, NSUInteger>(
                encoder, "setFragmentBuffer:offset:atIndex:", RaySceneBuffers[slot], 0, slot + 1);
        }
        for (std::size_t slot = 0; slot < RayRadianceBufferCount; ++slot)
        {
            Send<void, ObjCObject, NSUInteger, NSUInteger>(encoder, "setFragmentBuffer:offset:atIndex:",
                                                           RayRadianceBuffers[slot], 0, slot + 1 + RaySceneBufferCount);
        }
        Send<void, const void*, NSUInteger, NSUInteger>(encoder, "setFragmentBytes:length:atIndex:", &constants,
                                                        sizeof(constants), 0);
        Send<void, NSUInteger, NSUInteger, NSUInteger>(
            encoder, "drawPrimitives:vertexStart:vertexCount:", PrimitiveTypeTriangle, 0, 3);
        Send<void>(encoder, "endEncoding");
        if (phase >= 2)
        {
            ++PendingFrame.Statistics.ReservoirPassCount;
        }
    }
    ForwardColorWritten = true;
    return QueuePathDiagnostics(*this, FrameDebugView, plan, FrameRayRadianceSettings.Denoising.Enabled, resampling,
                                PendingFrame, PathMeans[plan.WriteIndex], PathMeans[plan.ReadIndex], PathFiltered,
                                ReservoirImages[reservoirWrite]) && PathFrame.Resolve(PendingFrame.Statistics);
}
