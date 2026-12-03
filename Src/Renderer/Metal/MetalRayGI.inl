#include <type_traits>
DDGIHistory DDGICache;
std::array<ObjCObject, 3> DDGIImages{};
std::array<DDGIExtent, 3> DDGISizes{};
// Each encoder snapshots its constants. Immutable shared buffers remain valid
// until command-buffer completion; cancelling a frame does not publish history.
std::array<ObjCObject, 2> RayGIImages{}, RayGIPipelines{};
int RayGIWidth = 0, RayGIHeight = 0;

void DestroyRayGI()
{
    for (std::add_pointer_t<void> image : DDGIImages)
    {
        ReleaseObject(image);
    }
    DDGIImages = {};
    DDGISizes = {};
    DDGICache = {};
    for (std::add_pointer_t<void>& image : RayGIImages)
    {
        ReleaseObject(image);
        image = nullptr;
    }
    for (std::add_pointer_t<void>& pipeline : RayGIPipelines)
    {
        ReleaseObject(pipeline);
        pipeline = nullptr;
    }
    RayGIWidth = RayGIHeight = 0;
}

bool EnsureRayGIResources()
{
    if (!EnsureRayRadiance())
    {
        return false;
    }
    if (Techniques::UsesDDGI(FrameGI))
    {
        const std::array<Evans::Renderer::DDGIExtent, 3> sizes = DDGIExtents(FrameGI.DDGI);
        for (unsigned i = 0; i < 3; ++i)
        {
            if (!DDGIImages[i] || sizes[i].Width != DDGISizes[i].Width || sizes[i].Height != DDGISizes[i].Height)
            {
                std::add_pointer_t<void> texture =
                    CreateNativeTexture(sizes[i].Width, sizes[i].Height, PixelFormatRGBA16Float,
                                        TextureUsageShaderRead | TextureUsageRenderTarget, "Evans DDGI probe cache");
                if (!texture)
                {
                    return Fail("Metal DDGI target allocation failed");
                }
                ReleaseObject(DDGIImages[i]);
                DDGIImages[i] = texture;
                DDGISizes[i] = sizes[i];
                DDGICache = {};
            }
        }
    }

    if (RayGIWidth != CreateInfo.Width || RayGIHeight != CreateInfo.Height)
    {
        std::array<ObjCObject, 2> images{};
        for (std::add_pointer_t<void>& image : images)
        {
            image =
                CreateNativeTexture(CreateInfo.Width, CreateInfo.Height, PixelFormatRGBA16Float,
                                    TextureUsageShaderRead | TextureUsageRenderTarget, "Evans Metal ray GI radiance");
        }
        if (!images[0] || !images[1])
        {
            for (std::add_pointer_t<void> image : images)
            {
                ReleaseObject(image);
            }
            return Fail("Metal ray GI target allocation failed");
        }
        for (std::add_pointer_t<void> image : RayGIImages)
        {
            ReleaseObject(image);
        }
        RayGIImages = images;
        RayGIWidth = CreateInfo.Width;
        RayGIHeight = CreateInfo.Height;
    }
    if (RayGIPipelines[0] && RayGIPipelines[1])
    {
        return true;
    }
    std::string source;
    if (!LoadTechniqueShaderSource("Metal", "RayTracedGI.metal", source, LastError))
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
        return Fail("Metal ray GI compilation failed: " + ErrorDescription(error));
    }
    ObjCObject vertex = Send<ObjCObject, ObjCObject>(library, "newFunctionWithName:", MakeString("VSMain"));
    ObjCObject fragment = Send<ObjCObject, ObjCObject>(library, "newFunctionWithName:", MakeString("PSMain"));
    std::array<ObjCObject, 2> pipelines{};
    if (vertex && fragment)
    {
        for (std::size_t index = 0; index < pipelines.size(); ++index)
        {
            const bool composite = index == 1;
            ObjCObject descriptor = Send<ObjCObject>(GetClass("MTLRenderPipelineDescriptor"), "new");
            Send<void, ObjCObject>(descriptor, "setVertexFunction:", vertex);
            Send<void, ObjCObject>(descriptor, "setFragmentFunction:", fragment);
            ObjCObject color = Send<ObjCObject, NSUInteger>(Send<ObjCObject>(descriptor, "colorAttachments"),
                                                            "objectAtIndexedSubscript:", 0);
            Send<void, NSUInteger>(color, "setPixelFormat:", PixelFormatRGBA16Float);
            Send<void, NSUInteger>(color, "setWriteMask:", composite ? ColorWriteMaskRGB : ColorWriteMaskAll);
            Send<void, ObjCBool>(color, "setBlendingEnabled:", composite ? ObjCYes : ObjCNo);
            if (composite)
            {
                Send<void, NSUInteger>(color, "setSourceRGBBlendFactor:", BlendFactorOne);
                Send<void, NSUInteger>(color, "setDestinationRGBBlendFactor:", BlendFactorOne);
                Send<void, NSUInteger>(color, "setRgbBlendOperation:", BlendOperationAdd);
            }
            error = nullptr;
            pipelines[index] = Evans::Renderer::CreateCachedMetalRenderPipeline(Device, descriptor, &error);
            ReleaseObject(descriptor);
            if (!pipelines[index])
            {
                break;
            }
        }
    }
    ReleaseObject(vertex);
    ReleaseObject(fragment);
    ReleaseObject(library);
    if (!pipelines[0] || !pipelines[1])
    {
        for (std::add_pointer_t<void> pipeline : pipelines)
        {
            ReleaseObject(pipeline);
        }
        return Fail("Metal ray GI pipeline failed: " + ErrorDescription(error));
    }
    for (std::add_pointer_t<void> pipeline : RayGIPipelines)
    {
        ReleaseObject(pipeline);
    }
    RayGIPipelines = pipelines;
    return true;
}
bool ApplyRayGI(const GlobalIlluminationDesc& desc)
{
    if (!EnsureRayGIResources())
    {
        return false;
    }
    RayTracedGIConstants constants;
    const Evans::Renderer::RayRadianceFrame& frame = FrameRayRadiance;
    if (!BuildRayTracedGIConstants(desc, FrameRayRadianceSettings, FrameGI.RayTracing, frame, CreateInfo.Width,
                                   CreateInfo.Height, Techniques::RayGIPass::Trace, constants))
    {
        return Fail("Metal ray GI frame is invalid");
    }
    const bool ddgi = Techniques::UsesDDGI(FrameGI);
    if (ddgi && !DDGICache.Prepare(constants, FrameGI.DDGI, frame))
    {
        return Fail("DDGI was already resolved in this frame");
    }
    const std::array<Evans::Techniques::RayGIPass, 4>& passes = ddgi ? DDGIPasses : RayGIPasses;
    const unsigned cacheRead = 1 + DDGICache.Read, cacheWrite = 2 - DDGICache.Read;
    const MTLViewport viewport{0, 0, static_cast<double>(CreateInfo.Width), static_cast<double>(CreateInfo.Height),
                               0, 1};
    for (const Evans::Techniques::RayGIPass pass : passes)
    {
        if (!ddgi && FrameRayRadianceSettings.Denoising.Enabled)
        {
            if (pass == Techniques::RayGIPass::Horizontal || pass == Techniques::RayGIPass::Vertical)
            {
                continue;
            }
            if (pass == Techniques::RayGIPass::Composite &&
                !ResolveDenoiser(desc, DenoiserSignal::Diffuse, RayGIImages[0]))
            {
                return false;
            }
        }

        GpuStageScope timing(*this, GpuStageName(pass));
        const unsigned long long index = static_cast<std::size_t>(pass);
        const bool composite = pass == Techniques::RayGIPass::Composite;
        const ObjCObject previous = ddgi
                                        ? (composite ? RayGIImages[0] : DDGIImages[index == 6 ? cacheWrite : cacheRead])
                                    : index ? RayGIImages[(index - 1) % RayGIImages.size()]
                                            : DummyColorTexture;
        const int targetIndex = ddgi && index == 4 ? 0 : ddgi && index == 5 ? int(cacheWrite) : -1;
        const ObjCObject destination = targetIndex >= 0 ? DDGIImages[targetIndex]
                                       : composite      ? HdrTextures[0]
                                                        : RayGIImages[index % RayGIImages.size()];
        const MTLViewport targetViewport =
            targetIndex >= 0
                ? MTLViewport{0, 0, double(DDGISizes[targetIndex].Width), double(DDGISizes[targetIndex].Height), 0, 1}
                : viewport;
        const ObjCObject opaque = ddgi && index == 5 ? DDGIImages[0] : HdrTextures[0];
        ObjCObject descriptor = Send<ObjCObject>(GetClass("MTLRenderPassDescriptor"), "renderPassDescriptor");
        ObjCObject color = Send<ObjCObject, NSUInteger>(Send<ObjCObject>(descriptor, "colorAttachments"),
                                                        "objectAtIndexedSubscript:", 0);
        Send<void, ObjCObject>(color, "setTexture:", destination);
        Send<void, NSUInteger>(color, "setLoadAction:", composite ? LoadActionLoad : LoadActionClear);
        Send<void, NSUInteger>(color, "setStoreAction:", StoreActionStore);
        ObjCObject encoder =
            Send<ObjCObject, ObjCObject>(CommandBuffer, "renderCommandEncoderWithDescriptor:", descriptor);
        if (!encoder)
        {
            return Fail("Metal ray GI encoder allocation failed");
        }
        Send<void, MTLViewport>(encoder, "setViewport:", targetViewport);
        Send<void, ObjCObject>(encoder, "setRenderPipelineState:", RayGIPipelines[composite ? 1 : 0]);
        Send<void, NSUInteger>(encoder, "setCullMode:", CullModeNone);
        Send<void, NSUInteger>(encoder, "setTriangleFillMode:", TriangleFillModeFill);
        const std::array<ObjCObject, 8> textures =
            composite
                ? std::array<ObjCObject, 8>{DummyShadowTexture, DummyColorTexture, DummyColorTexture, DummyColorTexture,
                                            previous,           DummyColorTexture, DummyColorTexture, DummyColorTexture}
                : std::array<ObjCObject, 8>{DepthTexture,       GBufferTextures[1], GBufferTextures[0],
                                            GBufferTextures[3], previous,           opaque,
                                            GBufferTextures[5], GBufferTextures[6]};
        for (std::size_t slot = 0; slot < textures.size(); ++slot)
        {
            Send<void, ObjCObject, NSUInteger>(encoder, "setFragmentTexture:atIndex:", textures[slot], slot);
        }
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
        constants.Options.X = static_cast<std::uint32_t>(pass);
        Send<void, const void*, NSUInteger, NSUInteger>(encoder, "setFragmentBytes:length:atIndex:", &constants,
                                                        sizeof(constants), 0);
        Send<void, NSUInteger, NSUInteger, NSUInteger>(
            encoder, "drawPrimitives:vertexStart:vertexCount:", PrimitiveTypeTriangle, 0, 3);
        Send<void>(encoder, "endEncoding");
        if (FrameDebugView == Techniques::RenderBuffer::GIRaw && pass == Techniques::RayGIPass::Trace &&
            !QueueDebugRadiance(1, RayGIImages[0]))
        {
            return false;
        }
        PendingFrame.RayGIPasses.push_back(pass);
    }
    GI.Resolved = true;
    PendingFrame.Statistics.GlobalIlluminationPassCount = static_cast<std::uint32_t>(PendingFrame.RayGIPasses.size());
    return true;
}
