#include <type_traits>
ObjCObject ShadingRateMap = nullptr, ShadingRateOutput = nullptr, ShadingRatePipeline = nullptr;
unsigned ShadingRateWidth = 0, ShadingRateHeight = 0;
bool ShadingRatePrepared = false;
void DestroyShadingRate()
{
    for (std::add_pointer_t<void>* object : {&ShadingRateMap, &ShadingRateOutput, &ShadingRatePipeline})
    {
        ReleaseObject(*object);
        *object = nullptr;
    }
    ShadingRateWidth = ShadingRateHeight = 0;
    ShadingRatePrepared = false;
}
bool EnsureShadingRate()
{
    if (ShadingRateWidth != unsigned(CreateInfo.Width) || ShadingRateHeight != unsigned(CreateInfo.Height))
    {
        const std::add_pointer_t<void> map =
            CreateNativeTexture((CreateInfo.Width + 3) / 4, (CreateInfo.Height + 3) / 4, PixelFormatRGBA16Float,
                                TextureUsageShaderRead | TextureUsageRenderTarget, "Evans shading rates");
        const std::add_pointer_t<void> output =
            CreateNativeTexture(CreateInfo.Width, CreateInfo.Height, PixelFormatRGBA16Float,
                                TextureUsageShaderRead | TextureUsageRenderTarget, "Evans shading rate resolve");
        if (!map || !output)
        {
            ReleaseObject(map);
            ReleaseObject(output);
            return false;
        }
        ReleaseObject(ShadingRateMap);
        ReleaseObject(ShadingRateOutput);
        ShadingRateMap = map;
        ShadingRateOutput = output;
        ShadingRateWidth = CreateInfo.Width;
        ShadingRateHeight = CreateInfo.Height;
    }
    if (!ShadingRatePipeline)
    {
        ShadingRatePipeline =
            CreateTechniquePipeline("ShadingRate.metal", "VSMain", "PSMain", 1, {PixelFormatRGBA16Float}, false);
    }
    return ShadingRatePipeline != nullptr;
}
bool ProcessRate(const ShadingRateFrame& frame)
{
    const bool resolve = frame.Extent.W != 0;
    if (!DeferredActive || !GBufferWritten || FrameSampleCount != 1 || frame.Extent.X != unsigned(CreateInfo.Width) ||
        frame.Extent.Y != unsigned(CreateInfo.Height) ||
        (resolve ? !ShadingRatePrepared || !DeferredResolved : ShadingRatePrepared || DeferredResolved))
    {
        return Fail("Shading rate requires ordered single-sample material classification and lighting resolve");
    }
    if (!EnsureShadingRate())
    {
        return false;
    }
    const std::add_pointer_t<void> descriptor =
        Send<ObjCObject>(GetClass("MTLRenderPassDescriptor"), "renderPassDescriptor");
    const std::add_pointer_t<void> color =
        Send<ObjCObject, NSUInteger>(Send<ObjCObject>(descriptor, "colorAttachments"), "objectAtIndexedSubscript:", 0);
    Send<void, ObjCObject>(color, "setTexture:", resolve ? ShadingRateOutput : ShadingRateMap);
    Send<void, NSUInteger>(color, "setLoadAction:", LoadActionClear);
    Send<void, NSUInteger>(color, "setStoreAction:", StoreActionStore);
    const std::add_pointer_t<void> encoder =
        Send<ObjCObject, ObjCObject>(CommandBuffer, "renderCommandEncoderWithDescriptor:", descriptor);
    if (!encoder)
    {
        return Fail("Metal shading rate encoder is unavailable");
    }
    Send<void, ObjCObject>(encoder, "setRenderPipelineState:", ShadingRatePipeline);
    Send<void, NSUInteger>(encoder, "setCullMode:", CullModeNone);
    Send<void, NSUInteger>(encoder, "setTriangleFillMode:", TriangleFillModeFill);
    Send<void, MTLViewport>(encoder, "setViewport:",
                            MTLViewport{0, 0, double(resolve ? CreateInfo.Width : (CreateInfo.Width + 3) / 4),
                                        double(resolve ? CreateInfo.Height : (CreateInfo.Height + 3) / 4), 0, 1});
    Send<void, const void*, NSUInteger, NSUInteger>(encoder, "setFragmentBytes:length:atIndex:", &frame, sizeof(frame),
                                                    0);
    for (NSUInteger i = 0; i < GBufferAttachmentCount; ++i)
    {
        Send<void, ObjCObject, NSUInteger>(encoder, "setFragmentTexture:atIndex:", GBufferTextures[i], i);
    }
    Send<void, ObjCObject, NSUInteger>(encoder, "setFragmentTexture:atIndex:", DepthTexture, 7);
    Send<void, ObjCObject, NSUInteger>(encoder, "setFragmentTexture:atIndex:", HdrTextures[0], 8);
    Send<void, ObjCObject, NSUInteger>(encoder, "setFragmentTexture:atIndex:", resolve ? ShadingRateMap : DepthTexture,
                                       9);
    Send<void, NSUInteger, NSUInteger, NSUInteger>(
        encoder, "drawPrimitives:vertexStart:vertexCount:", PrimitiveTypeTriangle, 0, 3);
    Send<void>(encoder, "endEncoding");
    if (resolve)
    {
        const std::add_pointer_t<void> blit = Send<ObjCObject>(CommandBuffer, "blitCommandEncoder");
        if (!blit)
        {
            return Fail("Metal shading rate copy encoder is unavailable");
        }
        const MTLOrigin origin{0, 0, 0};
        const MTLSize size{NSUInteger(CreateInfo.Width), NSUInteger(CreateInfo.Height), 1};
        Send<void, ObjCObject, NSUInteger, NSUInteger, MTLOrigin, MTLSize, ObjCObject, NSUInteger, NSUInteger,
             MTLOrigin>(blit,
                        "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:"
                        "destinationLevel:destinationOrigin:",
                        ShadingRateOutput, 0, 0, origin, size, HdrTextures[0], 0, 0, origin);
        Send<void>(blit, "endEncoding");
    }
    ShadingRatePrepared = !resolve;
    ++PendingFrame.Statistics.ShadingRatePassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
