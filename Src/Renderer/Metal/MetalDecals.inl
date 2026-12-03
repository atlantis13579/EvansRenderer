#include <type_traits>
std::array<ObjCObject, GBufferAttachmentCount> DecalTargets{};
std::unordered_map<unsigned, ObjCObject> DecalPipelines;
unsigned DecalWidth = 0, DecalHeight = 0, DecalSamples = 0;
void DestroyDecals()
{
    for (std::add_pointer_t<void>& target : DecalTargets)
    {
        ReleaseObject(target);
        target = nullptr;
    }
    for (std::pair<const unsigned int, void*>& pipeline : DecalPipelines)
    {
        ReleaseObject(pipeline.second);
    }
    DecalPipelines.clear();
    DecalWidth = DecalHeight = DecalSamples = 0;
}
bool EnsureDecals()
{
    if (DecalWidth != unsigned(CreateInfo.Width) || DecalHeight != unsigned(CreateInfo.Height) ||
        DecalSamples != FrameSampleCount)
    {
        std::array<ObjCObject, GBufferAttachmentCount> candidate{};
        for (std::add_pointer_t<void>& target : candidate)
        {
            target = CreateNativeTexture(CreateInfo.Width, CreateInfo.Height, PixelFormatRGBA16Float,
                                         TextureUsageShaderRead | TextureUsageRenderTarget, "Evans decal materials", 1,
                                         FrameSampleCount);
            if (!target)
            {
                for (std::add_pointer_t<void> texture : candidate)
                {
                    ReleaseObject(texture);
                }
                return false;
            }
        }
        for (std::add_pointer_t<void> target : DecalTargets)
        {
            ReleaseObject(target);
        }
        DecalTargets = candidate;
        DecalWidth = CreateInfo.Width;
        DecalHeight = CreateInfo.Height;
        DecalSamples = FrameSampleCount;
    }
    if (DecalPipelines.count(FrameSampleCount))
    {
        return true;
    }
    const std::add_pointer_t<void> pipeline = CreateTechniquePipeline(
        "Decals.metal", "VSMain", FrameSampleCount > 1 ? "PSMainMS" : "PSMain", FrameSampleCount,
        std::vector<NSUInteger>(GBufferAttachmentCount, PixelFormatRGBA16Float), false);
    if (!pipeline)
    {
        return false;
    }
    DecalPipelines.emplace(FrameSampleCount, pipeline);
    return true;
}
bool ApplyDecalFrame(const DecalFrame& frame)
{
    if (!frame.Control.X)
    {
        return true;
    }
    if (!DeferredActive || !GBufferWritten || DeferredResolved || PendingFrame.Statistics.DecalPassCount)
    {
        return Fail("Decals require material geometry before deferred lighting");
    }
    if (!EnsureDecals())
    {
        return false;
    }
    const std::add_pointer_t<void> descriptor =
        Send<ObjCObject>(GetClass("MTLRenderPassDescriptor"), "renderPassDescriptor");
    const std::add_pointer_t<void> colors = Send<ObjCObject>(descriptor, "colorAttachments");
    for (NSUInteger index = 0; index < GBufferAttachmentCount; ++index)
    {
        const std::add_pointer_t<void> attachment =
            Send<ObjCObject, NSUInteger>(colors, "objectAtIndexedSubscript:", index);
        Send<void, ObjCObject>(attachment, "setTexture:", DecalTargets[index]);
        Send<void, NSUInteger>(attachment, "setLoadAction:", LoadActionClear);
        Send<void, NSUInteger>(attachment, "setStoreAction:", StoreActionStore);
    }
    const std::add_pointer_t<void> encoder =
        Send<ObjCObject, ObjCObject>(CommandBuffer, "renderCommandEncoderWithDescriptor:", descriptor);
    if (!encoder)
    {
        return Fail("Metal decal encoder is unavailable");
    }
    Send<void, ObjCObject>(encoder, "setRenderPipelineState:", DecalPipelines.at(FrameSampleCount));
    Send<void, NSUInteger>(encoder, "setCullMode:", CullModeNone);
    Send<void, NSUInteger>(encoder, "setTriangleFillMode:", TriangleFillModeFill);
    Send<void, MTLViewport>(
        encoder, "setViewport:", MTLViewport{0, 0, double(CreateInfo.Width), double(CreateInfo.Height), 0, 1});
    Send<void, const void*, NSUInteger, NSUInteger>(encoder, "setFragmentBytes:length:atIndex:", &frame, sizeof(frame),
                                                    0);
    for (NSUInteger index = 0; index < GBufferAttachmentCount; ++index)
    {
        Send<void, ObjCObject, NSUInteger>(
            encoder, "setFragmentTexture:atIndex:",
            FrameSampleCount > 1 ? Multisample.Colors[SampleMaterialFirst + index] : GBufferTextures[index], index);
    }
    Send<void, ObjCObject, NSUInteger>(
        encoder, "setFragmentTexture:atIndex:", FrameSampleCount > 1 ? Multisample.Depth : DepthTexture, 7);
    Send<void, NSUInteger, NSUInteger, NSUInteger>(
        encoder, "drawPrimitives:vertexStart:vertexCount:", PrimitiveTypeTriangle, 0, 3);
    Send<void>(encoder, "endEncoding");
    // Encoders bind current material identities; swapping avoids a multisample copy.
    for (unsigned index = 0; index < GBufferAttachmentCount; ++index)
    {
        std::swap(DecalTargets[index],
                  FrameSampleCount > 1 ? Multisample.Colors[SampleMaterialFirst + index] : GBufferTextures[index]);
    }
    ++PendingFrame.Statistics.DecalPassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
