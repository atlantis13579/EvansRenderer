Techniques::RenderBuffer FrameDebugView = Techniques::RenderBuffer::Color;
std::array<ObjCObject, 2> DebugRadianceCopies{};
std::array<std::size_t, 2> DebugRadiancePitches{};
std::array<DDGIExtent, 2> DebugRadianceSizes{};
std::array<bool, 2> DebugRadianceFP32{};
std::array<bool, 2> DebugRadianceRGBA8{};
bool QueueDebugRadiance(unsigned slot, ObjCObject texture)
{
    if (!texture)
    {
        return Fail("Missing HDR diagnostic source");
    }
    const ObjCObject blit = Send<ObjCObject>(CommandBuffer, "blitCommandEncoder");
    if (!blit)
    {
        return Fail("Cannot create HDR diagnostic blit encoder");
    }
    ReleaseObject(DebugRadianceCopies[slot]);
    DebugRadianceCopies[slot] = nullptr;
    const NSUInteger format = Send<NSUInteger>(texture, "pixelFormat");
    DebugRadianceFP32[slot] = format == PixelFormatRGBA32Float;
    DebugRadianceRGBA8[slot] = format == PixelFormatRGBA8Unorm || format == PixelFormatRGBA8UnormSRGB;
    const unsigned width = unsigned(Send<NSUInteger>(texture, "width"));
    const unsigned height = unsigned(Send<NSUInteger>(texture, "height"));
    const bool copied = EnqueueReadback(blit, texture, int(width), int(height),
                                        DebugRadianceRGBA8[slot]  ? 4
                                        : DebugRadianceFP32[slot] ? 16
                                                                  : 8,
                                        DebugRadianceCopies[slot], DebugRadiancePitches[slot]);
    Send<void>(blit, "endEncoding");
    if (copied)
    {
        DebugRadianceSizes[slot] = {width, height};
        if (slot == 1)
        {
            PendingFrame.DiagnosticWidth = width;
            PendingFrame.DiagnosticHeight = height;
        }
        PendingFrame.DiagnosticRadianceMask |= 1u << slot;
    }
    return copied;
}
bool ReadDebugRadiance(unsigned slot, std::vector<Float4>& output)
{
    const void* data = Send<void*>(DebugRadianceCopies[slot], "contents");
    if (!data)
    {
        return Fail("Cannot read HDR diagnostic buffer");
    }
    const DDGIExtent extent = DebugRadianceSizes[slot];
    DecodeRadianceRows(data, DebugRadiancePitches[slot], extent.Width, extent.Height, DebugRadianceFP32[slot], output,
                       DebugRadianceRGBA8[slot]);
    return true;
}
