Techniques::RenderBuffer FrameDebugView = Techniques::RenderBuffer::Color;
std::array<RawBuffer, 2> DebugRadianceCopies{};
std::array<DDGIExtent, 2> DebugRadianceSizes{};
std::array<bool, 2> DebugRadianceFP32{};
std::array<bool, 2> DebugRadianceRGBA8{};
bool QueueDebugRadiance(unsigned slot, RawImage& image)
{
    if (!image.Image)
    {
        return Fail("Missing HDR diagnostic source");
    }
    RawBuffer& copy = DebugRadianceCopies[slot];
    DebugRadianceFP32[slot] = image.Format == VK_FORMAT_R32G32B32A32_SFLOAT;
    DebugRadianceRGBA8[slot] = image.Format == VK_FORMAT_R8G8B8A8_UNORM || image.Format == VK_FORMAT_R8G8B8A8_SRGB;
    const VkDeviceSize bytes = VkDeviceSize(image.Width) * image.Height *
                               (DebugRadianceRGBA8[slot]  ? 4
                                : DebugRadianceFP32[slot] ? 16
                                                          : 8);
    if (copy.Size < bytes || !copy.Buffer)
    {
        DestroyRawBuffer(copy);
        if (!CreateRawBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, copy))
        {
            return false;
        }
    }
    const VkImageLayout previous = image.Layout;
    CopyImageToReadback(image, copy);
    TransitionImage(CommandBuffer, image, previous);
    DebugRadianceSizes[slot] = {image.Width, image.Height};
    if (slot == 1)
    {
        PendingFrame.DiagnosticWidth = image.Width;
        PendingFrame.DiagnosticHeight = image.Height;
    }
    PendingFrame.DiagnosticRadianceMask |= 1u << slot;
    return true;
}
bool ReadDebugRadiance(unsigned slot, std::vector<Float4>& output)
{
    const DDGIExtent extent = DebugRadianceSizes[slot];
    DecodeRadianceRows(DebugRadianceCopies[slot].Mapped,
                       std::size_t(extent.Width) * (DebugRadianceRGBA8[slot]  ? 4
                                                    : DebugRadianceFP32[slot] ? 16
                                                                              : 8),
                       extent.Width, extent.Height, DebugRadianceFP32[slot], output, DebugRadianceRGBA8[slot]);
    return true;
}
