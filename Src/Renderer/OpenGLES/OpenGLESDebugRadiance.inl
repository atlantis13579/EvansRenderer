Techniques::RenderBuffer FrameDebugView = Techniques::RenderBuffer::Color;
std::array<std::vector<Float4>, 2> DebugRadianceCopies;
bool QueueDebugRadiance(unsigned slot, GLuint framebuffer, unsigned width = 0, unsigned height = 0)
{
    if (!framebuffer)
    {
        return Fail("Missing HDR diagnostic source");
    }
    constexpr GLenum ReadFramebufferBinding = 0x8CAA;
    GLint previous = 0;
    GlGetIntegerv(ReadFramebufferBinding, &previous);
    GlBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
    GlReadBuffer(GL_COLOR_ATTACHMENT0);
    width = width ? width : unsigned(CreateInfo.Width);
    height = height ? height : unsigned(CreateInfo.Height);
    std::vector<Float4>& copy = DebugRadianceCopies[slot];
    copy.resize(std::size_t(width) * height);
    const bool rgba8 = FrameDebugView == Techniques::RenderBuffer::BeforeImageEffects ||
                       (FrameDebugView == Techniques::RenderBuffer::SceneColor && !HdrActive);
    if (rgba8)
    {
        std::vector<std::uint8_t> bytes(std::size_t(width) * height * 4);
        GlReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, bytes.data());
        DecodeRadianceRows(bytes.data(), std::size_t(width) * 4, width, height, false, copy, true);
    }
    else
    {
        GlReadPixels(0, 0, width, height, GL_RGBA, GL_FLOAT, copy.data());
    }
    GlBindFramebuffer(GL_READ_FRAMEBUFFER, GLuint(previous));
    if (!CheckGL("Read HDR diagnostic signal"))
    {
        return false;
    }
    for (unsigned y = 0; y < height / 2; ++y)
    {
        Float4* row = copy.data() + std::size_t(y) * width;
        std::swap_ranges(row, row + width, copy.data() + std::size_t(height - 1 - y) * width);
    }
    if (slot == 1)
    {
        PendingFrame.DiagnosticWidth = width;
        PendingFrame.DiagnosticHeight = height;
    }
    PendingFrame.DiagnosticRadianceMask |= 1u << slot;
    return true;
}
bool ReadDebugRadiance(unsigned slot, std::vector<Float4>& output)
{
    output = std::move(DebugRadianceCopies[slot]);
    return true;
}
