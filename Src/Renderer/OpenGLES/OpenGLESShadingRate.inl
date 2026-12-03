std::array<GLuint, 2> ShadingRateTextures{}, ShadingRateFramebuffers{};
GLuint ShadingRateProgram = 0, ShadingRateUniform = 0;
unsigned ShadingRateWidth = 0, ShadingRateHeight = 0;
bool ShadingRatePrepared = false;
void DestroyShadingRate()
{
    if (GlDeleteTextures)
    {
        GlDeleteTextures(2, ShadingRateTextures.data());
    }
    ShadingRateTextures = {};
    if (GlDeleteFramebuffers)
    {
        GlDeleteFramebuffers(2, ShadingRateFramebuffers.data());
    }
    ShadingRateFramebuffers = {};
    if (ShadingRateProgram)
    {
        GlDeleteProgram(ShadingRateProgram);
    }
    if (ShadingRateUniform)
    {
        GlDeleteBuffers(1, &ShadingRateUniform);
    }
    ShadingRateProgram = ShadingRateUniform = 0;
    ShadingRateWidth = ShadingRateHeight = 0;
    ShadingRatePrepared = false;
}
bool EnsureShadingRate()
{
    if (!LoadGL(LumenBindSampler, "glBindSampler"))
    {
        return false;
    }
    if (ShadingRateWidth != unsigned(CreateInfo.Width) || ShadingRateHeight != unsigned(CreateInfo.Height))
    {
        UnbindSampledTextures();
        DestroyShadingRate();
        GlGenTextures(2, ShadingRateTextures.data());
        GlGenFramebuffers(2, ShadingRateFramebuffers.data());
        const GLenum color = GL_COLOR_ATTACHMENT0;
        for (unsigned i = 0; i < 2; ++i)
        {
            const int width = i ? CreateInfo.Width : (CreateInfo.Width + 3) / 4,
                      height = i ? CreateInfo.Height : (CreateInfo.Height + 3) / 4;
            GlBindTexture(GL_TEXTURE_2D, ShadingRateTextures[i]);
            ConfigureDepthTexture();
            GlTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_HALF_FLOAT, nullptr);
            GlBindFramebuffer(GL_FRAMEBUFFER, ShadingRateFramebuffers[i]);
            GlFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ShadingRateTextures[i], 0);
            GlDrawBuffers(1, &color);
            if (GlCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE ||
                !CheckGL("Allocate shading rate targets"))
            {
                DestroyShadingRate();
                return Fail("Shading rate framebuffer is incomplete");
            }
        }
        ShadingRateWidth = CreateInfo.Width;
        ShadingRateHeight = CreateInfo.Height;
    }
    if (!ShadingRateUniform)
    {
        GlGenBuffers(1, &ShadingRateUniform);
    }
    if (!ShadingRateProgram)
    {
        ShadingRateProgram = CompileStageProgram("ShadingRate.glsl");
        if (ShadingRateProgram)
        {
            const unsigned int block = GlGetUniformBlockIndex(ShadingRateProgram, "RateFrame");
            if (block != GL_INVALID_INDEX_VALUE)
            {
                GlUniformBlockBinding(ShadingRateProgram, block, 0);
            }
        }
    }
    return ShadingRateProgram != 0;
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
    UnbindSampledTextures();
    Evans::Renderer::ShadingRateFrame upload = frame;
    const std::array<float, 16> matrix = ToColumnMajor(frame.InverseViewProjection);
    std::memcpy(&upload.InverseViewProjection, matrix.data(), sizeof(upload.InverseViewProjection));
    GlBindBuffer(GL_UNIFORM_BUFFER, ShadingRateUniform);
    GlBufferData(GL_UNIFORM_BUFFER, sizeof(upload), &upload, GL_DYNAMIC_DRAW);
    GlBindBufferBase(GL_UNIFORM_BUFFER, 0, ShadingRateUniform);
    GlUseProgram(ShadingRateProgram);
    GlBindFramebuffer(GL_FRAMEBUFFER, ShadingRateFramebuffers[resolve ? 1 : 0]);
    GlViewport(0, 0, resolve ? CreateInfo.Width : (CreateInfo.Width + 3) / 4,
               resolve ? CreateInfo.Height : (CreateInfo.Height + 3) / 4);
    GlDisable(GL_DEPTH_TEST);
    GlDisable(GL_CULL_FACE);
    GlDisable(GL_BLEND);
    GlDisable(GL_DITHER);
    GlDisable(GL_POLYGON_OFFSET_FILL);
    GlDisable(LumenScissorTest);
    GlDisable(LumenStencilTest);
    GlDisable(GL_SAMPLE_MASK);
    GlDepthMask(GL_FALSE_VALUE);
    GlColorMask(GL_TRUE_VALUE, GL_TRUE_VALUE, GL_TRUE_VALUE, GL_TRUE_VALUE);
    GlBindVertexArray(VertexArray);
    const char* names[]{"Diffuse", "Normal",     "Specular", "Ambient", "Emission",
                        "Coat",    "Anisotropy", "Depth",    "Scene",   "Rates"};
    for (unsigned i = 0; i < 10; ++i)
    {
        const unsigned int image = i < 7     ? GBufferTextures[i]
                                   : i == 7  ? DepthTexture
                                   : i == 8  ? HdrTextures[0]
                                   : resolve ? ShadingRateTextures[0]
                                             : DepthTexture;
        GlActiveTexture(GL_TEXTURE0 + i);
        LumenBindSampler(i, 0);
        GlBindTexture(GL_TEXTURE_2D, image);
        GlUniform1i(GlGetUniformLocation(ShadingRateProgram, names[i]), i);
    }
    GlDrawArrays(GL_TRIANGLES, 0, 3);
    UnbindSampledTextures();
    if (resolve)
    {
        GlBindFramebuffer(GL_READ_FRAMEBUFFER, ShadingRateFramebuffers[1]);
        GlReadBuffer(GL_COLOR_ATTACHMENT0);
        GlActiveTexture(GL_TEXTURE0);
        GlBindTexture(GL_TEXTURE_2D, HdrTextures[0]);
        GlCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, CreateInfo.Width, CreateInfo.Height);
        GlBindTexture(GL_TEXTURE_2D, 0);
    }
    GlBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (!CheckGL("Process shading rates"))
    {
        return false;
    }
    ShadingRatePrepared = !resolve;
    ++PendingFrame.Statistics.ShadingRatePassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
