std::array<GLuint, GBufferAttachmentCount> DecalTargets{};
std::array<GLuint, 2> DecalPrograms{};
GLuint DecalFramebuffer = 0, DecalCopyFramebuffer = 0, DecalUniform = 0;
unsigned DecalWidth = 0, DecalHeight = 0, DecalSamples = 0;
void DestroyDecals()
{
    if (GlDeleteTextures)
    {
        GlDeleteTextures(GLsizei(DecalTargets.size()), DecalTargets.data());
    }
    DecalTargets = {};
    if (DecalFramebuffer)
    {
        GlDeleteFramebuffers(1, &DecalFramebuffer);
    }
    if (DecalCopyFramebuffer)
    {
        GlDeleteFramebuffers(1, &DecalCopyFramebuffer);
    }
    if (DecalUniform)
    {
        GlDeleteBuffers(1, &DecalUniform);
    }
    for (unsigned int program : DecalPrograms)
    {
        if (program)
        {
            GlDeleteProgram(program);
        }
    }
    DecalPrograms = {};
    DecalFramebuffer = DecalCopyFramebuffer = DecalUniform = 0;
    DecalWidth = DecalHeight = DecalSamples = 0;
}
bool EnsureDecals()
{
    if (!LoadGL(LumenBindSampler, "glBindSampler"))
    {
        return false;
    }
    const GLenum textureTarget = FrameSampleCount > 1 ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
    if (DecalWidth != unsigned(CreateInfo.Width) || DecalHeight != unsigned(CreateInfo.Height) ||
        DecalSamples != FrameSampleCount)
    {
        UnbindSampledTextures();
        DestroyDecals();
        GlGenTextures(GLsizei(DecalTargets.size()), DecalTargets.data());
        GlGenFramebuffers(1, &DecalFramebuffer);
        GlGenFramebuffers(1, &DecalCopyFramebuffer);
        GlBindFramebuffer(GL_FRAMEBUFFER, DecalFramebuffer);
        std::array<GLenum, GBufferAttachmentCount> attachments{};
        for (unsigned index = 0; index < GBufferAttachmentCount; ++index)
        {
            GlBindTexture(textureTarget, DecalTargets[index]);
            if (FrameSampleCount > 1)
            {
                GlTexStorage2DMultisample(textureTarget, FrameSampleCount, GL_RGBA16F, CreateInfo.Width,
                                          CreateInfo.Height, GL_TRUE_VALUE);
            }
            else
            {
                ConfigureDepthTexture();
                GlTexImage2D(textureTarget, 0, GL_RGBA16F, CreateInfo.Width, CreateInfo.Height, 0, GL_RGBA,
                             GL_HALF_FLOAT, nullptr);
            }
            attachments[index] = GL_COLOR_ATTACHMENT0 + index;
            GlFramebufferTexture2D(GL_FRAMEBUFFER, attachments[index], textureTarget, DecalTargets[index], 0);
        }
        GlDrawBuffers(GLsizei(attachments.size()), attachments.data());
        if (GlCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE ||
            !CheckGL("Allocate decal material targets"))
        {
            DestroyDecals();
            return Fail("Decal material framebuffer is incomplete");
        }
        DecalWidth = CreateInfo.Width;
        DecalHeight = CreateInfo.Height;
        DecalSamples = FrameSampleCount;
    }
    if (!DecalUniform)
    {
        GlGenBuffers(1, &DecalUniform);
    }
    const unsigned int variant = FrameSampleCount > 1 ? 1u : 0u;
    if (!DecalPrograms[variant])
    {
        DecalPrograms[variant] =
            CompileStageProgram("Decals.glsl", variant ? "#define EVANS_MULTISAMPLE 1\n" : "", variant != 0);
        if (DecalPrograms[variant])
        {
            const unsigned int block = GlGetUniformBlockIndex(DecalPrograms[variant], "DecalConstants");
            if (block != GL_INVALID_INDEX_VALUE)
            {
                GlUniformBlockBinding(DecalPrograms[variant], block, 0);
            }
        }
    }
    return DecalPrograms[variant] != 0;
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
    UnbindSampledTextures();
    const unsigned int variant = FrameSampleCount > 1 ? 1u : 0u;
    const GLuint program = DecalPrograms[variant];
    const GLenum textureTarget = variant ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
    GlBindBuffer(GL_UNIFORM_BUFFER, DecalUniform);
    GlBufferData(GL_UNIFORM_BUFFER, sizeof(frame), &frame, GL_DYNAMIC_DRAW);
    GlBindBufferBase(GL_UNIFORM_BUFFER, 0, DecalUniform);
    GlUseProgram(program);
    GlBindFramebuffer(GL_FRAMEBUFFER, DecalFramebuffer);
    GlViewport(0, 0, CreateInfo.Width, CreateInfo.Height);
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
    for (unsigned index = 0; index < 8; ++index)
    {
        const unsigned int texture =
            index == 7 ? (variant ? Multisample.Depth : DepthTexture)
                       : (variant ? Multisample.Textures[SampleMaterialFirst + index] : GBufferTextures[index]);
        GlActiveTexture(GL_TEXTURE0 + index);
        LumenBindSampler(index, 0);
        GlBindTexture(textureTarget, texture);
        const std::string name =
            index == 7 ? std::string("SceneDepth") : std::string("Material") + std::to_string(index);
        GlUniform1i(GlGetUniformLocation(program, name.c_str()), index);
    }
    if (variant)
    {
        GlEnable(GL_SAMPLE_MASK);
        const int sampleUniform = GlGetUniformLocation(program, "DecalSample"),
                  locationUniform = GlGetUniformLocation(program, "DecalLocation");
        for (GLuint sample = 0; sample < FrameSampleCount; ++sample)
        {
            const GLfloat position[]{Multisample.Locations[sample][0], Multisample.Locations[sample][1], 0, 0};
            GlSampleMaski(0, 1u << sample);
            GlUniform1i(sampleUniform, sample);
            GlUniform4f(locationUniform, position[0], position[1], 0, 0);
            GlDrawArrays(GL_TRIANGLES, 0, 3);
        }
        GlDisable(GL_SAMPLE_MASK);
        GlSampleMaski(0, ~0u);
    }
    else
    {
        GlDrawArrays(GL_TRIANGLES, 0, 3);
    }
    UnbindSampledTextures();
    GlBindFramebuffer(GL_READ_FRAMEBUFFER, DecalFramebuffer);
    GlBindFramebuffer(GL_DRAW_FRAMEBUFFER, DecalCopyFramebuffer);
    const GLenum color = GL_COLOR_ATTACHMENT0;
    GlDrawBuffers(1, &color);
    for (unsigned index = 0; index < GBufferAttachmentCount; ++index)
    {
        GlReadBuffer(GL_COLOR_ATTACHMENT0 + index);
        GlFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, textureTarget,
                               variant ? Multisample.Textures[SampleMaterialFirst + index] : GBufferTextures[index], 0);
        GlBlitFramebuffer(0, 0, CreateInfo.Width, CreateInfo.Height, 0, 0, CreateInfo.Width, CreateInfo.Height,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST);
    }
    GlBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (!CheckGL("Compose deferred decals"))
    {
        return false;
    }
    ++PendingFrame.Statistics.DecalPassCount;
    ++PendingFrame.Statistics.PassCount;
    return true;
}
