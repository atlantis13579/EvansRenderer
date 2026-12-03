struct DenoiserStorage
{
    DenoiserHistory History;
    std::array<GLuint, 4> Buffers{};
    std::size_t Bytes = 0;
};
std::array<DenoiserStorage, unsigned(DenoiserSignal::Count)> Denoisers;
GLuint DenoiserCompute = 0, DenoiserComposite = 0;
void FinishDenoiser(bool publish)
{
    for (Evans::Renderer::OpenGLESRHI::Impl::DenoiserStorage& state : Denoisers)
    {
        state.History.Finish(publish);
    }
}
void DestroyDenoiser()
{
    for (Evans::Renderer::OpenGLESRHI::Impl::DenoiserStorage& state : Denoisers)
    {
        if (GlDeleteBuffers)
        {
            GlDeleteBuffers(4, state.Buffers.data());
        }
        state = {};
    }
    if (DenoiserCompute)
    {
        GlDeleteProgram(DenoiserCompute);
    }
    if (DenoiserComposite)
    {
        GlDeleteProgram(DenoiserComposite);
    }
    DenoiserCompute = DenoiserComposite = 0;
}
bool EnsureDenoiser(DenoiserStorage& state, std::size_t bytes)
{
    if (!LoadGL(GpuDispatch, "glDispatchCompute") || !LoadGL(GpuMemoryBarrier, "glMemoryBarrier"))
    {
        return false;
    }
    if (state.Bytes != bytes)
    {
        std::array<GLuint, 4> buffers{};
        GlGenBuffers(4, buffers.data());
        for (unsigned int buffer : buffers)
        {
            GlBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
            GlBufferData(GL_SHADER_STORAGE_BUFFER, bytes, nullptr, GL_DYNAMIC_DRAW);
        }
        if (!CheckGL("Allocate denoiser history"))
        {
            GlDeleteBuffers(4, buffers.data());
            return false;
        }
        GlDeleteBuffers(4, state.Buffers.data());
        state.Buffers = buffers;
        state.Bytes = bytes;
        state.History.Invalidate();
    }
    if (!DenoiserComposite)
    {
        DenoiserComposite = CompileStageProgram("SpatiotemporalDenoiser.glsl", "#define EVANS_DENOISE_COMPOSITE 1\n");
    }
    if (!DenoiserComposite)
    {
        return false;
    }
    if (!DenoiserCompute)
    {
        std::string source;
        if (!LoadTechniqueShaderSource("OpenGLES", "SpatiotemporalDenoiser.glsl", source, LastError))
        {
            return false;
        }
        DenoiserCompute = CompileComputeProgram(source);
        if (!DenoiserCompute)
        {
            return false;
        }
    }
    return true;
}
bool ResolveDenoiser(const GlobalIlluminationDesc& camera, DenoiserSignal signal, GLuint source, GLuint framebuffer,
                     GLuint guide = 0)
{
    const Evans::Techniques::DenoisingSettings settings =
        Techniques::SanitizeDenoisingSettings(FrameRayRadianceSettings.Denoising);
    if (!settings.Enabled)
    {
        return true;
    }
    Evans::Renderer::OpenGLESRHI::Impl::DenoiserStorage& state = Denoisers[unsigned(signal)];
    if (!LoadGL(GpuDispatch, "glDispatchCompute") || !LoadGL(GpuMemoryBarrier, "glMemoryBarrier") ||
        !LoadGL(GpuGetIntegerIndexed, "glGetIntegeri_v") || !LoadGL(LumenIsEnabled, "glIsEnabled") ||
        !LoadGL(LumenGetBoolean, "glGetBooleanv") || !LoadGL(LumenGetFloat, "glGetFloatv") ||
        !LoadGL(LumenScissor, "glScissor") || !LoadGL(LumenBindSampler, "glBindSampler") ||
        !LoadGL(LumenDepthRange, "glDepthRangef") || !LoadGL(LumenGetRange, "glGetInteger64i_v") ||
        !LoadGL(LumenBindRange, "glBindBufferRange"))
    {
        return false;
    }
    LumenCaptureState saved(*this);
    LumenRadianceStorageState storage(*this);
    LumenCaptureBuffers constants(*this);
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
    GlGenBuffers(1, constants.Buffers.data());
    GlBindBuffer(GL_UNIFORM_BUFFER, constants.Buffers[0]);
    GlBindBufferBase(GL_UNIFORM_BUFFER, 0, constants.Buffers[0]);
    GlBindFramebuffer(GL_FRAMEBUFFER, 0);
    GlUseProgram(DenoiserCompute);
    const GLuint inputs[]{source, DepthTexture, guide ? guide : GBufferTextures[1],
                          guide ? source : MotionTextures[MotionVelocity]};
    const char* names[]{"Source", "Depth", "Normals", "Motion"};
    for (unsigned slot = 0; slot < 4; ++slot)
    {
        GlActiveTexture(GL_TEXTURE0 + slot);
        GlBindTexture(GL_TEXTURE_2D, inputs[slot]);
        LumenBindSampler(slot, 0);
        GlUniform1i(GlGetUniformLocation(DenoiserCompute, names[slot]), slot);
    }
    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    for (unsigned pass = 0; pass <= settings.Iterations; ++pass)
    {
        GpuStageScope timing(*this, pass ? "Denoiser a-trous filter" : "Denoiser temporal resolve");
        frame.Filter.X = pass ? float(1u << (pass - 1)) : 0;
        GlBindBuffer(GL_UNIFORM_BUFFER, constants.Buffers[0]);
        GlBufferData(GL_UNIFORM_BUFFER, sizeof(frame), &frame, GL_DYNAMIC_DRAW);
        GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, state.Buffers[read]);
        GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, state.Buffers[write]);
        GpuMemoryBarrier(GpuStorageBarrier);
        const unsigned int groups = (frame.Extent.Z + DenoiserThreads - 1) / DenoiserThreads;
        GpuDispatch(std::min(groups, DenoiserColumns), (groups + DenoiserColumns - 1) / DenoiserColumns, 1);
        GpuMemoryBarrier(GpuStorageBarrier);
        read = write;
        write = 2 + (pass % 2);
    }
    GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, 0);
    GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, state.Buffers[read]);
    GlUseProgram(DenoiserComposite);
    UnbindSampledTextures();
    for (unsigned int capability : LumenCaptureState::Switches)
    {
        GlDisable(capability);
    }
    GlDepthMask(GL_FALSE_VALUE);
    GlColorMask(GL_TRUE_VALUE, GL_TRUE_VALUE, GL_TRUE_VALUE, GL_TRUE_VALUE);
    GlBindVertexArray(VertexArray);
    GlBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    GlViewport(0, 0, CreateInfo.Width, CreateInfo.Height);
    GlDrawArrays(GL_TRIANGLES, 0, 3);
    if (!CheckGL("Resolve denoiser"))
    {
        return false;
    }
    state.History.Record();
    return true;
}

bool ReadDiagnosticWords(GLuint buffer, unsigned count, std::vector<unsigned>& output)
{
    GLint previous = 0;
    GlGetIntegerv(GpuStorageBinding, &previous);
    GlBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    GpuMemoryBarrier(GpuStorageBarrier | LumenBufferBarrier);
    const GLsizeiptr bytes = GLsizeiptr(count) * sizeof(unsigned);
    const void* mapped = LumenMapBuffer(GL_SHADER_STORAGE_BUFFER, 0, bytes, LumenMapRead);
    if (!mapped)
    {
        GlBindBuffer(GL_SHADER_STORAGE_BUFFER, GLuint(previous));
        return Fail("Cannot map diagnostic storage buffer");
    }
    output.resize(count);
    std::memcpy(output.data(), mapped, std::size_t(bytes));
    const bool valid = LumenUnmapBuffer(GL_SHADER_STORAGE_BUFFER) != 0;
    GlBindBuffer(GL_SHADER_STORAGE_BUFFER, GLuint(previous));
    return valid && CheckGL("Read diagnostic storage buffer");
}
