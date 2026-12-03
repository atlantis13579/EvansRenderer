struct VolumeHistoryStorage
{
    VolumeHistoryState History;
    std::array<GLuint, 2> Buffers{};
    std::size_t Bytes = 0;
};
std::array<VolumeHistoryStorage, 1> VolumeHistories;
GLuint VolumeHistoryCompute = 0, VolumeHistoryComposite = 0;
void FinishVolumeHistory(bool publish)
{
    for (Evans::Renderer::OpenGLESRHI::Impl::VolumeHistoryStorage& state : VolumeHistories)
    {
        state.History.Finish(publish);
    }
}
void DestroyVolumeHistory()
{
    for (Evans::Renderer::OpenGLESRHI::Impl::VolumeHistoryStorage& state : VolumeHistories)
    {
        if (GlDeleteBuffers)
        {
            GlDeleteBuffers(2, state.Buffers.data());
        }
        state = {};
    }
    if (VolumeHistoryCompute)
    {
        GlDeleteProgram(VolumeHistoryCompute);
    }
    if (VolumeHistoryComposite)
    {
        GlDeleteProgram(VolumeHistoryComposite);
    }
    VolumeHistoryCompute = VolumeHistoryComposite = 0;
}
bool EnsureVolumeHistory(VolumeHistoryStorage& state, std::size_t bytes)
{
    if (bytes > VolumeHistoryMaximumBytes)
    {
        return Fail("Volume history exceeds the device storage range");
    }
    if (!LoadGL(GpuDispatch, "glDispatchCompute") || !LoadGL(GpuMemoryBarrier, "glMemoryBarrier"))
    {
        return false;
    }
    if (state.Bytes != bytes)
    {
        std::array<GLuint, 2> buffers{};
        GlGenBuffers(2, buffers.data());
        for (unsigned int buffer : buffers)
        {
            GlBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
            GlBufferData(GL_SHADER_STORAGE_BUFFER, bytes, nullptr, GL_DYNAMIC_DRAW);
        }
        if (!CheckGL("Allocate volume history history"))
        {
            GlDeleteBuffers(2, buffers.data());
            return false;
        }
        GlDeleteBuffers(2, state.Buffers.data());
        state.Buffers = buffers;
        state.Bytes = bytes;
        state.History.Invalidate();
    }
    if (!VolumeHistoryComposite)
    {
        VolumeHistoryComposite = CompileStageProgram("VolumeTemporal.glsl", "#define EVANS_DENOISE_COMPOSITE 1\n");
    }
    if (!VolumeHistoryComposite)
    {
        return false;
    }
    if (!VolumeHistoryCompute)
    {
        std::string source;
        if (!LoadTechniqueShaderSource("OpenGLES", "VolumeTemporal.glsl", source, LastError))
        {
            return false;
        }
        VolumeHistoryCompute = CompileComputeProgram(source);
        if (!VolumeHistoryCompute)
        {
            return false;
        }
    }
    return true;
}
bool ResolveVolumeHistory(const GlobalIlluminationDesc& camera, const VolumeHistoryDesc& volume, GLuint source,
                          GLuint framebuffer)
{

    Evans::Renderer::OpenGLESRHI::Impl::VolumeHistoryStorage& state = VolumeHistories[0];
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
    if (!EnsureVolumeHistory(state,
                             std::size_t(volume.Grid.AtlasWidth()) * volume.Grid.Height * sizeof(VolumeHistoryPixel)))
    {
        return false;
    }
    VolumeHistoryFrame frame;
    if (!BuildVolumeHistoryFrame(camera, volume, state.History.CanReuse(), frame, LastError))
    {
        return false;
    }

    GlGenBuffers(1, constants.Buffers.data());
    GlBindBuffer(GL_UNIFORM_BUFFER, constants.Buffers[0]);
    GlBindBufferBase(GL_UNIFORM_BUFFER, 0, constants.Buffers[0]);
    GlBindFramebuffer(GL_FRAMEBUFFER, 0);
    GlUseProgram(VolumeHistoryCompute);
    const GLuint inputs[]{source, source, source, source};
    const char* names[]{"Source", "Depth", "Normals", "Motion"};
    for (unsigned slot = 0; slot < 4; ++slot)
    {
        GlActiveTexture(GL_TEXTURE0 + slot);
        GlBindTexture(GL_TEXTURE_2D, inputs[slot]);
        LumenBindSampler(slot, 0);
        GlUniform1i(GlGetUniformLocation(VolumeHistoryCompute, names[slot]), slot);
    }
    unsigned read = state.History.ReadIndex(), write = state.History.WriteIndex();
    for (unsigned pass = 0; pass < 1; ++pass)
    {
        frame.Filter.X = pass ? float(1u << (pass - 1)) : 0;
        GlBindBuffer(GL_UNIFORM_BUFFER, constants.Buffers[0]);
        GlBufferData(GL_UNIFORM_BUFFER, sizeof(frame), &frame, GL_DYNAMIC_DRAW);
        GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, state.Buffers[read]);
        GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, state.Buffers[write]);
        GpuMemoryBarrier(GpuStorageBarrier);
        const unsigned int groups = (frame.Extent.Z + VolumeHistoryThreads - 1) / VolumeHistoryThreads;
        GpuDispatch(std::min(groups, VolumeHistoryColumns), (groups + VolumeHistoryColumns - 1) / VolumeHistoryColumns,
                    1);
        GpuMemoryBarrier(GpuStorageBarrier);
        read = write;
        write = state.History.ReadIndex();
    }
    GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, 0);
    GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, state.Buffers[read]);
    GlUseProgram(VolumeHistoryComposite);
    UnbindSampledTextures();
    for (unsigned int capability : LumenCaptureState::Switches)
    {
        GlDisable(capability);
    }
    GlDepthMask(GL_FALSE_VALUE);
    GlColorMask(GL_TRUE_VALUE, GL_TRUE_VALUE, GL_TRUE_VALUE, GL_TRUE_VALUE);
    GlBindVertexArray(VertexArray);
    GlBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    GlViewport(0, 0, volume.Grid.AtlasWidth(), volume.Grid.AtlasHeight());
    GlDrawArrays(GL_TRIANGLES, 0, 3);
    if (!CheckGL("Resolve volume history"))
    {
        return false;
    }
    state.History.Record();
    return true;
}
