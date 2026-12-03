#include <functional>
ReSTIRHistory ReservoirHistory;
// FP32 running means are separate from the display HDR image. A cancelled frame
// may overwrite the uncommitted slot, but never the last published mean.
PathTracingFrameState PathFrame;
std::array<GLuint, 2> PathMeans{}, PathFramebuffers{};
std::array<GLuint, 4> PathPrograms{};
std::array<GLuint, 3> ReservoirImages{}, ReservoirFramebuffers{};
GLuint PathDepth = 0, PathComposeFramebuffer = 0, PathFiltered = 0, PathFilteredFramebuffer = 0;
int PathWidth = 0, PathHeight = 0;
bool PathTargetsSupported = false;

bool ProbePathTracingSupport()
{
    if (!HalfFloatTargetsSupported || !FloatDepthTargetSupported || MaximumDrawBuffers < 2 ||
        MaximumColorAttachments < 2)
    {
        return false;
    }
    // Weighted targets exercise FP32 attachment support, without
    // enabling blending. Path tracing does not require EXT_float_blend.
    const std::string previous = LastError;
    WeightedTargets probe;
    const bool supported = CreateWeightedTargets(probe, 1, 1, 1);
    DestroyWeightedTargets(probe);
    LastError = previous;
    return supported;
}
void DestroyPathTargets()
{
    if (GlDeleteFramebuffers)
    {
        GlDeleteFramebuffers(3, ReservoirFramebuffers.data());
    }
    if (GlDeleteTextures)
    {
        GlDeleteTextures(3, ReservoirImages.data());
    }
    ReservoirImages = {};
    ReservoirFramebuffers = {};
    ReservoirHistory = {};
    if (GlDeleteFramebuffers)
    {
        GlDeleteFramebuffers(2, PathFramebuffers.data());
        if (PathComposeFramebuffer)
        {
            GlDeleteFramebuffers(1, &PathComposeFramebuffer);
        }
        if (PathFilteredFramebuffer)
        {
            GlDeleteFramebuffers(1, &PathFilteredFramebuffer);
        }
    }
    if (GlDeleteTextures)
    {
        GlDeleteTextures(2, PathMeans.data());
        if (PathDepth)
        {
            GlDeleteTextures(1, &PathDepth);
        }
        if (PathFiltered)
        {
            GlDeleteTextures(1, &PathFiltered);
        }
    }
    PathMeans = {};
    PathFramebuffers = {};
    PathDepth = PathComposeFramebuffer = PathFiltered = PathFilteredFramebuffer = 0;
    PathWidth = PathHeight = 0;
    PathFrame.History.Invalidate();
}
void DestroyPathTracing()
{
    DestroyPathTargets();
    for (unsigned int program : PathPrograms)
    {
        if (program && GlDeleteProgram)
        {
            GlDeleteProgram(program);
        }
    }
    PathPrograms = {};
    PathFrame = {};
}
bool EnsureReservoirTargets()
{
    if (FrameRayRadianceSettings.PathTracing.ReSTIR.Mode == Techniques::ReSTIRMode::Disabled || ReservoirImages[0])
    {
        return true;
    }
    UnbindSampledTextures();
    GlActiveTexture(GL_TEXTURE0);
    GlGenTextures(3, ReservoirImages.data());
    GlGenFramebuffers(3, ReservoirFramebuffers.data());
    bool complete = true;
    for (unsigned i = 0; i < 3; ++i)
    {
        GlBindTexture(GL_TEXTURE_2D, ReservoirImages[i]);
        ConfigureDepthTexture();
        GlTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, CreateInfo.Width, CreateInfo.Height, 0, GL_RGBA, GL_FLOAT, nullptr);
        GlBindFramebuffer(GL_FRAMEBUFFER, ReservoirFramebuffers[i]);
        GlFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ReservoirImages[i], 0);
        const GLenum attachment = GL_COLOR_ATTACHMENT0;
        GlDrawBuffers(1, &attachment);
        complete = complete && GlCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    }
    GlBindTexture(GL_TEXTURE_2D, 0);
    GlBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (!CheckGL("Create ReSTIR reservoirs") || !complete)
    {
        GlDeleteFramebuffers(3, ReservoirFramebuffers.data());
        GlDeleteTextures(3, ReservoirImages.data());
        ReservoirImages = {};
        ReservoirFramebuffers = {};
        return Fail("OpenGL ES reservoir framebuffer is incomplete");
    }
    return true;
}
bool EnsurePathTracing()
{
    if (!PathTargetsSupported)
    {
        return Fail("OpenGL ES path tracing requires FP32 render/load targets");
    }
    if (!EnsureRayRadiance())
    {
        return false;
    }
    if (!LumenBindSampler && !LoadGL(LumenBindSampler, "glBindSampler"))
    {
        return false;
    }
    for (std::size_t phase = 0; phase < PathPrograms.size(); ++phase)
    {
        if (!PathPrograms[phase])
        {
            PathPrograms[phase] =
                CompileStageProgram("PathTracing.glsl", phase == 1   ? "#define EVANS_PATH_COMPOSE 1\n"
                                                        : phase == 2 ? "#define EVANS_RESERVOIR_INITIAL 1\n"
                                                        : phase == 3 ? "#define EVANS_RESERVOIR_SPATIAL 1\n"
                                                                     : "");
        }
        if (!PathPrograms[phase])
        {
            return false;
        }
    }
    if (PathWidth == CreateInfo.Width && PathHeight == CreateInfo.Height)
    {
        return EnsureReservoirTargets();
    }
    DestroyPathTargets();
    UnbindSampledTextures();
    GlActiveTexture(GL_TEXTURE0);
    GlGenTextures(2, PathMeans.data());
    GlGenTextures(1, &PathDepth);
    GlGenFramebuffers(2, PathFramebuffers.data());
    GlGenFramebuffers(1, &PathComposeFramebuffer);
    GlBindTexture(GL_TEXTURE_2D, PathDepth);
    ConfigureDepthTexture();
    GlTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, CreateInfo.Width, CreateInfo.Height, 0, GL_RGBA, GL_FLOAT, nullptr);
    const GLenum attachments[]{GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1};
    GlGenTextures(1, &PathFiltered);
    GlGenFramebuffers(1, &PathFilteredFramebuffer);
    GlBindTexture(GL_TEXTURE_2D, PathFiltered);
    ConfigureDepthTexture();
    GlTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, CreateInfo.Width, CreateInfo.Height, 0, GL_RGBA, GL_HALF_FLOAT, nullptr);
    GlBindFramebuffer(GL_FRAMEBUFFER, PathFilteredFramebuffer);
    GlFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, PathFiltered, 0);
    GlDrawBuffers(1, attachments);
    bool complete = GlCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    for (std::size_t index = 0; index < PathMeans.size(); ++index)
    {
        GlBindTexture(GL_TEXTURE_2D, PathMeans[index]);
        ConfigureDepthTexture();
        GlTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, CreateInfo.Width, CreateInfo.Height, 0, GL_RGBA, GL_FLOAT, nullptr);
        GlBindFramebuffer(GL_FRAMEBUFFER, PathFramebuffers[index]);
        GlFramebufferTexture2D(GL_FRAMEBUFFER, attachments[0], GL_TEXTURE_2D, PathMeans[index], 0);
        GlFramebufferTexture2D(GL_FRAMEBUFFER, attachments[1], GL_TEXTURE_2D, PathDepth, 0);
        GlDrawBuffers(2, attachments);
        complete = complete && GlCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    }
    GlBindFramebuffer(GL_FRAMEBUFFER, PathComposeFramebuffer);
    GlFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, HdrTextures[0], 0);
    GlFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, DepthTexture, 0);
    GlDrawBuffers(1, attachments);
    complete = complete && GlCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    GlBindTexture(GL_TEXTURE_2D, 0);
    GlBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (!CheckGL("Create path tracing targets") || !complete)
    {
        DestroyPathTargets();
        return Fail("OpenGL ES path tracing framebuffer is incomplete");
    }
    PathWidth = CreateInfo.Width;
    PathHeight = CreateInfo.Height;
    return EnsureReservoirTargets();
}
bool TracePaths(const PathTracingDesc& desc)
{
    PathTracingConstants constants;
    if (!PathFrame.Prepare(desc, FrameRayRadianceSettings, FrameRayRadiance, CreateInfo.Width, CreateInfo.Height,
                           constants))
    {
        return Fail("OpenGL ES path frame requires matched scene inputs and a finite invertible camera");
    }
    const Evans::Renderer::PathTracingSamplePlan plan = PathFrame.History.GetPlan();
    const bool resampling = ReservoirHistory.Prepare(constants, FrameRayRadianceSettings.PathTracing.ReSTIR);
    const unsigned reservoirRead = ReservoirHistory.Read, reservoirWrite = 1 - reservoirRead;
    const std::function<void()> restore = [&]()
    {
        UnbindSampledTextures();
        GlBindFramebuffer(GL_FRAMEBUFFER, 0);
        for (GLuint slot = 0; slot < RaySceneBufferCount + RayRadianceBufferCount; ++slot)
        {
            GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, slot, 0);
        }
        GlDepthMask(GL_TRUE_VALUE);
        GlDepthFunc(GL_LESS);
    };
    GlViewport(0, 0, CreateInfo.Width, CreateInfo.Height);
    GlDisable(GL_BLEND);
    GlDisable(GL_CULL_FACE);
    GlDisable(GL_DITHER);
    GlDisable(GL_POLYGON_OFFSET_FILL);
    GlDisable(LumenScissorTest);
    GlDisable(LumenStencilTest);
    GlBindVertexArray(VertexArray);
    GlColorMask(GL_TRUE_VALUE, GL_TRUE_VALUE, GL_TRUE_VALUE, GL_TRUE_VALUE);
    for (GLuint slot = 0; slot < RaySceneBufferCount; ++slot)
    {
        GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, slot, RaySceneBuffers[slot]);
    }
    for (GLuint slot = 0; slot < RayRadianceBufferCount; ++slot)
    {
        GlBindBufferBase(GL_SHADER_STORAGE_BUFFER, slot + RaySceneBufferCount, RayRadianceBuffers[slot]);
    }
    for (unsigned step = resampling ? 0u : 2u; step < 4; ++step)
    {
        const unsigned phase = step < 2 ? step + 2 : step - 2;
        const bool compose = phase == 1;
        if (compose && FrameRayRadianceSettings.Denoising.Enabled &&
            !ResolveDenoiser(GlobalIlluminationDesc{desc.ViewProjection, desc.ViewProjection, {}},
                             DenoiserSignal::PathTracing, PathMeans[plan.WriteIndex], PathFilteredFramebuffer,
                             PathDepth))
        {
            return false;
        }
        constexpr const char* stages[]{"Path integration", "Path composite", "ReSTIR candidates and temporal reuse",
                                       "ReSTIR spatial reuse"};
        GpuStageScope timing(*this, stages[phase]);

        UnbindSampledTextures();
        GlUseProgram(PathPrograms[phase]);
        const std::function<int(const char*)> location = [&](const char* name)
        {
            return GlGetUniformLocation(PathPrograms[phase], name);
        };
        const std::function<void(const char*, const Evans::Renderer::ShaderUInt4&)> uint4 =
            [&](const char* name, const ShaderUInt4& value)
        {
            GlUniform4ui(location(name), value.X, value.Y, value.Z, value.W);
        };
        const std::array<float, 16> inverse = ToColumnMajor(constants.InverseViewProjection),
                                    projection = ToColumnMajor(constants.ViewProjection);
        GlUniformMatrix4fv(location("WorldFromClip"), 1, GL_FALSE_VALUE, inverse.data());
        GlUniformMatrix4fv(location("ClipFromWorld"), 1, GL_FALSE_VALUE, projection.data());
        UploadFloat4(location("FrameSize"), constants.Viewport);
        UploadFloat4(location("RayParameters"), constants.Trace);
        UploadFloat4(location("BackgroundColor"), constants.Background);
        UploadFloat4(location("MaterialParameters"), constants.Material);
        uint4("GeometryCounts", constants.SceneCounts);
        uint4("SurfaceCounts", constants.ShadingCounts);
        uint4("Importance", constants.Importance);
        UploadFloat4(location("EmitterSampling"), constants.EmitterSampling);
        uint4("Samples", constants.Sampling);
        uint4("Control", constants.Options);
        const std::array<float, 16> previousProjection = ToColumnMajor(constants.ReservoirPreviousViewProjection);
        GlUniformMatrix4fv(location("ReservoirPreviousViewProjection"), 1, GL_FALSE_VALUE, previousProjection.data());
        uint4("ReservoirControl", constants.ReservoirControl);
        UploadFloat4(location("ReservoirSampling"), constants.ReservoirSampling);
        GlUniform1i(location("CommittedMean"), 0);
        GlUniform1i(location("PathDepth"), 1);
        GlUniform1i(location("ReservoirInput"), 2);
        GlUniform1i(location("ColorAtlas"), 3);
        const GLuint textures[]{
            compose ? (FrameRayRadianceSettings.Denoising.Enabled ? PathFiltered : PathMeans[plan.WriteIndex])
                    : (plan.PreviousSamples ? PathMeans[plan.ReadIndex] : 0),
            compose ? PathDepth : 0,
            resampling && !compose ? ReservoirImages[phase == 2   ? reservoirRead
                                                     : phase == 3 ? 2
                                                                  : reservoirWrite]
                                   : 0,
            RayRadianceColorAtlas};
        GlBindFramebuffer(GL_FRAMEBUFFER, compose      ? PathComposeFramebuffer
                                          : phase >= 2 ? ReservoirFramebuffers[phase == 2 ? 2 : reservoirWrite]
                                                       : PathFramebuffers[plan.WriteIndex]);
        if (compose)
        {
            GlEnable(GL_DEPTH_TEST);
            GlDepthFunc(GL_ALWAYS);
            GlDepthMask(GL_TRUE_VALUE);
        }
        else
        {
            GlDisable(GL_DEPTH_TEST);
            GlDepthMask(GL_FALSE_VALUE);
        }
        for (GLuint slot = 0; slot < std::size(textures); ++slot)
        {
            GlActiveTexture(GL_TEXTURE0 + slot);
            GlBindTexture(GL_TEXTURE_2D, textures[slot]);
            LumenBindSampler(slot, 0);
        }
        GlDrawArrays(GL_TRIANGLES, 0, 3);
        if (phase >= 2)
        {
            ++PendingFrame.Statistics.ReservoirPassCount;
        }
        if (!CheckGL("Draw path tracing pass"))
        {
            restore();
            return false;
        }
    }
    restore();
    ForwardColorWritten = true;
    return QueuePathDiagnostics(*this, FrameDebugView, plan, FrameRayRadianceSettings.Denoising.Enabled, resampling,
                                PendingFrame, PathFramebuffers[plan.WriteIndex], PathFramebuffers[plan.ReadIndex], PathFilteredFramebuffer,
                                ReservoirFramebuffers[reservoirWrite]) && PathFrame.Resolve(PendingFrame.Statistics);
}
