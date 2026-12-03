// Included in each native implementation. Target addresses remain stable:
// Vulkan's recording journal retains pointers to their image layout fields.
struct EnvironmentProbeStorage
{
    EnvironmentTargets Targets;
    EnvironmentCaptureFrame Frame;
    EnvironmentPrefilterCache Cache;
    unsigned Faces = 0;
    bool Ready = false, BackgroundUploaded = false;
};
std::array<EnvironmentProbeStorage, Techniques::MaximumLocalReflectionProbes + 1> EnvironmentProbes;
unsigned SelectedEnvironmentProbe = 0, EnvironmentProbeCount = 0;
EnvironmentTargets& Environment()
{
    return EnvironmentProbes[SelectedEnvironmentProbe].Targets;
}
void SelectEnvironmentProbe(unsigned index)
{
    if (index == SelectedEnvironmentProbe)
    {
        return;
    }
    EnvironmentProbeStorage& old = EnvironmentProbes[SelectedEnvironmentProbe];
    old.Frame = std::move(FrameEnvironment);
    old.Faces = EnvironmentFacesWritten;
    old.Ready = EnvironmentReady;
    std::swap(old.Cache, EnvironmentFilterCache);
    SelectedEnvironmentProbe = index;
    EnvironmentProbeStorage& next = EnvironmentProbes[index];
    FrameEnvironment = next.Frame;
    EnvironmentFacesWritten = next.Faces;
    EnvironmentReady = next.Ready;
    std::swap(next.Cache, EnvironmentFilterCache);
}
bool PrepareEnvironmentProbeBank(const EnvironmentCaptureFrame& global)
{
    SelectEnvironmentProbe(0);
    EnvironmentProbeCount =
        Techniques::UsesEnvironmentTexture(FrameReflections) ? unsigned(global.LocalProbes.size()) : 0;
    if (EnvironmentProbeCount > Techniques::MaximumLocalReflectionProbes)
    {
        return Fail("Too many local reflection probes");
    }
    for (unsigned index = 0; index <= EnvironmentProbeCount; ++index)
    {
        SelectEnvironmentProbe(index);
        EnvironmentProbes[index].BackgroundUploaded = false;
        const Evans::Renderer::EnvironmentCaptureFrame& frame = index ? global.LocalProbes[index - 1] : global;
        if (frame.Background)
        {
            Evans::Renderer::EnvironmentCaptureFrame underlay = frame;
            underlay.Source = frame.Background;
            if (!ValidEnvironmentSource(underlay))
            {
                SelectEnvironmentProbe(0);
                return Fail("Invalid local probe sky underlay");
            }
        }
        if (!PrepareEnvironmentCapture(frame))
        {
            SelectEnvironmentProbe(0);
            return false;
        }
    }
    SelectEnvironmentProbe(0);
    for (unsigned index = EnvironmentProbeCount + 1; index < EnvironmentProbes.size(); ++index)
    {
        DestroyEnvironmentTargets(EnvironmentProbes[index].Targets);
        EnvironmentProbes[index] = {};
    }
    return true;
}
void FinishEnvironmentProbes(bool publish)
{
    EnvironmentFilterCache.Finish(publish);
    for (EnvironmentProbeStorage& probe : EnvironmentProbes)
    {
        probe.Cache.Finish(publish);
    }
}
void DestroyEnvironmentProbes()
{
    SelectEnvironmentProbe(0);
    for (EnvironmentProbeStorage& probe : EnvironmentProbes)
    {
        DestroyEnvironmentTargets(probe.Targets);
        probe = {};
    }
    EnvironmentProbeCount = 0;
    EnvironmentFilterCache.Invalidate();
}
