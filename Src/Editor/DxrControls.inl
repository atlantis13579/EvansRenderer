#include <functional>
void DrawDxrTransportControls(EditorCore& editor)
{
    using namespace Techniques;
    Evans::Techniques::Settings requested = editor.Settings().Techniques;
    bool changed = false;
    ControlSections sections;
    sections.Next("Rendering");
    if (DrawBackendControls(editor))
    {
        return;
    }
    DrawRenderViewControls(editor);
    imguiLabel("DirectX Raytracing");
    const std::function<void(const char*, bool&)> toggle = [&](const char* name, bool& value)
    {
        if (imguiCheck(name, value))
        {
            value = !value;
            changed = true;
        }
    };
    const std::function<void(const char*, unsigned int&, unsigned int, unsigned int)> count =
        [&](const char* name, std::uint32_t& value, unsigned low, unsigned high)
    {
        float input = float(value);
        if (imguiSlider(name, &input, float(low), float(high), 1))
        {
            value = unsigned(input);
            changed = true;
        }
    };
    Evans::Techniques::PathTracingSettings& path = requested.PathTracing;
    const char* modes[]{"Path tracing", "DDGI diffuse transport"};
    int mode = UsesDDGI(requested.GlobalIllumination) ? 1 : 0;
    if (imguiCombo("Light transport", &mode, modes, 2))
    {
        requested.GlobalIllumination.Mode = mode ? GlobalIlluminationMode::DDGI : GlobalIlluminationMode::None;
        changed = true;
    }
    const char* materials[]{"GGX + diffuse", "Lambertian"};
    int material = int(path.Material);
    if (imguiCombo("Path material", &material, materials, 2))
    {
        path.Material = PathMaterial(material);
        changed = true;
    }
    count("Paths per frame", path.SamplesPerFrame, 1, MaximumPathsPerFrame);
    if (!mode)
    {
        count("Maximum path depth", path.MaximumDepth, 1, MaximumPathDepth);
        toggle("Accumulate samples", path.Accumulate);
        if (path.Accumulate)
        {
            count("Sample budget", path.AccumulationLimit, 1, MaximumAccumulatedPaths);
        }
    }
    changed |= imguiSlider("Ray distance (world)", &path.MaximumDistance, 0.01f, 10000, 0.01f);
    changed |= imguiSlider("Ray bias (world)", &path.NormalBias, 0, 1, 0.001f);
    if (imguiButton("New path sequence"))
    {
        ++path.Seed;
        changed = true;
    }
    imguiLabel(("Committed samples: " + std::to_string(editor.ViewportPathTracingSamples())).c_str());
    if (imguiCheck("Ray shadows", editor.Settings().ShadowsEnabled))
    {
        editor.SetShadowsEnabled(!editor.Settings().ShadowsEnabled);
    }
    if (imguiButton("Add point light"))
    {
        editor.AddLocalLight(LightType::Point);
    }
    if (imguiButton("Add spot light"))
    {
        editor.AddLocalLight(LightType::Spot);
    }
    if (imguiButton("Add area light"))
    {
        editor.AddLocalLight(LightType::Area);
    }

    sections.Next("Reservoir sampling");
    Evans::Techniques::ReSTIRSettings& reservoir = path.ReSTIR;
    const char* reservoirModes[]{"Off", "ReSTIR DI", "ReSTIR GI", "ReSTIR PT"};
    int reservoirMode = int(reservoir.Mode);
    if (imguiCombo("Reservoir mode", &reservoirMode, reservoirModes, 4))
    {
        reservoir.Mode = ReSTIRMode(reservoirMode);
        changed = true;
    }
    if (reservoir.Mode != ReSTIRMode::Disabled)
    {
        count("Reservoir candidates", reservoir.Candidates, 1, 32);
        count("Reservoir neighbors", reservoir.SpatialNeighbors, 0, 8);
        count("Reservoir history", reservoir.HistoryLimit, 1, 256);
        changed |= imguiSlider("Reservoir radius", &reservoir.SpatialRadius, 1, 64, 1);
        toggle("Temporal reservoir reuse", reservoir.Temporal);
    }

    sections.Next("Materials");
    toggle("Texture mapping", requested.TextureMapping);
    toggle("Normal mapping", requested.NormalMapping);
    toggle("Alpha testing", requested.AlphaTesting);
    changed |= imguiSlider("Roughness", &requested.Roughness, 0.045f, 1, 0.01f);
    changed |= imguiSlider("Metallic", &requested.Metallic, 0, 1, 0.01f);
    if (path.Material == PathMaterial::GGX)
    {
        static bool lobesExpanded = false;
        if (imguiCollapse("PBR surface lobes", "", lobesExpanded))
        {
            lobesExpanded = !lobesExpanded;
        }
        if (lobesExpanded)
        {
            imguiIndent();
            Evans::Techniques::SurfaceLobesSettings& lobes = requested.SurfaceLobes;
            changed |= imguiSlider("Clearcoat", &lobes.Clearcoat, 0, 1, 0.01f);
            changed |= imguiSlider("Coat roughness", &lobes.ClearcoatRoughness, 0.03f, 1, 0.01f);
            changed |= imguiSlider("Cloth sheen", &lobes.Sheen, 0, 1, 0.01f);
            changed |= imguiSlider("Sheen roughness", &lobes.SheenRoughness, 0.07f, 1, 0.01f);
            changed |= imguiSlider("Sheen tint", &lobes.SheenTint, 0, 1, 0.01f);
            changed |= imguiSlider("BRDF anisotropy", &lobes.Anisotropy, -0.95f, 0.95f, 0.01f);
            changed |= imguiSlider("Anisotropy rotation", &lobes.AnisotropyRotation, -3.14159f, 3.14159f, 0.01f);
            imguiUnindent();
        }
    }
    changed |= imguiSlider("Glass index of refraction", &requested.Refraction.MaterialIOR, 1, 4, 0.01f);

    if (mode)
    {
        sections.Next("DDGI probes");
        Evans::Techniques::DDGISettings& probes = requested.GlobalIllumination.DDGI;
        changed |= imguiSlider("Indirect intensity", &requested.GlobalIllumination.Intensity, 0, 4, 0.01f);
        const char* axes[]{"X", "Y", "Z"};
        for (unsigned i = 0; i < 3; ++i)
        {
            changed |=
                imguiSlider((std::string("Probe center ") + axes[i]).c_str(), &probes.Center[i], -100, 100, 0.1f);
            changed |=
                imguiSlider((std::string("Probe spacing ") + axes[i]).c_str(), &probes.Spacing[i], 0.01f, 20, 0.01f);
        }
        count("Probe count X", probes.CountX, 2, 32);
        count("Probe count Y", probes.CountY, 2, 8);
        count("Probe count Z", probes.CountZ, 2, 32);
        count("Rays per probe", probes.RaysPerProbe, 64, 256);
        count("Probes updated per frame", probes.ProbesPerFrame, 1,
              std::min(2048u, probes.CountX * probes.CountY * probes.CountZ));
        changed |= imguiSlider("Probe hysteresis", &probes.Hysteresis, 0, 0.99f, 0.01f);
        changed |= imguiSlider("Visibility moment exponent", &probes.DistanceExponent, 1, 128, 1);
        changed |= imguiSlider("Probe view bias", &probes.ViewBias, 0, 1, 0.001f);
        changed |= imguiSlider("Probe backface threshold", &probes.BackfaceThreshold, 0.01f, 0.9f, 0.01f);
        changed |= imguiSlider("Probe surface clearance", &probes.MinimumFrontfaceDistance, 0, 1, 0.01f);
        toggle("Probe relocation", probes.Relocation);
    }
    sections.Next("Ray denoising");
    Evans::Techniques::DenoisingSettings& denoising = requested.Denoising;
    toggle("Spatiotemporal denoising", denoising.Enabled);
    if (denoising.Enabled)
    {
        count("Atrous iterations", denoising.Iterations, 1, 5);
        count("Maximum history frames", denoising.MaximumFrames, 1, 64);
        changed |= imguiSlider("History weight", &denoising.HistoryWeight, 0, 0.98f, 0.01f);
        changed |= imguiSlider("Depth rejection", &denoising.DepthTolerance, 0.0001f, 0.1f, 0.0001f);
        changed |= imguiSlider("Normal rejection", &denoising.NormalThreshold, 0, 1, 0.01f);
        changed |= imguiSlider("Luminance sigma", &denoising.LuminanceSigma, 0.1f, 16, 0.1f);
    }
    sections.Next("Miscellaneous");
    DrawRenderMiscControls(editor);
    sections.End();
    if (changed)
    {
        requested.Pipeline = RenderingPipeline::PathTracing;
        requested.Shading = ShadingModel::PBR;
        editor.SetTechniqueSettings(requested);
    }
}
