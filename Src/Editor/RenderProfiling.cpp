#include <type_traits>
#include <functional>
#include "Editor/RenderProfiling.h"
#include "Editor/RenderViewCatalog.h"
#include "Renderer/RayTracing/RayTracing.h"
#include "Renderer/ShaderCache.h"
#include "Editor/ContentRoot.hpp"
#include "Editor/ModuleAdapters.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

namespace Evans::Editor
{
    std::optional<int> RunShaderCacheCommand(const std::vector<std::string>& arguments)
    {
        if (arguments.size() < 2 || arguments[1] != "--compile-shaders")
        {
            return std::nullopt;
        }
        if (arguments.size() > 3)
        {
            std::cerr << "Usage: EvansEditor --compile-shaders [dx11|dx12|vulkan|opengles|metal|dxr]\n";
            return 2;
        }
        if (!Renderer::ShaderCache::Enabled())
        {
            std::cerr << "Shader cache is disabled by EVANS_SHADER_CACHE\n";
            return 2;
        }

#if defined(_WIN32)
        const std::vector<std::string> backends{"dx11", "dx12", "vulkan", "opengles", "dxr"};
#elif defined(__APPLE__)
        const std::vector<std::string> backends{"metal"};
#else
        const std::vector<std::string> backends;
#endif
        const std::string requested = arguments.size() == 3 ? arguments[2] : "all";
        if (requested != "all" &&
            std::find(backends.begin(), backends.end(), requested) == backends.end())
        {
            std::cerr << "Shader cache backend is unavailable on this host: " << requested << '\n';
            return 2;
        }
        if (backends.empty())
        {
            std::cerr << "No shader cache backend is available on this host\n";
            return 2;
        }
        std::cout << "shader cache directory=" << Renderer::ShaderCache::Directory() << '\n';

        struct Case
        {
            const char* Name;
            const char* Scene;
            const char* Pipeline;
            const char* Features;
        };
        // These use the production renderer so the cache keys match normal draws.
        const Case cases[]{
            {"forward", "teapot", "forward", "none"},
            {"deferred", "teapot", "deferred", "none"},
            {"forward plus", "teapot", "forward-plus", "none"},
            {"clustered", "teapot", "clustered", "none"},
            {"tiled", "teapot", "tiled", "none"},
            {"screen space GI", "teapot", "deferred", "gi=ssgi,+render-info,+gpu-timings"},
            {"voxel GI", "triangle", "deferred", "gi=voxel,debug=VoxelRadiance"},
            {"ray GI", "teapot", "hybrid", "gi=ray,+denoising,+render-info,+gpu-timings"},
            {"DDGI", "teapot", "deferred", "gi=ddgi,debug=DDGIProbeSpheres"},
            {"Lumen", "teapot", "deferred", "gi=lumen,+world-cache,+lumen-reflections,debug=LumenTraceSource"},
            {"Nanite", "teapot", "visibility", "+nanite,debug=NaniteClusters"},
            {"path tracing", "teapot", "path", "restir=gi,+denoising,debug=ReSTIRWeight"},
            {"baked probes", "sponza", "deferred", "gi=baked,debug=BakedProbeRadiance"},
            {"lightmaps", "sponza", "deferred", "gi=lightmaps,debug=LightmapCoverage"},
            {"area lights", "sponza", "deferred", "+area"},
            {"virtual textures", "sponza", "deferred", "+vt"},
            {"vegetation", "world", "visibility", "+nanite,debug=NaniteVegetation"},
            {"fur", "fur", "forward", "none"},
        };

        unsigned completed = 0;
        for (const std::string& backend : backends)
        {
            if (requested != "all" && requested != backend)
            {
                continue;
            }
            if (backend == "dxr")
            {
                const std::vector<std::string> profile{"EvansEditor", "--profile-render", backend,
                                                       "teapot", "1", "128", "96", "default", "none"};
                std::cout << "shader cache " << backend << ": path tracing\n" << std::flush;
                const int status = *RunRenderProfileCommand(profile);
                if (status != 0)
                {
                    std::cerr << "Shader cache compilation failed for " << backend << " path tracing\n";
                    return status;
                }
                ++completed;
                continue;
            }
            for (const Case& item : cases)
            {
                const std::vector<std::string> profile{"EvansEditor", "--profile-render", backend,
                                                       item.Scene, "1", "128", "96", item.Pipeline, item.Features};
                std::cout << "shader cache " << backend << ": " << item.Name << '\n' << std::flush;
                const int status = *RunRenderProfileCommand(profile);
                if (status != 0)
                {
                    std::cerr << "Shader cache compilation failed for " << backend << ' ' << item.Name << '\n';
                    return status;
                }
                ++completed;
            }
        }
        std::cout << "shader cache configurations completed=" << completed << '\n';
        return 0;
    }

    std::optional<int> RunRenderProfileCommand(const std::vector<std::string>& arguments)
    {
        if (arguments.size() < 2 || arguments[1] != "--profile-render")
        {
            return std::nullopt;
        }
        if (arguments.size() < 4 || arguments.size() > 10)
        {
            std::cerr
                << "Usage: EvansEditor --profile-render dx11|dx12|vulkan|opengles|metal|dxr "
                   "triangle|teapot|cornell|sponza|dragon|fur|world [frames=60] [width=1280] [height=720] "
                   "[default|forward|deferred|forward-plus|clustered|tiled|visibility|hybrid|path] [feature overrides: "
                   "shadows,outline,gi,ibl,denoising,area,vt,post,+denoising,+area,+vt,+nanite,+world-cache,"
                   "+lumen-reflections,gi=ssgi|baked|lightmaps|ray|voxel|lumen|ddgi,restir=di|gi|pt,view=VIEW,+render-"
                   "info,+gpu-timings] [image.ppm]\n";
            return 2;
        }
        try
        {
            struct TickWait
            {
#if defined(_WIN32)
                HANDLE Timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                                      TIMER_MODIFY_STATE | SYNCHRONIZE);
                ~TickWait()
                {
                    if (Timer)
                    {
                        CloseHandle(Timer);
                    }
                }
                void Wait()
                {
                    // Sleep(1) can round up to a 15.6 ms system tick and cap
                    // measured throughput independently of the renderer.
                    LARGE_INTEGER due;
                    due.QuadPart = -10000;
                    if (Timer && SetWaitableTimer(Timer, &due, 0, nullptr, nullptr, FALSE))
                    {
                        WaitForSingleObject(Timer, INFINITE);
                    }
                    else
                    {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
#else
                void Wait()
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
#endif
            } tickWait;
            constexpr unsigned WarmupFrames = 32;
            using Clock = std::chrono::steady_clock;
            const std::chrono::time_point<std::chrono::steady_clock> started = Clock::now();
            const std::add_pointer_t<double(std::chrono::duration<long long, std::ratio<1, 1000000000>>)> milliseconds =
                [](std::chrono::duration<long long, std::ratio<1, 1000000000>> duration)
            {
                return std::chrono::duration<double, std::milli>(duration).count();
            };
            const std::function<unsigned int(unsigned long long, unsigned int, unsigned int, unsigned int)> number =
                [&](std::size_t index, unsigned fallback, unsigned low, unsigned high)
            {
                if (arguments.size() <= index)
                {
                    return fallback;
                }
                std::size_t used = 0;
                const unsigned long value = std::stoul(arguments[index], &used);
                if (used != arguments[index].size() || value < low || value > high)
                {
                    throw std::runtime_error("Profile numeric argument is out of range");
                }
                return unsigned(value);
            };
            const unsigned frames = number(4, 60, 1, 10000), width = number(5, 1280, 64, 8192),
                           height = number(6, 720, 64, 8192);
            const std::pair<const char*, DemoId> demos[] = {
                {"triangle", DemoId::Triangle},     {"teapot", DemoId::UtahTeapot}, {"cornell", DemoId::CornellGI},
                {"sponza", DemoId::SponzaAtrium},
                {"dragon", DemoId::StanfordDragon}, {"fur", DemoId::FurCube},       {"world", DemoId::BigWorld}};
            Evans::Editor::DemoId demo = DemoId::Triangle;
            bool found = false;
            for (const std::pair<const char*, Evans::Editor::DemoId>& entry : demos)
            {
                if (arguments[3] == entry.first)
                {
                    demo = entry.second;
                    found = true;
                }
            }
            if (!found)
            {
                throw std::runtime_error("Unknown profiling scene");
            }
            EditorCore editor(ResolveContentRoot());
            // Readback provides a completion point without presenting a window.
            // Report this overhead explicitly instead of claiming interactive FPS.
            editor.SetGpuPresentation(false);
            editor.SetContinuousRendering(true);
            const std::string backend = "renderer." + arguments[2];
            RegisterModuleAdapters(editor);
            editor.SelectDemo(demo);
            editor.ResizeViewport(width, height);
            editor.SelectBackend(backend);
            found = false;
            for (const Evans::Editor::BackendDescriptor& entry : editor.Backends())
            {
                if (entry.Id == backend)
                {
                    found = true;
                }
            }
            if (!found)
            {
                throw std::runtime_error("Requested profiling backend is unavailable on this host");
            }
            if (editor.SelectedBackend() != backend)
            {
                throw std::runtime_error("Requested scene/backend combination is unsupported");
            }
            std::cout << std::fixed << std::setprecision(3) << "profile backend=" << backend
                      << " scene=" << arguments[3] << " size=" << width << 'x' << height << " frames=" << frames
                      << " readback=1 warmup=" << WarmupFrames << '\n'
                      << std::flush;
            bool configured = false, firstFrameReported = false;
            Techniques::RenderViewSettings debug;
            debug.GpuTimings = true;
            unsigned completed = 0;
            std::chrono::time_point<std::chrono::steady_clock> previousTick = Clock::now(),
                                                               previousFrame = previousTick, progress = previousTick;
            std::uint64_t revision = editor.ViewportRevision();
            std::vector<double> wall, gpu;
            while (completed < frames + WarmupFrames)
            {
                const std::chrono::time_point<std::chrono::steady_clock> now = Clock::now();
                if (now - started > std::chrono::minutes(20))
                {
                    throw std::runtime_error("Render profiling exceeded 20 minutes");
                }
                editor.Tick(std::min(float(std::chrono::duration<double>(now - previousTick).count()), 0.1f));
                previousTick = now;
                if (!editor.LastRenderError().empty())
                {
                    throw std::runtime_error(editor.LastRenderError());
                }
                if (!configured && !editor.IsDemoLoading() && editor.Scene().Demo == demo)
                {
                    Evans::Techniques::Settings settings = editor.Settings().Techniques;
                    if (arguments.size() > 7 && arguments[7] != "default")
                    {
                        const std::pair<const char*, Techniques::RenderingPipeline> pipelines[] = {
                            {"forward", Techniques::RenderingPipeline::Forward},
                            {"deferred", Techniques::RenderingPipeline::Deferred},
                            {"forward-plus", Techniques::RenderingPipeline::ForwardPlus},
                            {"clustered", Techniques::RenderingPipeline::ClusteredForward},
                            {"tiled", Techniques::RenderingPipeline::TiledDeferred},
                            {"visibility", Techniques::RenderingPipeline::VisibilityBuffer}, {"hybrid", Techniques::RenderingPipeline::Hybrid},
                            {"path", Techniques::RenderingPipeline::PathTracing}};
                        bool matched = false;
                        for (const std::pair<const char*, Evans::Techniques::RenderingPipeline>& entry : pipelines)
                        {
                            if (arguments[7] == entry.first)
                            {
                                settings.Pipeline = entry.second;
                                matched = true;
                            }
                        }
                        if (!matched)
                        {
                            throw std::runtime_error("Unknown profiling pipeline");
                        }
                    }
                    if (arguments.size() > 8)
                    {
                        std::istringstream features(arguments[8]);
                        std::string feature;
                        while (std::getline(features, feature, ','))
                        {
                            if (feature == "shadows")
                            {
                                editor.SetShadowsEnabled(false);
                            }
                            else if (feature == "outline")
                            {
                                editor.SetOutlineEnabled(false);
                            }
                            else if (feature == "gi")
                            {
                                settings.GlobalIllumination.Mode = Techniques::GlobalIlluminationMode::None;
                            }
                            else if (feature.rfind("gi=", 0) == 0)
                            {
                                using GI = Techniques::GlobalIlluminationMode;
                                const std::pair<const char*, GI> modes[]{{"ssgi", GI::ScreenSpace}, {"baked", GI::BakedProbes},
                                    {"lightmaps", GI::Lightmaps}, {"ray", GI::RayTraced}, {"voxel", GI::Voxel},
                                    {"lumen", GI::Lumen}, {"ddgi", GI::DDGI}, {"none", GI::None}};
                                const std::string name = feature.substr(3);
                                const std::pair<const char*, GI>* mode = std::find_if(std::begin(modes), std::end(modes),
                                    [&](const std::pair<const char*, GI>& entry) { return name == entry.first; });
                                if (mode == std::end(modes))
                                {
                                    throw std::runtime_error("Unknown GI mode: " + name);
                                }
                                settings.GlobalIllumination.Mode = mode->second;
                            }
                            else if (feature.rfind("debug=", 0) == 0 || feature.rfind("view=", 0) == 0)
                            {
                                const std::string name = feature.substr(feature[0] == 'v' ? 5 : 6);
                                // Keep old profiling invocations usable without a second view state.
                                if (name == "FrameInfo")
                                {
                                    debug.ShowRenderInfo = debug.GpuTimings = true;
                                    continue;
                                }
                                if (name == "None" || name == "Color")
                                {
                                    debug.View = Techniques::RenderBuffer::Color;
                                    debug.SpecularHistory = false;
                                    continue;
                                }
                                const RenderViewOption* option =
                                    std::find_if(std::begin(RenderViewOptions), std::end(RenderViewOptions),
                                                 [&](const RenderViewOption& item)
                                                 {
                                                     return name == item.Id || name == item.Label;
                                                 });
                                if (option == std::end(RenderViewOptions))
                                {
                                    std::string choices;
                                    for (const RenderViewOption& item : RenderViewOptions)
                                    {
                                        choices += std::string(" ") + item.Id;
                                    }
                                    throw std::runtime_error("Unknown Render View. Available views:" + choices);
                                }
                                debug.View = option->Buffer;
                                debug.SpecularHistory = option->Specular;
                            }
                            else if (feature == "+render-info" || feature == "render-info")
                            {
                                debug.ShowRenderInfo = feature[0] == '+';
                            }
                            else if (feature == "+gpu-timings" || feature == "gpu-timings")
                            {
                                debug.GpuTimings = feature[0] == '+';
                            }
                            else if (feature.rfind("restir=", 0) == 0)
                            {
                                const std::string name = feature.substr(7);
                                if (name == "di")
                                {
                                    settings.PathTracing.ReSTIR.Mode = Techniques::ReSTIRMode::Direct;
                                }
                                else if (name == "gi")
                                {
                                    settings.PathTracing.ReSTIR.Mode = Techniques::ReSTIRMode::Indirect;
                                }
                                else if (name == "pt")
                                {
                                    settings.PathTracing.ReSTIR.Mode = Techniques::ReSTIRMode::Path;
                                }
                                else
                                {
                                    throw std::runtime_error("Unknown ReSTIR mode: " + name);
                                }
                            }
                            else if (feature == "+world-cache")
                            {
                                settings.GlobalIllumination.Lumen.WorldCache.Enabled = true;
                            }
                            else if (feature == "+lumen-reflections")
                            {
                                settings.Reflections.Mode = Techniques::ReflectionMode::Lumen;
                            }
                            else if (feature == "+nanite")
                            {
                                settings.Nanite.Enabled = true;
                                settings.Pipeline = Techniques::RenderingPipeline::VisibilityBuffer;
                            }
                            else if (feature == "ibl")
                            {
                                settings.Reflections.Mode = Techniques::ReflectionMode::None;
                                settings.Reflections.Skybox = false;
                                settings.Reflections.DiffuseIBL = 0;
                            }
                            else if (feature == "denoising")
                            {
                                settings.Denoising.Enabled = false;
                            }
                            else if (feature == "area")
                            {
                                settings.AreaLights.Enabled = false;
                            }
                            else if (feature == "vt")
                            {
                                settings.VirtualTexturing.Enabled = false;
                            }
                            else if (feature == "post")
                            {
                                settings.PostProcessing = {};
                            }
                            else if (feature == "+denoising")
                            {
                                settings.Denoising.Enabled = true;
                            }
                            else if (feature == "+area")
                            {
                                settings.AreaLights.Enabled = true;
                                settings.Shading = Techniques::ShadingModel::PBR;
                                settings.PostProcessing.HDR.ToneMapping = Techniques::ToneMappingMode::ACESFitted;
                            }
                            else if (feature == "+vt")
                            {
                                settings.VirtualTexturing.Enabled = true;
                            }
                            else if (feature != "none")
                            {
                                throw std::runtime_error("Unknown profiling feature override: " + feature);
                            }
                        }
                    }
                    if (settings != editor.Settings().Techniques)
                    {
                        editor.SetTechniqueSettings(settings);
                    }
                    editor.SetRenderView(debug);
                    const Techniques::Backend api = Techniques::BackendFromId(backend);
                    settings = Techniques::ResolveSettings(editor.Settings().Techniques, api).Effective;
                    if (debug.View != Techniques::RenderBuffer::Color)
                    {
                        const auto selected = std::find_if(std::begin(RenderViewOptions), std::end(RenderViewOptions),
                                                           [&](const RenderViewOption& option)
                                                           {
                                                               return option.Buffer == debug.View &&
                                                                      option.Specular == debug.SpecularHistory;
                                                           });
                        if (selected == std::end(RenderViewOptions) ||
                            !HasRenderViewOutput(*selected, settings, api, editor.Settings().ShadowsEnabled))
                        {
                            throw std::runtime_error(
                                "The selected scene and algorithm do not produce this Render View");
                        }
                    }
                    configured = true;
                    revision = editor.ViewportRevision();
                    previousFrame = Clock::now();
                    std::cout << "configuration load_ms=" << milliseconds(previousFrame - started)
                              << " pipeline=" << unsigned(settings.Pipeline)
                              << " shading=" << unsigned(settings.Shading)
                              << " gi=" << unsigned(settings.GlobalIllumination.Mode)
                              << " shadows=" << editor.Settings().ShadowsEnabled
                              << " denoising=" << settings.Denoising.Enabled << " area=" << settings.AreaLights.Enabled
                              << " vt=" << settings.VirtualTexturing.Enabled << " decals=" << settings.Decals.Enabled
                              << " shading_rate=" << settings.ShadingRate.Enabled
                              << " local_probes=" << settings.Reflections.LocalProbeCount << '\n'
                              << std::flush;
                }
                if (configured && editor.ViewportRevision() != revision && editor.ViewportBackend() == backend &&
                    editor.ViewportImage().IsValid())
                {
                    const std::chrono::time_point<std::chrono::steady_clock> finished = Clock::now();
                    const Evans::Editor::GeometryStatistics& geometry = editor.ViewportGeometry();
                    revision = editor.ViewportRevision();
                    if (!firstFrameReported)
                    {
                        std::cout << "first_frame_ms=" << milliseconds(finished - started) << '\n';
                        firstFrameReported = true;
                    }
                    // Native atlas construction and cluster cooking continue on background workers.
                    // Color captures also need a published cache before temporal warm-up starts.
                    const auto preparing = [](const std::string& status)
                    {
                        return !status.empty() && status != "Idle" && status.rfind("Ready", 0) != 0 &&
                               status.rfind("Failed", 0) != 0 && status != "Loaded baked resource" &&
                               status != "Waiting for external bake";
                    };
                    const bool waiting =
                        (preparing(editor.ViewportLumenGIStatus()) || preparing(editor.ViewportVoxelGIStatus()) ||
                         preparing(editor.ViewportBakedLightingStatus()) ||
                         (Techniques::IsNaniteDebugView(debug.View) && !geometry.NaniteRasterExportCount &&
                          geometry.NaniteCookRequests != 0));
                    if (completed >= WarmupFrames && !waiting)
                    {
                        wall.push_back(milliseconds(finished - previousFrame));
                        if (geometry.GpuFrameTimingAvailable)
                        {
                            gpu.push_back(geometry.GpuFrameMilliseconds);
                        }
                        std::cout << "frame=" << (completed - WarmupFrames + 1) << " wall_ms=" << wall.back()
                                  << " gpu_ms="
                                  << (geometry.GpuFrameTimingAvailable ? geometry.GpuFrameMilliseconds : -1.0)
                                  << " draws=" << geometry.MeshDrawCalls << '\n';
                        if (debug.View != Techniques::RenderBuffer::Color || debug.ShowRenderInfo || debug.GpuTimings)
                        {
                            std::cout << "view=" << geometry.RenderDebugStatus << " nanite_exports="
                                      << geometry.NaniteRasterExportCount << " timing_frame=" << geometry.GpuStageFrame << '\n';
                            if (Techniques::IsNaniteDebugView(debug.View))
                            {
                                std::cout << "  Nanite meshes=" << geometry.NaniteMeshCount
                                          << " clusters=" << geometry.NaniteSelectedClusters
                                          << " root_pages=" << geometry.NaniteRootPages << '\n';
                            }
                            for (const std::pair<std::string, double>& stage : geometry.GpuStageTimes)
                            {
                                std::cout << "  " << stage.first << " gpu_ms=" << stage.second << '\n';
                            }
                        }
                    }
                    if (!waiting)
                    {
                        ++completed;
                    }
                    previousFrame = finished;
                    std::cout << std::flush;
                }
                if (configured && !editor.IsRendering() && !editor.IsDemoLoading() &&
                    !editor.ViewportImage().IsValid() && !editor.PendingPreparation().WaitingForPreviousFrame &&
                    editor.StatusText() != "Preparing fur...")
                {
                    throw std::runtime_error(editor.StatusText());
                }
                if (now - progress > std::chrono::seconds(5))
                {
                    std::cout << "progress elapsed_ms=" << milliseconds(now - started) << " completed=" << completed
                              << " status=" << editor.StatusText()
                              << " lumen=" << editor.ViewportLumenGIStatus() << " voxel=" << editor.ViewportVoxelGIStatus()
                              << " shader=" << editor.PendingPreparation().Shaders.Source << '\n'
                              << std::flush;
                    progress = now;
                }
                tickWait.Wait();
            }
            editor.SetContinuousRendering(false);
            const std::function<void(const char*, std::vector<double>)> report =
                [&](const char* label, std::vector<double> values)
            {
                if (values.empty())
                {
                    return;
                }
                std::sort(values.begin(), values.end());
                std::cout << label << " mean_ms=" << std::accumulate(values.begin(), values.end(), 0.0) / values.size()
                          << " median_ms=" << values[values.size() / 2]
                          << " p95_ms=" << values[std::min(values.size() - 1, std::size_t(values.size() * 0.95))]
                          << '\n';
            };
            if (arguments.size() > 9)
            {
                const Image& image = editor.ViewportImage();
                if (image.PixelsRGBA8.size() != std::size_t(image.Width) * image.Height * 4)
                {
                    throw std::runtime_error("The profiled frame has no readable color image");
                }
                RayTracing::Image capture(image.Width, image.Height);
                capture.GetPixelsRGBA8() = image.PixelsRGBA8;
                std::string error;
                if (!capture.SavePPM(arguments[9], &error))
                {
                    throw std::runtime_error(error);
                }
            }
            report("wall", wall);
            report("gpu", gpu);
            return 0;
        }
        catch (const std::exception& error)
        {
            std::cerr << "Render profiling: " << error.what() << '\n';
            return 1;
        }
    }
} // namespace Evans::Editor
