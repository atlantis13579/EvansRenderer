#include "Renderer/Renderer.h"
#include "Renderer/DebugImage.h"
#include "Renderer/DiagnosticBuffer.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Evans::Renderer
{
    namespace
    {
        using View = Techniques::RenderBuffer;

        const char* DiffusePath(const Techniques::Settings& settings, const FrameStatistics& stats)
        {
            if (stats.PathTracingPassCount)
            {
                if (!stats.ReservoirPassCount)
                {
                    return "Path tracing";
                }
                switch (settings.PathTracing.ReSTIR.Mode)
                {
                case Techniques::ReSTIRMode::Direct: return "Path tracing + ReSTIR DI";
                case Techniques::ReSTIRMode::Indirect: return "Path tracing + ReSTIR GI";
                case Techniques::ReSTIRMode::Path: return "Path tracing + ReSTIR PT";
                default: return "Path tracing";
                }
            }
            if (stats.GlobalIlluminationPassCount || stats.LightmapReceiverDrawCount)
            {
                switch (settings.GlobalIllumination.Mode)
                {
                case Techniques::GlobalIlluminationMode::ScreenSpace: return "SSGI";
                case Techniques::GlobalIlluminationMode::BakedProbes: return "Baked probes";
                case Techniques::GlobalIlluminationMode::Lightmaps: return "Lightmaps";
                case Techniques::GlobalIlluminationMode::Voxel: return "Voxel GI";
                case Techniques::GlobalIlluminationMode::DDGI: return "DDGI";
                case Techniques::GlobalIlluminationMode::RayTraced: return "Ray-traced GI";
                case Techniques::GlobalIlluminationMode::Lumen:
                    return stats.LumenHardwareRayCount ? "Lumen (hardware queries)" : "Lumen";
                default: break;
                }
            }
            return "Off";
        }

    }

    bool Renderer::CaptureDenoiserDebug(View view, DenoiserSignal signal)
    {
        FrameCapture& frame = m_LastFrameCapture;
        const unsigned width = frame.RenderWidth ? frame.RenderWidth : frame.Width;
        const unsigned height = frame.RenderHeight ? frame.RenderHeight : frame.Height;
        std::vector<unsigned> words;
        if (!m_RHI->ReadDenoiserDebug(signal, words) ||
            words.size() != std::size_t(width) * height * (sizeof(DenoiserPixel) / sizeof(unsigned)))
        {
            return false;
        }
        frame.DiagnosticPixels.resize(std::size_t(width) * height);
        for (std::size_t i = 0; i < frame.DiagnosticPixels.size(); ++i)
        {
            DenoiserPixel sample;
            std::memcpy(&sample, &words[i * sizeof(DenoiserPixel) / sizeof(unsigned)], sizeof(sample));
            const float count = sample.Radiance.W;
            const bool receiver = sample.Moments.W < 1.0f && count > 0.0f;
            const float reason = !receiver ? 2.0f : count < 1.0f ? std::round(count * 16.0f) : 0.0f;
            if (view == View::DenoiserVariance)
            {
                const float variance = sample.Moments.Z;
                frame.DiagnosticPixels[i] = {variance, variance, variance, 1};
            }
            else
            {
                frame.DiagnosticPixels[i] = sample.Radiance;
                frame.DiagnosticPixels[i].W = view == View::GIHistoryRejection ? reason :
                                              receiver ? std::max(count, 1.0f) : 0.0f;
            }
        }
        return true;
    }

    void Renderer::CaptureRenderDebug(const Techniques::Settings& settings)
    {
        if (m_RenderView.View == View::Color && !m_RenderView.ShowRenderInfo)
        {
            return;
        }
        FrameCapture& frame = m_LastFrameCapture;
        const View view = m_RenderView.View;
        frame.RenderDebugStatus = std::string("GI: ") + DiffusePath(settings, frame.Statistics);
        if (!frame.Statistics.GlobalIlluminationPassCount && !frame.Statistics.LightmapReceiverDrawCount &&
            !frame.Statistics.PathTracingPassCount)
        {
            if (!frame.LumenGIStatus.empty())
            {
                frame.RenderDebugStatus += " | Lumen: " + frame.LumenGIStatus;
            }
            if (!frame.VoxelGIStatus.empty())
            {
                frame.RenderDebugStatus += " | Voxel GI: " + frame.VoxelGIStatus;
            }
            if (!frame.BakedLightingStatus.empty())
            {
                frame.RenderDebugStatus += " | Baked lighting: " + frame.BakedLightingStatus;
            }
        }
        if (frame.Statistics.ReflectionPassCount > frame.Statistics.SkyboxPassCount)
        {
            switch (settings.Reflections.Mode)
            {
            case Techniques::ReflectionMode::ScreenSpace: frame.RenderDebugStatus += " | SSR"; break;
            case Techniques::ReflectionMode::RayTraced: frame.RenderDebugStatus += " | Ray-traced reflections"; break;
            case Techniques::ReflectionMode::Lumen: frame.RenderDebugStatus += " | Lumen reflections"; break;
            case Techniques::ReflectionMode::Cubemap: frame.RenderDebugStatus += " | Cubemap reflections"; break;
            case Techniques::ReflectionMode::LatitudeLongitude: frame.RenderDebugStatus += " | Environment reflections"; break;
            default: break;
            }
            if (settings.Reflections.Planar.Enabled)
            {
                frame.RenderDebugStatus += " | Planar reflections";
            }
        }
        if (view <= View::Motion)
        {
            return;
        }
        if (view == View::SceneColor || view == View::BeforeImageEffects)
        {
            const unsigned width = frame.DiagnosticWidth, height = frame.DiagnosticHeight;
            if (width && height && frame.DiagnosticPixels.size() == std::size_t(width) * height)
            {
                const bool hdr = view == View::SceneColor && Techniques::RequiresHDR(settings.PostProcessing.HDR);
                DisplayAtlas(frame, width, height, hdr,
                             [&](unsigned x, unsigned y)
                             {
                                 return frame.DiagnosticPixels[std::size_t(y) * width + x];
                             });
            }
            else
            {
                frame.RenderDebugStatus += " | Color stage unavailable this frame";
            }
            return;
        }
        if (view == View::ContactVisibility)
        {
            const unsigned width = frame.RenderWidth ? frame.RenderWidth : frame.Width;
            const unsigned height = frame.RenderHeight ? frame.RenderHeight : frame.Height;
            if (width && height && frame.ContactVisibility.size() == std::size_t(width) * height)
            {
                DisplayAtlas(frame, width, height, false, [&](unsigned x, unsigned y)
                {
                    const float value = frame.ContactVisibility[std::size_t(y) * width + x];
                    return Float4{value, value, value, 1};
                });
            }
            else
            {
                frame.RenderDebugStatus += " | Contact visibility unavailable this frame";
            }
            return;
        }
        if (view == View::VSMMoment0 || view == View::VSMMoment1)
        {
            if (frame.ShadowWidth && frame.ShadowHeight &&
                frame.ShadowMoments.size() == std::size_t(frame.ShadowWidth) * frame.ShadowHeight)
            {
                DisplayAtlas(frame, frame.ShadowWidth, frame.ShadowHeight, false, [&](unsigned x, unsigned y)
                {
                    const Float2 moments = frame.ShadowMoments[std::size_t(y) * frame.ShadowWidth + x];
                    const float value = view == View::VSMMoment0 ? moments.X : moments.Y;
                    return Float4{value, value, value, 1};
                });
            }
            else
            {
                frame.RenderDebugStatus += " | Filtered VSM moments unavailable this frame";
            }
            return;
        }
        if (Techniques::IsHDRStageDebugView(view) || view == View::MotionTileMax ||
            view == View::MotionNeighborMax || view == View::VolumetricAtlas || view == View::LightShaftMask ||
            view == View::WeightedAccumulation || view == View::DepthPeelingAccumulation)
        {
            const unsigned width = frame.DiagnosticWidth, height = frame.DiagnosticHeight;
            if (width && height && frame.DiagnosticPixels.size() == std::size_t(width) * height)
            {
                const bool motion = view == View::MotionTileMax || view == View::MotionNeighborMax;
                const bool mask = view == View::LightShaftMask;
                const float radius = std::max(1.0f, settings.PostProcessing.MotionBlur.MaxRadiusPixels);
                DisplayAtlas(frame, width, height, !motion && !mask, [&](unsigned x, unsigned y)
                {
                    const Float4 sample = frame.DiagnosticPixels[std::size_t(y) * width + x];
                    return motion ? Float4{sample.X / (2 * radius) + 0.5f,
                                           sample.Y / (2 * radius) + 0.5f, 0.5f, 1} :
                           mask ? Float4{sample.X, sample.X, sample.X, 1} : sample;
                });
            }
            else
            {
                frame.RenderDebugStatus += " | Selected stage unavailable this frame";
            }
            return;
        }
        if (Techniques::IsSceneDeltaDebugView(view) || Techniques::IsHDRDeltaDebugView(view))
        {
            const unsigned width = frame.RenderWidth ? frame.RenderWidth : frame.Width;
            const unsigned height = frame.RenderHeight ? frame.RenderHeight : frame.Height;
            if (width && height && frame.DiagnosticPixels.size() == std::size_t(width) * height)
            {
                frame.RenderDebugStatus += " | Absolute linear HDR change";
                DisplayAtlas(frame, width, height, true, [&](unsigned x, unsigned y)
                {
                    const Float4 sample = frame.DiagnosticPixels[std::size_t(y) * width + x];
                    return Float4{std::fabs(sample.X), std::fabs(sample.Y), std::fabs(sample.Z), 1};
                });
            }
            else
            {
                frame.RenderDebugStatus += " | Selected stage unavailable this frame";
            }
            return;
        }
        if (view == View::AOEstimate || view == View::AOHorizontal ||
            view == View::ReflectionTrace || view == View::PlanarReflectionLookup ||
            view == View::DepthOfFieldGather || view == View::MotionBlurGather ||
            view == View::SubsurfaceSource || view == View::SubsurfaceHorizontal || view == View::SubsurfaceVertical)
        {
            const unsigned width = frame.RenderWidth ? frame.RenderWidth : frame.Width;
            const unsigned height = frame.RenderHeight ? frame.RenderHeight : frame.Height;
            if (width && height && frame.DiagnosticPixels.size() == std::size_t(width) * height)
            {
                const bool occlusion = view == View::AOEstimate || view == View::AOHorizontal;
                DisplayAtlas(frame, width, height, !occlusion, [&](unsigned x, unsigned y)
                {
                    const Float4 sample = frame.DiagnosticPixels[std::size_t(y) * width + x];
                    return occlusion ? Float4{sample.X, sample.X, sample.X, 1} : sample;
                });
            }
            else
            {
                frame.RenderDebugStatus += " | Selected stage unavailable this frame";
            }
            return;
        }
        if (Techniques::IsNaniteDebugView(view))
        {
            if (!CaptureNaniteDebug(view))
            {
                frame.RenderDebugStatus += " | Nanite raster unavailable this frame";
            }
            return;
        }
        if (view >= View::LumenCardAlbedo && view <= View::LumenWorldDistance)
        {
            const bool produced = view >= View::LumenWorldRadiance ? CaptureLumenWorldDebug(view) : CaptureLumenAtlasDebug(view);
            if (!produced)
            {
                frame.RenderDebugStatus += " | Published Lumen cache unavailable this frame";
            }
            return;
        }
        if ((view >= View::LumenSurfaceCoverage && view <= View::LumenProbeIrradiance) ||
            (view == View::GIRaw && !frame.Statistics.PathTracingPassCount && Techniques::UsesLumen(settings.GlobalIllumination)))
        {
            const bool scene = view >= View::LumenSurfaceCoverage && view <= View::LumenCardId;
            const bool produced = scene ? CaptureLumenSceneDebug(view) : CaptureLumenProbeDebug(view);
            if (!produced)
            {
                frame.RenderDebugStatus += " | Lumen debug data unavailable this frame";
            }
            return;
        }
        const unsigned width = frame.RenderWidth ? frame.RenderWidth : frame.Width;
        const unsigned height = frame.RenderHeight ? frame.RenderHeight : frame.Height;
        if (view >= View::ReSTIRWeight && view <= View::ReSTIRTarget)
        {
            if (!frame.Statistics.ReservoirPassCount || frame.DiagnosticPixels.size() != std::size_t(width) * height)
            {
                frame.RenderDebugStatus += " | No ReSTIR reservoir published this frame";
                return;
            }
            DisplayAtlas(frame, width, height, true, [&](unsigned x, unsigned y)
            {
                const Float4 reservoir = frame.DiagnosticPixels[std::size_t(y) * width + x];
                const float value = view == View::ReSTIRSamples ? std::log2(1.0f + reservoir.Z) :
                                    view == View::ReSTIRWeight ? reservoir.Y : reservoir.W;
                return Float4{value, value, value, 1};
            });
            return;
        }
        if (view == View::GIRaw && frame.Statistics.PathTracingPassCount)
        {
            frame.RenderDebugStatus += " | New path samples " + std::to_string(frame.DiagnosticBatchSamples);
        }
        const bool specularHistory =
            m_RenderView.SpecularHistory && Techniques::UsesLumenReflections(settings.Reflections);
        const bool inspectHistory = view == View::GITemporal || view == View::GIHistoryLength ||
                                    view == View::GIHistoryRejection || view == View::DenoiserVariance;
        DenoiserSignal signal = DenoiserSignal::Count;
        if (inspectHistory && settings.Denoising.Enabled)
        {
            if (frame.Statistics.PathTracingPassCount)
            {
                signal = DenoiserSignal::PathTracing;
            }
            else if (m_RenderView.SpecularHistory && !specularHistory)
            {
                if (frame.Statistics.HybridRenderingPassCount)
                {
                    signal = DenoiserSignal::Hybrid;
                }
                else if (settings.Reflections.Mode == Techniques::ReflectionMode::RayTraced)
                {
                    signal = DenoiserSignal::Specular;
                }
            }
            else if (!specularHistory && Techniques::UsesRayTracedGI(settings.GlobalIllumination) &&
                     !Techniques::UsesDDGI(settings.GlobalIllumination))
            {
                signal = DenoiserSignal::Diffuse;
            }
        }
        if (signal != DenoiserSignal::Count)
        {
            if (!CaptureDenoiserDebug(view, signal))
            {
                frame.RenderDebugStatus += " | Denoiser history unavailable this frame";
                return;
            }
            frame.RenderDebugStatus += signal == DenoiserSignal::PathTracing ? " | Path denoiser" :
                signal == DenoiserSignal::Diffuse ? " | Diffuse denoiser" : " | Specular denoiser";
        }
        else if (!frame.Statistics.PathTracingPassCount && inspectHistory && view != View::DenoiserVariance &&
                 (specularHistory || Techniques::UsesLumen(settings.GlobalIllumination)))
        {
            std::vector<unsigned> history;
            if (!m_RHI->ReadLumenHistoryDebug(specularHistory, history) ||
                history.size() != std::size_t(width) * height * 4)
            {
                frame.RenderDebugStatus += " | Lumen temporal history unavailable this frame";
                return;
            }
            frame.RenderDebugStatus += specularHistory ? " | Specular history" : " | Diffuse history";
            frame.DiagnosticPixels.resize(history.size() / 4);
            for (std::size_t i = 0; i < frame.DiagnosticPixels.size(); ++i)
            {
                const unsigned rg = history[4 * i], bc = history[4 * i + 1];
                const float count = DiagnosticHalf(std::uint16_t(bc >> 16));
                const float reason = count < 0 ? -count : count == 0 ? 2.0f : count < 1 ? 8.0f : 0.0f;
                frame.DiagnosticPixels[i] = {DiagnosticHalf(std::uint16_t(rg)), DiagnosticHalf(std::uint16_t(rg >> 16)),
                    DiagnosticHalf(std::uint16_t(bc)), view == View::GIHistoryRejection ? reason : count < 0 ? 1.0f : count};
            }
        }
        if (!frame.Statistics.PathTracingPassCount && Techniques::UsesDDGI(settings.GlobalIllumination) &&
            (view == View::GIRaw || (view >= View::DDGIProbeSpheres && view <= View::DDGIMeanSquaredDistance)))
        {
            if (!CaptureDDGIDebug(view, settings.GlobalIllumination.DDGI))
            {
                frame.RenderDebugStatus += " | DDGI probe data unavailable this frame";
            }
            return;
        }
        if (((view >= View::IndirectDiffuse && view <= View::GIHistoryRejection) || view == View::IndirectSpecular ||
             view == View::DenoiserVariance) &&
            width && height &&
            frame.DiagnosticPixels.size() == std::size_t(width) * height)
        {
            const bool color = view != View::GIHistoryLength && view != View::GIHistoryRejection;
            float maximumHistory = 32;
            if (signal != DenoiserSignal::Count)
            {
                maximumHistory = float(settings.Denoising.MaximumFrames);
            }
            else if (specularHistory || Techniques::UsesLumen(settings.GlobalIllumination))
            {
                maximumHistory = float(specularHistory ? settings.Reflections.Lumen.Temporal.MaximumFrames :
                                                         settings.GlobalIllumination.Lumen.Temporal.MaximumFrames);
            }
            const float historyScale = 1.0f / std::log2(1 + std::max(maximumHistory, 1.0f));
            const float intensity = view == View::IndirectDiffuse && Techniques::UsesScreenSpaceGI(settings.GlobalIllumination)
                ? settings.GlobalIllumination.Intensity : 1;
            DisplayAtlas(frame, width, height, color, [&](unsigned x, unsigned y)
            {
                const Float4 sample = frame.DiagnosticPixels[std::size_t(y) * width + x];
                if (view == View::GIHistoryRejection)
                {
                    constexpr Float4 palette[]{{0, 1, 0, 1}, {0.4f, 0.4f, 0.4f, 1}, {0, 0, 0, 1}, {1, 1, 0, 1},
                                               {0, 0.35f, 1, 1}, {1, 0, 0, 1}, {1, 0, 1, 1}, {1, 1, 1, 1},
                                               {1, 0.45f, 0, 1}};
                    return palette[std::clamp(int(sample.W), 0, 8)];
                }
                if (view == View::GIHistoryLength)
                {
                    const float length = std::log2(1 + std::max(0.0f, sample.W)) * historyScale;
                    return Float4{length, length, length, 1};
                }
                return Float4{sample.X * intensity, sample.Y * intensity, sample.Z * intensity, 1};
            });
            return;
        }

        if ((view == View::VoxelRadiance || view == View::VoxelOpacity) &&
            Techniques::UsesVoxelGI(settings.GlobalIllumination) && m_VoxelStatus.Current())
        {
            const VoxelRadianceVolume& volume = *m_VoxelStatus.Published->Radiance;
            const unsigned mip = std::min(m_RenderView.Mip, volume.MipCount - 1);
            const VoxelMipLevel& level = volume.Levels[mip];
            const unsigned side = level.Dimension;
            const unsigned slice = unsigned(std::lround(std::clamp(m_RenderView.Slice, 0.0f, 1.0f) * (side - 1)));
            const unsigned offset = level.Offset + std::min(m_RenderView.Face, 5u) * level.FaceStride;
            frame.RenderDebugStatus += " | mip " + std::to_string(mip) + ", Z " + std::to_string(slice) +
                                       " / " + std::to_string(side - 1);
            DisplayAtlas(frame, side, side, view == View::VoxelRadiance, [&](unsigned x, unsigned y)
            {
                const Float4 rgba = volume.Texels[offset + x + side * ((side - 1 - y) + side * slice)];
                return view == View::VoxelOpacity ? Float4{rgba.W, rgba.W, rgba.W, 1} : rgba;
            });
            return;
        }
        if ((view == View::LightmapFront || view == View::LightmapBack || view == View::LightmapCoverage) &&
            Techniques::UsesLightmaps(settings.GlobalIllumination) && m_LightmapStatus.Current())
        {
            const BakedLightmap& map = *m_LightmapStatus.Published->Irradiance;
            const unsigned side = map.Atlas->Settings.Resolution;
            const std::size_t count = std::size_t(side) * side;
            const std::vector<Float4>& irradiance = view == View::LightmapBack ? map.BackIrradiance : map.FrontIrradiance;
            if (view == View::LightmapCoverage ? map.TexelKinds.size() == count : irradiance.size() == count)
            {
                DisplayAtlas(frame, side, side, view != View::LightmapCoverage, [&](unsigned x, unsigned y)
                {
                    const std::size_t index = std::size_t(y) * side + x;
                    if (view != View::LightmapCoverage)
                    {
                        return irradiance[index];
                    }
                    switch (map.TexelKinds[index])
                    {
                    case LightmapTexelKind::Surface: return Float4{0, 1, 0, 1};
                    case LightmapTexelKind::Gutter: return Float4{0, 0.4f, 1, 1};
                    default: return Float4{};
                    }
                });
                return;
            }
        }
        if ((view == View::BakedProbeRadiance || view == View::BakedProbeDistance) &&
            Techniques::UsesBakedProbes(settings.GlobalIllumination) && m_BakedProbes.Samples())
        {
            const BakedProbeSamples& probes = *m_BakedProbes.Samples();
            DisplayAtlas(frame, probes.Settings.RayCount, probes.ProbeCount(), view == View::BakedProbeRadiance,
                         [&](unsigned ray, unsigned probe)
            {
                const Float4 value = probes.Texels[std::size_t(probe + 1) * probes.Width() + ray + 1];
                const float distance = value.W / probes.Settings.MaximumDistance;
                return view == View::BakedProbeRadiance ? value : Float4{distance, distance, distance, 1};
            });
            return;
        }
        frame.RenderDebugStatus += " | Selected output unavailable this frame";
    }
}
