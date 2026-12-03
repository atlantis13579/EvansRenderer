#pragma once

#include "Techniques/RenderBuffer.h"
#include "Techniques/TechniqueCatalog.h"
#include <string>
#include <vector>

namespace Evans::Editor
{
    struct Image;
    struct GeometryStatistics;
    void DrawRenderDebugOverlay(Image& image, const GeometryStatistics& geometry,
                                const Techniques::RenderViewSettings& debug, float fps);

    std::vector<std::string> RenderOverlayLines(const GeometryStatistics& geometry,
                                                const Techniques::RenderViewSettings& view, float fps);

    struct RenderViewOption
    {
        Techniques::RenderBuffer Buffer;
        const char* Id;
        const char* Label;
        const char* Group;
        bool Specular = false;
    };

    inline constexpr RenderViewOption RenderViewOptions[]{
        {Techniques::RenderBuffer::Color, "FinalColor", "Final Color", "Basic Buffers"},
        {Techniques::RenderBuffer::Depth, "Depth", "Depth", "Basic Buffers"},
        {Techniques::RenderBuffer::AmbientOcclusion, "AmbientOcclusion", "AO / SSAO", "Basic Buffers"},
        {Techniques::RenderBuffer::SceneColor, "SceneColor", "Scene Color", "Basic Buffers"},
        {Techniques::RenderBuffer::BeforeImageEffects, "BeforeImageEffects", "Before Image Effects", "Basic Buffers"},
        {Techniques::RenderBuffer::Shadow, "Shadow", "Shadow map", "Shadows"},
        {Techniques::RenderBuffer::Cascade0, "Cascade0", "Shadow cascade 1", "Shadows"},
        {Techniques::RenderBuffer::Cascade1, "Cascade1", "Shadow cascade 2", "Shadows"},
        {Techniques::RenderBuffer::Cascade2, "Cascade2", "Shadow cascade 3", "Shadows"},
        {Techniques::RenderBuffer::Cascade3, "Cascade3", "Shadow cascade 4", "Shadows"},
        {Techniques::RenderBuffer::Albedo, "Albedo", "Albedo", "Basic Buffers"},
        {Techniques::RenderBuffer::Normal, "Normal", "World normals", "Basic Buffers"},
        {Techniques::RenderBuffer::Roughness, "Roughness", "Roughness", "Basic Buffers"},
        {Techniques::RenderBuffer::Metallic, "Metallic", "Metallic", "Basic Buffers"},
        {Techniques::RenderBuffer::Emission, "Emission", "Emission", "Basic Buffers"},
        {Techniques::RenderBuffer::Motion, "Motion", "Motion vectors", "Basic Buffers"},
        {Techniques::RenderBuffer::GITemporal, "SpecularTemporal", "Specular temporal resolve", "Reflections", true},
        {Techniques::RenderBuffer::GIHistoryLength, "SpecularHistoryLength", "Specular history length", "Reflections",
         true},
        {Techniques::RenderBuffer::GIHistoryRejection, "SpecularHistoryRejection", "Specular history rejection",
         "Reflections", true},
        {Techniques::RenderBuffer::DenoiserVariance, "SpecularVariance", "Specular denoiser variance", "Reflections",
         true},
        {Techniques::RenderBuffer::IndirectDiffuse, "IndirectDiffuse", "Indirect Diffuse", "GI"},
        {Techniques::RenderBuffer::IndirectSpecular, "IndirectSpecular", "Indirect Specular", "Reflections"},
        {Techniques::RenderBuffer::AOEstimate, "AOEstimate", "AO raw estimate", "Basic Buffers"},
        {Techniques::RenderBuffer::AOHorizontal, "AOHorizontal", "AO horizontal filter", "Basic Buffers"},
        {Techniques::RenderBuffer::ReflectionTrace, "ReflectionTrace", "Reflection raw trace or lookup", "Reflections"},
        {Techniques::RenderBuffer::PlanarReflectionLookup, "PlanarReflectionLookup", "Planar reflection lookup",
         "Reflections"},
        {Techniques::RenderBuffer::DepthOfFieldGather, "DepthOfFieldGather", "Depth of field gather",
         "Post Processing"},
        {Techniques::RenderBuffer::MotionBlurGather, "MotionBlurGather", "Motion blur gather", "Post Processing"},
        {Techniques::RenderBuffer::MotionTileMax, "MotionTileMax", "Motion blur tile maximum", "Post Processing"},
        {Techniques::RenderBuffer::MotionNeighborMax, "MotionNeighborMax", "Motion blur neighbor maximum",
         "Post Processing"},
        {Techniques::RenderBuffer::SubsurfaceSource, "SubsurfaceSource", "Subsurface direct diffuse", "Basic Buffers"},
        {Techniques::RenderBuffer::SubsurfaceHorizontal, "SubsurfaceHorizontal", "Subsurface horizontal filter",
         "Basic Buffers"},
        {Techniques::RenderBuffer::SubsurfaceVertical, "SubsurfaceVertical", "Subsurface vertical filter",
         "Basic Buffers"},
        {Techniques::RenderBuffer::VolumetricAtlas, "VolumetricAtlas", "Integrated volume lighting atlas",
         "Basic Buffers"},
        {Techniques::RenderBuffer::LightShaftMask, "LightShaftMask", "Light shaft occlusion mask", "Basic Buffers"},
        {Techniques::RenderBuffer::WeightedAccumulation, "WeightedAccumulation", "Weighted transparency radiance sum",
         "Basic Buffers"},
        {Techniques::RenderBuffer::DepthPeelingAccumulation, "DepthPeelingAccumulation",
         "Depth peeling accumulated layers", "Basic Buffers"},
        {Techniques::RenderBuffer::VSMMoment0, "VSMMoment0", "VSM filtered moment 0", "Shadows"},
        {Techniques::RenderBuffer::VSMMoment1, "VSMMoment1", "VSM filtered moment 1", "Shadows"},
        {Techniques::RenderBuffer::ContactVisibility, "ContactVisibility", "Contact shadow visibility (sample 0)",
         "Shadows"},
        {Techniques::RenderBuffer::BloomContribution, "BloomContribution", "Bloom HDR contribution", "Post Processing"},
        {Techniques::RenderBuffer::BloomExtract, "BloomExtract", "Bloom threshold extraction", "Post Processing"},
        {Techniques::RenderBuffer::BloomBlurHorizontal, "BloomBlurHorizontal", "Bloom horizontal filter",
         "Post Processing"},
        {Techniques::RenderBuffer::BloomBlurVertical, "BloomBlurVertical", "Bloom vertical filter", "Post Processing"},
        {Techniques::RenderBuffer::FlareContribution, "FlareContribution", "Lens flare HDR contribution",
         "Post Processing"},
        {Techniques::RenderBuffer::FlareExtract, "FlareExtract", "Lens flare threshold extraction", "Post Processing"},
        {Techniques::RenderBuffer::FlareFeatures, "FlareFeatures", "Lens flare ghost and halo features",
         "Post Processing"},
        {Techniques::RenderBuffer::FlareBlurHorizontal, "FlareBlurHorizontal", "Lens flare horizontal filter",
         "Post Processing"},
        {Techniques::RenderBuffer::FlareBlurVertical, "FlareBlurVertical", "Lens flare vertical filter",
         "Post Processing"},
        {Techniques::RenderBuffer::ColorGradingChange, "ColorGradingChange", "Color grading HDR change",
         "Post Processing"},
        {Techniques::RenderBuffer::SubsurfaceContribution, "SubsurfaceContribution", "Subsurface HDR change",
         "Basic Buffers"},
        {Techniques::RenderBuffer::VolumetricContribution, "VolumetricContribution", "Volume HDR change",
         "Basic Buffers"},
        {Techniques::RenderBuffer::LightShaftContribution, "LightShaftContribution", "Light shaft HDR change",
         "Basic Buffers"},
        {Techniques::RenderBuffer::TemporalAAChange, "TemporalAAChange", "TAA HDR change", "Post Processing"},
        {Techniques::RenderBuffer::MotionBlurChange, "MotionBlurChange", "Motion blur HDR change", "Post Processing"},
        {Techniques::RenderBuffer::DepthOfFieldChange, "DepthOfFieldChange", "Depth of field HDR change",
         "Post Processing"},
        {Techniques::RenderBuffer::RefractionContribution, "RefractionContribution", "Refraction HDR change",
         "Reflections"},
        {Techniques::RenderBuffer::GIRaw, "GIRaw", "GI raw estimate", "GI"},
        {Techniques::RenderBuffer::GIFiltered, "GIFiltered", "GI spatial filter", "GI"},
        {Techniques::RenderBuffer::GITemporal, "GITemporal", "GI temporal resolve", "GI"},
        {Techniques::RenderBuffer::GIHistoryLength, "GIHistoryLength", "GI history length", "GI"},
        {Techniques::RenderBuffer::ReSTIRWeight, "ReSTIRWeight", "ReSTIR normalized weight", "GI"},
        {Techniques::RenderBuffer::ReSTIRSamples, "ReSTIRSamples", "ReSTIR candidate count", "GI"},
        {Techniques::RenderBuffer::ReSTIRTarget, "ReSTIRTarget", "ReSTIR selected target density", "GI"},
        {Techniques::RenderBuffer::DenoiserVariance, "DenoiserVariance", "Denoiser luminance variance", "GI"},
        {Techniques::RenderBuffer::GIHistoryRejection, "GIHistoryRejection", "GI history rejection", "GI"},
        {Techniques::RenderBuffer::VoxelRadiance, "VoxelRadiance", "Voxel radiance slice", "GI"},
        {Techniques::RenderBuffer::VoxelOpacity, "VoxelOpacity", "Voxel opacity slice", "GI"},
        {Techniques::RenderBuffer::LightmapFront, "LightmapFront", "Lightmap front irradiance", "GI"},
        {Techniques::RenderBuffer::LightmapBack, "LightmapBack", "Lightmap back irradiance", "GI"},
        {Techniques::RenderBuffer::LightmapCoverage, "LightmapCoverage", "Lightmap coverage", "GI"},
        {Techniques::RenderBuffer::BakedProbeRadiance, "BakedProbeRadiance", "Baked probe ray radiance", "GI"},
        {Techniques::RenderBuffer::BakedProbeDistance, "BakedProbeDistance", "Baked probe hit distance", "GI"},
        {Techniques::RenderBuffer::LumenCardAlbedo, "LumenCardAlbedo", "Lumen card albedo", "Lumen"},
        {Techniques::RenderBuffer::LumenCardNormal, "LumenCardNormal", "Lumen card normal", "Lumen"},
        {Techniques::RenderBuffer::LumenCardDepth, "LumenCardDepth", "Lumen card depth", "Lumen"},
        {Techniques::RenderBuffer::LumenCardEmission, "LumenCardEmission", "Lumen card emission", "Lumen"},
        {Techniques::RenderBuffer::LumenCardLighting, "LumenCardLighting", "Lumen card lighting", "Lumen"},
        {Techniques::RenderBuffer::LumenCardLightingStatus, "LumenCardLightingStatus", "Lumen card lighting status",
         "Lumen"},
        {Techniques::RenderBuffer::LumenWorldRadiance, "LumenWorldRadiance", "Lumen world cache radiance", "Lumen"},
        {Techniques::RenderBuffer::LumenWorldDistance, "LumenWorldDistance", "Lumen world cache distance", "Lumen"},
        {Techniques::RenderBuffer::LumenSurfaceCoverage, "LumenSurfaceCoverage", "Lumen Surface Cache Coverage",
         "Lumen"},
        {Techniques::RenderBuffer::LumenSceneRadiance, "LumenSceneRadiance", "Lumen Scene radiance", "Lumen"},
        {Techniques::RenderBuffer::LumenCardId, "LumenCardId", "Lumen Card ID", "Lumen"},
        {Techniques::RenderBuffer::LumenTraceSource, "LumenTraceSource", "Lumen Trace Source", "Lumen"},
        {Techniques::RenderBuffer::LumenProbeCoverage, "LumenProbeCoverage", "Lumen probe coverage", "Lumen"},
        {Techniques::RenderBuffer::LumenProbeIrradiance, "LumenProbeIrradiance", "Lumen probe irradiance (SH L0)",
         "Lumen"},
        {Techniques::RenderBuffer::DDGIProbeSpheres, "DDGIProbeSpheres", "DDGI probe spheres", "GI"},
        {Techniques::RenderBuffer::DDGIIrradianceAtlas, "DDGIIrradianceAtlas", "DDGI irradiance atlas", "GI"},
        {Techniques::RenderBuffer::DDGIMeanDistance, "DDGIMeanDistance", "DDGI mean distance", "GI"},
        {Techniques::RenderBuffer::DDGIMeanSquaredDistance, "DDGIMeanSquaredDistance", "DDGI mean squared distance",
         "GI"},
        {Techniques::RenderBuffer::NaniteClusters, "NaniteClusters", "Nanite clusters", "Nanite"},
        {Techniques::RenderBuffer::NaniteRasterRoute, "NaniteRasterRoute", "Nanite raster route", "Nanite"},
        {Techniques::RenderBuffer::NaniteResidency, "NaniteResidency", "Nanite page residency", "Nanite"},
        {Techniques::RenderBuffer::NaniteLOD, "NaniteLOD", "Nanite cluster LOD", "Nanite"},
        {Techniques::RenderBuffer::NaniteVegetation, "NaniteVegetation", "Nanite vegetation", "Nanite"},
    };

    inline bool HasRenderViewOutput(const RenderViewOption& option, const Techniques::Settings& settings,
                                    Techniques::Backend backend, bool shadowsEnabled = true)
    {
        using namespace Techniques;
        using B = RenderBuffer;
        const B view = option.Buffer;
        if (view == B::Color)
        {
            return true;
        }
        if (!IsNativeRaster(backend))
        {
            return false;
        }
        const bool path = UsesPathTracing(settings.Pipeline);
        if (view == B::SceneColor)
        {
            return RequiresHDR(settings.PostProcessing.HDR) ||
                   !BuildPostProcessPlan(settings.PostProcessing).empty();
        }
        if (view == B::BeforeImageEffects)
        {
            return !BuildPostProcessPlan(settings.PostProcessing).empty();
        }
        if (view == B::Depth)
        {
            return true;
        }
        if (view >= B::Shadow && view <= B::Cascade3)
        {
            if (path || !shadowsEnabled || settings.Shadows == ShadowRepresentation::RayTraced)
            {
                return false;
            }
            return view == B::Shadow || (settings.Shadows == ShadowRepresentation::Cascaded &&
                                         unsigned(view) - unsigned(B::Cascade0) < settings.Cascades.CascadeCount);
        }
        if (view >= B::Albedo && view <= B::Emission)
        {
            return !path &&
                   (UsesDeferredLighting(settings.Pipeline) || UsesAmbientOcclusion(settings.AmbientOcclusion) ||
                    settings.Reflections.Mode != ReflectionMode::None ||
                    settings.GlobalIllumination.Mode != GlobalIlluminationMode::None);
        }
        if (view == B::AmbientOcclusion)
        {
            return !path && UsesAmbientOcclusion(settings.AmbientOcclusion);
        }
        if (view == B::Motion)
        {
            return !path &&
                   (RequiresMotionVectors(settings.PostProcessing) || UsesTemporalReflections(settings.Reflections) ||
                    UsesTemporalGI(settings.GlobalIllumination));
        }
        if (IsNaniteDebugView(view))
        {
            return UsesVisibilityBuffer(settings.Pipeline) && settings.Nanite.Enabled;
        }
        if (view == B::AOEstimate || view == B::AOHorizontal)
        {
            return !path && UsesAmbientOcclusion(settings.AmbientOcclusion);
        }
        if (view == B::ReflectionTrace)
        {
            return !path && settings.Reflections.Mode != ReflectionMode::None &&
                   !UsesLumenReflections(settings.Reflections) && !UsesHybridRendering(settings.Pipeline);
        }
        if (view == B::PlanarReflectionLookup)
        {
            return !path && UsesPlanarCapture(settings.Reflections) &&
                   settings.Reflections.Mode != ReflectionMode::RayTraced &&
                   !UsesLumenReflections(settings.Reflections);
        }
        if (view == B::DepthOfFieldGather)
        {
            return settings.PostProcessing.DepthOfField.Enabled;
        }
        if (view == B::MotionBlurGather || view == B::MotionTileMax || view == B::MotionNeighborMax)
        {
            return !path && settings.PostProcessing.MotionBlur.Enabled;
        }
        if (view == B::SubsurfaceSource || view == B::SubsurfaceHorizontal || view == B::SubsurfaceVertical)
        {
            return !path && UsesSubsurfaceScattering(settings.Subsurface);
        }
        if (view == B::VolumetricAtlas)
        {
            return !path && UsesVolumetricFog(settings.VolumetricFog) &&
                   (UsesVolumetricLighting(settings.VolumetricLighting) || UsesBoundedMedium(settings.VolumetricFog) ||
                    settings.VolumetricFog.Temporal);
        }
        if (view == B::LightShaftMask)
        {
            return !path && UsesLightShafts(settings.LightShafts);
        }
        if (view == B::WeightedAccumulation)
        {
            return !path && UsesWeightedTransparency(settings) && settings.SampleCount == 1;
        }
        if (view == B::DepthPeelingAccumulation)
        {
            return !path && UsesDepthPeeling(settings);
        }
        if (view == B::VSMMoment0 || view == B::VSMMoment1)
        {
            return !path && shadowsEnabled && settings.ShadowFilter.Mode == ShadowFilterMode::VSM &&
                   settings.Shadows != ShadowRepresentation::Virtual &&
                   settings.Shadows != ShadowRepresentation::RayTraced;
        }
        if (view == B::ContactVisibility)
        {
            return !path && settings.ContactShadows.Enabled;
        }
        if (IsHDRDeltaDebugView(view))
        {
            const HdrSettings& hdr = settings.PostProcessing.HDR;
            return view == B::BloomContribution   ? hdr.Bloom
                   : view == B::FlareContribution ? UsesLensFlare(hdr)
                                                  : hdr.ColorGrading;
        }
        if (IsHDRStageDebugView(view))
        {
            return view <= B::BloomBlurVertical ? settings.PostProcessing.HDR.Bloom
                                                : UsesLensFlare(settings.PostProcessing.HDR);
        }
        if (IsSceneDeltaDebugView(view))
        {
            if (!RequiresHDR(settings.PostProcessing.HDR))
            {
                return false;
            }
            if (path)
            {
                return view == B::DepthOfFieldChange && settings.PostProcessing.DepthOfField.Enabled;
            }
            switch (view)
            {
            case B::SubsurfaceContribution:
                return UsesSubsurfaceScattering(settings.Subsurface);
            case B::VolumetricContribution:
                return UsesVolumetricFog(settings.VolumetricFog);
            case B::LightShaftContribution:
                return UsesLightShafts(settings.LightShafts);
            case B::TemporalAAChange:
                return UsesTemporalAA(settings.PostProcessing);
            case B::MotionBlurChange:
                return settings.PostProcessing.MotionBlur.Enabled;
            case B::DepthOfFieldChange:
                return settings.PostProcessing.DepthOfField.Enabled;
            case B::RefractionContribution:
                return UsesRefraction(settings);
            default:
                return false;
            }
        }
        if (path)
        {
            if (option.Specular)
            {
                return false;
            }
            if (view >= B::ReSTIRWeight && view <= B::ReSTIRTarget)
            {
                return settings.PathTracing.ReSTIR.Mode != ReSTIRMode::Disabled;
            }
            return view == B::GIRaw || view == B::GITemporal ||
                   (settings.Denoising.Enabled && (view == B::GIFiltered || view == B::GIHistoryLength ||
                                                   view == B::GIHistoryRejection || view == B::DenoiserVariance));
        }
        const GlobalIlluminationSettings& gi = settings.GlobalIllumination;
        const bool screen = UsesScreenSpaceGI(gi), voxel = UsesVoxelGI(gi), ddgi = UsesDDGI(gi);
        const bool ray = UsesRayTracedGI(gi) && !ddgi, lumen = UsesLumen(gi);
        const bool reflection = UsesLumenReflections(settings.Reflections);
        const bool raySpecular =
            settings.Denoising.Enabled &&
            (settings.Reflections.Mode == ReflectionMode::RayTraced || UsesHybridRendering(settings.Pipeline));
        if (option.Specular)
        {
            return view == B::DenoiserVariance
                       ? raySpecular
                       : raySpecular || (reflection && settings.Reflections.Lumen.Temporal.Enabled);
        }
        if (view >= B::LumenTraceSource && view <= B::LumenProbeIrradiance)
        {
            return lumen;
        }
        if ((view >= B::LumenSurfaceCoverage && view <= B::LumenCardId) ||
            (view >= B::LumenCardAlbedo && view <= B::LumenCardLightingStatus))
        {
            return lumen || reflection;
        }
        if (view == B::LumenWorldRadiance || view == B::LumenWorldDistance)
        {
            return (lumen || reflection) && gi.Lumen.WorldCache.Enabled;
        }
        if (view >= B::DDGIProbeSpheres && view <= B::DDGIMeanSquaredDistance)
        {
            return ddgi;
        }
        if (view >= B::LightmapFront && view <= B::LightmapCoverage)
        {
            return UsesLightmaps(gi);
        }
        switch (view)
        {
        case B::VoxelRadiance:
        case B::VoxelOpacity:
            return voxel;
        case B::BakedProbeRadiance:
        case B::BakedProbeDistance:
            return UsesBakedProbes(gi);
        case B::IndirectDiffuse:
            return screen || voxel || ray || ddgi || lumen || UsesBakedProbes(gi) || UsesLightmaps(gi);
        case B::IndirectSpecular:
            return settings.Reflections.Mode != ReflectionMode::None || UsesPlanarCapture(settings.Reflections);
        case B::GIRaw:
            return screen || voxel || ray || ddgi || lumen;
        case B::GIFiltered:
            return screen || voxel || ray || lumen;
        case B::GITemporal:
        case B::GIHistoryLength:
        case B::GIHistoryRejection:
            return screen || (ray && settings.Denoising.Enabled) || (lumen && gi.Lumen.Temporal.Enabled);
        case B::DenoiserVariance:
            return ray && settings.Denoising.Enabled;
        default:
            return false;
        }
    }
} // namespace Evans::Editor
