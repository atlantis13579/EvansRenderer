#pragma once
#include <cstdint>
namespace Evans::Techniques
{
    enum class RenderBuffer : std::uint32_t
    {
        Color,
        Depth,
        Shadow,
        Cascade0,
        Cascade1,
        Cascade2,
        Cascade3,
        Albedo,
        Normal,
        Roughness,
        Metallic,
        Emission,
        AmbientOcclusion,
        Motion,
        VoxelRadiance,
        VoxelOpacity,
        LightmapFront,
        LightmapBack,
        LightmapCoverage,
        BakedProbeRadiance,
        BakedProbeDistance,
        IndirectDiffuse,
        GIRaw,
        GIFiltered,
        GITemporal,
        GIHistoryLength,
        GIHistoryRejection,
        LumenSurfaceCoverage,
        LumenSceneRadiance,
        LumenCardId,
        LumenTraceSource,
        LumenProbeCoverage,
        LumenProbeIrradiance,
        DDGIProbeSpheres,
        DDGIIrradianceAtlas,
        DDGIMeanDistance,
        DDGIMeanSquaredDistance,
        IndirectSpecular,
        NaniteClusters,
        NaniteRasterRoute,
        NaniteResidency,
        NaniteLOD,
        NaniteVegetation,
        LumenCardAlbedo,
        LumenCardNormal,
        LumenCardDepth,
        LumenCardEmission,
        LumenCardLighting,
        LumenCardLightingStatus,
        LumenWorldRadiance,
        LumenWorldDistance,
        DenoiserVariance,
        ReSTIRWeight,
        ReSTIRSamples,
        ReSTIRTarget,
        BloomExtract,
        BloomBlurHorizontal,
        BloomBlurVertical,
        FlareExtract,
        FlareFeatures,
        FlareBlurHorizontal,
        FlareBlurVertical,
        AOEstimate,
        AOHorizontal,
        ReflectionTrace,
        PlanarReflectionLookup,
        DepthOfFieldGather,
        MotionBlurGather,
        MotionTileMax,
        MotionNeighborMax,
        SubsurfaceSource,
        SubsurfaceHorizontal,
        SubsurfaceVertical,
        VolumetricAtlas,
        LightShaftMask,
        WeightedAccumulation,
        DepthPeelingAccumulation,
        VSMMoment0,
        VSMMoment1,
        ContactVisibility,
        BloomContribution,
        FlareContribution,
        ColorGradingChange,
        SubsurfaceContribution,
        VolumetricContribution,
        LightShaftContribution,
        TemporalAAChange,
        MotionBlurChange,
        DepthOfFieldChange,
        RefractionContribution,
        SceneColor,
        BeforeImageEffects
    };
    inline bool IsNaniteDebugView(RenderBuffer view)
    {
        return view >= RenderBuffer::NaniteClusters && view <= RenderBuffer::NaniteVegetation;
    }
    inline bool IsSceneDeltaDebugView(RenderBuffer view)
    {
        return view >= RenderBuffer::SubsurfaceContribution && view <= RenderBuffer::RefractionContribution;
    }
    inline bool IsHDRDeltaDebugView(RenderBuffer view)
    {
        return view >= RenderBuffer::BloomContribution && view <= RenderBuffer::ColorGradingChange;
    }
    inline bool IsHDRStageDebugView(RenderBuffer view)
    {
        return view >= RenderBuffer::BloomExtract && view <= RenderBuffer::FlareBlurVertical;
    }
    struct RenderViewSettings
    {
        RenderBuffer View = RenderBuffer::Color;
        bool ShowRenderInfo = false;
        bool GpuTimings = false;
        unsigned Mip = 0, Face = 0;
        float Slice = 0.5f;
        unsigned WorldCascade = 0, WorldLayer = 0;
        int ProbeRay = -1;
        bool SpecularHistory = false;
        bool operator==(const RenderViewSettings& other) const noexcept
        {
            return View == other.View && ShowRenderInfo == other.ShowRenderInfo && GpuTimings == other.GpuTimings &&
                   Mip == other.Mip && Face == other.Face && Slice == other.Slice && ProbeRay == other.ProbeRay &&
                   SpecularHistory == other.SpecularHistory && WorldCascade == other.WorldCascade &&
                   WorldLayer == other.WorldLayer;
        }
    };
    inline int MaterialBufferIndex(RenderBuffer value)
    {
        switch (value)
        {
        case RenderBuffer::Albedo:
            return 0;
        case RenderBuffer::Normal:
        case RenderBuffer::Roughness:
            return 1;
        case RenderBuffer::Metallic:
            return 3;
        case RenderBuffer::Emission:
            return 4;
        default:
            return -1;
        }
    }
} // namespace Evans::Techniques
