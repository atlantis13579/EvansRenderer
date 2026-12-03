#pragma once
#include <functional>
#include "Renderer/Volumetrics/VolumetricFogContract.h"
#include "Renderer/RayTracing/SpatiotemporalDenoiser.h"

namespace Evans::Renderer
{
    inline constexpr unsigned VolumeHistoryThreads = 64, VolumeHistoryColumns = 1024, VolumeHistoryMaximumPasses = 2;
    struct alignas(16) VolumeHistoryPixel
    {
        Float4 Radiance, Normal;
    };
    static_assert(sizeof(VolumeHistoryPixel) == 32, "Volume coefficient stride changed");
    using VolumeHistoryState = DenoiserHistory;
    inline int FogHistoryTextureLimit(int width, int height, const Techniques::VolumetricFogSettings& settings,
                                      int textureLimit, std::uint64_t storageBytes)
    {
        if (!settings.Temporal)
        {
            return textureLimit;
        }
        const std::function<bool(int)> fits = [&](int limit)
        {
            const Evans::Renderer::FogGrid grid = BuildFogGrid(width, height, settings, limit);
            return grid.Width > 0 &&
                   std::uint64_t(grid.AtlasWidth()) * grid.Height * sizeof(VolumeHistoryPixel) <= storageBytes;
        };
        if (fits(textureLimit))
        {
            return textureLimit;
        }
        int low = int(settings.SliceCount), high = textureLimit;
        if (low > high || !fits(low))
        {
            return 0;
        }
        while (low < high)
        {
            const int middle = low + (high - low + 1) / 2;
            if (fits(middle))
            {
                low = middle;
            }
            else
            {
                high = middle - 1;
            }
        }
        return low;
    }
    struct alignas(16) VolumeHistoryFrame
    {
        Matrix4 Inverse, PreviousInverse;
        Float4 PreviousPlane; // Slices, transport planes, history weight, reserved.
        ShaderUInt4 Extent;   // History width, logical height, texels, dispatch row stride.
        Float4 Temporal, Jitter;
        Float4 Filter; // Reserved, grid width, grid height, maximum distance.
        Matrix4 PreviousProjection;
    };
    static_assert(sizeof(VolumeHistoryFrame) == 272, "Volume temporal uniform ABI changed");
    struct VolumeHistoryDesc
    {
        FogGrid Grid;
        float MaximumDistance = 100, HistoryWeight = 0.9f;
    };
    inline bool BuildVolumeHistoryFrame(const GlobalIlluminationDesc& camera, const VolumeHistoryDesc& volume,
                                        bool valid, VolumeHistoryFrame& output, std::string& error)
    {
        if (volume.Grid.Width <= 0 || volume.Grid.Height <= 0 || volume.Grid.Slices <= 0 || volume.Grid.Slices > 64 ||
            (volume.Grid.Planes != 1 && volume.Grid.Planes != 2))
        {
            error = "Invalid temporal volume grid";
            return false;
        }
        DenoiserFrame base;
        if (!BuildDenoiserFrame(camera, {}, volume.Grid.AtlasWidth(), volume.Grid.Height, valid, base, error))
        {
            return false;
        }
        output = {};
        output.Inverse = base.Inverse;
        output.PreviousInverse = base.PreviousInverse;
        output.PreviousProjection = camera.PreviousViewProjection;
        output.Extent = base.Extent;
        output.Jitter = base.Jitter;
        output.PreviousPlane = {float(volume.Grid.Slices), float(volume.Grid.Planes),
                                std::clamp(volume.HistoryWeight, 0.0f, 0.98f), 0};
        output.Filter = {0, float(volume.Grid.Width), float(volume.Grid.Height), volume.MaximumDistance};
        return true;
    }
} // namespace Evans::Renderer
