#pragma once
#include "Renderer/PostProcessing/MotionBlurContract.h"
#include "Techniques/Denoising.h"

namespace Evans::Renderer
{
    enum class DenoiserSignal : unsigned
    {
        Diffuse,
        Specular,
        Occlusion,
        Shadow,
        Hybrid,
        PathTracing,
        Volume,
        Count
    };
    inline constexpr unsigned DenoiserThreads = 64, DenoiserColumns = 1024, DenoiserMaximumPasses = 7;
    struct alignas(16) DenoiserPixel
    {
        Float4 Radiance; // RGB radiance and effective sample count.
        Float4 Moments;  // Luminance, squared luminance, variance and device depth.
        Float4 Normal;   // World normal and material roughness.
    };
    struct alignas(16) DenoiserFrame
    {
        Matrix4 Inverse, PreviousInverse;
        Float4 PreviousPlane;
        ShaderUInt4 Extent;
        Float4 Temporal; // Weight, relative depth tolerance, normal threshold, maximum frames.
        Float4 Jitter;   // Current minus previous pixels, valid history, reserved.
        Float4 Filter;   // A-trous step (zero for temporal), luminance sigma, normal power, reserved.
    };
    static_assert(sizeof(DenoiserPixel) == 48 && sizeof(DenoiserFrame) == 208, "Denoiser uniform ABI changed");
    class DenoiserHistory
    {
      public:
        unsigned ReadIndex() const noexcept
        {
            return Read;
        }
        unsigned WriteIndex() const noexcept
        {
            return 1 - Read;
        }
        bool CanReuse() const noexcept
        {
            return Valid;
        }
        void Record() noexcept
        {
            Ready = true;
        }
        void Finish(bool publish) noexcept
        {
            if (publish)
            {
                if (Ready)
                {
                    Read = WriteIndex();
                    Valid = true;
                }
                else
                {
                    Valid = false;
                }
            }
            Ready = false;
        }
        void Invalidate() noexcept
        {
            Valid = Ready = false;
        }

      private:
        unsigned Read = 0;
        bool Valid = false, Ready = false;
    };
    inline bool BuildDenoiserFrame(const GlobalIlluminationDesc& camera, const Techniques::DenoisingSettings& requested,
                                   int width, int height, bool valid, DenoiserFrame& output, std::string& error)
    {
        if (width <= 0 || height <= 0 ||
            std::uint64_t(width) * height > std::uint64_t(512) * 1024 * 1024 / sizeof(DenoiserPixel))
        {
            error = "Denoiser history exceeds its bounded pixel storage";
            return false;
        }
        MotionBlurDesc current, previous;
        current.ViewProjection = camera.ViewProjection;
        previous.ViewProjection = camera.PreviousViewProjection;
        MotionBlurConstants a, b;
        if (!BuildMotionBlurConstants(current, {}, width, height, a) ||
            !BuildMotionBlurConstants(previous, {}, width, height, b))
        {
            error = "Denoiser requires finite invertible cameras";
            return false;
        }
        const Evans::Techniques::DenoisingSettings settings = Techniques::SanitizeDenoisingSettings(requested);
        output = {};
        output.Inverse = a.InverseViewProjection;
        output.PreviousInverse = b.InverseViewProjection;
        output.PreviousPlane = b.DepthPlane;
        output.Extent = {unsigned(width), unsigned(height), unsigned(width) * unsigned(height),
                         DenoiserThreads * DenoiserColumns};
        output.Temporal = {settings.HistoryWeight, settings.DepthTolerance, settings.NormalThreshold,
                           float(settings.MaximumFrames)};
        output.Jitter = {camera.Sampling.JitterPixels.X - camera.Sampling.PreviousJitterPixels.X,
                         camera.Sampling.JitterPixels.Y - camera.Sampling.PreviousJitterPixels.Y,
                         valid && camera.Sampling.HistoryValid ? 1.0f : 0.0f, 0};
        output.Filter = {0, settings.LuminanceSigma, settings.NormalPower, 0};
        return true;
    }
} // namespace Evans::Renderer
