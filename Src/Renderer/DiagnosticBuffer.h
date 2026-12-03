#pragma once
#include "Renderer/Types.h"
#include "Renderer/RayTracing/DDGIContract.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "Renderer/RayTracing/PathTracingContract.h"
namespace Evans::Renderer
{
    inline bool CapturesHDRDelta(Techniques::RenderBuffer view, Techniques::HdrPassKind pass)
    {
        using B = Techniques::RenderBuffer;
        using P = Techniques::HdrPassKind;
        return (view == B::BloomContribution && pass == P::BloomComposite) ||
               (view == B::FlareContribution && pass == P::FlareComposite) ||
               (view == B::ColorGradingChange && pass == P::ColorGrading);
    }
    inline bool CapturesHDRStage(Techniques::RenderBuffer view, Techniques::HdrPassKind pass)
    {
        using B = Techniques::RenderBuffer;
        using P = Techniques::HdrPassKind;
        return (view == B::BloomExtract && pass == P::BloomExtract) ||
               (view == B::BloomBlurHorizontal && pass == P::BloomBlurHorizontal) ||
               (view == B::BloomBlurVertical && pass == P::BloomBlurVertical) ||
               (view == B::FlareExtract && pass == P::FlareExtract) ||
               (view == B::FlareFeatures && pass == P::FlareFeatures) ||
               (view == B::FlareBlurHorizontal && pass == P::FlareBlurHorizontal) ||
               (view == B::FlareBlurVertical && pass == P::FlareBlurVertical);
    }
    inline bool CapturesMotionStage(Techniques::RenderBuffer view, Techniques::MotionBlurPassKind pass)
    {
        using B = Techniques::RenderBuffer;
        using P = Techniques::MotionBlurPassKind;
        return (view == B::MotionTileMax && pass == P::TileMax) ||
               (view == B::MotionNeighborMax && pass == P::NeighborMax) ||
               (view == B::MotionBlurGather && pass == P::Gather);
    }
    enum class GIImageOwner { None, ScreenSpace, RayTracing, Voxel, DDGI };
    struct GIImageSelection
    {
        GIImageOwner Owner = GIImageOwner::None;
        unsigned Slot = 0;
        DDGIExtent Extent{};
    };
    inline GIImageSelection SelectGIImage(Techniques::RenderBuffer view, const Techniques::GlobalIlluminationSettings& gi,
                                          const FrameCapture& frame, bool resolved, unsigned writeIndex)
    {
        using B = Techniques::RenderBuffer;
        if (Techniques::UsesScreenSpaceGI(gi) && resolved && frame.Statistics.GlobalIlluminationPassCount)
        {
            // Raw estimate, spatial filter, composite, two colors, two depths, two normal/rejection targets.
            switch (view)
            {
            case B::GIRaw:
                return {GIImageOwner::ScreenSpace, 0};
            case B::GIFiltered:
                return {GIImageOwner::ScreenSpace, 1};
            case B::IndirectDiffuse:
            case B::GITemporal:
            case B::GIHistoryLength:
                return {GIImageOwner::ScreenSpace, 3 + writeIndex};
            case B::GIHistoryRejection:
                return {GIImageOwner::ScreenSpace, 7 + writeIndex};
            default:
                return {};
            }
        }
        if (Techniques::UsesDDGI(gi) && !frame.RayGIPasses.empty() &&
            frame.RayGIPasses.back() == Techniques::RayGIPass::Composite &&
            (view == B::GIRaw || (view >= B::DDGIProbeSpheres && view <= B::DDGIMeanSquaredDistance)))
        {
            const unsigned slot = view == B::GIRaw ? 0 : 1;
            return {GIImageOwner::DDGI, slot, DDGIExtents(gi.DDGI)[slot]};
        }
        if (view == B::IndirectDiffuse || view == B::GIFiltered)
        {
            if (!frame.VoxelGIPasses.empty() && frame.VoxelGIPasses.back() == Techniques::VoxelGIPass::Composite)
            {
                return {GIImageOwner::Voxel, 0};
            }
            if (!frame.RayGIPasses.empty() && frame.RayGIPasses.back() == Techniques::RayGIPass::Composite &&
                (view == B::IndirectDiffuse || !Techniques::UsesDDGI(gi)))
            {
                return {GIImageOwner::RayTracing, 0};
            }
        }
        return {};
    }
    inline float DiagnosticHalf(std::uint16_t bits)
    {
        const int exponent = (bits >> 10) & 31, fraction = bits & 1023;
        const float value = exponent == 0    ? std::ldexp(float(fraction), -24)
                            : exponent == 31 ? 0.0f
                                             : std::ldexp(float(fraction + 1024), exponent - 25);
        return bits & 32768 ? -value : value;
    }
    inline void DecodeDiagnosticRows(const void* data, std::size_t pitch, unsigned width, unsigned height,
                                     std::vector<Float4>& output)
    {
        output.resize(std::size_t(width) * height);
        for (unsigned y = 0; y < height; ++y)
        {
            const unsigned short* row =
                reinterpret_cast<const std::uint16_t*>(static_cast<const std::uint8_t*>(data) + y * pitch);
            for (unsigned x = 0; x < width; ++x)
            {
                output[std::size_t(y) * width + x] = {DiagnosticHalf(row[x * 4]), DiagnosticHalf(row[x * 4 + 1]),
                                                      DiagnosticHalf(row[x * 4 + 2]), DiagnosticHalf(row[x * 4 + 3])};
            }
        }
    }
    inline void DecodeRadianceRows(const void* data, std::size_t pitch, unsigned width, unsigned height,
                                   bool fullPrecision, std::vector<Float4>& output, bool rgba8 = false)
    {
        if (rgba8)
        {
            output.resize(std::size_t(width) * height);
            for (unsigned y = 0; y < height; ++y)
            {
                const std::uint8_t* row = static_cast<const std::uint8_t*>(data) + y * pitch;
                for (unsigned x = 0; x < width; ++x)
                {
                    output[std::size_t(y) * width + x] = {row[x * 4] / 255.0f, row[x * 4 + 1] / 255.0f,
                                                          row[x * 4 + 2] / 255.0f, row[x * 4 + 3] / 255.0f};
                }
            }
            return;
        }
        if (!fullPrecision)
        {
            DecodeDiagnosticRows(data, pitch, width, height, output);
            return;
        }
        output.resize(std::size_t(width) * height);
        for (unsigned y = 0; y < height; ++y)
        {
            std::memcpy(output.data() + std::size_t(y) * width, static_cast<const std::uint8_t*>(data) + y * pitch,
                        std::size_t(width) * sizeof(Float4));
        }
    }

    template <class Backend, class Image>
    bool QueuePathDiagnostics(Backend& device, Techniques::RenderBuffer view, const PathTracingSamplePlan& plan,
                              bool denoised, bool resampled, FrameCapture& frame, Image& mean, Image& previous,
                              Image& filtered, Image& reservoir)
    {
        using B = Techniques::RenderBuffer;
        if (view == B::GIRaw && plan.NewSamples)
        {
            frame.DiagnosticPreviousSamples = plan.PreviousSamples;
            frame.DiagnosticBatchSamples = plan.NewSamples;
            return (!plan.PreviousSamples || device.QueueDebugRadiance(0, previous)) && device.QueueDebugRadiance(1, mean);
        }
        if (view == B::GITemporal && !denoised)
        {
            return device.QueueDebugRadiance(1, mean);
        }
        if (view == B::GIFiltered && denoised)
        {
            return device.QueueDebugRadiance(1, filtered);
        }
        if (view >= B::ReSTIRWeight && view <= B::ReSTIRTarget && resampled)
        {
            return device.QueueDebugRadiance(1, reservoir);
        }
        return true;
    }

    template <class Read> bool ResolveDebugRadiance(FrameCapture& frame, Read read)
    {
        if (!(frame.DiagnosticRadianceMask & 2))
        {
            return true;
        }
        std::vector<Float4> signal;
        if (!read(1, signal))
        {
            return false;
        }
        if (frame.DiagnosticRadianceMask & 1)
        {
            std::vector<Float4> baseline;
            if (!read(0, baseline) || signal.size() != baseline.size())
            {
                return false;
            }
            for (std::size_t i = 0; i < signal.size(); ++i)
            {
                if (frame.DiagnosticBatchSamples)
                {
                    // Subtract consecutive FP32 running sums in double precision to isolate this frame's batch.
                    const double previous = frame.DiagnosticPreviousSamples, batch = frame.DiagnosticBatchSamples;
                    const double total = previous + batch;
                    signal[i] = {float((signal[i].X * total - baseline[i].X * previous) / batch),
                                 float((signal[i].Y * total - baseline[i].Y * previous) / batch),
                                 float((signal[i].Z * total - baseline[i].Z * previous) / batch), 1};
                }
                else
                {
                    signal[i] = {signal[i].X - baseline[i].X, signal[i].Y - baseline[i].Y,
                                 signal[i].Z - baseline[i].Z, 1};
                }
            }
        }
        frame.DiagnosticPixels = std::move(signal);
        return true;
    }
    inline void ApplyDiagnosticCapture(FrameCapture& frame, Techniques::RenderBuffer buffer)
    {
        using B = Techniques::RenderBuffer;
        if (buffer == B::Color || buffer > B::Motion)
        {
            return;
        }
        const std::vector<float>* depth = nullptr;
        unsigned width = frame.Width, height = frame.Height;
        if (buffer == B::Depth)
        {
            depth = &frame.Depth32;
        }
        if (buffer == B::Shadow)
        {
            depth = &frame.ShadowDepth32;
            width = frame.ShadowWidth;
            height = frame.ShadowHeight;
        }
        if (buffer >= B::Cascade0 && buffer <= B::Cascade3)
        {
            const unsigned int i = unsigned(buffer) - unsigned(B::Cascade0);
            if (i < frame.CascadeDepth32.size())
            {
                depth = &frame.CascadeDepth32[i];
                width = height = unsigned(std::sqrt(double(depth->size())));
            }
        }
        frame.ColorRGBA8.assign(std::size_t(frame.Width) * frame.Height * 4, 0);
        for (unsigned y = 0; y < frame.Height; ++y)
        {
            for (unsigned x = 0; x < frame.Width; ++x)
            {
                const unsigned long long p = std::size_t(y) * frame.Width + x;
                Float4 value{0, 0, 0, 1};
                if (depth && width && height && depth->size() == std::size_t(width) * height)
                {
                    float d = (*depth)[std::size_t(y * height / frame.Height) * width + x * width / frame.Width];
                    d = buffer == B::Depth ? std::pow(std::max(0.0f, 1 - d), 0.2f) : d;
                    value = {d, d, d, 1};
                }
                else if (buffer == B::Motion && p < frame.MotionVectors.size())
                {
                    const Evans::Renderer::Float4 m = frame.MotionVectors[p];
                    value = {m.X / 32 + 0.5f, m.Y / 32 + 0.5f, m.W, 1};
                }
                else if (!frame.DiagnosticPixels.empty())
                {
                    const bool renderSized =
                        frame.RenderWidth && frame.RenderHeight &&
                        frame.DiagnosticPixels.size() == std::size_t(frame.RenderWidth) * frame.RenderHeight;
                    const unsigned sourceWidth = renderSized ? frame.RenderWidth : frame.Width,
                                   sourceHeight = renderSized ? frame.RenderHeight : frame.Height;
                    const unsigned long long source =
                        std::size_t(y * sourceHeight / frame.Height) * sourceWidth + x * sourceWidth / frame.Width;
                    if (source >= frame.DiagnosticPixels.size())
                    {
                        continue;
                    }
                    value = frame.DiagnosticPixels[source];
                    if (buffer == B::Normal)
                    {
                        value = {value.X * 0.5f + 0.5f, value.Y * 0.5f + 0.5f, value.Z * 0.5f + 0.5f, 1};
                    }
                    else if (buffer == B::Roughness || buffer == B::Metallic)
                    {
                        value = {value.W, value.W, value.W, 1};
                    }
                    else if (buffer == B::AmbientOcclusion)
                    {
                        value = {value.X, value.X, value.X, 1};
                    }
                    else
                    {
                        value.X = std::pow(std::max(0.0f, value.X), 1 / 2.2f);
                        value.Y = std::pow(std::max(0.0f, value.Y), 1 / 2.2f);
                        value.Z = std::pow(std::max(0.0f, value.Z), 1 / 2.2f);
                    }
                }
                frame.ColorRGBA8[p * 4] = std::uint8_t(std::clamp(value.X, 0.0f, 1.0f) * 255);
                frame.ColorRGBA8[p * 4 + 1] = std::uint8_t(std::clamp(value.Y, 0.0f, 1.0f) * 255);
                frame.ColorRGBA8[p * 4 + 2] = std::uint8_t(std::clamp(value.Z, 0.0f, 1.0f) * 255);
                frame.ColorRGBA8[p * 4 + 3] = 255;
            }
        }
    }
} // namespace Evans::Renderer
