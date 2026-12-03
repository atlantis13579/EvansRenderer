#pragma once
#include "Renderer/Types.h"
#include <algorithm>
#include <cmath>

namespace Evans::Renderer
{
    inline unsigned char DisplayChannel(float value, bool radiance)
    {
        if (!std::isfinite(value) || value <= 0)
        {
            return 0;
        }
        if (radiance)
        {
            value = value / (1 + value);
            value = value <= 0.0031308f ? 12.92f * value : 1.055f * std::pow(value, 1 / 2.4f) - 0.055f;
        }
        return static_cast<unsigned char>(std::lround(255 * std::clamp(value, 0.0f, 1.0f)));
    }

    // Preserve the source aspect ratio and texel boundaries even for non-square probe tables.
    template <class Sample>
    void DisplayAtlas(FrameCapture& capture, unsigned width, unsigned height, bool radiance, Sample sample)
    {
        if (!width || !height || !capture.Width || !capture.Height)
        {
            return;
        }
        const double scale = std::min(double(capture.Width) / width, double(capture.Height) / height);
        const unsigned w = std::clamp(unsigned(std::lround(width * scale)), 1u, capture.Width);
        const unsigned h = std::clamp(unsigned(std::lround(height * scale)), 1u, capture.Height);
        const unsigned left = (capture.Width - w) / 2, top = (capture.Height - h) / 2;
        capture.GpuColor.reset();
        capture.ColorRGBA8.resize(std::size_t(capture.Width) * capture.Height * 4);
        for (unsigned y = 0; y < capture.Height; ++y)
        {
            for (unsigned x = 0; x < capture.Width; ++x)
            {
                Float4 color{};
                if (x >= left && y >= top && x - left < w && y - top < h)
                {
                    color = sample(unsigned(std::uint64_t(x - left) * width / w),
                                   unsigned(std::uint64_t(y - top) * height / h));
                }
                std::uint8_t* pixel = &capture.ColorRGBA8[(std::size_t(y) * capture.Width + x) * 4];
                pixel[0] = DisplayChannel(color.X, radiance);
                pixel[1] = DisplayChannel(color.Y, radiance);
                pixel[2] = DisplayChannel(color.Z, radiance);
                pixel[3] = 255;
            }
        }
    }
} // namespace Evans::Renderer
