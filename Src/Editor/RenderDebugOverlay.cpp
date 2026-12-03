#include "Editor/RenderViewCatalog.h"
#include "Editor/RenderAdapter.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <functional>

namespace Evans::Editor
{
    namespace
    {
        using Glyph = std::array<unsigned char, 5>;
        // Five pixel columns, least-significant bit at the top. This font is independent of the UI presenter.
        Glyph DebugGlyph(char value)
        {
            constexpr Glyph letters[]{
                {126,17,17,17,126}, {127,73,73,73,54}, {62,65,65,65,34}, {127,65,65,34,28},
                {127,73,73,73,65}, {127,9,9,9,1}, {62,65,73,73,122}, {127,8,8,8,127},
                {0,65,127,65,0}, {32,64,65,63,1}, {127,8,20,34,65}, {127,64,64,64,64},
                {127,2,12,2,127}, {127,4,8,16,127}, {62,65,65,65,62}, {127,9,9,9,6},
                {62,65,81,33,94}, {127,9,25,41,70}, {38,73,73,73,50}, {1,1,127,1,1},
                {63,64,64,64,63}, {31,32,64,32,31}, {63,64,56,64,63}, {99,20,8,20,99},
                {7,8,112,8,7}, {97,81,73,69,67}};
            constexpr Glyph digits[]{
                {62,81,73,69,62},{0,66,127,64,0},{98,81,73,73,70},{34,65,73,73,54},{24,20,18,127,16},
                {39,69,69,69,57},{60,74,73,73,48},{1,113,9,5,3},{54,73,73,73,54},{6,73,73,41,30}};
            const int c = std::toupper(static_cast<unsigned char>(value));
            if (c >= 'A' && c <= 'Z')
            {
                return letters[c - 'A'];
            }
            if (c >= '0' && c <= '9')
            {
                return digits[c - '0'];
            }
            switch (c)
            {
            case ':': return {0,0,36,0,0};
            case '.': return {0,0,64,0,0};
            case ',': return {0,64,32,0,0};
            case '/': return {32,16,8,4,2};
            case '-': return {8,8,8,8,8};
            case '+': return {8,8,62,8,8};
            case '|': return {0,0,127,0,0};
            case '(': return {0,28,34,65,0};
            case ')': return {0,65,34,28,0};
            default: return {};
            }
        }

        void DrawViewportLine(Image& image, const std::string& text, unsigned y, unsigned scale)
        {
            const unsigned right = image.Width - std::min(12u, image.Width / 12);
            const unsigned width = std::min(right, unsigned(text.size() * 6 + 4) * scale);
            const unsigned left = right - width;
            const unsigned bottom = std::min(image.Height, y + 9 * scale);
            for (unsigned py = y; py < bottom; ++py)
            {
                for (unsigned px = left; px < right; ++px)
                {
                    unsigned char* rgba = &image.PixelsRGBA8[(std::size_t(py) * image.Width + px) * 4];
                    const unsigned x = (px - left) / scale, row = (py - y) / scale;
                    const bool ink = x >= 2 && (x - 2) / 6 < text.size() && (x - 2) % 6 < 5 && row > 0 && row < 8 &&
                        (DebugGlyph(text[(x - 2) / 6])[(x - 2) % 6] & (1u << (row - 1)));
                    for (unsigned channel = 0; channel < 3; ++channel)
                    {
                        rgba[channel] = ink ? 245 : static_cast<unsigned char>(rgba[channel] / 4);
                    }
                    rgba[3] = 255;
                }
            }
        }
    }

    std::vector<std::string> RenderOverlayLines(const GeometryStatistics& geometry,
                                                const Techniques::RenderViewSettings& debug, float fps)
    {
        using B = Techniques::RenderBuffer;
        std::vector<std::string> lines;
        const std::function<void(const std::string&)> line = [&](const std::string& value)
        {
            if (!value.empty())
            {
                lines.push_back(value);
            }
        };
        if (debug.ShowRenderInfo)
        {
            char frameRate[48]{};
            std::snprintf(frameRate, sizeof(frameRate), "%.1f FPS", fps);
            line(frameRate);
            line(geometry.RenderDebugStatus);
            switch (debug.View)
            {
            case B::LumenSurfaceCoverage:
                line("Green covered / yellow partial / pink missing card / red missing geometry / purple unresolved");
                break;
            case B::LumenTraceSource:
                line("Cyan screen / green geometry / orange world / blue sky / magenta unresolved");
                line(debug.ProbeRay < 0 ? "Wheel: most frequent source"
                                        : "Wheel: ray " + std::to_string(debug.ProbeRay));
                break;
            case B::VoxelOpacity:
            case B::VoxelRadiance:
                line("Wheel Z / shift mip / ctrl direction");
                break;
            case B::LumenWorldDistance:
            case B::LumenWorldRadiance:
                line("Wheel Z / shift cascade / ctrl depth layer");
                break;
            case B::LumenCardLightingStatus:
                line("Green complete / pink unresolved / red invalid / black uncovered");
                break;
            case B::GIHistoryRejection:
                line("Green reused / gray reset / black no receiver / yellow motion / blue offscreen");
                line("Red depth / magenta normal or roughness / white empty / orange partial");
                break;
            case B::DDGIProbeSpheres:
                line("Red inactive / shaded spheres show directional irradiance");
                break;
            case B::NaniteVegetation:
                line("Green grass / amber tree / gray rigid / purple other geometry");
                break;
            case B::NaniteRasterRoute:
                line("Blue hardware / orange software");
                break;
            case B::NaniteResidency:
                line("Green detail / blue pinned / orange refinement pending");
                break;
            case B::LightmapCoverage:
                line("Green surface / blue gutter / black empty");
                break;
            default:
                break;
            }
        }
        if (debug.GpuTimings)
        {
            if (geometry.GpuFrameTimingAvailable)
            {
                char gpuTime[48]{};
                std::snprintf(gpuTime, sizeof(gpuTime), "GPU frame %.3f ms", geometry.GpuFrameMilliseconds);
                line(gpuTime);
            }
            if (geometry.GpuStageTimes.empty())
            {
                line("GPU stage times unavailable");
            }
            else
            {
                line("GPU timings / frame " + std::to_string(geometry.GpuStageFrame));
                for (const std::pair<std::string, double>& stage : geometry.GpuStageTimes)
                {
                    char milliseconds[40]{};
                    std::snprintf(milliseconds, sizeof(milliseconds), "  %.3f ms", stage.second);
                    line(stage.first + milliseconds);
                }
            }
        }
        return lines;
    }

    void DrawRenderDebugOverlay(Image& image, const GeometryStatistics& geometry,
                                const Techniques::RenderViewSettings& debug, float fps)
    {
        if (image.GpuColor || (!debug.ShowRenderInfo && !debug.GpuTimings) || !image.Width || !image.Height ||
            image.PixelsRGBA8.size() != std::size_t(image.Width) * image.Height * 4)
        {
            return;
        }
        const unsigned scale = image.Width >= 640 && image.Height >= 320 ? 2u : 1u;
        const unsigned margin = std::min(12u, image.Width / 12);
        const unsigned columns = std::clamp((image.Width - 2 * margin) / (6 * scale), 2u, 56u) - 1;
        unsigned y = std::min(12u, image.Height / 12);
        const unsigned limit = image.Height;
        const std::function<void(const std::string&)> line = [&](const std::string& text)
        {
            std::size_t begin = 0;
            while (begin < text.size() && y + 9 * scale <= limit)
            {
                std::size_t end = std::min(text.size(), begin + columns);
                if (end < text.size())
                {
                    const std::size_t space = text.rfind(' ', end);
                    if (space != std::string::npos && space > begin)
                    {
                        end = space;
                    }
                }
                DrawViewportLine(image, text.substr(begin, end - begin), y, scale);
                y += 9 * scale;
                begin = text.find_first_not_of(' ', end);
            }
        };
        for (const std::string& text : RenderOverlayLines(geometry, debug, fps))
        {
            line(text);
        }
    }
}
