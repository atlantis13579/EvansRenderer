#include "Renderer/Renderer.h"
#include "Renderer/DebugImage.h"

#include <cstring>

namespace Evans::Renderer
{
    bool Renderer::CaptureNaniteDebug(Techniques::RenderBuffer view)
    {
        using View = Techniques::RenderBuffer;
        FrameCapture& frame = m_LastFrameCapture;
        const unsigned width = frame.RenderWidth ? frame.RenderWidth : frame.Width;
        const unsigned height = frame.RenderHeight ? frame.RenderHeight : frame.Height;
        const std::size_t pixels = std::size_t(width) * height;
        std::vector<unsigned> words;
        if (!pixels || !frame.Statistics.NaniteRasterExportCount || !m_RHI->ReadNaniteRasterDebug(words))
        {
            return false;
        }
        const std::size_t imageWords = pixels * (m_NaniteDebugTwoPhase ? 3 : 2);
        if (words.size() <= imageWords)
        {
            return false;
        }
        const std::size_t triangles = words.size() - imageWords;
        std::vector<Float4> colors;
        if (view != View::NaniteRasterRoute)
        {
            colors.resize(triangles);
            for (const NaniteDebugRange& range : m_NaniteDebugRanges)
            {
                if (range.First > triangles || range.Count > triangles - range.First)
                {
                    return false;
                }
                Float4 color{};
                if (view == View::NaniteVegetation)
                {
                    constexpr Float4 palette[]{{0.35f, 0.35f, 0.35f, 1}, {0, 1, 0.1f, 1}, {1, 0.6f, 0, 1}};
                    color = palette[std::min(range.Vegetation, 2u)];
                }
                else if (view == View::NaniteResidency)
                {
                    constexpr Float4 palette[]{{0, 0.8f, 0.25f, 1}, {0, 0.4f, 1, 1}, {1, 0.45f, 0, 1}};
                    color = palette[range.Residency];
                }
                else if (view == View::NaniteLOD)
                {
                    const float level = float(range.Level) / (float(range.Level) + 3.0f);
                    color = {level, 1 - level, 0.2f, 1};
                }
                else
                {
                    const unsigned hash = (range.ColorKey + 1) * 2654435761u;
                    color = {float(48 + (hash & 207)) / 255, float(48 + ((hash >> 8) & 207)) / 255,
                             float(48 + ((hash >> 16) & 207)) / 255, 1};
                }
                std::fill_n(colors.begin() + range.First, range.Count, color);
            }
        }
        // The GPU stores the final owner after merging hardware, software and both occlusion phases.
        // With two phases the owner retains the route of a main-pass winner through the post pass.
        DisplayAtlas(frame, width, height, false, [&](unsigned x, unsigned y)
        {
            const std::size_t at = std::size_t(y) * width + x;
            const unsigned owner = words[pixels + at];
            const unsigned ref = (owner & 0x7fffffffu) >> 1u;
            if (frame.Depth32.size() == pixels)
            {
                float rasterDepth = 1.0f;
                std::memcpy(&rasterDepth, &words[at], sizeof(rasterDepth));
                const float depth = frame.Depth32[at];
                const bool other = depth < 1 && (!ref || ref > triangles || depth + 0.000001f < rasterDepth);
                if (other)
                {
                    return view == View::NaniteVegetation ? Float4{0.55f, 0.2f, 0.8f, 1} : Float4{};
                }
            }
            if (!ref || ref > triangles)
            {
                return Float4{};
            }
            if (view != View::NaniteRasterRoute)
            {
                return colors[ref - 1];
            }
            const bool software = m_NaniteDebugTwoPhase ? (owner >> 31u) != 0 :
                words[2 * pixels + ref - 1] == unsigned(NaniteRasterRoute::Compute);
            return software ? Float4{1, 0.45f, 0, 1} : Float4{0, 0.4f, 1, 1};
        });
        frame.Statistics.NaniteReadbackBytes += words.size() * sizeof(unsigned);
        frame.RenderDebugStatus += " | Nanite: " + std::to_string(m_NaniteDebugRanges.size()) + " cluster ranges";
        return true;
    }
} // namespace Evans::Renderer
