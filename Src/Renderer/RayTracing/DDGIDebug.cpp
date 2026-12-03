#include "Renderer/Renderer.h"
#include "Renderer/DebugImage.h"
#include "Renderer/RayTracing/DDGIContract.h"
#include "Maths/Matrix4.h"

namespace Evans::Renderer
{
    namespace
    {
        using Maths::Vector3;
        using Maths::Vector4;
        using View = Techniques::RenderBuffer;

        Vector3 RGB(const Float4& v)
        {
            return {v.X, v.Y, v.Z};
        }

        Vector3 DirectionalIrradiance(const std::vector<Float4>& atlas, unsigned width, unsigned probe, Vector3 n)
        {
            n = n / (std::abs(n.x) + std::abs(n.y) + std::abs(n.z));
            if (n.z < 0)
            {
                const float oldX = n.x;
                n.x = (1 - std::abs(n.y)) * (n.x >= 0 ? 1 : -1);
                n.y = (1 - std::abs(oldX)) * (n.y >= 0 ? 1 : -1);
            }
            // The 8x8 octahedron has a one-texel folded border for bilinear sampling.
            const float u = n.x * 4 + 4.5f, v = n.y * 4 + 4.5f;
            const unsigned columns = width / 10;
            const unsigned x = probe % columns * 10 + unsigned(u), y = probe / columns * 10 + unsigned(v);
            const float fx = u - std::floor(u), fy = v - std::floor(v);
            const std::size_t base = std::size_t(y) * width + x;
            return (RGB(atlas[base]) * (1 - fx) + RGB(atlas[base + 1]) * fx) * (1 - fy) +
                   (RGB(atlas[base + width]) * (1 - fx) + RGB(atlas[base + width + 1]) * fx) * fy;
        }

        struct Bounds
        {
            unsigned Left, Right, Top, Bottom;
        };

        float ViewportEdge(float ndc, unsigned size)
        {
            return std::clamp(ndc * 0.5f + 0.5f, 0.0f, 1.0f) * size;
        }

        Bounds ProjectBounds(const Maths::Matrix4& vp, Vector3 center, float radius, unsigned width, unsigned height)
        {
            float left = 1, right = -1, top = -1, bottom = 1;
            unsigned behind = 0;
            for (unsigned corner = 0; corner < 8; ++corner)
            {
                const Vector3 offset{corner & 1 ? radius : -radius, corner & 2 ? radius : -radius,
                                     corner & 4 ? radius : -radius};
                const Vector4 clip = vp * Vector4(center + offset, 1);
                if (clip.w <= 1.0e-6f)
                {
                    ++behind;
                    continue;
                }
                left = std::min(left, clip.x / clip.w);
                right = std::max(right, clip.x / clip.w);
                top = std::max(top, clip.y / clip.w);
                bottom = std::min(bottom, clip.y / clip.w);
            }
            if (behind)
            {
                return behind == 8 ? Bounds{} : Bounds{0, width, 0, height};
            }
            return {unsigned(ViewportEdge(left, width)), unsigned(std::ceil(ViewportEdge(right, width))),
                    unsigned(ViewportEdge(-top, height)), unsigned(std::ceil(ViewportEdge(-bottom, height)))};
        }
    }

    bool Renderer::CaptureDDGIDebug(View view, const Techniques::DDGISettings& input)
    {
        FrameCapture& frame = m_LastFrameCapture;
        const Techniques::DDGISettings s = Techniques::SanitizeDDGISettings(input);
        const DDGIExtent extent = DDGIExtents(s)[view == View::GIRaw ? 0 : 1];
        const std::vector<Float4>& atlas = frame.DiagnosticPixels;
        if (atlas.size() != std::size_t(extent.Width) * extent.Height)
        {
            return false;
        }
        const unsigned count = s.CountX * s.CountY * s.CountZ;
        const unsigned width = extent.Width;
        if (view == View::GIRaw)
        {
            frame.RenderDebugStatus += " | Updated probes by ray index";
            DisplayAtlas(frame, width, extent.Height, true, [&](unsigned x, unsigned y)
            {
                return atlas[std::size_t(y) * width + x];
            });
            return true;
        }
        const unsigned halfHeight = (extent.Height - (count + width - 1) / width) / 2;
        if (view != View::DDGIProbeSpheres)
        {
            const bool irradiance = view == View::DDGIIrradianceAtlas;
            DisplayAtlas(frame, width, halfHeight, irradiance, [&](unsigned x, unsigned y)
            {
                const Float4 value = atlas[std::size_t(y + (irradiance ? 0 : halfHeight)) * width + x];
                const float moment = view == View::DDGIMeanSquaredDistance ? value.Y : value.X;
                return irradiance ? value : Float4{moment, moment, moment, 1};
            });
            return true;
        }
        const Maths::Matrix4 vp(m_RasterViewProjection.Values);
        Maths::Matrix4 inverse;
        const std::size_t pixelCount = std::size_t(frame.Width) * frame.Height;
        if (!vp.Inverse(inverse) || frame.ColorRGBA8.size() != pixelCount * 4 || frame.Depth32.size() != pixelCount)
        {
            return false;
        }
        std::vector<float> depth = frame.Depth32;
        frame.GpuColor.reset();
        const Vector3 spacing{s.Spacing[0], s.Spacing[1], s.Spacing[2]};
        const Vector3 origin = Vector3{s.Center[0], s.Center[1], s.Center[2]} -
                               Vector3{float(s.CountX - 1), float(s.CountY - 1), float(s.CountZ - 1)} * spacing * 0.5f;
        const float radius = std::min({spacing.x, spacing.y, spacing.z}) * 0.13f;
        unsigned active = 0;
        for (unsigned probe = 0; probe < count; ++probe)
        {
            const Float4 meta = atlas[std::size_t(halfHeight) * 2 * width + probe];
            const bool valid = meta.W >= 0.5f;
            active += unsigned(valid);
            const Vector3 center = origin + Vector3{float(probe % s.CountX) + meta.X,
                float((probe / s.CountX) % s.CountY) + meta.Y, float(probe / (s.CountX * s.CountY)) + meta.Z} * spacing;
            const Bounds box = ProjectBounds(vp, center, radius, frame.Width, frame.Height);
            for (unsigned y = box.Top; y < box.Bottom; ++y)
            {
                for (unsigned x = box.Left; x < box.Right; ++x)
                {
                    const float u = (float(x) + 0.5f) * 2 / frame.Width - 1;
                    const float v = 1 - (float(y) + 0.5f) * 2 / frame.Height;
                    const Vector4 a = inverse * Vector4{u, v, 0, 1}, b = inverse * Vector4{u, v, 0.5f, 1};
                    if (std::abs(a.w) <= 1.0e-8f || std::abs(b.w) <= 1.0e-8f)
                    {
                        continue;
                    }
                    const Vector3 nearPoint = a.XYZ() / a.w, direction = (b.XYZ() / b.w - nearPoint).Normalized();
                    const Vector3 offset = center - nearPoint;
                    const float along = direction.Dot(offset);
                    const float squared = radius * radius - (offset - direction * along).LengthSquared();
                    if (squared < 0)
                    {
                        continue;
                    }
                    const float root = std::sqrt(squared), t = along >= root ? along - root : along + root;
                    if (t < 0)
                    {
                        continue;
                    }
                    const Vector3 hit = nearPoint + direction * t;
                    const Vector4 clip = vp * Vector4(hit, 1);
                    const std::size_t pixel = std::size_t(y) * frame.Width + x;
                    if (clip.w <= 0 || clip.z < 0 || clip.z > clip.w * depth[pixel])
                    {
                        continue;
                    }
                    depth[pixel] = clip.z / clip.w;
                    const Vector3 color = valid ? DirectionalIrradiance(atlas, width, probe, (hit - center).Normalized())
                                                : Vector3{1, 0, 0};
                    for (unsigned channel = 0; channel < 3; ++channel)
                    {
                        frame.ColorRGBA8[pixel * 4 + channel] = DisplayChannel(color[channel], valid);
                    }
                }
            }
        }
        frame.RenderDebugStatus += " | " + std::to_string(active) + " / " + std::to_string(count) + " active probes";
        return true;
    }
} // namespace Evans::Renderer
