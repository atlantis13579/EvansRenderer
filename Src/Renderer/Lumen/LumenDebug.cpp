#include "Renderer/Renderer.h"
#include "Renderer/DebugImage.h"
#include "Maths/Matrix4.h"

namespace Evans::Renderer
{
    namespace
    {
        using View = Techniques::RenderBuffer;
        enum class Source : unsigned { Screen, Geometry, World, Sky, Unknown };

        Source TransportSource(const LumenRadianceSample& sample)
        {
            switch (sample.Hit.Metadata.Z)
            {
            case LumenRadianceScreenSurface:
                return Source::Screen;
            case LumenRadianceWorldCache:
                return Source::World;
            case unsigned(LumenDistanceTraceStatus::Surface):
                return sample.Cache.Z == unsigned(LumenRadianceStatus::Complete) ||
                       sample.Cache.Z == unsigned(LumenRadianceStatus::Partial) ? Source::Geometry : Source::Unknown;
            case unsigned(LumenDistanceTraceStatus::Miss):
                return Source::Sky;
            default:
                return Source::Unknown;
            }
        }

        bool Unproject(const Maths::Matrix4& inverse, float x, float y, float depth, Maths::Vector3& point)
        {
            const Maths::Vector4 h = inverse * Maths::Vector4{x, y, depth, 1};
            if (!std::isfinite(h.w) || std::abs(h.w) <= 1.0e-8f)
            {
                return false;
            }
            point = h.XYZ() / h.w;
            return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
        }

        Float4 CardColor(unsigned id)
        {
            const unsigned hash = (id + 1u) * 2654435761u;
            return {float(64 + (hash & 191)) / 255, float(64 + ((hash >> 8) & 191)) / 255,
                    float(64 + ((hash >> 16) & 191)) / 255, 1};
        }
    }

    bool Renderer::CaptureLumenAtlasDebug(View view)
    {
        const LumenRenderStatus cache = GetLumenGIStatus();
        const LumenSurfaceLayout& layout = cache.SurfaceLayout;
        if (!cache.Surface || !layout.Width || !layout.Height || !(m_RHI->GetLumenLighting() == cache.Lighting))
        {
            return false;
        }
        FrameCapture& frame = m_LastFrameCapture;
        const std::size_t count = std::size_t(layout.Width) * layout.Height;
        if (view == View::LumenCardLighting || view == View::LumenCardLightingStatus)
        {
            std::vector<LumenLightingTexel> texels;
            if (!m_RHI->ReadLumenLighting(cache.Lighting, texels) || texels.size() != count)
            {
                return false;
            }
            DisplayAtlas(frame, layout.Width, layout.Height, view == View::LumenCardLighting, [&](unsigned x, unsigned y)
            {
                const LumenLightingTexel& t = texels[std::size_t(y) * layout.Width + x];
                if (view == View::LumenCardLighting)
                {
                    return t.RadianceCoverage;
                }
                constexpr Float4 palette[]{{}, {0, 1, 0, 1}, {1, 0, 0.7f, 1}, {1, 0, 0, 1}};
                return palette[std::min(t.Metadata.X, 3u)];
            });
            return true;
        }
        std::vector<LumenSurfaceTexel> texels;
        if (!m_RHI->ReadLumenSurface(cache.Surface, texels) || texels.size() != count)
        {
            return false;
        }
        DisplayAtlas(frame, layout.Width, layout.Height, view == View::LumenCardEmission, [&](unsigned x, unsigned y)
        {
            const LumenSurfaceTexel& t = texels[std::size_t(y) * layout.Width + x];
            const Float4 n = t.NormalDepth;
            if (n.X == 0 && n.Y == 0 && n.Z == 0)
            {
                return Float4{};
            }
            switch (view)
            {
            case View::LumenCardNormal: return Float4{0.5f + n.X * 0.5f, 0.5f + n.Y * 0.5f, 0.5f + n.Z * 0.5f, 1};
            case View::LumenCardDepth: return Float4{n.W, n.W, n.W, 1};
            case View::LumenCardEmission: return t.EmissionRoughness;
            default: return t.AlbedoMetallic;
            }
        });
        return true;
    }

    bool Renderer::CaptureLumenWorldDebug(View view)
    {
        if (!m_LumenWorldCache)
        {
            return false;
        }
        const LumenWorldCacheSnapshot& cache = m_LumenWorldCache->Snapshot();
        if (!cache.Radiance || !(cache.Radiance == m_RHI->GetLumenWorldCache().Radiance) ||
            !(cache.Lighting == m_RHI->GetLumenLighting()))
        {
            return false;
        }
        const unsigned cascade = std::min(m_RenderView.WorldCascade, unsigned(cache.Coarser.size()));
        const LumenWorldCacheLayout& layout = cascade ? cache.Coarser[cascade - 1] : cache.Layout;
        const ShaderUInt4 grid = layout.Dimensions;
        const LumenProbeRaySet& probes = cache.Info.Probes;
        const unsigned layers = probes.DepthLayers, rays = probes.RaysPerProbe;
        if (!layers || !grid.X || !grid.Y || !grid.Z || !grid.W || rays != grid.W * grid.W)
        {
            return false;
        }
        const unsigned z = unsigned(std::lround(std::clamp(m_RenderView.Slice, 0.0f, 1.0f) * (grid.Z - 1)));
        const unsigned layer = std::min(m_RenderView.WorldLayer, layers - 1);
        const std::size_t plane = std::size_t(grid.X) * grid.Y, first = (cascade * grid.Z + z) * plane;
        std::vector<LumenRadianceSample> samples;
        if (!m_RHI->ReadLumenRadiance(cache.Radiance, samples) || samples.size() < (first + plane) * layers * rays)
        {
            return false;
        }
        FrameCapture& frame = m_LastFrameCapture;
        frame.RenderDebugStatus += " | Cascade " + std::to_string(cascade) + ", Z " + std::to_string(z) +
                                   ", layer " + std::to_string(layer) + " | Each tile is one directional probe";
        DisplayAtlas(frame, grid.X * grid.W, grid.Y * grid.W, view == View::LumenWorldRadiance, [&](unsigned x, unsigned y)
        {
            const std::size_t probe = first + (y / grid.W) * grid.X + x / grid.W;
            const unsigned ray = (y % grid.W) * grid.W + x % grid.W;
            const LumenRadianceSample& sample = samples[(probe * layers + layer) * rays + ray];
            if (view == View::LumenWorldRadiance)
            {
                return sample.RadianceCoverage;
            }
            if (sample.Hit.Metadata.Z != unsigned(LumenDistanceTraceStatus::Surface))
            {
                return Float4{};
            }
            const float distance = sample.Hit.PositionDistance.W / layout.Distances.Z;
            return Float4{distance, distance, distance, 1};
        });
        return true;
    }

    bool Renderer::CaptureLumenSceneDebug(View view)
    {
        FrameCapture& frame = m_LastFrameCapture;
        const LumenLightingHandle lighting = m_RHI->GetLumenLighting();
        Maths::Matrix4 inverse;
        if (!lighting || !frame.Width || !frame.Height || frame.Depth32.size() != std::size_t(frame.Width) * frame.Height ||
            !Maths::Matrix4(m_RasterViewProjection.Values).Inverse(inverse))
        {
            return false;
        }
        // Query the published scene with camera rays. Match against primary depth so geometry missing
        // from the proxy cannot silently borrow a valid card from a wall behind the receiver.
        constexpr unsigned MaximumSide = 384;
        const unsigned stride = (std::max(frame.Width, frame.Height) + MaximumSide - 1) / MaximumSide;
        const unsigned width = (frame.Width + stride - 1) / stride, height = (frame.Height + stride - 1) / stride;
        std::vector<Float4> colors(std::size_t(width) * height);
        std::vector<unsigned> pixels;
        std::vector<float> depths, footprints;
        LumenRadianceTraceUpload trace;
        trace.Readback = true;
        trace.Trace.HairTransport = false;
        for (unsigned y = 0; y < height; ++y)
        {
            for (unsigned x = 0; x < width; ++x)
            {
                const unsigned sx = std::min(frame.Width - 1, x * stride + stride / 2);
                const unsigned sy = std::min(frame.Height - 1, y * stride + stride / 2);
                const float z = frame.Depth32[std::size_t(sy) * frame.Width + sx];
                if (!(z >= 0 && z < 1))
                {
                    continue;
                }
                const float u = (sx + 0.5f) * 2 / frame.Width - 1, v = 1 - (sy + 0.5f) * 2 / frame.Height;
                Maths::Vector3 origin, surface, neighbor;
                if (!Unproject(inverse, u, v, 0, origin) || !Unproject(inverse, u, v, z, surface) ||
                    !Unproject(inverse, u + 2.0f / frame.Width, v, z, neighbor))
                {
                    continue;
                }
                const Maths::Vector3 offset = surface - origin;
                const float distance = offset.Length(), footprint = (surface - neighbor).Length();
                if (!std::isfinite(distance) || !std::isfinite(footprint) || distance <= 0)
                {
                    continue;
                }
                const Maths::Vector3 direction = offset / distance;
                pixels.push_back(y * width + x);
                depths.push_back(distance);
                footprints.push_back(footprint);
                trace.Trace.Rays.push_back({{origin.x, origin.y, origin.z, 0},
                    {direction.x, direction.y, direction.z, distance + std::max(distance * 0.05f, footprint * 4)}});
            }
        }
        if (!pixels.empty())
        {
            LumenRadianceTraceResult result;
            if (!m_RHI->TraceLumenRadiance(lighting, trace, result))
            {
                frame.RenderDebugStatus += " | " + m_RHI->GetLastError();
                return false;
            }
            const bool released = m_RHI->DestroyLumenRadiance(result.Handle);
            if (!released || result.Samples.size() != pixels.size())
            {
                return false;
            }
            for (std::size_t i = 0; i < result.Samples.size(); ++i)
            {
                const LumenRadianceSample& sample = result.Samples[i];
                const LumenDistanceHit& hit = sample.Hit;
                const float tolerance = std::max(footprints[i] * 2, hit.Uncertainty.X + hit.Uncertainty.Y);
                const bool matches = hit.Metadata.Z == unsigned(LumenDistanceTraceStatus::Surface) &&
                                     std::abs(hit.PositionDistance.W - depths[i]) <= tolerance;
                if (view == View::LumenSurfaceCoverage)
                {
                    if (hit.Metadata.Z == unsigned(LumenDistanceTraceStatus::Unresolved))
                    {
                        colors[pixels[i]] = {0.45f, 0, 1, 1};
                    }
                    else if (!matches)
                    {
                        colors[pixels[i]] = {1, 0, 0, 1};
                    }
                    else if (sample.Cache.Z == unsigned(LumenRadianceStatus::Complete))
                    {
                        colors[pixels[i]] = {0, sample.RadianceCoverage.W, 0, 1};
                    }
                    else if (sample.Cache.Z == unsigned(LumenRadianceStatus::Partial))
                    {
                        colors[pixels[i]] = {1, 0.8f, 0, 1};
                    }
                    else
                    {
                        colors[pixels[i]] = {1, 0, 0.65f, 1};
                    }
                }
                else if (matches && sample.Cache.X != LumenLookupMissingCard)
                {
                    colors[pixels[i]] = view == View::LumenCardId ? CardColor(sample.Cache.X) : sample.RadianceCoverage;
                }
            }
        }
        DisplayAtlas(frame, width, height, view == View::LumenSceneRadiance, [&](unsigned x, unsigned y)
        {
            return colors[std::size_t(y) * width + x];
        });
        return true;
    }

    bool Renderer::CaptureLumenProbeDebug(View view)
    {
        FrameCapture& frame = m_LastFrameCapture;
        const unsigned width = frame.RenderWidth ? frame.RenderWidth : frame.Width;
        const unsigned height = frame.RenderHeight ? frame.RenderHeight : frame.Height;
        const unsigned tile = frame.LumenDebugTileSide;
        const LumenRadianceHandle rays{frame.LumenDebugRays};
        const LumenProbeHandle irradiance{frame.LumenDebugProbes};
        std::vector<LumenProbeOrigin> origins;
        if (!rays || !irradiance || !tile || !width || !height || !m_RHI->ReadLumenProbeOrigins(rays, origins) ||
            origins.empty())
        {
            return false;
        }
        const unsigned columns = (width + tile - 1) / tile, rows = (height + tile - 1) / tile;
        std::vector<std::vector<unsigned>> buckets(std::size_t(columns) * rows);
        std::vector<Float4> colors(origins.size());
        std::vector<LumenRadianceSample> samples;
        std::vector<LumenProbeIrradiance> probes;
        if (view == View::LumenTraceSource || view == View::GIRaw)
        {
            if (!m_RHI->ReadLumenRadiance(rays, samples) || samples.empty() || samples.size() % origins.size())
            {
                return false;
            }
            if (view == View::GIRaw)
            {
                const unsigned raysPerProbe = unsigned(samples.size() / origins.size());
                const unsigned side = unsigned(std::ceil(std::sqrt(double(raysPerProbe))));
                const unsigned across = std::max(1u, unsigned(std::ceil(std::sqrt(double(origins.size()) * width / height))));
                const unsigned down = (unsigned(origins.size()) + across - 1) / across;
                frame.RenderDebugStatus += " | Raw probe radiance before sky lighting | One tile per probe, rays in row order";
                DisplayAtlas(frame, across * side, down * side, true, [&](unsigned x, unsigned y)
                {
                    const std::size_t probe = (y / side) * across + x / side;
                    const unsigned ray = (y % side) * side + x % side;
                    return probe < origins.size() && ray < raysPerProbe ? samples[probe * raysPerProbe + ray].RadianceCoverage :
                                                                         Float4{};
                });
                return true;
            }
        }
        else if (!m_RHI->ReadLumenProbes(irradiance, probes) || probes.size() != origins.size())
        {
            return false;
        }
        const std::size_t rayCount = samples.size() / origins.size();
        for (unsigned i = 0; i < origins.size(); ++i)
        {
            const ShaderUInt4& id = origins[i].Metadata;
            if (id.Y || id.Z >= width || id.W >= height)
            {
                continue;
            }
            buckets[(id.W / tile) * columns + id.Z / tile].push_back(i);
            if (view == View::LumenTraceSource)
            {
                constexpr Float4 palette[]{{0, 1, 1, 1}, {0, 1, 0, 1}, {1, 0.5f, 0, 1}, {0, 0.3f, 1, 1}, {1, 0, 1, 1}};
                if (m_RenderView.ProbeRay >= 0)
                {
                    const std::size_t ray = std::min<std::size_t>(m_RenderView.ProbeRay, rayCount - 1);
                    colors[i] = palette[unsigned(TransportSource(samples[i * rayCount + ray]))];
                }
                else
                {
                    std::array<unsigned, 5> counts{};
                    for (std::size_t j = 0; j < rayCount; ++j)
                    {
                        ++counts[unsigned(TransportSource(samples[i * rayCount + j]))];
                    }
                    colors[i] = palette[std::max_element(counts.begin(), counts.end()) - counts.begin()];
                }
            }
            else if (view == View::LumenProbeCoverage)
            {
                const Float4 c = probes[i].Coverage;
                colors[i] = {1 - c.X, c.X, c.Z, 1};
            }
            else
            {
                const Float4 sh = probes[i].Coefficients[0];
                constexpr float Y00 = 0.28209479f;
                colors[i] = {sh.X * Y00, sh.Y * Y00, sh.Z * Y00, 1};
            }
        }
        DisplayAtlas(frame, width, height, view == View::LumenProbeIrradiance, [&](unsigned x, unsigned y)
        {
            Float4 color{};
            float nearest = std::numeric_limits<float>::max();
            for (unsigned i : buckets[(y / tile) * columns + x / tile])
            {
                const float dx = float(x) - origins[i].Metadata.Z, dy = float(y) - origins[i].Metadata.W;
                const float distance = dx * dx + dy * dy;
                if (distance < nearest)
                {
                    nearest = distance;
                    color = colors[i];
                }
            }
            return color;
        });
        return true;
    }
} // namespace Evans::Renderer
