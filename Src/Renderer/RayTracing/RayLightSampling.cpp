#include "Renderer/RayTracing/RayLightSampling.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace Evans::Renderer
{
    namespace
    {
        double Luminance(Float3 value)
        {
            return std::max(0.0, 0.2126 * value.X + 0.7152 * value.Y + 0.0722 * value.Z);
        }
        double PrimitiveArea(const RaySceneTriangle& t)
        {
            const double ax = double(t.B.X) - t.A.X, ay = double(t.B.Y) - t.A.Y, az = double(t.B.Z) - t.A.Z;
            const double bx = double(t.C.X) - t.A.X, by = double(t.C.Y) - t.A.Y, bz = double(t.C.Z) - t.A.Z;
            return std::hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx) * 0.5;
        }
        double SolidAngle(double x, double y)
        {
            return std::atan2(x * y, std::sqrt(x * x + y * y + 1));
        }
        bool PackDistribution(std::vector<Float4>& atlas, std::size_t offset, const std::vector<double>& weights)
        {
            double total = 0;
            for (double weight : weights)
            {
                total += weight;
            }
            if (!(total > 0) || !std::isfinite(total))
            {
                return false;
            }
            double accumulated = 0;
            float previous = 0;
            for (std::size_t i = 0; i < weights.size(); ++i)
            {
                accumulated += weights[i];
                const float cdf =
                    i + 1 == weights.size() ? 1.0f : std::clamp(float(accumulated / total), previous, 1.0f);
                // Store the represented PMF, so float CDF quantization cannot
                // disagree with the PDF used by the light/BSDF MIS estimator.
                atlas[offset + i].X = cdf;
                atlas[offset + i].Y = cdf - previous;
                previous = cdf;
            }
            return true;
        }
    } // namespace
    bool BuildRayLightSampling(const RaySceneUpload& geometry, const RaySceneShadingUpload& materials,
                               const EnvironmentRadiance* environment, RaySceneShadingUpload& output,
                               std::string& error)
    {
        if (materials.Materials.size() != geometry.Materials.size() || materials.SamplingAtlasOffset != UINT32_MAX)
        {
            error = "Light importance requires an unextended material snapshot";
            return false;
        }
        constexpr unsigned MaximumEnvironmentSide = 256;
        const unsigned side = environment ? std::min(environment->Resolution, MaximumEnvironmentSide) : 0;
        const std::uint64_t pixels = 6ull * side * side;
        const std::uint64_t required = materials.Texels.size() + geometry.Triangles.size() + pixels * 2;
        if (required > UINT32_MAX)
        {
            error = "Ray light importance exceeds 32-bit atlas addressing";
            return false;
        }
        RaySceneShadingUpload candidate = materials;
        candidate.SamplingAtlasOffset = unsigned(candidate.Texels.size());
        candidate.Importance.X = unsigned(candidate.Texels.size());
        candidate.Texels.resize(std::size_t(required));
        std::vector<double> weights(geometry.Triangles.size());
        for (std::size_t i = 0; i < geometry.Triangles.size(); ++i)
        {
            const Evans::Renderer::RaySceneTriangle& triangle = geometry.Triangles[i];
            const Evans::Renderer::RaySceneSurfaceMaterial& material = materials.Materials[triangle.Metadata[0]];
            const double area = PrimitiveArea(triangle);
            if (!std::isfinite(area) || area > std::numeric_limits<float>::max())
            {
                error = "Emissive triangle area exceeds FP32 range";
                return false;
            }
            candidate.Texels[candidate.Importance.X + i].Z = float(area);
            weights[i] = material.Emission.W > 1.0f
                             ? 0.0
                             : area * Luminance({material.Emission.X, material.Emission.Y, material.Emission.Z});
        }
        candidate.ImportanceWeights.Y =
            PackDistribution(candidate.Texels, candidate.Importance.X, weights) ? 1.0f : 0.0f;
        candidate.Importance.Y = candidate.Importance.X + unsigned(geometry.Triangles.size());
        candidate.Importance.Z = candidate.Importance.Y + unsigned(pixels);
        candidate.Importance.W = side;
        if (side)
        {
            const std::size_t expected = std::size_t(environment->Resolution) * environment->Resolution * 4;
            for (const std::vector<unsigned short>& face : environment->FacesRGBA16)
            {
                if (face.size() != expected)
                {
                    error = "Ray environment has incomplete HDR cube faces";
                    return false;
                }
            }
            weights.assign(std::size_t(pixels), 0);
            for (unsigned face = 0; face < 6; ++face)
            {
                for (unsigned y = 0; y < side; ++y)
                {
                    for (unsigned x = 0; x < side; ++x)
                    {
                        const unsigned int beginX = x * environment->Resolution / side,
                                           endX = (x + 1) * environment->Resolution / side;
                        const unsigned int beginY = y * environment->Resolution / side,
                                           endY = (y + 1) * environment->Resolution / side;
                        double red = 0, green = 0, blue = 0;
                        for (unsigned sy = beginY; sy < endY; ++sy)
                        {
                            for (unsigned sx = beginX; sx < endX; ++sx)
                            {
                                const Evans::Renderer::Float3 value = environment->Texel(EnvironmentFace(face), sx, sy);
                                red += value.X;
                                green += value.Y;
                                blue += value.Z;
                            }
                        }
                        const double count = double(endX - beginX) * (endY - beginY);
                        Float3 radiance{float(red / count), float(green / count), float(blue / count)};
                        const unsigned int index = (face * side + y) * side + x;
                        candidate.Texels[candidate.Importance.Z + index] = {radiance.X, radiance.Y, radiance.Z, 0};
                        const double x0 = 2.0 * x / side - 1, x1 = 2.0 * (x + 1) / side - 1, y0 = 2.0 * y / side - 1,
                                     y1 = 2.0 * (y + 1) / side - 1;
                        const double measure =
                            SolidAngle(x1, y1) - SolidAngle(x0, y1) - SolidAngle(x1, y0) + SolidAngle(x0, y0);
                        weights[index] = Luminance(radiance) * measure;
                    }
                }
            }
            candidate.ImportanceWeights.X =
                PackDistribution(candidate.Texels, candidate.Importance.Y, weights) ? 1.0f : 0.0f;
        }
        output = std::move(candidate);
        error.clear();
        return true;
    }
} // namespace Evans::Renderer
