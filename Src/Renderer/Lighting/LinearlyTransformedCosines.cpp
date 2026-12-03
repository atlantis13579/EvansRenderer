#include <functional>
#include "Renderer/Lighting/LinearlyTransformedCosines.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace Evans::Renderer
{
    namespace
    {
        // Heitz et al., SIGGRAPH 2016. Fit the normalized GGX projected BRDF
        // with a linear image of the cosine density. Coefficients are generated
        // once from the BRDF, without an imported lookup texture or asset.
        constexpr double Pi = 3.14159265358979323846;
        constexpr unsigned SampleCount = 256, FitIterations = 96;
        struct V3
        {
            double X, Y, Z;
        };
        V3 operator+(V3 a, V3 b)
        {
            return {a.X + b.X, a.Y + b.Y, a.Z + b.Z};
        }
        V3 operator*(V3 a, double b)
        {
            return {a.X * b, a.Y * b, a.Z * b};
        }
        double Dot(V3 a, V3 b)
        {
            return a.X * b.X + a.Y * b.Y + a.Z * b.Z;
        }
        V3 Unit(V3 v)
        {
            return v * (1 / std::sqrt(std::max(Dot(v, v), 1e-30)));
        }
        double RadicalInverse(unsigned bits)
        {
            bits = (bits << 16) | (bits >> 16);
            bits = ((bits & 0x55555555u) << 1) | ((bits & 0xaaaaaaaau) >> 1);
            bits = ((bits & 0x33333333u) << 2) | ((bits & 0xccccccccu) >> 2);
            bits = ((bits & 0x0f0f0f0fu) << 4) | ((bits & 0xf0f0f0f0u) >> 4);
            bits = ((bits & 0x00ff00ffu) << 8) | ((bits & 0xff00ff00u) >> 8);
            return double(bits) / 4294967296.0;
        }
        double Distribution(double cosine, double alpha)
        {
            const double a2 = alpha * alpha, d = cosine * cosine * (a2 - 1) + 1;
            return a2 / (Pi * d * d);
        }
        double Smith(double cosine, double alpha)
        {
            if (cosine <= 0)
            {
                return 0;
            }
            return 2 * cosine / (cosine + std::sqrt(alpha * alpha + (1 - alpha * alpha) * cosine * cosine));
        }
        struct Sample
        {
            V3 Direction;
            double Target, Weight;
        };
        using Parameters = std::array<double, 4>;
        struct Fit
        {
            std::array<Sample, SampleCount * 2> Samples;
            double Energy = 0, Fresnel = 0;
            Fit(double roughness, double cosine)
            {
                const double alpha = roughness * roughness;
                const V3 view{std::sqrt(1 - cosine * cosine), 0, cosine};
                const std::function<double(V3, double&)> evaluate = [&](V3 light, double& pdf)
                {
                    V3 half = Unit(view + light);
                    if (half.Z < 0)
                    {
                        half = half * (-1);
                    }
                    const double hv = Dot(half, view);
                    pdf = std::abs(hv) > 1e-15 ? Distribution(half.Z, alpha) * half.Z / (4 * std::abs(hv)) : 0;
                    return light.Z > 0 && half.Z > 0 && hv > 0 ? Distribution(half.Z, alpha) * Smith(cosine, alpha) *
                                                                     Smith(light.Z, alpha) / (4 * cosine)
                                                               : 0;
                };
                for (unsigned index = 0; index < SampleCount; ++index)
                {
                    const double u = (index + 0.5) / SampleCount, v = RadicalInverse(index), phi = 2 * Pi * v;
                    const double hz = std::sqrt((1 - u) / (1 + (alpha * alpha - 1) * u)),
                                 hr = std::sqrt(std::max(1 - hz * hz, 0.0));
                    const V3 half{hr * std::cos(phi), hr * std::sin(phi), hz};
                    const double hv = Dot(half, view);
                    const V3 light = half * (2 * hv) + view * (-1);
                    double pdf = 0;
                    const double target = evaluate(light, pdf);
                    const double contribution = pdf > 1e-30 ? target / pdf : 0;
                    Energy += contribution / SampleCount;
                    Fresnel += contribution * std::pow(std::max(1 - hv, 0.0), 5) / SampleCount;
                    Samples[index] = {light, target, 1 / std::max(0.5 * pdf + 0.5 / (4 * Pi), 1e-30)};
                    const double z = 1 - 2 * u, r = std::sqrt(std::max(1 - z * z, 0.0));
                    const V3 uniform{r * std::cos(phi), r * std::sin(phi), z};
                    const double uniformTarget = evaluate(uniform, pdf);
                    Samples[index + SampleCount] = {uniform, uniformTarget,
                                                    1 / std::max(0.5 * pdf + 0.5 / (4 * Pi), 1e-30)};
                }
                Energy = std::clamp(Energy, 1e-5, 1.0);
                Fresnel = std::clamp(Fresnel, 0.0, Energy);
                for (Sample& sample : Samples)
                {
                    sample.Target /= Energy;
                }
            }
            double Error(const Parameters& p) const
            {
                if (std::abs(p[0]) > 12 || std::abs(p[1]) > 12 || std::abs(p[2]) > 40 || std::abs(p[3]) > 40)
                {
                    return 1e30;
                }
                const double a = std::exp(p[0]), c = std::exp(p[1]), b = a * p[2], d = p[3], det = c * (a - b * d);
                if (!(det > 1e-8))
                {
                    return 1e30;
                }
                double result = 0;
                for (const Sample& sample : Samples)
                {
                    const V3& l = sample.Direction;
                    const V3 transformed{a * l.X + b * l.Z, c * l.Y, d * l.X + l.Z};
                    const double squared = std::max(Dot(transformed, transformed), 1e-30);
                    // Spherical change-of-variables determinant times cosine density.
                    const double density = std::max(transformed.Z, 0.0) * det / (Pi * squared * squared);
                    const double difference =
                        std::sqrt(std::max(sample.Target, 0.0)) - std::sqrt(std::max(density, 0.0));
                    result += difference * difference * sample.Weight;
                }
                return result / (SampleCount * 2);
            }
            Parameters Solve(Parameters seed) const
            {
                struct Vertex
                {
                    Parameters P;
                    double Error;
                };
                std::array<Vertex, 5> simplex;
                simplex[0] = {seed, Error(seed)};
                for (unsigned axis = 0; axis < 4; ++axis)
                {
                    std::array<double, 4> p = seed;
                    p[axis] += axis < 2 ? 0.15 : 0.08;
                    simplex[axis + 1] = {p, Error(p)};
                }
                const std::function<Vertex(const std::array<double, 4>&, const std::array<double, 4>&, double)>
                    candidate = [&](const Parameters& center, const Parameters& worst, double scale)
                {
                    Parameters p;
                    for (unsigned i = 0; i < 4; ++i)
                    {
                        p[i] = center[i] + scale * (center[i] - worst[i]);
                    }
                    return Vertex{p, Error(p)};
                };
                for (unsigned iteration = 0; iteration < FitIterations; ++iteration)
                {
                    std::sort(simplex.begin(), simplex.end(),
                              [](const Vertex& a, const Vertex& b)
                              {
                                  return a.Error < b.Error;
                              });
                    Parameters center{};
                    for (unsigned i = 0; i < 4; ++i)
                    {
                        for (unsigned axis = 0; axis < 4; ++axis)
                        {
                            center[axis] += simplex[i].P[axis] * 0.25;
                        }
                    }
                    Vertex reflected = candidate(center, simplex[4].P, 1);
                    if (reflected.Error < simplex[0].Error)
                    {
                        Vertex expanded = candidate(center, simplex[4].P, 2);
                        simplex[4] = expanded.Error < reflected.Error ? expanded : reflected;
                    }
                    else if (reflected.Error < simplex[3].Error)
                    {
                        simplex[4] = reflected;
                    }
                    else
                    {
                        const bool outside = reflected.Error < simplex[4].Error;
                        Vertex contracted = candidate(center, simplex[4].P, outside ? 0.5 : -0.5);
                        if (contracted.Error < (outside ? reflected.Error : simplex[4].Error))
                        {
                            simplex[4] = contracted;
                        }
                        else
                        {
                            for (unsigned i = 1; i < 5; ++i)
                            {
                                for (unsigned axis = 0; axis < 4; ++axis)
                                {
                                    simplex[i].P[axis] = (simplex[i].P[axis] + simplex[0].P[axis]) * 0.5;
                                }
                                simplex[i].Error = Error(simplex[i].P);
                            }
                        }
                    }
                }
                return std::min_element(simplex.begin(), simplex.end(),
                                        [](const Vertex& a, const Vertex& b)
                                        {
                                            return a.Error < b.Error;
                                        })
                    ->P;
            }
        };
        double SheenLambda(double cosine, double alpha)
        {
            const double blend = (1 - alpha) * (1 - alpha);
            const std::function<double(double)> curve = [&](double x)
            {
                const double a = 21.5473 + (25.3245 - 21.5473) * blend, b = 3.82987 + (3.32435 - 3.82987) * blend;
                const double c = 0.19823 + (0.16801 - 0.19823) * blend, d = -1.97760 + (-1.27393 + 1.97760) * blend,
                             e = -4.32054 + (-4.85967 + 4.32054) * blend;
                return a / (1 + b * std::pow(std::max(x, 0.0), c)) + d * x + e;
            };
            return std::exp(cosine < 0.5 ? curve(cosine) : 2 * curve(0.5) - curve(1 - cosine));
        }
        LTCTable BuildTable(bool fitAreaLights)
        {
            LTCTable table{};
            if (fitAreaLights)
            {
                for (unsigned y = 0; y < LTCSide; ++y)
                {
                    const double v = double(y) / (LTCSide - 1), cosine = std::max(1 - v * v, 0.05),
                                 sine = std::sqrt(1 - cosine * cosine);
                    Parameters previous{};
                    for (int x = int(LTCSide) - 1; x >= 0; --x)
                    {
                        const double roughness = std::max(double(x) / (LTCSide - 1), 0.045),
                                     alpha = roughness * roughness;
                        Parameters seed{std::log(1 / (2 * alpha)), std::log(1 / (2 * alpha * cosine)), sine / cosine,
                                        -sine / cosine};
                        Fit fit(roughness, cosine);
                        if (x < int(LTCSide) - 1 && fit.Error(previous) < fit.Error(seed))
                        {
                            seed = previous;
                        }
                        previous = fit.Solve(seed);
                        const double a = std::exp(previous[0]), c = std::exp(previous[1]);
                        const unsigned int index = (y * LTCSide + unsigned(x)) * 2;
                        table.Entries[index] = {float(a), float(c), float(a * previous[2]), float(previous[3])};
                        table.Entries[index + 1] = {float(fit.Energy), float(fit.Fresnel), 0, 0};
                    }
                }
            }
            // Integrate the Charlie distribution and masking directional albedo for energy-
            // conserving cloth layering. The native table stores four scalar cells
            // per vector and shares the existing immutable lighting lookup buffer.
            constexpr unsigned SheenSamples = 512;
            for (unsigned y = 0; y < SheenAlbedoSide; ++y)
            {
                for (unsigned x = 0; x < SheenAlbedoSide; ++x)
                {
                    const double cosine = 0.01 + 0.99 * y / (SheenAlbedoSide - 1),
                                 roughness = 0.07 + 0.93 * x / (SheenAlbedoSide - 1);
                    const double alpha = roughness * roughness;
                    const V3 view{std::sqrt(1 - cosine * cosine), 0, cosine};
                    double energy = 0;
                    for (unsigned sample = 0; sample < SheenSamples; ++sample)
                    {
                        const double nl = (sample + 0.5) / SheenSamples, radius = std::sqrt(1 - nl * nl),
                                     phi = 2 * Pi * RadicalInverse(sample);
                        const V3 light{radius * std::cos(phi), radius * std::sin(phi), nl};
                        const V3 half = Unit(view + light);
                        const double d =
                            (2 + 1 / alpha) * std::pow(std::max(1 - half.Z * half.Z, 0.0), 0.5 / alpha) / (2 * Pi);
                        const double visibility =
                            1 / (4 * cosine * nl * (1 + SheenLambda(cosine, alpha) + SheenLambda(nl, alpha)));
                        energy += d * visibility * nl * (2 * Pi / SheenSamples);
                    }
                    const unsigned cell = y * SheenAlbedoSide + x;
                    Evans::Renderer::Float4& packed = table.Entries[SheenAlbedoOffset + cell / 4];
                    const float value = float(std::clamp(energy, 0.0, 1.0));
                    if (cell % 4 == 0)
                    {
                        packed.X = value;
                    }
                    else if (cell % 4 == 1)
                    {
                        packed.Y = value;
                    }
                    else if (cell % 4 == 2)
                    {
                        packed.Z = value;
                    }
                    else
                    {
                        packed.W = value;
                    }
                }
            }
            return table;
        }
    } // namespace
    const LTCTable& GetLTCTable(bool fitAreaLights)
    {
        if (fitAreaLights)
        {
            static const LTCTable table = BuildTable(true);
            return table;
        }
        static const LTCTable sheen = BuildTable(false);
        return sheen;
    }
} // namespace Evans::Renderer
