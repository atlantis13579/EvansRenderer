#include <type_traits>
#include <functional>
#include "Renderer/DX12/DxrTransportScene.h"
#include "Renderer/RayTracing/RayLightSampling.h"
#include "Renderer/Lighting/LinearlyTransformedCosines.h"
#include "Maths/ColorSpace.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace Evans::RayTracing
{
    bool BuildDxrTransportScene(const Scene& scene, DxrTransportScene& output, std::string& error)
    {
        using Descriptor = std::array<std::uint32_t, 4>;
        constexpr float Pi = 3.14159265358979323846f;
        DxrTransportScene result;
        const std::array<Evans::Renderer::Float4, 864>& lookup = Renderer::GetLTCTable(false).Entries;
        result.Shading.Texels.assign(lookup.begin() + Renderer::SheenAlbedoOffset, lookup.end());
        std::vector<std::array<Descriptor, 4>> images(scene.Textures.size());
        bool overflow = false;
        std::function<std::array<unsigned int, 4>(unsigned int, unsigned int)> image =
            [&](std::uint32_t index, unsigned channel) -> Descriptor
        {
            if (index >= scene.Textures.size() || !scene.Textures[index].IsValid())
            {
                return {};
            }
            std::array<unsigned int, 4>& cached = images[index][channel];
            if (cached[3])
            {
                return cached;
            }
            const Evans::RayTracing::RayTexture& source = scene.Textures[index];
            const std::uint64_t count = std::uint64_t(source.Width) * source.Height;
            const unsigned long long offset =
                channel < 2 ? result.Shading.Texels.size() : result.Geometry.CoverageTexels.size();
            if (offset + count > UINT32_MAX)
            {
                overflow = true;
                return {};
            }
            cached = {std::uint32_t(offset), source.Width, source.Height, 1};
            const std::vector<unsigned char>& pixels = *source.PixelsRGBA8;
            for (std::size_t i = 0; i < count; ++i)
            {
                if (channel >= 2)
                {
                    result.Geometry.CoverageTexels.push_back(pixels[i * 4 + (channel == 2 ? 3 : 0)] / 255.0f);
                }
                else
                {
                    float rgb[3]{};
                    for (unsigned c = 0; c < 3; ++c)
                    {
                        rgb[c] = pixels[i * 4 + c] / 255.0f;
                        if (!channel)
                        {
                            rgb[c] = Maths::SRGBToLinear(rgb[c]);
                        }
                    }
                    result.Shading.Texels.push_back({rgb[0], rgb[1], rgb[2], pixels[i * 4 + 3] / 255.0f});
                }
            }
            return cached;
        };
        const std::add_pointer_t<float(float, float, float, float)> bounded =
            [](float value, float fallback, float low, float high)
        {
            return std::clamp(std::isfinite(value) ? value : fallback, low, high);
        };
        for (const Evans::RayTracing::Material& source : scene.Materials)
        {
            DxrSurfaceMaterial material{};
            Evans::Renderer::RaySceneSurfaceMaterial& surface = material.Surface;
            const float opacity = bounded(source.Opacity, 1, 0, 1);
            surface.BaseColor = {source.Albedo.X, source.Albedo.Y, source.Albedo.Z, opacity};
            surface.AmbientColor = {source.AmbientColor.X, source.AmbientColor.Y, source.AmbientColor.Z, 0};
            surface.SpecularShininess = {source.SpecularColor.X, source.SpecularColor.Y, source.SpecularColor.Z,
                                         std::max(source.Shininess, 1.0f)};
            surface.Emission = {source.Emission.X, source.Emission.Y, source.Emission.Z,
                                bounded(source.IndexOfRefraction, 0, 0, 4)};
            surface.DiffuseImage = image(source.DiffuseTextureIndex, 0);
            surface.NormalImage = image(source.NormalTextureIndex, 1);
            const Evans::Techniques::SurfaceLobesSettings lobes =
                Techniques::SanitizeSurfaceLobesSettings(source.SurfaceLobes);
            surface.CoatSheen = {lobes.Clearcoat, lobes.ClearcoatRoughness, lobes.Sheen, lobes.SheenRoughness};
            surface.Anisotropy = {lobes.Anisotropy, std::cos(lobes.AnisotropyRotation),
                                  std::sin(lobes.AnisotropyRotation), lobes.SheenTint};
            material.Physical = {bounded(source.Roughness, 0.5f, 0.045f, 1), bounded(source.Metallic, 0, 0, 1),
                                 bounded(source.DielectricReflectance, 0.04f, 0, 1), 0};
            material.MetallicRoughness = image(source.MetallicRoughnessTextureIndex, 1);
            Renderer::RaySceneMaterial coverage{};
            coverage.DiffuseAlpha = image(source.DiffuseTextureIndex, 2);
            coverage.OpacityRed = image(source.OpacityTextureIndex, 3);
            coverage.Coverage = {opacity, bounded(source.AlphaCutoff, 0, 0, 1), 0, 0};
            result.Geometry.Materials.push_back(coverage);
            result.Shading.Materials.push_back(surface);
            result.Materials.push_back(material);
        }
        if (overflow)
        {
            error = "DXR material atlases exceed 32-bit addressing";
            return false;
        }
        std::add_pointer_t<Evans::Renderer::Float4(Evans::RayTracing::Float3, float)> vector =
            [](Float3 value, float w) -> Renderer::Float4
        {
            return {value.X, value.Y, value.Z, w};
        };
        std::function<bool(const Evans::RayTracing::Triangle&)> append = [&](const Triangle& source) -> bool
        {
            if (source.MaterialIndex >= result.Materials.size())
            {
                error = "DXR triangle has no material";
                return false;
            }
            if (result.Geometry.Triangles.size() >= UINT32_MAX / 3u)
            {
                error = "DXR expanded geometry exceeds 32-bit vertex addressing";
                return false;
            }
            Renderer::RaySceneTriangle triangle{};
            triangle.A = vector(source.Position0, bounded(source.VertexOpacity.X, 1, 0, 1));
            triangle.B = vector(source.Position1, bounded(source.VertexOpacity.Y, 1, 0, 1));
            triangle.C = vector(source.Position2, bounded(source.VertexOpacity.Z, 1, 0, 1));
            triangle.UVAB = {source.TexCoord0.X, source.TexCoord0.Y, source.TexCoord1.X, source.TexCoord1.Y};
            triangle.UVC = {source.TexCoord2.X, source.TexCoord2.Y, 0, 0};
            triangle.Metadata = {source.MaterialIndex, std::uint32_t(result.Geometry.Triangles.size()), 0,
                                 source.CastShadows ? 1u : 0u};
            result.Geometry.Triangles.push_back(triangle);
            result.Vertices.insert(result.Vertices.end(), {triangle.A, triangle.B, triangle.C});
            Renderer::RaySceneSurface surface{};
            const Evans::RayTracing::Float3 normal =
                Normalize(Cross(source.Position1 - source.Position0, source.Position2 - source.Position0));
            surface.NormalA = vector(source.SmoothNormals ? source.Normal0 : normal, 0);
            surface.NormalB = vector(source.SmoothNormals ? source.Normal1 : normal, 0);
            surface.NormalC = vector(source.SmoothNormals ? source.Normal2 : normal, 0);
            surface.ColorA = vector(source.Color0, 1);
            surface.ColorB = vector(source.Color1, 1);
            surface.ColorC = vector(source.Color2, 1);
            result.Shading.Surfaces.push_back(surface);
            return true;
        };
        for (const Evans::RayTracing::Triangle& triangle : scene.Triangles)
        {
            if (!append(triangle))
            {
                return false;
            }
        }
        constexpr unsigned Latitudes = 12, Longitudes = 24;
        for (const Evans::RayTracing::Sphere& sphere : scene.Spheres)
        {
            for (unsigned y = 0; y < Latitudes; ++y)
            {
                for (unsigned x = 0; x < Longitudes; ++x)
                {
                    std::function<Evans::RayTracing::Float3(unsigned int, unsigned int)> normal =
                        [&](unsigned u, unsigned v)
                    {
                        const float theta = -Pi * 0.5f + Pi * v / Latitudes, phi = 2 * Pi * u / Longitudes;
                        return Float3{std::cos(theta) * std::cos(phi), std::sin(theta),
                                      std::cos(theta) * std::sin(phi)};
                    };
                    const Float3 normals[]{normal(x, y), normal(x + 1, y), normal(x, y + 1), normal(x + 1, y + 1)};
                    const Float2 uv[]{Float2{float(x) / Longitudes, float(y) / Latitudes},
                                      Float2{float(x + 1) / Longitudes, float(y) / Latitudes},
                                      Float2{float(x) / Longitudes, float(y + 1) / Latitudes},
                                      Float2{float(x + 1) / Longitudes, float(y + 1) / Latitudes}};
                    for (unsigned half = 0; half < 2; ++half)
                    {
                        if ((!half && !y) || (half && y + 1 == Latitudes))
                        {
                            continue;
                        }
                        const unsigned a = 0, b = half ? 2 : 3, c = half ? 3 : 1;
                        Triangle triangle;
                        triangle.Position0 = sphere.Center + normals[a] * sphere.Radius;
                        triangle.Position1 = sphere.Center + normals[b] * sphere.Radius;
                        triangle.Position2 = sphere.Center + normals[c] * sphere.Radius;
                        triangle.Normal0 = normals[a];
                        triangle.Normal1 = normals[b];
                        triangle.Normal2 = normals[c];
                        triangle.TexCoord0 = uv[a];
                        triangle.TexCoord1 = uv[b];
                        triangle.TexCoord2 = uv[c];
                        triangle.SmoothNormals = true;
                        triangle.MaterialIndex = sphere.MaterialIndex;
                        if (!append(triangle))
                        {
                            return false;
                        }
                    }
                }
            }
        }
        const std::function<void(Evans::Renderer::LightType, Evans::RayTracing::Float3, Evans::RayTracing::Float3,
                                 Evans::RayTracing::Float3, float, bool, float, Evans::Renderer::Float2)>
            packLight = [&](Renderer::LightType type, Float3 position, Float3 direction, Float3 color, float intensity,
                            bool shadows, float range, Renderer::Float2 area)
        {
            Renderer::SceneLight light;
            light.Type = type;
            light.Position = {position.X, position.Y, position.Z};
            light.Direction = {direction.X, direction.Y, direction.Z};
            light.Color = {color.X, color.Y, color.Z};
            light.Intensity = intensity;
            light.CastShadows = shadows;
            light.Range = range;
            light.AreaSize = area;
            light.AreaSampleAxisCount = 1;
            light.AreaLTC = false;
            if (type == Renderer::LightType::Spot)
            {
                light.SpotAngles = area;
            }
            result.Lights.push_back(Renderer::BuildShaderLight(light));
        };
        for (const Evans::RayTracing::DirectionalLight& light : scene.DirectionalLights)
        {
            packLight(Renderer::LightType::Directional, {}, Normalize(light.DirectionToLight), light.Color,
                      light.Intensity, light.CastShadows, 0, {});
        }
        for (const Evans::RayTracing::PointLight& light : scene.PointLights)
        {
            packLight(Renderer::LightType::Point, light.Position, {}, light.Color, light.Intensity, light.CastShadows,
                      light.Range, {});
        }
        for (const Evans::RayTracing::RectAreaLight& light : scene.RectAreaLights)
        {
            packLight(Renderer::LightType::RectArea, light.Position, Normalize(light.Direction), light.Color,
                      light.Intensity, light.CastShadows, light.Range, {light.Size.X, light.Size.Y});
        }
        for (const Evans::RayTracing::SpotLight& light : scene.SpotLights)
        {
            packLight(Renderer::LightType::Spot, light.Position, Normalize(light.Direction), light.Color,
                      light.Intensity, light.CastShadows, light.Range,
                      {light.InnerConeDegrees, light.OuterConeDegrees});
        }
        Renderer::RaySceneShadingUpload importance;
        if (!Renderer::BuildRayLightSampling(result.Geometry, result.Shading, scene.Environment.get(), importance,
                                             error))
        {
            return false;
        }
        result.Shading = std::move(importance);
        output = std::move(result);
        error.clear();
        return true;
    }
} // namespace Evans::RayTracing
