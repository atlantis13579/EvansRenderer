#include <functional>
#include "Editor/Campfire.h"
#include "Editor/BigWorld.hpp"
#include "Renderer/Particles/ParticleSystem.h"
#include <algorithm>
#include <cmath>

namespace Evans::Editor
{
    namespace
    {
        constexpr float Pi = 3.14159265359f;
        void AddNode(SceneSnapshot& scene, const char* name, MeshAsset mesh, Float3 position, SceneNodeId id)
        {
            SceneNode node;
            node.Name = name;
            node.Id = id;
            node.LocalTransform.Translation = position;
            node.Mesh = std::make_shared<MeshAsset>(std::move(mesh));
            scene.Nodes.push_back(std::move(node));
        }
        void Log(MeshAsset& mesh, Float3 center, float angle, float length, float radius, bool charred)
        {
            constexpr unsigned sides = 12;
            const Float3 axis{std::cos(angle), 0, std::sin(angle)}, side{-axis.Z, 0, axis.X};
            const std::function<Evans::Editor::Float3(float, float, float)> point = [&](float end, float theta, float r)
            {
                return Float3{center.X + axis.X * end + side.X * std::cos(theta) * r, center.Y + std::sin(theta) * r,
                              center.Z + axis.Z * end + side.Z * std::cos(theta) * r};
            };
            for (unsigned i = 0; i < sides; ++i)
            {
                const float a = i * 2 * Pi / sides, b = (i + 1) * 2 * Pi / sides;
                const float grain = 0.7f + 0.3f * std::sin(i * 8.1f + center.X * 3);
                const Color bark = charred ? Color{0.14f * grain, 0.065f * grain, 0.028f * grain, 1}
                                           : Color{0.32f * grain, 0.16f * grain, 0.055f * grain, 1};
                const unsigned int base = unsigned(mesh.Vertices.size());
                for (const Evans::Editor::Float2 sample :
                     {Float2{-0.5f, a}, Float2{0.5f, a}, Float2{0.5f, b}, Float2{-0.5f, b}})
                {
                    mesh.Vertices.push_back(
                        {point(sample.X * length, sample.Y, radius * (1 + 0.05f * std::sin(i * 7.f))),
                         {side.X * std::cos(sample.Y), std::sin(sample.Y), side.Z * std::cos(sample.Y)},
                         {sample.X + 0.5f, sample.Y / (2 * Pi)},
                         bark});
                }
                mesh.Indices.insert(mesh.Indices.end(), {base, base + 2, base + 1, base, base + 3, base + 2});
                for (float end : {-0.5f, 0.5f})
                {
                    const unsigned int cap = unsigned(mesh.Vertices.size());
                    const Float3 normal{axis.X * end * 2, 0, axis.Z * end * 2};
                    const Color wood = charred ? Color{0.20f, 0.10f, 0.035f, 1} : Color{0.62f, 0.40f, 0.19f, 1};
                    for (Evans::Editor::Float3 p :
                         {point(end * length, 0, 0), point(end * length, a, radius), point(end * length, b, radius)})
                    {
                        mesh.Vertices.push_back({p, normal, {}, wood});
                    }
                    if (end > 0)
                    {
                        mesh.Indices.insert(mesh.Indices.end(), {cap, cap + 1, cap + 2});
                    }
                    else
                    {
                        mesh.Indices.insert(mesh.Indices.end(), {cap, cap + 2, cap + 1});
                    }
                }
            }
        }
        void Emitter(SceneSnapshot& scene, const char* name, Renderer::ParticleEmitter emitter, Float3 origin,
                     Color emission, Color diffuse, float opacity, SceneNodeId id)
        {
            const Evans::Renderer::MeshData source = Renderer::BuildParticleMesh(emitter);
            MeshAsset mesh;
            mesh.Name = name;
            mesh.Indices = source.Indices;
            for (const Evans::Renderer::Vertex& v : source.Vertices)
            {
                mesh.Vertices.push_back({{v.Position.X, v.Position.Y, v.Position.Z},
                                         {v.Normal.X, v.Normal.Y, v.Normal.Z},
                                         {v.TexCoord.X, v.TexCoord.Y},
                                         {v.Color.X, v.Color.Y, v.Color.Z, v.Color.W}});
            }
            mesh.Sections.push_back({name, 0, unsigned(mesh.Indices.size())});
            Material material;
            material.Name = name;
            material.Diffuse = diffuse;
            material.Emissive = emission;
            material.Opacity = opacity;
            material.Roughness = 1;
            const std::shared_ptr<const Evans::Renderer::ImageData> sprite = Renderer::BuildParticleSprite();
            std::shared_ptr<Evans::Editor::ImageAsset> image = std::make_shared<ImageAsset>();
            image->Width = sprite->Width;
            image->Height = sprite->Height;
            image->PixelsRGBA8 = sprite->PixelsRGBA8;
            material.DiffuseImage = image;
            scene.Materials.push_back(std::move(material));
            AddNode(scene, name, std::move(mesh), origin, id);
            scene.Nodes.back().Selectable = false;
            scene.Nodes.back().Particles = source.Particles;
        }
    } // namespace
    void BuildCampfire(SceneSnapshot& scene, const BigWorldSettings& settings)
    {
        const Float3 location{20, BigWorldHeight(settings, 20, LakeRadius + 15) + 0.12f, LakeRadius + 15};
        Material wood;
        wood.Name = "Campfire wood";
        wood.Diffuse = {1, 1, 1, 1};
        wood.Roughness = 0.97f;
        scene.Materials.push_back(wood);
        MeshAsset logs;
        logs.Name = "Crossed burning logs";
        for (unsigned layer = 0; layer < 3; ++layer)
        {
            for (float offset : {-0.45f, 0.45f})
            {
                Log(logs, {layer % 2 ? offset : 0, 0.24f + layer * 0.32f, layer % 2 ? 0 : offset},
                    layer % 2 ? Pi * 0.5f : 0.1f, 2.4f - layer * 0.22f, 0.22f, true);
            }
        }
        logs.Sections.push_back({wood.Name, 0, unsigned(logs.Indices.size())});
        AddNode(scene, "Campfire logs", std::move(logs), location, 95001);
        MeshAsset stock;
        stock.Name = "Stacked firewood";
        for (unsigned row = 0; row < 3; ++row)
        {
            for (unsigned i = 0; i < 3 - row; ++i)
            {
                Log(stock, {3.3f + (float(i) - 1 + row * 0.5f) * 0.43f, 0.22f + row * 0.36f, 0.3f}, Pi * 0.5f, 1.6f,
                    0.21f, false);
            }
        }
        stock.Sections.push_back({wood.Name, 0, unsigned(stock.Indices.size())});
        AddNode(scene, "Firewood stack", std::move(stock), location, 95002);
        Renderer::ParticleEmitter flames;
        flames.Capacity = 240;
        flames.Radius = 0.6f;
        flames.Lifetime = 1.5f;
        flames.Velocity = {0, 2.2f, 0};
        flames.StartSize = 1.05f;
        flames.EndSize = 0.03f;
        flames.Stretch = 1.7f;
        flames.Turbulence = 0.32f;
        const Float3 origin{location.X, location.Y + 0.45f, location.Z};
        Emitter(scene, "Campfire flames", flames, origin, {5.5f, 1.05f, 0.06f, 1}, {0, 0, 0, 1}, 0.72f, 95003);
        Evans::Renderer::ParticleEmitter core = flames;
        core.Capacity = 96;
        core.Radius = 0.32f;
        core.Lifetime = 0.7f;
        core.StartSize = 0.65f;
        core.Seed = 43;
        Emitter(scene, "Campfire core", core, origin, {9, 4.5f, 0.7f, 1}, {0, 0, 0, 1}, 0.62f, 95004);
        Evans::Renderer::ParticleEmitter sparks = flames;
        sparks.Capacity = 64;
        sparks.Radius = 0.4f;
        sparks.Lifetime = 2.4f;
        sparks.StartSize = 0.055f;
        sparks.EndSize = 0.008f;
        sparks.Velocity = {0, 3.8f, 0};
        sparks.VelocitySpread = {1.1f, 1.3f, 1.1f};
        sparks.Acceleration = {0, -0.8f, 0};
        sparks.Drag = 0.12f;
        sparks.Stretch = 2.4f;
        sparks.Seed = 71;
        Emitter(scene, "Campfire sparks", sparks, origin, {12, 3.4f, 0.2f, 1}, {0, 0, 0, 1}, 0.95f, 95005);
        Evans::Renderer::ParticleEmitter smoke = flames;
        smoke.Capacity = 100;
        smoke.Lifetime = 5.5f;
        smoke.StartSize = 0.7f;
        smoke.EndSize = 3.2f;
        smoke.Stretch = 1;
        smoke.Velocity = {0.3f, 1.5f, 0.1f};
        smoke.VelocitySpread = {0.25f, 0.3f, 0.25f};
        smoke.Acceleration = {0.12f, 0.25f, 0.03f};
        smoke.Drag = 0.25f;
        smoke.Turbulence = 0.5f;
        smoke.Seed = 97;
        Emitter(scene, "Campfire smoke", smoke, {origin.X, origin.Y + 1.3f, origin.Z}, {0.015f, 0.017f, 0.02f, 1},
                {0.18f, 0.19f, 0.21f, 1}, 0.09f, 95006);
        if (scene.Lights.size() < 3)
        {
            scene.Lights.resize(3);
        }
        Evans::Editor::Light& light = scene.Lights[2];
        light.Type = LightType::Point;
        light.Position = {origin.X, origin.Y + 1, origin.Z};
        light.LightColor = {1, 0.28f, 0.055f, 1};
        light.Intensity = 55;
        light.Range = 16;
        light.CastShadows = false;
    }
    void UpdateCampfireLight(SceneSnapshot& scene, double time)
    {
        if (scene.Lights.size() < 3 || scene.Lights[2].EditorOverride)
        {
            return;
        }
        scene.Lights[2].Intensity =
            55 * (0.9f + 0.07f * float(std::sin(time * 9.7)) + 0.03f * float(std::sin(time * 23.3)));
    }
} // namespace Evans::Editor
