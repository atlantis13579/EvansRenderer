#include "Editor/Demos.hpp"
#include "Renderer/Reflections/EnvironmentRadiance.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace Evans::Editor
{
    namespace
    {

        [[nodiscard]] MeshAsset CreateTriangleMesh()
        {
            MeshAsset mesh;
            mesh.Name = "Triangle";
            mesh.Vertices = {{{-0.9f, -0.65f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f}, {0.10f, 0.80f, 0.20f, 1.0f}},
                             {{0.9f, -0.65f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}, {0.10f, 0.35f, 1.0f, 1.0f}},
                             {{0.0f, 0.9f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.5f, 0.0f}, {1.0f, 0.15f, 0.10f, 1.0f}}};
            mesh.Indices = {0, 1, 2};
            mesh.Sections = {{"TriangleMaterial", 0, 3}};
            return mesh;
        }

        struct Bounds
        {
            Float3 Minimum{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                           std::numeric_limits<float>::max()};
            Float3 Maximum{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                           std::numeric_limits<float>::lowest()};
            bool Valid = false;
        };

        [[nodiscard]] Bounds ComputeBounds(const std::vector<MeshAsset>& meshes)
        {
            Bounds bounds;
            for (const MeshAsset& mesh : meshes)
            {
                for (const Vertex& vertex : mesh.Vertices)
                {
                    bounds.Valid = true;
                    bounds.Minimum.X = std::min(bounds.Minimum.X, vertex.Position.X);
                    bounds.Minimum.Y = std::min(bounds.Minimum.Y, vertex.Position.Y);
                    bounds.Minimum.Z = std::min(bounds.Minimum.Z, vertex.Position.Z);
                    bounds.Maximum.X = std::max(bounds.Maximum.X, vertex.Position.X);
                    bounds.Maximum.Y = std::max(bounds.Maximum.Y, vertex.Position.Y);
                    bounds.Maximum.Z = std::max(bounds.Maximum.Z, vertex.Position.Z);
                }
            }
            return bounds;
        }

        [[nodiscard]] Transform FrameTransform(const Bounds& bounds, float targetExtent)
        {
            if (!bounds.Valid)
            {
                return {};
            }
            const Float3 center{(bounds.Minimum.X + bounds.Maximum.X) * 0.5f,
                                (bounds.Minimum.Y + bounds.Maximum.Y) * 0.5f,
                                (bounds.Minimum.Z + bounds.Maximum.Z) * 0.5f};
            const float extent = std::max({bounds.Maximum.X - bounds.Minimum.X, bounds.Maximum.Y - bounds.Minimum.Y,
                                           bounds.Maximum.Z - bounds.Minimum.Z});
            const float scale = extent > 1.0e-6f ? targetExtent / extent : 1.0f;

            Transform transform;
            transform.Scale = {scale, scale, scale};
            transform.Translation = {-center.X * scale, -center.Y * scale, -center.Z * scale};
            return transform;
        }

        [[nodiscard]] std::filesystem::path ModelPath(DemoId demo)
        {
            switch (demo)
            {
            case DemoId::UtahTeapot:
                return "Models/UtahTeapot/teapot.obj";
            case DemoId::SponzaAtrium:
                return "Scenes/Sponza/sponza.obj";
            case DemoId::StanfordDragon:
                return "Models/StanfordDragon/dragon.obj";
            case DemoId::Triangle:
            case DemoId::CornellGI:
            case DemoId::FurCube:
                break;
            }
            throw std::invalid_argument("The procedural demo does not have an external model path");
        }

    } // namespace

    DemoCatalog::DemoCatalog(std::filesystem::path contentRoot) : ContentRoot_(std::move(contentRoot))
    {
        constexpr unsigned EnvironmentFaceResolution = 128;
        std::string error;
        SkyEnvironment_ = Renderer::LoadEnvironmentRadiance(
            ContentRoot_ / "Environments/KloppenheimSky/kloppenheim_06_puresky_1k.hdr", EnvironmentFaceResolution,
            error);
        if (!SkyEnvironment_)
        {
            throw std::runtime_error(error);
        }
    }

    const std::vector<DemoDescriptor>& DemoCatalog::Descriptors()
    {
        static const std::vector<DemoDescriptor> descriptors = {
            {DemoId::Triangle, "Triangle", "A colored triangle used to validate the selected RHI."},
            {DemoId::UtahTeapot, "Rotating Utah Teapot", "The classic Utah teapot with continuous rotation."},
            {DemoId::CornellGI, "Cornell GI", "A flattened Cornell box with four color-bleed subjects."},
            {DemoId::SponzaAtrium, "Sponza Atrium", "A detailed architectural stress scene."},
            {DemoId::StanfordDragon, "Stanford Dragon",
             "Four fixed exhibits for diffusion, glass, transparency and planar reflection."},
            {DemoId::FurCube, "Fur Cube", "A procedural cube with short fibers and editable fur parameters."},
            {DemoId::BigWorld, "Big World",
             "Procedural mountains, lakes, forests, weather and real-time volumetric clouds."}};
        return descriptors;
    }

    bool DemoCatalog::SupportsBackend(DemoId demo, Techniques::Backend backend)
    {
        using Techniques::Technique;
        switch (demo)
        {
        case DemoId::FurCube:
            return Techniques::QuerySupport(Technique::HairFur, backend).Available();
        case DemoId::StanfordDragon:
            return Techniques::IsSoftwareRaster(backend) ||
                   Techniques::QuerySupport(Technique::Refraction, backend).Available();
        case DemoId::BigWorld:
            return Techniques::QuerySupport(Technique::VolumetricClouds, backend).Available();
        default:
            return true;
        }
    }

    SceneSnapshot DemoCatalog::Load(DemoId demo) const
    {
        Evans::Editor::SceneSnapshot scene = demo == DemoId::Triangle         ? LoadTriangle()
                                             : demo == DemoId::CornellGI       ? LoadCornell()
                                             : demo == DemoId::StanfordDragon ? LoadDragon()
                                             : demo == DemoId::FurCube        ? LoadHair()
                                             : IsVolumeDemo(demo)             ? LoadVolume(demo)
                                                                              : LoadModelDemo(demo, ModelPath(demo));
        if (demo != DemoId::BigWorld && demo != DemoId::CornellGI)
        {
            scene.Environment = SkyEnvironment_;
        }
        for (const Evans::Editor::SceneNode& node : scene.Nodes)
        {
            if (node.Visible && node.Mesh)
            {
                scene.TriangleCountAtLoad += node.Mesh->Indices.size() / 3;
            }
        }
        return scene;
    }

    void DemoCatalog::Update(SceneSnapshot& scene, float deltaSeconds, float teapotSpeedDegrees) const
    {
        if (scene.Demo != DemoId::UtahTeapot || deltaSeconds <= 0.0f)
        {
            return;
        }
        const float delta = deltaSeconds * teapotSpeedDegrees;
        // Paused animation must not invalidate cached frames or schedule new work.
        if (delta == 0.0f)
        {
            return;
        }
        for (SceneNode& node : scene.Nodes)
        {
            node.LocalTransform.RotationDegrees.Y = std::fmod(node.LocalTransform.RotationDegrees.Y + delta, 360.0f);
        }
        ++scene.TransformRevision;
    }

    SceneSnapshot DemoCatalog::LoadTriangle() const
    {
        SceneSnapshot scene;
        scene.Demo = DemoId::Triangle;
        scene.Revision = 1;
        scene.SceneCamera.Position = {0.0f, 0.0f, 3.0f};
        scene.SceneCamera.Target = {0.0f, 0.0f, 0.0f};
        scene.Materials.push_back({"TriangleMaterial", {0.05f, 0.05f, 0.05f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}});
        scene.Nodes.push_back({1, "Triangle", {}, std::make_shared<MeshAsset>(CreateTriangleMesh())});
        scene.Lights.push_back({LightType::Directional, {}, {-0.4f, -1.0f, -0.5f}, {}, 2.0f, {}, true});
        return scene;
    }

    SceneSnapshot DemoCatalog::LoadCornell() const
    {
        constexpr float halfWidth = 2.5f, halfDepth = 1.8f, roomHeight = 2.7f;
        constexpr float pi = 3.14159265358979323846f;
        SceneSnapshot scene;
        scene.Demo = DemoId::CornellGI;
        scene.Revision = 1;
        scene.SceneCamera.Position = {0.0f, 1.35f, 5.5f};
        scene.SceneCamera.Target = {0.0f, 1.25f, 0.0f};
        scene.SceneCamera.VerticalFieldOfViewDegrees = 55.0f;

        const auto addMaterial = [&scene](const char* name, Color color, float roughness)
        {
            Material material;
            material.Name = name;
            material.Diffuse = color;
            material.Roughness = roughness;
            material.Metallic = 0.0f;
            scene.Materials.push_back(std::move(material));
        };
        addMaterial("Cornell white", {0.78f, 0.78f, 0.75f, 1}, 0.85f);
        addMaterial("Cornell red wall", {0.70f, 0.12f, 0.10f, 1}, 0.9f);
        addMaterial("Cornell green wall", {0.12f, 0.55f, 0.18f, 1}, 0.9f);
        addMaterial("Cornell emitter", {1, 1, 1, 1}, 0.8f);
        scene.Materials.back().Emissive = {1.75f, 1.645f, 1.47f, 1};
        addMaterial("Blue box", {0.08f, 0.27f, 0.85f, 1}, 0.55f);
        addMaterial("Orange box", {0.95f, 0.35f, 0.06f, 1}, 0.65f);
        addMaterial("White sphere", {0.92f, 0.92f, 0.90f, 1}, 0.28f);
        addMaterial("Teal teapot", {0.06f, 0.67f, 0.62f, 1}, 0.4f);

        SceneNodeId nextId = 1;
        const auto addQuad = [&scene, &nextId](const char* name, const char* material, Float3 a, Float3 b,
                                                Float3 c, Float3 d, Float3 normal)
        {
            MeshAsset mesh;
            mesh.Name = name;
            mesh.Vertices = {{a, normal, {0, 0}, {}}, {b, normal, {1, 0}, {}},
                             {c, normal, {1, 1}, {}}, {d, normal, {0, 1}, {}}};
            mesh.Indices = {0, 1, 2, 0, 2, 3};
            mesh.Sections = {{material, 0, 6}};
            scene.Nodes.push_back({nextId++, name, {}, std::make_shared<MeshAsset>(std::move(mesh))});
        };
        addQuad("Floor", "Cornell white", {-halfWidth, 0, halfDepth}, {halfWidth, 0, halfDepth},
                {halfWidth, 0, -halfDepth}, {-halfWidth, 0, -halfDepth}, {0, 1, 0});
        addQuad("Ceiling", "Cornell white", {-halfWidth, roomHeight, -halfDepth},
                {halfWidth, roomHeight, -halfDepth}, {halfWidth, roomHeight, halfDepth},
                {-halfWidth, roomHeight, halfDepth}, {0, -1, 0});
        addQuad("Back wall", "Cornell white", {-halfWidth, 0, -halfDepth},
                {halfWidth, 0, -halfDepth}, {halfWidth, roomHeight, -halfDepth},
                {-halfWidth, roomHeight, -halfDepth}, {0, 0, 1});
        addQuad("Red wall", "Cornell red wall", {-halfWidth, 0, halfDepth},
                {-halfWidth, 0, -halfDepth}, {-halfWidth, roomHeight, -halfDepth},
                {-halfWidth, roomHeight, halfDepth}, {1, 0, 0});
        addQuad("Green wall", "Cornell green wall", {halfWidth, 0, -halfDepth},
                {halfWidth, 0, halfDepth}, {halfWidth, roomHeight, halfDepth},
                {halfWidth, roomHeight, -halfDepth}, {-1, 0, 0});
        addQuad("Ceiling light", "Cornell emitter", {-0.55f, roomHeight - 0.005f, -0.45f},
                {0.55f, roomHeight - 0.005f, -0.45f}, {0.55f, roomHeight - 0.005f, 0.45f},
                {-0.55f, roomHeight - 0.005f, 0.45f}, {0, -1, 0});

        MeshAsset cube;
        cube.Name = "Unit box";
        const auto cubeFace = [&cube](Float3 a, Float3 b, Float3 c, Float3 d, Float3 normal)
        {
            const std::uint32_t first = static_cast<std::uint32_t>(cube.Vertices.size());
            cube.Vertices.insert(cube.Vertices.end(), {{a, normal, {0, 0}, {}}, {b, normal, {1, 0}, {}},
                                                     {c, normal, {1, 1}, {}}, {d, normal, {0, 1}, {}}});
            cube.Indices.insert(cube.Indices.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
        };
        cubeFace({-0.5f, 0, 0.5f}, {0.5f, 0, 0.5f}, {0.5f, 1, 0.5f}, {-0.5f, 1, 0.5f}, {0, 0, 1});
        cubeFace({0.5f, 0, -0.5f}, {-0.5f, 0, -0.5f}, {-0.5f, 1, -0.5f}, {0.5f, 1, -0.5f}, {0, 0, -1});
        cubeFace({-0.5f, 0, -0.5f}, {-0.5f, 0, 0.5f}, {-0.5f, 1, 0.5f}, {-0.5f, 1, -0.5f}, {-1, 0, 0});
        cubeFace({0.5f, 0, 0.5f}, {0.5f, 0, -0.5f}, {0.5f, 1, -0.5f}, {0.5f, 1, 0.5f}, {1, 0, 0});
        cubeFace({-0.5f, 1, 0.5f}, {0.5f, 1, 0.5f}, {0.5f, 1, -0.5f}, {-0.5f, 1, -0.5f}, {0, 1, 0});
        cubeFace({-0.5f, 0, -0.5f}, {0.5f, 0, -0.5f}, {0.5f, 0, 0.5f}, {-0.5f, 0, 0.5f}, {0, -1, 0});
        cube.Sections = {{"Cornell white", 0, static_cast<std::uint32_t>(cube.Indices.size())}};
        const std::shared_ptr<const MeshAsset> cubeMesh = std::make_shared<MeshAsset>(std::move(cube));
        constexpr float objectScale = 0.8f;
        SceneNode blue{nextId++, "Blue box", {}, cubeMesh};
        blue.LocalTransform.Translation = {1.27f, 0, -0.76f};
        blue.LocalTransform.RotationDegrees.Y = 17.0f;
        blue.LocalTransform.Scale = {1.2f * objectScale, 1.2f * objectScale, 1.2f * objectScale};
        blue.MaterialOverride = "Blue box";
        scene.Nodes.push_back(std::move(blue));
        SceneNode orange{nextId++, "Orange box", {}, cubeMesh};
        orange.LocalTransform.Translation = {0.80f, 0, 0.86f};
        orange.LocalTransform.RotationDegrees.Y = -31.0f;
        constexpr float orangeSize = 0.88f * 0.7f * objectScale;
        orange.LocalTransform.Scale = {orangeSize, orangeSize, orangeSize};
        orange.MaterialOverride = "Orange box";
        scene.Nodes.push_back(std::move(orange));

        MeshAsset sphere;
        sphere.Name = "White sphere";
        constexpr unsigned rings = 20, slices = 32;
        for (unsigned ring = 0; ring <= rings; ++ring)
        {
            const float theta = pi * static_cast<float>(ring) / rings;
            for (unsigned slice = 0; slice <= slices; ++slice)
            {
                const float phi = 2 * pi * static_cast<float>(slice) / slices;
                const Float3 normal{std::sin(theta) * std::cos(phi), std::cos(theta),
                                    std::sin(theta) * std::sin(phi)};
                sphere.Vertices.push_back({{0.6f * normal.X, 0.6f + 0.6f * normal.Y, 0.6f * normal.Z},
                                           normal, {static_cast<float>(slice) / slices,
                                                    static_cast<float>(ring) / rings}, {}});
            }
        }
        for (unsigned ring = 0; ring < rings; ++ring)
        {
            for (unsigned slice = 0; slice < slices; ++slice)
            {
                const std::uint32_t a = ring * (slices + 1) + slice;
                const std::uint32_t b = a + slices + 1;
                if (ring != 0)
                {
                    sphere.Indices.insert(sphere.Indices.end(), {a, a + 1, b});
                }
                if (ring + 1 != rings)
                {
                    sphere.Indices.insert(sphere.Indices.end(), {a + 1, b + 1, b});
                }
            }
        }
        sphere.Sections = {{"White sphere", 0, static_cast<std::uint32_t>(sphere.Indices.size())}};
        SceneNode whiteSphere{nextId++, "White sphere", {}, std::make_shared<MeshAsset>(std::move(sphere))};
        whiteSphere.LocalTransform.Translation = {-1.38f, 0, -0.72f};
        whiteSphere.LocalTransform.RotationDegrees.Y = 23.0f;
        whiteSphere.LocalTransform.Scale = {objectScale, objectScale, objectScale};
        scene.Nodes.push_back(std::move(whiteSphere));

        LoadedModel teapot = FileResourceLoader::LoadObj(ContentRoot_ / "Models/UtahTeapot/teapot.obj");
        const Bounds bounds = ComputeBounds(teapot.Geometry.Meshes);
        if (!bounds.Valid)
        {
            throw std::runtime_error("Cornell teapot source mesh is empty");
        }
        const float extent = std::max({bounds.Maximum.X - bounds.Minimum.X, bounds.Maximum.Y - bounds.Minimum.Y,
                                       bounds.Maximum.Z - bounds.Minimum.Z});
        constexpr float teapotLength = 0.65f * 2.0f * 0.7f;
        const float scale = teapotLength / extent;
        const float centerX = (bounds.Minimum.X + bounds.Maximum.X) * 0.5f;
        const float centerZ = (bounds.Minimum.Z + bounds.Maximum.Z) * 0.5f;
        for (MeshAsset& mesh : teapot.Geometry.Meshes)
        {
            for (Vertex& vertex : mesh.Vertices)
            {
                vertex.Position = {(vertex.Position.X - centerX) * scale,
                                   (vertex.Position.Y - bounds.Minimum.Y) * scale,
                                   (vertex.Position.Z - centerZ) * scale};
            }
            SceneNode node;
            node.Id = nextId++;
            node.Name = "Teal teapot";
            node.Mesh = std::make_shared<MeshAsset>(std::move(mesh));
            node.LocalTransform.Translation = {-1.03f + teapotLength - teapotLength * objectScale * 0.5f,
                                               0, 0.84f};
            node.LocalTransform.RotationDegrees.Y = 38.0f;
            node.LocalTransform.Scale = {objectScale, objectScale, objectScale};
            node.MaterialOverride = "Teal teapot";
            scene.Nodes.push_back(std::move(node));
        }

        scene.Lights.push_back({LightType::Area, {0, roomHeight - 0.06f, 0}, {0, -1, 0},
                                {1, 0.94f, 0.84f, 1}, 1.75f, {1.1f, 0.9f}, false});
        scene.Lights.push_back({LightType::Point, {0, roomHeight - 0.12f, 0}, {},
                                {1, 0.94f, 0.84f, 1}, 2.25f, {}, true});
        scene.AlternateMaterials = scene.Materials;
        scene.UsePbrMaterials(true);
        return scene;
    }

    void DemoCatalog::ApplyCornellAppearance(Techniques::Settings& settings)
    {
        settings = {};
        settings.Shading = Techniques::ShadingModel::PBR;
        settings.GlobalIllumination.Mode = Techniques::GlobalIlluminationMode::None;
        settings.GlobalIllumination.MaximumDistance = 4.0f;
        // Cover the room with local probes, including a small margin beyond its walls.
        settings.GlobalIllumination.DDGI.Center = {0, 1.35f, 0};
        settings.GlobalIllumination.DDGI.Spacing = {0.65f, 0.7f, 0.65f};
        settings.GlobalIllumination.DDGI.CountX = 9;
        settings.GlobalIllumination.DDGI.CountY = 5;
        settings.GlobalIllumination.DDGI.CountZ = 7;
        settings.GlobalIllumination.DDGI.RaysPerProbe = 256;
        settings.GlobalIllumination.DDGI.Hysteresis = 0.97f;
        settings.AreaLights.Enabled = true;
        settings.AreaLights.EnergyUnit = Techniques::AreaLightEnergyUnit::Radiance;
        settings.Reflections.Mode = Techniques::ReflectionMode::None;
        settings.Reflections.Skybox = false;
        settings.Reflections.DiffuseIBL = 0;
        settings.PostProcessing.HDR.ToneMapping = Techniques::ToneMappingMode::ACESFitted;
        settings = Techniques::SanitizeSettings(settings);
    }

    SceneSnapshot DemoCatalog::LoadModelDemo(DemoId demo, const std::filesystem::path& relativePath) const
    {
        LoadedModel model = FileResourceLoader::LoadObj(ContentRoot_ / relativePath);
        if (model.Geometry.Meshes.empty())
        {
            throw std::runtime_error("The demo resource contains no triangles: " + relativePath.string());
        }

        SceneSnapshot scene;
        scene.Demo = demo;
        scene.Revision = 1;
        scene.Materials = std::move(model.Materials);

        const float targetExtent = demo == DemoId::SponzaAtrium ? 5.0f : 3.0f;
        const Transform frameTransform = FrameTransform(ComputeBounds(model.Geometry.Meshes), targetExtent);
        SceneNodeId nodeId = 1;
        for (MeshAsset& mesh : model.Geometry.Meshes)
        {
            // Bake the common framing transform so rotating multi-object models uses
            // the normalized model center as its pivot in every render adapter.
            for (Vertex& vertex : mesh.Vertices)
            {
                vertex.Position.X = vertex.Position.X * frameTransform.Scale.X + frameTransform.Translation.X;
                vertex.Position.Y = vertex.Position.Y * frameTransform.Scale.Y + frameTransform.Translation.Y;
                vertex.Position.Z = vertex.Position.Z * frameTransform.Scale.Z + frameTransform.Translation.Z;
            }
            SceneNode node;
            node.Id = nodeId++;
            node.Name = mesh.Name.empty() ? "Mesh " + std::to_string(node.Id) : mesh.Name;
            node.Mesh = std::make_shared<MeshAsset>(std::move(mesh));
            scene.Nodes.push_back(std::move(node));
        }

        if (demo == DemoId::SponzaAtrium)
        {
            scene.AlternateMaterials =
                FileResourceLoader::LoadMaterialLibrary(ContentRoot_ / "Scenes/Sponza/PBR/Sponza.mtl");
            scene.UsePbrMaterials(true);
            ConfigureSponzaLighting(scene);
            scene.BakedLightingDirectory = ContentRoot_ / "Scenes/Sponza/Baked";
        }
        else
        {
            // Preserve highlight headroom so the shading-model comparison does not
            // collapse to saturated white on the teapot's white diffuse material.
            constexpr float TeapotDirectionalIntensity = 0.8f;
            scene.SceneCamera.Position = {0.0f, 1.4f, 4.5f};
            scene.SceneCamera.Target = {0.0f, 0.3f, 0.0f};
            scene.Lights.push_back(
                {LightType::Directional, {}, {-0.35f, -1.0f, -0.25f}, {}, TeapotDirectionalIntensity, {}, true});
        }
        return scene;
    }

} // namespace Evans::Editor
