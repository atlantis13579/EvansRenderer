#pragma once

#include "Renderer/RayTracing/RayTracing.h"
#include "Renderer/RayTracing/SceneRayShadingUpload.h"

namespace Evans::RayTracing
{
    struct alignas(16) DxrSurfaceMaterial
    {
        Renderer::RaySceneSurfaceMaterial Surface;
        Renderer::Float4 Physical; // Roughness, metallic, dielectric F0, reserved.
        std::array<std::uint32_t, 4> MetallicRoughness{};
    };
    static_assert(sizeof(DxrSurfaceMaterial) == 160, "DXR surface material ABI changed");

    struct DxrTransportScene
    {
        std::vector<Renderer::Float4> Vertices;
        Renderer::RaySceneUpload Geometry;
        Renderer::RaySceneShadingUpload Shading;
        std::vector<DxrSurfaceMaterial> Materials;
        std::vector<Renderer::ShaderLight> Lights;
    };

    // Preserve source triangle order so hardware primitive indices address the
    // same material, emissive distribution and shading records.
    bool BuildDxrTransportScene(const Scene&, DxrTransportScene&, std::string& error);
} // namespace Evans::RayTracing
