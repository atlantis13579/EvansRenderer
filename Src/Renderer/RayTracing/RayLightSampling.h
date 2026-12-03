#pragma once
#include "Renderer/RayTracing/SceneRayShadingUpload.h"
#include "Renderer/Reflections/EnvironmentRadiance.h"

namespace Evans::Renderer
{
    // Importance tables share the existing FP32 material atlas. No external LUT
    // or texture resource is required; triangle order is the visibility BVH order.
    bool BuildRayLightSampling(const RaySceneUpload& geometry, const RaySceneShadingUpload& materials,
                               const EnvironmentRadiance* environment, RaySceneShadingUpload& output,
                               std::string& error);
} // namespace Evans::Renderer
