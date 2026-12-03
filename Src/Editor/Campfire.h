#pragma once
#include "Editor/Types.hpp"
namespace Evans::Editor
{
    struct BigWorldSettings;
    void BuildCampfire(SceneSnapshot& scene, const BigWorldSettings& settings);
    void UpdateCampfireLight(SceneSnapshot& scene, double time);
} // namespace Evans::Editor
