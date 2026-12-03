#pragma once
#include "Renderer/RealtimeShaderContract.h"

namespace Evans::Renderer
{
    struct LocalReflectionProbeConstants
    {
        ShaderUInt4 Control; // Selected bank slot (zero is global), local count, reserved.
        std::array<Float4, Techniques::MaximumLocalReflectionProbes> Minimum, Maximum, Position;
    };
    static_assert(sizeof(LocalReflectionProbeConstants) == 208, "Local probe uniform ABI changed");
    inline LocalReflectionProbeConstants BuildLocalReflectionProbeConstants(
        const ReflectionDesc& desc, const Techniques::ReflectionSettings& settings)
    {
        LocalReflectionProbeConstants result{};
        result.Control = {desc.EnvironmentProbeIndex, settings.LocalProbeCount, 0, 0};
        for (unsigned i = 0; i < settings.LocalProbeCount; ++i)
        {
            const Evans::Techniques::LocalReflectionProbe& p = settings.LocalProbes[i];
            result.Minimum[i] = {p.Minimum[0], p.Minimum[1], p.Minimum[2], p.BlendDistance};
            result.Maximum[i] = {p.Maximum[0], p.Maximum[1], p.Maximum[2], p.BoxProjection ? 1.0f : 0.0f};
            result.Position[i] = {p.Position[0], p.Position[1], p.Position[2], p.Intensity};
        }
        return result;
    }
} // namespace Evans::Renderer
