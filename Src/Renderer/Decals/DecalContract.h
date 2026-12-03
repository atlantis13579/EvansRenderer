#pragma once

#include "Maths/Matrix4.h"
#include "Renderer/RealtimeShaderContract.h"
#include "Techniques/Decals.h"

namespace Evans::Renderer
{
    struct DecalLayer
    {
        Matrix4 WorldToDecal;
        Float4 Color, NormalRoughness, EmissionMetallic, Controls, AxisX, AxisY, AxisZ;
    };
    struct DecalFrame
    {
        Matrix4 InverseViewProjection;
        Float4 Viewport, Ambient;
        ShaderUInt4 Control;
        std::array<DecalLayer, Techniques::MaximumDecals> Layers;
    };
    static_assert(sizeof(DecalLayer) == 176 && sizeof(DecalFrame) == 2928, "Decal shader layout changed");
    inline bool BuildDecalFrame(const Matrix4& camera, const LightingState& lighting,
                                const Techniques::DecalSettings& requested, unsigned width, unsigned height,
                                unsigned shading, DecalFrame& output, std::string& error)
    {
        Maths::Matrix4 inverse;
        if (!width || !height || !Maths::Matrix4(camera.Values).Inverse(inverse))
        {
            error = "Decals require an invertible camera and a nonempty viewport";
            return false;
        }
        const Evans::Techniques::DecalSettings settings = Techniques::SanitizeDecalSettings(requested);
        DecalFrame frame{};
        std::copy(inverse.Data(), inverse.Data() + 16, frame.InverseViewProjection.Values.begin());
        frame.Viewport = {float(width), float(height), 0.5f, 0.5f};
        frame.Control = {settings.Enabled ? settings.Count : 0, shading, 0, 0};
        frame.Ambient = {lighting.AmbientColor.X * lighting.AmbientStrength,
                         lighting.AmbientColor.Y * lighting.AmbientStrength,
                         lighting.AmbientColor.Z * lighting.AmbientStrength, 0};
        for (unsigned index = 0; index < frame.Control.X; ++index)
        {
            const Evans::Techniques::Decal& source = settings.Layers[index];
            Evans::Renderer::DecalLayer& layer = frame.Layers[index];
            const Evans::Maths::Matrix4 rotation = Maths::Matrix4::Rotation(Maths::Quaternion::FromEulerXYZ(
                {source.RotationDegrees[0] * 0.01745329252f, source.RotationDegrees[1] * 0.01745329252f,
                 source.RotationDegrees[2] * 0.01745329252f}));
            const Evans::Maths::Matrix4 world =
                Maths::Matrix4::Translation({source.Center[0], source.Center[1], source.Center[2]}) * rotation *
                Maths::Matrix4::Scale({source.HalfExtent[0], source.HalfExtent[1], source.HalfExtent[2]});
            if (!world.Inverse(inverse))
            {
                error = "Decal projection is singular";
                return false;
            }
            std::copy(inverse.Data(), inverse.Data() + 16, layer.WorldToDecal.Values.begin());
            layer.Color = {source.Color[0], source.Color[1], source.Color[2], source.Color[3]};
            layer.NormalRoughness = {source.Normal[0], source.Normal[1], source.NormalStrength, source.Roughness};
            layer.EmissionMetallic = {source.Emission[0], source.Emission[1], source.Emission[2], source.Metallic};
            layer.Controls = {source.Feather, source.MaterialWeight, source.MinimumNormalCosine, float(source.Shape)};
            layer.AxisX = {rotation(0, 0), rotation(1, 0), rotation(2, 0), source.Frequency};
            layer.AxisY = {rotation(0, 1), rotation(1, 1), rotation(2, 1), 0};
            layer.AxisZ = {rotation(0, 2), rotation(1, 2), rotation(2, 2), 0};
        }
        output = frame;
        error.clear();
        return true;
    }
} // namespace Evans::Renderer
