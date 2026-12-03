#pragma once
#include "Renderer/Types.h"

namespace Evans::Renderer
{
    // Immutable emitter seeds are uploaded once. Native vertex shaders evaluate
    // continuous emission, drag, acceleration, turbulence and camera-facing quads.
    struct ParticleEmitter
    {
        unsigned Capacity = 256, Seed = 18;
        float Lifetime = 2, Radius = 0.3f, StartSize = 0.35f, EndSize = 0.08f;
        Float3 Velocity{0, 2, 0}, VelocitySpread{0.3f, 0.6f, 0.3f}, Acceleration{0, 0.4f, 0};
        float Drag = 0.2f, Turbulence = 0.2f, Stretch = 1.5f;
        void Validate() const;
        [[nodiscard]] float BoundsRadius() const;
    };
    [[nodiscard]] MeshData BuildParticleMesh(const ParticleEmitter& emitter);
    [[nodiscard]] std::shared_ptr<const ImageData> BuildParticleSprite();
    [[nodiscard]] DrawInstance ParticleInstance(const Matrix4& world, const MotionTransform& motion,
                                                const ParticleEmitter& emitter, double time, double previousTime);
} // namespace Evans::Renderer
