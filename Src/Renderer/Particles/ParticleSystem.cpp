#include <type_traits>
#include <functional>
#include "Renderer/Particles/ParticleSystem.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace Evans::Renderer
{
    void ParticleEmitter::Validate() const
    {
        for (float value : {Lifetime, Radius, StartSize, EndSize, Velocity.X, Velocity.Y, Velocity.Z, VelocitySpread.X,
                            VelocitySpread.Y, VelocitySpread.Z, Acceleration.X, Acceleration.Y, Acceleration.Z, Drag,
                            Turbulence, Stretch})
        {
            if (!std::isfinite(value))
            {
                throw std::invalid_argument("Non-finite particle emitter parameter");
            }
        }
        if (!Capacity || Capacity > 65536 || Lifetime <= 0 || Lifetime > 120 || Radius < 0 || StartSize <= 0 ||
            EndSize < 0 || VelocitySpread.X < 0 || VelocitySpread.Y < 0 || VelocitySpread.Z < 0 || Drag < 0 ||
            Turbulence < 0 || Stretch <= 0)
        {
            throw std::invalid_argument("Invalid particle emitter dimensions");
        }
    }
    float ParticleEmitter::BoundsRadius() const
    {
        const float life = Lifetime * 1.25f;
        const std::add_pointer_t<float(Evans::Renderer::Float3)> length = [](Float3 v)
        {
            return std::sqrt(v.X * v.X + v.Y * v.Y + v.Z * v.Z);
        };
        return Radius + (length(Velocity) + length(VelocitySpread)) * life + 0.5f * length(Acceleration) * life * life +
               2 * Turbulence + std::max(StartSize, EndSize) * std::max(1.f, Stretch) + 0.1f;
    }
    MeshData BuildParticleMesh(const ParticleEmitter& emitter)
    {
        emitter.Validate();
        MeshData mesh;
        mesh.Id = "GPU particles";
        mesh.CastShadow = false;
        mesh.ManagedLod = true;
        mesh.Particles = std::make_shared<ParticleEmitter>(emitter);
        mesh.Material.BaseColor.W = 0.6f;
        mesh.Material.DiffuseImage = BuildParticleSprite();
        mesh.Vertices.reserve(std::size_t(emitter.Capacity) * 4);
        mesh.Indices.reserve(std::size_t(emitter.Capacity) * 6);
        unsigned state = emitter.Seed;
        const std::function<float()> random = [&]()
        {
            state += 0x9e3779b9u;
            unsigned v = state;
            v = (v ^ (v >> 16)) * 0x21f0aaadu;
            v = (v ^ (v >> 15)) * 0x735a2d97u;
            return float((v ^ (v >> 15)) & 0xffffffu) / 16777216.f;
        };
        for (unsigned index = 0; index < emitter.Capacity; ++index)
        {
            const float angle = random() * 6.2831853f, radius = std::sqrt(random()) * emitter.Radius;
            const Float3 center{std::cos(angle) * radius, random() * emitter.Radius * 0.2f, std::sin(angle) * radius};
            const Float3 velocity{emitter.Velocity.X + (2 * random() - 1) * emitter.VelocitySpread.X,
                                  emitter.Velocity.Y + (2 * random() - 1) * emitter.VelocitySpread.Y,
                                  emitter.Velocity.Z + (2 * random() - 1) * emitter.VelocitySpread.Z};
            const Float4 seed{(index + random()) / emitter.Capacity, random(), random(), 1};
            for (const Float2 uv : {Float2{0, 0}, Float2{1, 0}, Float2{1, 1}, Float2{0, 1}})
            {
                mesh.Vertices.push_back(
                    {{center.X + (2 * uv.X - 1) * 0.01f, center.Y + (2 * uv.Y - 1) * 0.01f, center.Z},
                     velocity,
                     seed,
                     uv});
            }
            const unsigned base = index * 4;
            mesh.Indices.insert(mesh.Indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
        return mesh;
    }
    std::shared_ptr<const ImageData> BuildParticleSprite()
    {
        static const std::shared_ptr<Evans::Renderer::ImageData> sprite = []
        {
            std::shared_ptr<Evans::Renderer::ImageData> image = std::make_shared<ImageData>();
            image->Width = image->Height = 64;
            image->PixelsRGBA8.resize(64 * 64 * 4);
            for (unsigned y = 0; y < 64; ++y)
            {
                for (unsigned x = 0; x < 64; ++x)
                {
                    const float u = (x + 0.5f) / 32 - 1, v = (y + 0.5f) / 32 - 1;
                    const float coverage = std::max(0.f, 1 - u * u - v * v);
                    const float texture = 0.82f + 0.18f * std::sin(u * 13 + std::sin(v * 9)) * std::sin(v * 11 - u * 4);
                    const unsigned int offset = (y * 64 + x) * 4;
                    image->PixelsRGBA8[offset] = image->PixelsRGBA8[offset + 1] = image->PixelsRGBA8[offset + 2] = 255;
                    image->PixelsRGBA8[offset + 3] = std::uint8_t(255 * coverage * coverage * texture);
                }
            }
            return image;
        }();
        return sprite;
    }
    DrawInstance ParticleInstance(const Matrix4& world, const MotionTransform& motion, const ParticleEmitter& emitter,
                                  double time, double previousTime)
    {
        DrawInstance instance{world, motion};
        // The shared deformation ABI uses a negative discriminator for particles.
        // Timing: time/lifetime/start/end size; forces: acceleration/discriminator;
        // shape: turbulence/drag/vertical stretch/previous time.
        instance.Wind = {float(time), emitter.Lifetime, emitter.StartSize, emitter.EndSize};
        instance.Gust = {emitter.Acceleration.X, emitter.Acceleration.Y, emitter.Acceleration.Z, -1};
        instance.VegetationHistory = {emitter.Turbulence, emitter.Drag, emitter.Stretch, float(previousTime)};
        return instance;
    }
} // namespace Evans::Renderer
