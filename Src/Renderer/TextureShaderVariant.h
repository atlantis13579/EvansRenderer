#pragma once

#include <array>
#include <cstddef>

namespace Evans::Renderer
{
    // A native RHI call establishes the material permutation for its nested compilers
    // and program caches. Scopes restore the caller's mode when RHIs are interleaved.
    std::size_t CurrentTextureShaderVariant() noexcept;

    class TextureShaderScope
    {
      public:
        explicit TextureShaderScope(bool virtualTextures) noexcept;
        ~TextureShaderScope();
        TextureShaderScope(const TextureShaderScope&) = delete;
        TextureShaderScope& operator=(const TextureShaderScope&) = delete;

      private:
        std::size_t Previous;
    };

    template <class T> class TextureShaderVariants
    {
      public:
        T& Current() noexcept
        {
            return Variants[CurrentTextureShaderVariant()];
        }
        const T& Current() const noexcept
        {
            return Variants[CurrentTextureShaderVariant()];
        }
        std::array<T, 2>& All() noexcept
        {
            return Variants;
        }
        void Clear()
        {
            Variants = {};
        }

      private:
        std::array<T, 2> Variants{};
    };
} // namespace Evans::Renderer
