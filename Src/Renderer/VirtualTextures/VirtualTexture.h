#pragma once

#include "Renderer/MaterialTexture.h"
#include <unordered_map>

namespace Evans::Renderer
{
    // Portable indirection uses ordinary sampled RGBA8 textures on all APIs.
    // Alpha-only metadata preserves integer bytes even through an sRGB view.
    // A pinned mip tail guarantees valid sampling before fine pages arrive.
    // https://learn.microsoft.com/en-us/windows/win32/direct3d11/why-are-tiled-resources-needed-
    inline constexpr unsigned VirtualTexturePageSize = 128, VirtualTextureBorder = 4;
    inline constexpr unsigned VirtualTextureTileSize = VirtualTexturePageSize + 2 * VirtualTextureBorder;
    struct VirtualTextureRequest
    {
        unsigned Page = 0;
        float Priority = 0;
    };
    class VirtualTexture
    {
      public:
        static std::uint64_t EstimateBytes(unsigned width, unsigned height, unsigned capacity);
        void ReleaseInitialPixels()
        {
            std::vector<std::uint8_t>().swap(AtlasPixels);
        }
        bool Initialize(const TextureDesc&, const ImageData&, unsigned capacity, unsigned anisotropy = 8);
        void Request(const Float2& minimum, const Float2& maximum, float mip, float priority);
        // Produces physical-page patches followed by the new page table. The
        // caller publishes this cache only after its upload has been accepted.
        unsigned Stream(unsigned budget, std::vector<TextureRegionUpdate>& updates);
        const TextureDesc& Description() const
        {
            return AtlasDescription;
        }
        const std::vector<std::uint8_t>& InitialPixels() const
        {
            return AtlasPixels;
        }
        std::uint64_t ByteSize() const
        {
            return std::uint64_t(AtlasDescription.Width) * AtlasDescription.Height * 4;
        }
        unsigned Capacity() const
        {
            return unsigned(Slots.size());
        }
        unsigned Width() const
        {
            return Levels.empty() ? 0 : Levels.front().Width;
        }
        unsigned Height() const
        {
            return Levels.empty() ? 0 : Levels.front().Height;
        }
        void BeginRequests()
        {
            Requests.clear();
            ++Clock;
        }
        std::uint64_t ResidentPages() const;

      private:
        struct Level
        {
            unsigned Width = 0, Height = 0, Columns = 0, Rows = 0, First = 0;
            std::size_t Offset = 0;
        };
        struct Slot
        {
            unsigned Page = ~0u;
            std::uint64_t LastUse = 0;
            bool Pinned = false;
        };
        TextureDesc AtlasDescription;
        std::vector<Level> Levels;
        std::vector<Slot> Slots;
        std::vector<unsigned> Mapping;
        std::shared_ptr<const std::vector<std::uint8_t>> Mips;
        std::vector<std::uint8_t> AtlasPixels;
        std::unordered_map<unsigned, float> Requests;
        unsigned Columns = 0, HeaderRows = 0, Tail = 0, Anisotropy = 8;
        std::uint64_t Clock = 0;
        TextureRegionUpdate BuildPage(unsigned page, unsigned slot) const;
        TextureRegionUpdate BuildTable() const;
    };
} // namespace Evans::Renderer
