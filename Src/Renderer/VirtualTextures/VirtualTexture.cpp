#include <type_traits>
#include <functional>
#include "Renderer/VirtualTextures/VirtualTexture.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace Evans::Renderer
{
    std::uint64_t VirtualTexture::EstimateBytes(unsigned width, unsigned height, unsigned capacity)
    {
        unsigned count = 0;
        for (unsigned w = width, h = height;; w = std::max(1u, w / 2), h = std::max(1u, h / 2))
        {
            count += ((w + 127) / 128) * ((h + 127) / 128);
            if (w == 1 && h == 1)
            {
                break;
            }
        }
        capacity = std::min(capacity, count);
        const unsigned columns = unsigned(std::ceil(std::sqrt(float(capacity))));
        const unsigned atlasWidth = columns * VirtualTextureTileSize,
                       header = (8 + 4 * count + atlasWidth - 1) / atlasWidth;
        return std::uint64_t(atlasWidth) * (header + ((capacity + columns - 1) / columns) * VirtualTextureTileSize) * 4;
    }

    bool VirtualTexture::Initialize(const TextureDesc& source, const ImageData& image, unsigned capacity,
                                    unsigned anisotropy)
    {
        if (!image.IsValid() || source.Width <= 0 || source.Height <= 0 || source.Width > 16384 ||
            source.Height > 16384 || image.Width != unsigned(source.Width) || image.Height != unsigned(source.Height) ||
            capacity < 16 || capacity > 196)
        {
            return false;
        }
        *this = {};
        Anisotropy = std::clamp(anisotropy, 1u, 8u);
        TextureDesc mipDescription = source;
        mipDescription.MipLevels = MaterialMipLevels(source);
        Mips =
            std::make_shared<const std::vector<std::uint8_t>>(BuildMaterialMipChain(mipDescription, image.PixelsRGBA8));
        unsigned count = 0;
        VisitTextureMips(mipDescription,
                         [&](int, unsigned width, unsigned height, std::size_t offset)
                         {
                             const unsigned columns = (width + 127) / 128, rows = (height + 127) / 128;
                             Levels.push_back({width, height, columns, rows, count, offset});
                             count += columns * rows;
                         });
        while (Levels[Tail].Width > 128 || Levels[Tail].Height > 128)
        {
            ++Tail;
        }
        capacity = std::min(capacity, count);
        Slots.resize(capacity);
        Mapping.assign(count, ~0u);
        Columns = unsigned(std::ceil(std::sqrt(float(capacity))));
        AtlasDescription = source;
        AtlasDescription.MipLevels = 1;
        AtlasDescription.Width = int(Columns * VirtualTextureTileSize);
        HeaderRows = (8 + 4 * count + unsigned(AtlasDescription.Width) - 1) / unsigned(AtlasDescription.Width);
        AtlasDescription.Height = int(HeaderRows + ((capacity + Columns - 1) / Columns) * VirtualTextureTileSize);
        AtlasDescription.DebugName += " virtual pages";
        AtlasPixels.assign(std::size_t(AtlasDescription.Width) * AtlasDescription.Height * 4, 0);
        unsigned slot = 0;
        std::function<void(const Evans::Renderer::TextureRegionUpdate&)> apply = [&](const TextureRegionUpdate& patch)
        {
            for (unsigned row = 0; row < patch.Height; ++row)
            {
                std::memcpy(AtlasPixels.data() + (std::size_t(patch.Y + row) * AtlasDescription.Width + patch.X) * 4,
                            patch.Pixels.data() + std::size_t(row) * patch.Width * 4, std::size_t(patch.Width) * 4);
            }
        };
        for (unsigned mip = Tail; mip < Levels.size(); ++mip, ++slot)
        {
            const unsigned page = Levels[mip].First;
            Slots[slot] = {page, Clock, true};
            Mapping[page] = slot;
            apply(BuildPage(page, slot));
        }
        apply(BuildTable());
        return true;
    }

    TextureRegionUpdate VirtualTexture::BuildPage(unsigned page, unsigned slot) const
    {
        unsigned mip = 0;
        while (mip + 1 < Levels.size() && page >= Levels[mip + 1].First)
        {
            ++mip;
        }
        const Evans::Renderer::VirtualTexture::Level& level = Levels[mip];
        const unsigned local = page - level.First;
        TextureRegionUpdate patch;
        patch.X = (slot % Columns) * VirtualTextureTileSize;
        patch.Y = HeaderRows + (slot / Columns) * VirtualTextureTileSize;
        patch.Width = patch.Height = VirtualTextureTileSize;
        patch.Pixels.resize(std::size_t(patch.Width) * patch.Height * 4);
        for (unsigned y = 0; y < patch.Height; ++y)
        {
            for (unsigned x = 0; x < patch.Width; ++x)
            {
                const int sourceX = int((local % level.Columns) * 128 + x) - int(VirtualTextureBorder);
                const int sourceY = int((local / level.Columns) * 128 + y) - int(VirtualTextureBorder);
                const unsigned sx = unsigned((sourceX % int(level.Width) + int(level.Width)) % int(level.Width));
                const unsigned sy = unsigned((sourceY % int(level.Height) + int(level.Height)) % int(level.Height));
                std::memcpy(patch.Pixels.data() + (std::size_t(y) * patch.Width + x) * 4,
                            Mips->data() + level.Offset + (std::size_t(sy) * level.Width + sx) * 4, 4);
            }
        }
        return patch;
    }

    TextureRegionUpdate VirtualTexture::BuildTable() const
    {
        TextureRegionUpdate table;
        table.Width = unsigned(AtlasDescription.Width);
        table.Height = HeaderRows;
        table.Pixels.assign(std::size_t(table.Width) * table.Height * 4, 0);
        std::function<void(unsigned int, unsigned int)> byte = [&](unsigned index, unsigned value)
        {
            table.Pixels[std::size_t(index) * 4 + 3] = std::uint8_t(value);
        };
        byte(0, Width());
        byte(1, Width() >> 8);
        byte(2, Height());
        byte(3, Height() >> 8);
        byte(4, HeaderRows);
        byte(5, HeaderRows >> 8);
        byte(6, unsigned(Levels.size()));
        byte(7, Anisotropy);
        for (unsigned page = 0; page < Mapping.size(); ++page)
        {
            if (Mapping[page] != ~0u)
            {
                const unsigned int slot = Mapping[page];
                byte(8 + page * 4, slot % Columns);
                byte(9 + page * 4, slot / Columns);
                byte(11 + page * 4, 1);
            }
        }
        return table;
    }

    void VirtualTexture::Request(const Float2& minimum, const Float2& maximum, float mip, float priority)
    {
        if (Levels.empty() || !std::isfinite(mip) || !std::isfinite(priority) || priority <= 0 ||
            !std::isfinite(minimum.X) || !std::isfinite(minimum.Y) || !std::isfinite(maximum.X) ||
            !std::isfinite(maximum.Y))
        {
            return;
        }
        unsigned first = unsigned(std::clamp(std::floor(mip), 0.0f, float(Tail)));
        // Coarse parents arrive first under pressure; every finer request is
        // retained for following frames. Bounding boxes deliberately overfetch
        // occluded or perspective-distorted triangles instead of missing pages.
        for (unsigned level = first; level < Tail; ++level)
        {
            const Evans::Renderer::VirtualTexture::Level& l = Levels[level];
            std::add_pointer_t<std::array<int, 2>(float, float, unsigned int, unsigned int)> range =
                [](float lo, float hi, unsigned extent, unsigned pages)
            {
                lo -= float(VirtualTextureBorder) / float(extent);
                hi += float(VirtualTextureBorder) / float(extent);
                if (hi - lo >= 1.0f)
                {
                    return std::array<int, 2>{0, int(pages) - 1};
                }
                const float origin = std::floor(lo);
                lo -= origin;
                hi -= origin;
                // A wrapping interval visits both sides of the texture. The
                // extra partial edge tile must not be confused with a full page.
                if (hi >= 1.0f)
                {
                    return std::array<int, 2>{0, int(pages) - 1};
                }
                return std::array<int, 2>{int(std::floor(lo * extent / 128)),
                                          std::min(int(pages) - 1, int(std::floor(hi * extent / 128)))};
            };
            std::array<int, 2> xs =
                range(std::min(minimum.X, maximum.X), std::max(minimum.X, maximum.X), l.Width, l.Columns);
            std::array<int, 2> ys =
                range(std::min(minimum.Y, maximum.Y), std::max(minimum.Y, maximum.Y), l.Height, l.Rows);
            const float weight =
                priority / float(std::max(1, (xs[1] - xs[0] + 1) * (ys[1] - ys[0] + 1))) * float(1 + level - first);
            for (int y = ys[0]; y <= ys[1]; ++y)
            {
                for (int x = xs[0]; x <= xs[1]; ++x)
                {
                    const unsigned page = l.First + unsigned(y) * l.Columns + unsigned(x);
                    float& request = Requests[page];
                    request = std::max(request, weight);
                }
            }
        }
    }

    unsigned VirtualTexture::Stream(unsigned budget, std::vector<TextureRegionUpdate>& updates)
    {
        updates.clear();
        std::vector<VirtualTextureRequest> ordered;
        ordered.reserve(Requests.size());
        for (const std::pair<const unsigned int, float>& request : Requests)
        {
            ordered.push_back({request.first, request.second});
        }
        std::sort(ordered.begin(), ordered.end(),
                  [](const Evans::Renderer::VirtualTextureRequest& a, const Evans::Renderer::VirtualTextureRequest& b)
                  {
                      return a.Priority != b.Priority ? a.Priority > b.Priority : a.Page < b.Page;
                  });
        // Only the highest-priority working set is protected. Otherwise an
        // oversubscribed view would permanently lock its first resident pages.
        const unsigned pinned = unsigned(Levels.size()) - Tail;
        if (ordered.size() > Slots.size() - pinned)
        {
            ordered.resize(Slots.size() - pinned);
        }
        for (const Evans::Renderer::VirtualTextureRequest& request : ordered)
        {
            if (Mapping[request.Page] != ~0u)
            {
                Slots[Mapping[request.Page]].LastUse = Clock;
            }
        }
        unsigned uploaded = 0;
        for (const Evans::Renderer::VirtualTextureRequest& request : ordered)
        {
            if (uploaded >= budget)
            {
                break;
            }
            if (Mapping[request.Page] != ~0u)
            {
                continue;
            }
            unsigned best = ~0u;
            for (unsigned slot = 0; slot < Slots.size(); ++slot)
            {
                if (!Slots[slot].Pinned && Slots[slot].LastUse != Clock &&
                    (best == ~0u || Slots[slot].Page == ~0u || Slots[slot].LastUse < Slots[best].LastUse))
                {
                    best = slot;
                    if (Slots[slot].Page == ~0u)
                    {
                        break;
                    }
                }
            }
            if (best == ~0u)
            {
                break;
            }
            Evans::Renderer::VirtualTexture::Slot& slot = Slots[best];
            if (slot.Page != ~0u)
            {
                Mapping[slot.Page] = ~0u;
            }
            slot = {request.Page, Clock, false};
            Mapping[request.Page] = best;
            updates.push_back(BuildPage(request.Page, best));
            ++uploaded;
        }
        if (uploaded)
        {
            updates.push_back(BuildTable());
        }
        return uploaded;
    }

    std::uint64_t VirtualTexture::ResidentPages() const
    {
        return std::count_if(Slots.begin(), Slots.end(),
                             [](const Evans::Renderer::VirtualTexture::Slot& slot)
                             {
                                 return slot.Page != ~0u;
                             });
    }
} // namespace Evans::Renderer
