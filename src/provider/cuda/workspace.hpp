#pragma once

// What the FP16 and the exact executor share: picture sizes and the layout of their workspace.

#include <algorithm>
#include <cstddef>
#include <vector>

namespace nvcr::cuda {

struct Extent final {
    int height{0};
    int width{0};
    bool operator==(const Extent&) const = default;
};

// A buffer that is in use from step `first` to step `last`.
struct Buffer final {
    std::size_t bytes{0};
    std::size_t first{0};
    std::size_t last{0};
    std::size_t* offset{nullptr};
};

// Gives each buffer the lowest offset that no buffer in use at the same time covers. Returns the bytes for all.
inline std::size_t place(std::vector<Buffer>& buffers) {
    constexpr std::size_t alignment = 256;
    std::stable_sort(buffers.begin(), buffers.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::size_t total = 0;
    for (std::size_t index = 0; index < buffers.size(); ++index) {
        auto& buffer = buffers[index];
        buffer.bytes = (buffer.bytes + alignment - 1U) / alignment * alignment;
        std::vector<const Buffer*> busy;
        for (std::size_t other = 0; other < index; ++other) {
            if (buffers[other].last >= buffer.first) busy.push_back(&buffers[other]);
        }
        std::sort(busy.begin(), busy.end(), [](const auto* a, const auto* b) { return *a->offset < *b->offset; });
        std::size_t offset = 0;
        for (const auto* used : busy) {
            if (offset + buffer.bytes <= *used->offset) break;
            offset = std::max(offset, *used->offset + used->bytes);
        }
        *buffer.offset = offset;
        total = std::max(total, offset + buffer.bytes);
    }
    return total;
}

}  // namespace nvcr::cuda
