#pragma once

#include "fx_executor.hpp"

namespace nvcr::vulkan {

// Runs a small program of every kind of layer and compares its numbers with the reference's. A driver whose compiler gets
// a shader wrong is found before the first picture.
[[nodiscard]] Result<void> self_test(const std::shared_ptr<Device>& device, FxExecutor& executor, bool quick);

}  // namespace nvcr::vulkan
