#pragma once

namespace nvcr::vulkan {

// Registers the provider "vulkan": nvcr.fx.v1 and nvcr.fx.v2 on GPUs with Vulkan 1.1, integer dot products and 64-bit
// integers. It has none of the codecs' native stages, so it decodes, and encodes only with stages that are programs.
void register_provider();

}  // namespace nvcr::vulkan
