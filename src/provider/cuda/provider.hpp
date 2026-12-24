#pragma once

namespace nvcr::cuda {

// Registers the provider "cuda": nvcr.fx.v1 on NVIDIA GPUs from Ampere (SM 8.0) on, with NVCR's own kernels.
void register_provider();

}  // namespace nvcr::cuda
