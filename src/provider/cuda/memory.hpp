#pragma once

#include <cuda_runtime.h>
#include <sys/mman.h>

#include <cstddef>
#include <fstream>
#include <string>

namespace nvcr::cuda {

// JetPack 6.2.1 refuses GPU memory that the file cache holds, although the system counts it as available. Filling that
// much ordinary memory for a moment makes the system take it back. Call this before allocating on a GPU that shares the
// system's memory; it does nothing on others.
inline void take_from_file_cache(std::size_t bytes) {
    int device = 0;
    int integrated = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) != cudaSuccess || integrated == 0) {
        return;
    }
    constexpr std::size_t kept_free = std::size_t{256} << 20U;  // CUDA allocates too, for example to start a kernel
    const auto needed = bytes + kept_free;
    std::size_t free_kib = 0;
    std::size_t available_kib = 0;
    std::ifstream meminfo("/proc/meminfo");
    for (std::string word; available_kib == 0 && meminfo >> word;) {
        if (word == "MemFree:") meminfo >> free_kib;
        if (word == "MemAvailable:") meminfo >> available_kib;
    }
    if (free_kib * 1024U >= needed || available_kib * 1024U < needed + kept_free) return;
    void* filled = mmap(nullptr, needed, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (filled != MAP_FAILED) munmap(filled, needed);
}

inline cudaError_t device_malloc(void** pointer, std::size_t bytes) {
    take_from_file_cache(bytes);
    return cudaMalloc(pointer, bytes);
}

inline cudaError_t pinned_malloc(void** pointer, std::size_t bytes) {
    take_from_file_cache(bytes);
    return cudaMallocHost(pointer, bytes);
}

}  // namespace nvcr::cuda
