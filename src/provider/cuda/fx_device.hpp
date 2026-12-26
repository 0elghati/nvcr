#pragma once

// What the matrix products of the exact kernels share.

#include <algorithm>
#include <vector>

namespace nvcr::cuda::fx {

inline constexpr int team_threads = 128;
inline constexpr int most_blocks = 192;  // more than any GPU has cores

__device__ __forceinline__ unsigned shared_address(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// The instructions below need compute capability 8.0. Older devices never run these kernels.
__device__ __forceinline__ void copy16(void* to, const void* from) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared_address(to)), "l"(from));
#endif
}
__device__ __forceinline__ void end_copies() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
// Waits for every group of copies but the last ones.
template <int last = 1>
__device__ __forceinline__ void wait_for_earlier_copies() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(last) : "memory");
#endif
}
__device__ __forceinline__ void wait_for_copies() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}
// The teams of a block run different numbers of rounds, so their barriers must not be the aligned kind.
template <int threads = team_threads>
__device__ __forceinline__ void meet(int team) {
    asm volatile("barrier.sync %0, %1;" ::"r"(team + 1), "n"(threads) : "memory");
}
__device__ __forceinline__ void load_matrices(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)));
}
// The low and the high bytes of four 16-bit numbers.
__device__ __forceinline__ void split(const unsigned (&u)[4], unsigned& low, unsigned& high) {
    const unsigned a = __byte_perm(u[0], u[1], 0x5410);
    const unsigned b = __byte_perm(u[2], u[3], 0x5410);
    low = __byte_perm(a, b, 0x6420);
    high = __byte_perm(a, b, 0x7531);
}

// Splits a layer's tiles so that the block with the most work has as little as possible. Its teams work in rounds; time
// counts in eighths of one. Loading other weights, for the next tile of rows, takes about five of them, and a round in
// which some teams have nothing to do is not much shorter than a full one.
inline std::vector<int> spread(int row_tiles, int position_tiles, int cores, int teams) {
    const int tiles = row_tiles * position_tiles;
    const auto split = [&](int time) {
        std::vector<int> first{0};
        while (first.back() < tiles) {
            int tile = first.back();
            for (int left = time - 5; left > 4 && tile < tiles; left -= 5) {
                const int fit = left / 8 * teams + std::max(0, left % 8 - 4);
                const int taken = std::min(fit, position_tiles - tile % position_tiles);
                tile += taken;
                left -= taken / teams * 8 + (taken % teams > 0 ? 4 + taken % teams : 0);
            }
            first.push_back(tile);
        }
        return first;
    };
    int time = 10;
    for (;; ++time) {
        auto first = split(time);
        if (static_cast<int>(first.size()) <= cores + 1) return first;
    }
}

}  // namespace nvcr::cuda::fx
