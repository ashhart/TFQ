#pragma once
#include <cstdint>

// The K smallest of 512 (error, state, meta) entries, in order: sort 512/K lists of K, then merge pairs of lists and
// keep each pair's lower half. On the GPU a block's 256 threads run one comparator each; the CPU test runs them in turn.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define TFQ6_TOPK_FN __device__ __forceinline__
#define TFQ6_TOPK_BLOCK() __syncthreads()
#define TFQ6_TOPK_WARP() TFQ6_SYNCWARP_32()
#else
#define TFQ6_TOPK_FN inline
#define TFQ6_TOPK_BLOCK() ((void)0)
#define TFQ6_TOPK_WARP() ((void)0)
#endif

namespace tfq6_topk {
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
constexpr unsigned stride = 256;
#else
constexpr unsigned stride = 1;
#endif

TFQ6_TOPK_FN void compare(float* e, uint32_t* s, uint32_t* m, unsigned i, unsigned j, bool ascending, bool both) {
    const float a = e[i], b = e[j];
    const uint32_t x = s[i], y = s[j], u = m[i], v = m[j];
    const bool gt = a > b || (a == b && (x > y || (x == y && u > v)));
    const bool lt = a < b || (a == b && (x < y || (x == y && u < v)));
    if (ascending ? gt : lt) {
        e[i] = b; s[i] = y; m[i] = v;
        if (both) { e[j] = a; s[j] = x; m[j] = u; }
    }
}

template<unsigned K>
TFQ6_TOPK_FN void select(float* e, uint32_t* s, uint32_t* m, unsigned tid) {
    static_assert(K == 64 || K == 128);
    // Sort 512/K disjoint lists, all ascending at their last level.
    for (unsigned k = 2; k <= K; k <<= 1) {
        for (unsigned j = k >> 1; j; j >>= 1) {
            for (unsigned p = tid; p < 256; p += stride) {
                const unsigned i = (p / j) * (2 * j) + p % j;
                compare(e, s, m, i, i + j, k == K || (i & k) == 0, true);
            }
            if (j >= 64 || (j == 1 && k >= 64)) TFQ6_TOPK_BLOCK();
            else TFQ6_TOPK_WARP();
        }
    }
    // Each span starts with its K smallest entries in order. Pair these
    // against the reversed next list. Only the low bitonic half survives.
    for (unsigned span = K; span < 512; span <<= 1) {
        const unsigned pairs = 256 / span;
        for (unsigned p = tid; p < pairs * K; p += stride) {
            const unsigned start = (p / K) * (2 * span);
            compare(e, s, m, start + p % K, start + span + K - 1 - p % K, true, false);
        }
        TFQ6_TOPK_BLOCK();
        for (unsigned j = K / 2; j; j >>= 1) {
            for (unsigned p = tid; p < pairs * (K / 2); p += stride) {
                const unsigned start = (p / (K / 2)) * (2 * span);
                const unsigned q = p % (K / 2);
                const unsigned i = start + (q / j) * (2 * j) + q % j;
                compare(e, s, m, i, i + j, true, true);
            }
            if (j >= 64 || j == 1) TFQ6_TOPK_BLOCK();
            else TFQ6_TOPK_WARP();
        }
    }
}
} // namespace tfq6_topk

#undef TFQ6_TOPK_FN
#undef TFQ6_TOPK_BLOCK
#undef TFQ6_TOPK_WARP
