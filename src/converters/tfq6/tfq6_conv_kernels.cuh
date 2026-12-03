#pragma once
// ============================================================================
// Deterministic CUDA & AMD ROCm/HIP GPU Converter Kernels for TFQ (TFP6)
// (100% SHA-256 Bit-Identical to convert_v6.metal across Apple Metal,
//  NVIDIA CUDA, AMD CDNA3 wave64 & RDNA3 wave32!)
//
// Shared by convert_v6.cu (dense) and convert_moe_v6.cu (Frontier MoE).
//   CUDA: --fmad=false --prec-div=true --prec-sqrt=true -Xcompiler -ffp-contract=off
//   HIP:  -x hip -O3 -std=c++17 --offload-arch=gfx942 -ffp-contract=off -fno-fast-math
//
// Zero-LUT pure-ALU decorrelated IH-4 Gaussian trellis (L=18, open-start):
//   - tfq6_vit18_k:  262,144-state exact strength-reduced Viterbi in <= 18 KiB SMEM/LDS
//                    (4-way rn-unrolled src reuse, uint8 backpointers, zero inner muls)
//   - tfq6_beam18_k: 1-pass open-start wide-beam (keep=128 fast / keep=64 turbo)
//                    with race-free deterministic bitonic_sort_512 on the EXACT same wire ABI
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || defined(__HIPCC__)
#define TFQ6_HIP_BACKEND 1
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define TFQ6_SHFL_XOR(val, delta) __shfl_xor((val), (delta), 32)
#define TFQ6_SYNCWARP_32()        __syncthreads()
// CUDA -> HIP runtime API aliases shared by convert_v6.cu and convert_moe_v6.cu
#define cudaError_t               hipError_t
#define cudaSuccess               hipSuccess
#define cudaGetErrorString        hipGetErrorString
#define cudaGetLastError          hipGetLastError
#define cudaDeviceProp            hipDeviceProp_t
#define cudaGetDeviceProperties   hipGetDeviceProperties
#define cudaMemGetInfo            hipMemGetInfo
#define cudaMalloc                hipMalloc
#define cudaFree                  hipFree
#define cudaMemcpy                hipMemcpy
#define cudaMemcpyAsync           hipMemcpyAsync
#define cudaMemcpyHostToDevice    hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost    hipMemcpyDeviceToHost
#define cudaDeviceSynchronize     hipDeviceSynchronize
#define cudaStream_t              hipStream_t
#define cudaStreamCreate          hipStreamCreate
#define cudaStreamDestroy         hipStreamDestroy
#define cudaStreamSynchronize     hipStreamSynchronize
#define cudaHostAlloc             hipHostMalloc
#define cudaHostAllocDefault      hipHostMallocDefault
#define cudaFreeHost              hipHostFree
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define TFQ6_SHFL_XOR(val, delta) __shfl_xor_sync(0xFFFFFFFFu, (val), (delta))
#define TFQ6_SYNCWARP_32()        __syncwarp()
#endif
#include <cmath>
#include <cstdint>

__device__ static constexpr uint32_t TFQ6_DEV_M0[4] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu
};
__device__ static constexpr uint32_t TFQ6_DEV_M1[4] = {
    0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u
};
static constexpr uint32_t TFQ6_DEV_SEED = 0x9E375A5Au;
static constexpr uint32_t TFQ6_DEV_MASK = 0x3FFFFu;

__device__ __forceinline__ float tfq6_det_warp_sum(float v) {
    v = v + TFQ6_SHFL_XOR(v, 16);
    v = v + TFQ6_SHFL_XOR(v, 8);
    v = v + TFQ6_SHFL_XOR(v, 4);
    v = v + TFQ6_SHFL_XOR(v, 2);
    v = v + TFQ6_SHFL_XOR(v, 1);
    return v;
}

__device__ __forceinline__ float tfq6_det_warp_min(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov = TFQ6_SHFL_XOR(v, d);
        v = (ov < v) ? ov : v;
    }
    return v;
}

__device__ __forceinline__ void tfq6_fwht128_warp4(float4& v, uint32_t lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float4 o;
        o.x = TFQ6_SHFL_XOR(v.x, d);
        o.y = TFQ6_SHFL_XOR(v.y, d);
        o.z = TFQ6_SHFL_XOR(v.z, d);
        o.w = TFQ6_SHFL_XOR(v.w, d);
        bool keep = ((lane & (uint32_t)d) == 0u);
        v.x = keep ? (v.x + o.x) : (o.x - v.x);
        v.y = keep ? (v.y + o.y) : (o.y - v.y);
        v.z = keep ? (v.z + o.z) : (o.z - v.z);
        v.w = keep ? (v.w + o.w) : (o.w - v.w);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f;
    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

__global__ void tfq6_row_fwht_k(
    const float* __restrict__ W_in, float* __restrict__ W_tmp, uint32_t R, uint32_t C
) {
    uint32_t r = blockIdx.y, bc = blockIdx.x, c0 = bc * 128u, lane = threadIdx.x;
    if (r >= R || c0 >= C) return;
    const float* row = W_in + (uint64_t)r * C + c0;
    float4 v = make_float4(row[lane + 0u], row[lane + 32u], row[lane + 64u], row[lane + 96u]);
    tfq6_fwht128_warp4(v, lane);
    float* dst = W_tmp + (uint64_t)r * C + c0;
    dst[lane +  0u] = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

__global__ void tfq6_col_fwht_ss_k(
    const float* __restrict__ W_tmp, float* __restrict__ W_rot, float* __restrict__ col_ss,
    uint32_t R, uint32_t C
) {
    uint32_t c = blockIdx.x, br = blockIdx.y, r0 = br * 128u, lane = threadIdx.x;
    if (c >= C || r0 >= R) return;
    float4 v = make_float4(
        W_tmp[(uint64_t)(r0 + lane +  0u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 32u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 64u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 96u) * C + c]
    );
    tfq6_fwht128_warp4(v, lane);
    W_rot[(uint64_t)(r0 + lane +  0u) * C + c] = v.x;
    W_rot[(uint64_t)(r0 + lane + 32u) * C + c] = v.y;
    W_rot[(uint64_t)(r0 + lane + 64u) * C + c] = v.z;
    W_rot[(uint64_t)(r0 + lane + 96u) * C + c] = v.w;
    float ss = tfq6_det_warp_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    uint32_t bi = br * (C >> 7) + (c >> 7);
    if (lane == 0u) col_ss[(uint64_t)bi * 128ull + (c & 127u)] = ss;
}

__global__ void tfq6_finalize_scales_k(
    const float* __restrict__ col_ss, __half* __restrict__ scales_f16, uint32_t n_blocks
) {
    uint32_t bi = blockIdx.x, lane = threadIdx.x;
    if (bi >= n_blocks) return;
    const float* cs = col_ss + (uint64_t)bi * 128ull;
    float s = tfq6_det_warp_sum((cs[lane + 0u] + cs[lane + 32u]) + (cs[lane + 64u] + cs[lane + 96u]));
    if (lane == 0u) {
        if (s > 0.0f) {
            scales_f16[bi] = __float2half_rn(sqrtf(s * (1.0f / 16384.0f) + 1e-12f));
        } else {
            scales_f16[bi] = __ushort_as_half((unsigned short)0u);
        }
    }
}

// Extract normalized 16x16 tiles in br-major, bc, tc8-major (8*tc8 + tr8),
// straight row-major (row = p >> 4, col = p & 15) order.
__global__ void tfq6_extract_tiles_k(
    const float* __restrict__ W_rot, const __half* __restrict__ scales_f16,
    float* __restrict__ tiles_out, uint32_t R, uint32_t C
) {
    uint32_t n_bc = C >> 7;
    uint32_t n_br = R >> 7;
    uint32_t total_tiles = n_br * n_bc * 64u;
    uint32_t tgid = blockIdx.x;
    if (tgid >= total_tiles) return;

    uint32_t p = threadIdx.x;
    uint32_t blk_idx = tgid >> 6;
    uint32_t t_in_blk = tgid & 63u;
    uint32_t br = blk_idx / n_bc;
    uint32_t bc = blk_idx - br * n_bc;
    uint32_t tc8 = t_in_blk >> 3;
    uint32_t tr8 = t_in_blk & 7u;

    uint32_t out_r = p >> 4;
    uint32_t in_c  = p & 15u;
    uint32_t gr = br * 128u + tr8 * 16u + out_r;
    uint32_t gc = bc * 128u + tc8 * 16u + in_c;

    float sc = __half2float(scales_f16[blk_idx]);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    tiles_out[(uint64_t)tgid * 256ull + p] = W_rot[(uint64_t)gr * C + gc] * inv_sc;
}

__device__ __forceinline__ uint32_t tfq6_dev_ror18_7(uint32_t x) {
    return ((x >> 7u) | (x << 11u)) & TFQ6_DEV_MASK;
}

__device__ __forceinline__ uint32_t tfq6_ih4_packed_from_AB(uint32_t A, uint32_t B) {
    const uint32_t m = 0x0F0F0F0Fu;
    uint32_t s = (A & m) + ((A >> 4) & m) + (B & m) + ((B >> 4) & m); // 0..60 per byte
    return (s + 0x62626262u) ^ 0x80808080u;                           // exact signed int8 in [-30, +30]
}

template <uint32_t F_BITS, int A_MUL, int B_MUL>
__device__ __forceinline__ float tfq6_eval_ab_err(
    uint32_t A, uint32_t B, float4 tgt, float4 hw, float unit_sq
) {
    const uint32_t pk = tfq6_ih4_packed_from_AB(A, B);
    const float c0 = (float)(int8_t)(pk & 0xFFu) * (float)A_MUL;
    const float c1 = (float)(int8_t)((pk >> 8u) & 0xFFu) * (float)A_MUL;
    const float c2 = (float)(int8_t)((pk >> 16u) & 0xFFu) * (float)A_MUL;
    const float c3 = (float)(int8_t)((pk >> 24u) & 0xFFu) * (float)A_MUL;

    float d0, d1, d2, d3;
    if constexpr (F_BITS == 0u) {
        d0 = c0 - tgt.x;
        d1 = c1 - tgt.y;
        d2 = c2 - tgt.z;
        d3 = c3 - tgt.w;
    } else {
        constexpr float nF_m1 = (float)((1u << F_BITS) - 1u);
        constexpr float nF_m1_half = 0.5f * nF_m1;
        constexpr float inv_2b = 0.5f / (float)(B_MUL ? B_MUL : 1);
        constexpr float bf = (float)B_MUL;
        const float f0 = fminf(fmaxf(rintf((tgt.x - c0) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f1 = fminf(fmaxf(rintf((tgt.y - c1) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f2 = fminf(fmaxf(rintf((tgt.z - c2) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f3 = fminf(fmaxf(rintf((tgt.w - c3) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        d0 = (c0 + bf * (2.0f * f0 - nF_m1)) - tgt.x;
        d1 = (c1 + bf * (2.0f * f1 - nF_m1)) - tgt.y;
        d2 = (c2 + bf * (2.0f * f2 - nF_m1)) - tgt.z;
        d3 = (c3 + bf * (2.0f * f3 - nF_m1)) - tgt.w;
    }
    const float e0 = hw.x * (d0 * d0);
    const float e1 = hw.y * (d1 * d1);
    const float e2 = hw.z * (d2 * d2);
    const float e3 = hw.w * (d3 * d3);
    return ((e0 + e1) + (e2 + e3)) * unit_sq;
}

template <uint32_t F_BITS>
__device__ __forceinline__ void tfq6_pack_fine_planar(
    const uint32_t* s_syms, uint32_t* s_words, uint32_t W_C, uint32_t tid
) {
    if constexpr (F_BITS == 1u) {
        if (tid < 8u) {
            uint32_t w = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) w |= s_syms[tid * 8u + k] << k;
            s_words[W_C + tid] = w;
        }
    } else if constexpr (F_BITS == 2u) {
        if (tid < 16u) {
            uint32_t w = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) w |= s_syms[tid * 4u + k] << (k * 2u);
            s_words[W_C + tid] = w;
        }
    } else if constexpr (F_BITS == 3u) {
        if (tid < 24u) {
            uint32_t p = tid >> 3;
            uint32_t wi = tid & 7u;
            uint32_t w = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) w |= ((s_syms[wi * 8u + k] >> p) & 0x01010101u) << k;
            s_words[W_C + tid] = w;
        }
    } else if constexpr (F_BITS == 4u) {
        if (tid < 32u) {
            s_words[W_C + tid] = s_syms[tid * 2u] | (s_syms[tid * 2u + 1u] << 4u);
        }
    }
}

template <uint32_t KS_C, uint32_t F_BITS, int A_MUL, int B_MUL>
__device__ __forceinline__ void tfq6_finalize_redecode_pack(
    const float* __restrict__ tile_in,
    const float* s_tgt,
    uint32_t* s_words,
    uint32_t* s_syms,
    float* s_xx64,
    float* s_xq64,
    float* s_qq64,
    uint32_t* __restrict__ streams_out,
    float* __restrict__ W_q_out,
    float* __restrict__ stats_out,
    uint32_t tgid,
    float unit,
    uint32_t write_q,
    uint32_t tid
) {
    constexpr uint32_t W_C = (64u * KS_C) / 32u;
    constexpr uint32_t W_TOT = W_C + (256u * F_BITS) / 32u;

    if (tid < 64u) {
        const uint32_t t = tid;
        const int end_pos = (int)((t + 1u) * KS_C);
        uint32_t x = 0u;
        #pragma unroll
        for (int i = 0; i < 18; ++i) {
            const int pos = end_pos - 18 + i;
            const uint32_t bit = (pos < 0)
                ? ((TFQ6_DEV_SEED >> (uint32_t)(-1 - pos)) & 1u)
                : ((s_words[pos >> 5] >> (31 - (pos & 31))) & 1u);
            x = (x << 1) | bit;
        }
        x &= TFQ6_DEV_MASK;

        const uint32_t ph = t & 3u;
        const uint32_t pk = tfq6_ih4_packed_from_AB(x * TFQ6_DEV_M0[ph], tfq6_dev_ror18_7(x) * TFQ6_DEV_M1[ph]);
        const int c0 = (int)(int8_t)(pk & 0xFFu) * A_MUL;
        const int c1 = (int)(int8_t)((pk >> 8u) & 0xFFu) * A_MUL;
        const int c2 = (int)(int8_t)((pk >> 16u) & 0xFFu) * A_MUL;
        const int c3 = (int)(int8_t)((pk >> 24u) & 0xFFu) * A_MUL;

        const uint32_t base = t * 4u;
        int q0, q1, q2, q3;
        uint32_t f_packed = 0u;
        if constexpr (F_BITS == 0u) {
            q0 = c0; q1 = c1; q2 = c2; q3 = c3;
        } else {
            constexpr float nF_m1 = (float)((1u << F_BITS) - 1u);
            constexpr float nF_m1_half = 0.5f * nF_m1;
            constexpr float inv_2b = 0.5f / (float)(B_MUL ? B_MUL : 1);
            constexpr int nF_m1_i = (int)((1u << F_BITS) - 1u);
            const int f0 = (int)fminf(fmaxf(rintf((s_tgt[base + 0u] - (float)c0) * inv_2b + nF_m1_half), 0.0f), nF_m1);
            const int f1 = (int)fminf(fmaxf(rintf((s_tgt[base + 1u] - (float)c1) * inv_2b + nF_m1_half), 0.0f), nF_m1);
            const int f2 = (int)fminf(fmaxf(rintf((s_tgt[base + 2u] - (float)c2) * inv_2b + nF_m1_half), 0.0f), nF_m1);
            const int f3 = (int)fminf(fmaxf(rintf((s_tgt[base + 3u] - (float)c3) * inv_2b + nF_m1_half), 0.0f), nF_m1);
            q0 = c0 + B_MUL * (2 * f0 - nF_m1_i);
            q1 = c1 + B_MUL * (2 * f1 - nF_m1_i);
            q2 = c2 + B_MUL * (2 * f2 - nF_m1_i);
            q3 = c3 + B_MUL * (2 * f3 - nF_m1_i);
            f_packed = (uint32_t)f0 | ((uint32_t)f1 << 8u) | ((uint32_t)f2 << 16u) | ((uint32_t)f3 << 24u);
        }
        s_syms[t] = f_packed;

        const float qv0 = (float)q0 * unit;
        const float qv1 = (float)q1 * unit;
        const float qv2 = (float)q2 * unit;
        const float qv3 = (float)q3 * unit;
        if (write_q) {
            float* tile_out = W_q_out + (uint64_t)tgid * 256ull;
            tile_out[base + 0u] = qv0;
            tile_out[base + 1u] = qv1;
            tile_out[base + 2u] = qv2;
            tile_out[base + 3u] = qv3;
        }
        const float xv0 = tile_in[base + 0u];
        const float xv1 = tile_in[base + 1u];
        const float xv2 = tile_in[base + 2u];
        const float xv3 = tile_in[base + 3u];
        s_xx64[t] = ((xv0 * xv0) + (xv1 * xv1)) + ((xv2 * xv2) + (xv3 * xv3));
        s_xq64[t] = ((xv0 * qv0) + (xv1 * qv1)) + ((xv2 * qv2) + (xv3 * qv3));
        s_qq64[t] = ((qv0 * qv0) + (qv1 * qv1)) + ((qv2 * qv2) + (qv3 * qv3));
    }
    __syncthreads();

    if constexpr (F_BITS > 0u) tfq6_pack_fine_planar<F_BITS>(s_syms, s_words, W_C, tid);
    if (tid == 64u) {
        float s = 0.0f;
        for (uint32_t t = 0u; t < 64u; ++t) s = s + s_xx64[t];
        stats_out[(uint64_t)tgid * 3ull + 0ull] = s;
    } else if (tid == 128u) {
        float s = 0.0f;
        for (uint32_t t = 0u; t < 64u; ++t) s = s + s_xq64[t];
        stats_out[(uint64_t)tgid * 3ull + 1ull] = s;
    } else if (tid == 192u) {
        float s = 0.0f;
        for (uint32_t t = 0u; t < 64u; ++t) s = s + s_qq64[t];
        stats_out[(uint64_t)tgid * 3ull + 2ull] = s;
    }
    __syncthreads();

    if (tid < W_TOT) streams_out[(uint64_t)tgid * W_TOT + tid] = s_words[tid];
}

// ============================================================================
// 1. Exact 262,144-State Strength-Reduced Viterbi (L=18, <= 18 KiB SMEM/LDS)
//    4-way rn-unrolled src reuse + uint8 backpointers + zero inner muls/rotates
// ============================================================================
template <uint32_t KS_C, uint32_t F_BITS, int A_MUL, int B_MUL>
__global__ __launch_bounds__(256, 2)
void tfq6_vit18_k(
    const float* __restrict__ W_in,      // [n_tiles * 256]
    const float* __restrict__ H_col,     // [n_tiles * 16] (if use_hcol)
    uint8_t* __restrict__ bp_buf,        // [n_tiles * 63 * R]
    uint32_t* __restrict__ streams_out,  // [n_tiles * W_TOT]
    float* __restrict__ W_q_out,         // [n_tiles * 256] (if write_q)
    float* __restrict__ stats_out,       // [n_tiles * 3]
    uint32_t n_tiles,
    uint32_t use_hcol,
    uint32_t write_q,
    float unit,
    float inv_unit,
    float unit_sq
) {
    const uint32_t tgid = blockIdx.x;
    if (tgid >= n_tiles) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    constexpr uint32_t L = 18u;
    constexpr uint32_t R = 1u << (L - KS_C);       // 4096 (kS=6) or 1024 (kS=8)
    constexpr uint32_t R4 = R >> 2u;               // 1024 (kS=6) or 256 (kS=8)
    constexpr uint32_t A_CNT = 1u << KS_C;         // 64 or 256
    constexpr uint32_t W_C = (64u * KS_C) / 32u;   // 12 or 16
    constexpr uint32_t W_TOT = W_C + (256u * F_BITS) / 32u;
    constexpr uint32_t SH_A = L - KS_C;            // 12 or 10
    constexpr uint32_t SH_B = SH_A - 7u;           // 5 or 3
    constexpr uint32_t U_SH = SH_A - KS_C;         // 6 or 2

    __shared__ __half s_M0[R];
    __shared__ __half s_M1[R];
    __shared__ float  s_tgt[256];
    __shared__ float  s_hcol[16];
    __shared__ uint32_t s_words[W_TOT];
    __shared__ uint32_t s_syms[64];
    __shared__ float  s_red_c[8];
    __shared__ uint32_t s_red_s[8];
    __shared__ float  s_xx64[64];
    __shared__ float  s_xq64[64];
    __shared__ float  s_qq64[64];

    const __half INF_H = __ushort_as_half((unsigned short)0x7C00u);
    const float* tile_in = W_in + (uint64_t)tgid * 256ull;
    s_tgt[tid] = tile_in[tid] * inv_unit;
    if (tid < 16u) s_hcol[tid] = use_hcol ? H_col[(uint64_t)tgid * 16ull + tid] : 1.0f;
    if (tid < W_TOT) s_words[tid] = 0u;

    const uint32_t r_init = TFQ6_DEV_SEED & (R - 1u);
    for (uint32_t r = tid; r < R; r += 256u) {
        s_M0[r] = (r == r_init) ? __ushort_as_half((unsigned short)0u) : INF_H;
    }
    __syncthreads();

    uint8_t* bp = bp_buf + (uint64_t)tgid * (63ull * (uint64_t)R);

    for (uint32_t t = 0u; t < 64u; ++t) {
        const uint32_t base = t * 4u;
        const uint32_t c0 = base & 15u;
        const float4 tgt = make_float4(s_tgt[base], s_tgt[base + 1u], s_tgt[base + 2u], s_tgt[base + 3u]);
        const float4 hw  = make_float4(s_hcol[c0], s_hcol[c0 + 1u], s_hcol[c0 + 2u], s_hcol[c0 + 3u]);

        const uint32_t m0 = TFQ6_DEV_M0[t & 3u];
        const uint32_t m1 = TFQ6_DEV_M1[t & 3u];
        const uint32_t m0_2 = m0 + m0;
        const uint32_t m0_3 = m0_2 + m0;
        const uint32_t b_step = m1 << 11u;
        const uint32_t b_step2 = b_step + b_step;
        const uint32_t b_step3 = b_step2 + b_step;
        const uint32_t dA = m0 << SH_A;
        const uint32_t dB = m1 << SH_B;

        __half* src = (t & 1u) ? s_M1 : s_M0;
        __half* dst = (t & 1u) ? s_M0 : s_M1;

        if (t < 63u) {
            uint8_t* bp_row = bp + (uint64_t)t * (uint64_t)R;
            float local_min = 1e30f;
            const bool all_finite = (t >= 2u);
            for (uint32_t k = tid; k < R4; k += 256u) {
                const uint32_t rn0 = k << 2u;
                const uint32_t rn_hi = rn0 >> KS_C;
                uint32_t Av = rn0 * m0;
                uint32_t Bv = tfq6_dev_ror18_7(rn0) * m1;

                float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (all_finite) {
                    for (uint32_t a = 0u; a < A_CNT; ++a) {
                        const float pc = __half2float(src[(a << U_SH) | rn_hi]);
                        const float c0v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av,        Bv,           tgt, hw, unit_sq);
                        const float c1v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0,   Bv + b_step,  tgt, hw, unit_sq);
                        const float c2v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_2, Bv + b_step2, tgt, hw, unit_sq);
                        const float c3v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_3, Bv + b_step3, tgt, hw, unit_sq);
                        if (c0v < b0) { b0 = c0v; a0 = a; }
                        if (c1v < b1) { b1 = c1v; a1 = a; }
                        if (c2v < b2) { b2 = c2v; a2 = a; }
                        if (c3v < b3) { b3 = c3v; a3 = a; }
                        Av += dA;
                        Bv += dB;
                    }
                } else {
                    for (uint32_t a = 0u; a < A_CNT; ++a) {
                        const float pc = __half2float(src[(a << U_SH) | rn_hi]);
                        if (pc < 65000.0f) {
                            const float c0v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av,        Bv,           tgt, hw, unit_sq);
                            const float c1v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0,   Bv + b_step,  tgt, hw, unit_sq);
                            const float c2v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_2, Bv + b_step2, tgt, hw, unit_sq);
                            const float c3v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_3, Bv + b_step3, tgt, hw, unit_sq);
                            if (c0v < b0) { b0 = c0v; a0 = a; }
                            if (c1v < b1) { b1 = c1v; a1 = a; }
                            if (c2v < b2) { b2 = c2v; a2 = a; }
                            if (c3v < b3) { b3 = c3v; a3 = a; }
                        }
                        Av += dA;
                        Bv += dB;
                    }
                }
                const __half h0 = (b0 < 1e29f) ? __float2half_rn(fminf(b0, 60000.0f)) : INF_H;
                const __half h1 = (b1 < 1e29f) ? __float2half_rn(fminf(b1, 60000.0f)) : INF_H;
                const __half h2 = (b2 < 1e29f) ? __float2half_rn(fminf(b2, 60000.0f)) : INF_H;
                const __half h3 = (b3 < 1e29f) ? __float2half_rn(fminf(b3, 60000.0f)) : INF_H;
                const uint32_t p01 = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16u);
                const uint32_t p23 = (uint32_t)__half_as_ushort(h2) | ((uint32_t)__half_as_ushort(h3) << 16u);
                *reinterpret_cast<uint2*>(dst + rn0) = make_uint2(p01, p23);
                *reinterpret_cast<uchar4*>(bp_row + rn0) = make_uchar4((uint8_t)a0, (uint8_t)a1, (uint8_t)a2, (uint8_t)a3);
                const float m01 = fminf(b0, b1);
                const float m23 = fminf(b2, b3);
                local_min = fminf(local_min, fminf(m01, m23));
            }
            local_min = tfq6_det_warp_min(local_min);
            if (lane == 0u) s_red_c[warp] = local_min;
            __syncthreads();
            float g_min = s_red_c[0];
            #pragma unroll
            for (uint32_t g = 1u; g < 8u; ++g) g_min = fminf(g_min, s_red_c[g]);
            if (g_min < 1e29f) {
                const float sub = fminf(g_min, 60000.0f);
                for (uint32_t rn = tid; rn < R; rn += 256u) {
                    const float v = __half2float(dst[rn]);
                    if (v < 65000.0f) dst[rn] = __float2half_rn(fmaxf(0.0f, v - sub));
                }
            }
            __syncthreads();
        } else {
            float lb = 1e30f;
            uint32_t ls = 0xFFFFFFFFu;
            for (uint32_t k = tid; k < R4; k += 256u) {
                const uint32_t rn0 = k << 2u;
                const uint32_t rn_hi = rn0 >> KS_C;
                uint32_t Av = rn0 * m0;
                uint32_t Bv = tfq6_dev_ror18_7(rn0) * m1;
                for (uint32_t a = 0u; a < A_CNT; ++a) {
                    const float pc = __half2float(src[(a << U_SH) | rn_hi]);
                    const uint32_t s_base = (a << SH_A) | rn0;
                    const float c0v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av,        Bv,           tgt, hw, unit_sq);
                    const float c1v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0,   Bv + b_step,  tgt, hw, unit_sq);
                    const float c2v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_2, Bv + b_step2, tgt, hw, unit_sq);
                    const float c3v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_3, Bv + b_step3, tgt, hw, unit_sq);
                    if (c0v < lb || (c0v == lb && (s_base + 0u) < ls)) { lb = c0v; ls = s_base + 0u; }
                    if (c1v < lb || (c1v == lb && (s_base + 1u) < ls)) { lb = c1v; ls = s_base + 1u; }
                    if (c2v < lb || (c2v == lb && (s_base + 2u) < ls)) { lb = c2v; ls = s_base + 2u; }
                    if (c3v < lb || (c3v == lb && (s_base + 3u) < ls)) { lb = c3v; ls = s_base + 3u; }
                    Av += dA;
                    Bv += dB;
                }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                const float oc = TFQ6_SHFL_XOR(lb, d);
                const uint32_t os = TFQ6_SHFL_XOR(ls, d);
                if (oc < lb || (oc == lb && os < ls)) { lb = oc; ls = os; }
            }
            if (lane == 0u) { s_red_c[warp] = lb; s_red_s[warp] = ls; }
            __syncthreads();
            if (tid == 0u) {
                float gb = s_red_c[0];
                uint32_t gs = s_red_s[0];
                for (uint32_t g = 1u; g < 8u; ++g) {
                    if (s_red_c[g] < gb || (s_red_c[g] == gb && s_red_s[g] < gs)) {
                        gb = s_red_c[g]; gs = s_red_s[g];
                    }
                }
                uint32_t s = gs;
                constexpr uint32_t SYM_MASK = (1u << KS_C) - 1u;
                for (int tt = 63; tt >= 0; --tt) {
                    s_syms[tt] = s & SYM_MASK;
                    if (tt > 0) {
                        const uint32_t rn = s >> KS_C;
                        const uint32_t a = (uint32_t)bp[(uint64_t)(tt - 1) * (uint64_t)R + rn];
                        s = (a << SH_A) | rn;
                    }
                }
                for (uint32_t tt = 0u; tt < 64u; ++tt) {
                    const uint32_t sym = s_syms[tt];
                    const uint32_t b0 = tt * KS_C;
                    for (uint32_t b = 0u; b < KS_C; ++b) {
                        if ((sym >> (KS_C - 1u - b)) & 1u) {
                            const uint32_t pos = b0 + b;
                            s_words[pos >> 5] |= (1u << (31u - (pos & 31u)));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    tfq6_finalize_redecode_pack<KS_C, F_BITS, A_MUL, B_MUL>(
        tile_in, s_tgt, s_words, s_syms, s_xx64, s_xq64, s_qq64,
        streams_out, W_q_out, stats_out, tgid, unit, write_q, tid
    );
}

// ============================================================================
// 2. Fast 1-Pass Open-Start Wide-Beam (L=18, keep=128 fast / keep=64 turbo)
//    Same exact TFP6 wire ABI as tfq6_vit18_k! Deterministic bitonic sort.
// ============================================================================
__device__ __forceinline__ void tfq6_bitonic_sort_512(
    float* s_err, uint32_t* s_state, uint32_t* s_meta, uint32_t tid
) {
    for (uint32_t k = 2u; k <= 512u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t block_idx = tid / j;
            const uint32_t offset    = tid % j;
            const uint32_t i   = block_idx * (2u * j) + offset;
            const uint32_t ixj = i + j;
            const bool asc = ((i & k) == 0u);
            const float e1 = s_err[i], e2 = s_err[ixj];
            const uint32_t st1 = s_state[i], st2 = s_state[ixj];
            const uint32_t m1  = s_meta[i],  m2  = s_meta[ixj];
            const bool gt = (e1 > e2) || (e1 == e2 && (st1 > st2 || (st1 == st2 && m1 > m2)));
            const bool lt = (e1 < e2) || (e1 == e2 && (st1 < st2 || (st1 == st2 && m1 < m2)));
            if ((asc && gt) || (!asc && lt)) {
                s_err[i] = e2;    s_err[ixj] = e1;
                s_state[i] = st2; s_state[ixj] = st1;
                s_meta[i] = m2;   s_meta[ixj] = m1;
            }
            if (j >= 64u || (j == 1u && k >= 64u)) {
                __syncthreads();
            } else {
                TFQ6_SYNCWARP_32();
            }
        }
    }
}

template <uint32_t KS_C, uint32_t F_BITS, int A_MUL, int B_MUL>
__global__ __launch_bounds__(256, 2)
void tfq6_beam18_k(
    const float* __restrict__ W_in,
    const float* __restrict__ H_col,
    uint32_t* __restrict__ bt_buf,       // [n_tiles * 64 * 128]
    uint32_t* __restrict__ streams_out,
    float* __restrict__ W_q_out,
    float* __restrict__ stats_out,
    uint32_t n_tiles,
    uint32_t keep,                       // 64 (turbo) or 128 (fast)
    uint32_t use_hcol,
    uint32_t write_q,
    float unit,
    float inv_unit,
    float unit_sq
) {
    const uint32_t tgid = blockIdx.x;
    if (tgid >= n_tiles) return;
    const uint32_t tid = threadIdx.x;

    constexpr uint32_t W_C = (64u * KS_C) / 32u;
    constexpr uint32_t W_TOT = W_C + (256u * F_BITS) / 32u;
    constexpr uint32_t N_SYM = 1u << KS_C;

    __shared__ float    s_err[512];
    __shared__ uint32_t s_state[512];
    __shared__ uint32_t s_meta[512];
    __shared__ float    s_cur_err[128];
    __shared__ uint32_t s_cur_st[128];
    __shared__ float    s_tgt[256];
    __shared__ float    s_hcol[16];
    __shared__ uint32_t s_words[W_TOT];
    __shared__ uint32_t s_syms[64];
    __shared__ float    s_xx64[64];
    __shared__ float    s_xq64[64];
    __shared__ float    s_qq64[64];

    const float* tile_in = W_in + (uint64_t)tgid * 256ull;
    s_tgt[tid] = tile_in[tid] * inv_unit;
    if (tid < 16u) s_hcol[tid] = use_hcol ? H_col[(uint64_t)tgid * 16ull + tid] : 1.0f;
    if (tid < W_TOT) s_words[tid] = 0u;
    if (tid == 0u) {
        s_cur_err[0] = 0.0f;
        s_cur_st[0]  = TFQ6_DEV_SEED & TFQ6_DEV_MASK;
    }
    __syncthreads();

    uint32_t* bt = bt_buf + (uint64_t)tgid * (64ull * 128ull);
    const uint32_t keep_c = (keep <= 128u) ? keep : 128u;
    uint32_t n_act = 1u;

    for (uint32_t t = 0u; t < 64u; ++t) {
        const uint32_t base = t * 4u;
        const uint32_t c0 = base & 15u;
        const float4 tgt = make_float4(s_tgt[base], s_tgt[base + 1u], s_tgt[base + 2u], s_tgt[base + 3u]);
        const float4 hw  = make_float4(s_hcol[c0], s_hcol[c0 + 1u], s_hcol[c0 + 2u], s_hcol[c0 + 3u]);
        const uint32_t m0 = TFQ6_DEV_M0[t & 3u];
        const uint32_t m1 = TFQ6_DEV_M1[t & 3u];

        const uint32_t n_cand = n_act * N_SYM;
        if (n_cand <= 512u) {
            for (uint32_t slot = tid; slot < 512u; slot += 256u) {
                if (slot < n_cand) {
                    const uint32_t p = slot / N_SYM;
                    const uint32_t sym = slot % N_SYM;
                    const uint32_t nx = ((s_cur_st[p] << KS_C) | sym) & TFQ6_DEV_MASK;
                    const float e = s_cur_err[p] + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(
                        nx * m0, tfq6_dev_ror18_7(nx) * m1, tgt, hw, unit_sq
                    );
                    s_err[slot] = e;
                    s_state[slot] = nx;
                    s_meta[slot] = (p << 16u) | sym;
                } else {
                    s_err[slot] = 1e30f;
                    s_state[slot] = 0xFFFFFFFFu;
                    s_meta[slot] = 0xFFFFFFFFu;
                }
            }
        } else {
            const uint32_t t_per_p = (256u / n_act) ? (256u / n_act) : 1u;
            const uint32_t p   = tid / t_per_p;
            const uint32_t sub = tid % t_per_p;
            float b0_e = 1e30f, b1_e = 1e30f;
            uint32_t b0_x = 0xFFFFFFFFu, b1_x = 0xFFFFFFFFu;
            uint32_t b0_m = 0xFFFFFFFFu, b1_m = 0xFFFFFFFFu;
            if (p < n_act) {
                const float pe = s_cur_err[p];
                const uint32_t px_sh = (s_cur_st[p] << KS_C) & TFQ6_DEV_MASK;
                uint32_t Av = (px_sh + sub) * m0;
                const uint32_t dA = t_per_p * m0;
                for (uint32_t sym = sub; sym < N_SYM; sym += t_per_p) {
                    const uint32_t nx = px_sh | sym;
                    const float e = pe + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(
                        Av, tfq6_dev_ror18_7(nx) * m1, tgt, hw, unit_sq
                    );
                    if (e < b0_e) {
                        b1_e = b0_e; b1_x = b0_x; b1_m = b0_m;
                        b0_e = e;    b0_x = nx;   b0_m = (p << 16u) | sym;
                    } else if (e < b1_e) {
                        b1_e = e;    b1_x = nx;   b1_m = (p << 16u) | sym;
                    }
                    Av += dA;
                }
            }
            s_err[tid]        = b0_e; s_state[tid]        = b0_x; s_meta[tid]        = b0_m;
            s_err[tid + 256u] = b1_e; s_state[tid + 256u] = b1_x; s_meta[tid + 256u] = b1_m;
        }
        __syncthreads();
        tfq6_bitonic_sort_512(s_err, s_state, s_meta, tid);

        const uint32_t next_act = (keep_c < n_cand) ? keep_c : n_cand;
        const float e_min = s_err[0];
        if (tid < next_act) {
            s_cur_err[tid] = s_err[tid] - e_min;
            s_cur_st[tid]  = s_state[tid];
            bt[t * 128u + tid] = s_meta[tid];
        }
        n_act = next_act;
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t cur = 0u;
        for (int t = 63; t >= 0; --t) {
            const uint32_t meta = bt[(uint32_t)t * 128u + cur];
            s_syms[t] = meta & 0xFFFFu;
            cur = meta >> 16u;
        }
        for (uint32_t t = 0u; t < 64u; ++t) {
            const uint32_t sym = s_syms[t];
            const uint32_t b0 = t * KS_C;
            for (uint32_t b = 0u; b < KS_C; ++b) {
                if ((sym >> (KS_C - 1u - b)) & 1u) {
                    const uint32_t pos = b0 + b;
                    s_words[pos >> 5] |= (1u << (31u - (pos & 31u)));
                }
            }
        }
    }
    __syncthreads();

    tfq6_finalize_redecode_pack<KS_C, F_BITS, A_MUL, B_MUL>(
        tile_in, s_tgt, s_words, s_syms, s_xx64, s_xq64, s_qq64,
        streams_out, W_q_out, stats_out, tgid, unit, write_q, tid
    );
}

// ============================================================================
// Host Dispatchers for All 10 Canonical TFQ Rates (rate_x2 = 3..12)
// ============================================================================
static inline size_t tfq6_bp_bytes_per_tile(uint32_t quality_mode, uint32_t min_rate_x2, uint32_t max_rate_x2) {
    // quality_mode: 0 = exact, 1 = fast (keep=128), 2 = turbo (keep=64)
    if (quality_mode != 0u) return 64ull * 128ull * sizeof(uint32_t); // 32 KiB/tile
    bool has_ks6 = false;
    for (uint32_t r = min_rate_x2; r <= max_rate_x2; ++r) {
        if ((r & 1u) != 0u) has_ks6 = true;
    }
    return 63ull * (has_ks6 ? 4096ull : 1024ull); // 252 KiB/tile or 63 KiB/tile
}

static inline void tfq6_launch_vit18(
    uint32_t rate_x2,
    uint32_t n_tiles,
    cudaStream_t stream,
    const float* d_tiles,
    const float* d_hcol,
    uint8_t* d_bp,
    uint32_t* d_wout,
    float* d_qout,
    float* d_stats,
    uint32_t use_hcol,
    uint32_t write_q,
    float unit
) {
    const float inv_unit = 1.0f / unit;
    const float unit_sq = unit * unit;
    switch (rate_x2) {
        case  3u: tfq6_vit18_k<6u, 0u, 1, 0><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  4u: tfq6_vit18_k<8u, 0u, 1, 0><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  5u: tfq6_vit18_k<6u, 1u, 1, 6><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  6u: tfq6_vit18_k<8u, 1u, 1, 5><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  7u: tfq6_vit18_k<6u, 2u, 1, 3><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  8u: tfq6_vit18_k<8u, 2u, 2, 5><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  9u: tfq6_vit18_k<6u, 3u, 3, 5><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case 10u: tfq6_vit18_k<8u, 3u, 3, 5><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case 11u: tfq6_vit18_k<6u, 4u, 3, 2><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case 12u: tfq6_vit18_k<8u, 4u, 3, 2><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bp, d_wout, d_qout, d_stats, n_tiles, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        default: break;
    }
}

static inline void tfq6_launch_beam18(
    uint32_t rate_x2,
    uint32_t n_tiles,
    uint32_t keep,
    cudaStream_t stream,
    const float* d_tiles,
    const float* d_hcol,
    uint32_t* d_bt,
    uint32_t* d_wout,
    float* d_qout,
    float* d_stats,
    uint32_t use_hcol,
    uint32_t write_q,
    float unit
) {
    const float inv_unit = 1.0f / unit;
    const float unit_sq = unit * unit;
    switch (rate_x2) {
        case  3u: tfq6_beam18_k<6u, 0u, 1, 0><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  4u: tfq6_beam18_k<8u, 0u, 1, 0><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  5u: tfq6_beam18_k<6u, 1u, 1, 6><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  6u: tfq6_beam18_k<8u, 1u, 1, 5><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  7u: tfq6_beam18_k<6u, 2u, 1, 3><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  8u: tfq6_beam18_k<8u, 2u, 2, 5><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case  9u: tfq6_beam18_k<6u, 3u, 3, 5><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case 10u: tfq6_beam18_k<8u, 3u, 3, 5><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case 11u: tfq6_beam18_k<6u, 4u, 3, 2><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        case 12u: tfq6_beam18_k<8u, 4u, 3, 2><<<n_tiles, 256, 0, stream>>>(d_tiles, d_hcol, d_bt, d_wout, d_qout, d_stats, n_tiles, keep, use_hcol, write_q, unit, inv_unit, unit_sq); break;
        default: break;
    }
}
