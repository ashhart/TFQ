#!/usr/bin/env python3
"""Canonical Reference Implementation of TFQ (`TFP6`, Zero-LUT Pure-ALU Exact-int8 Trellis).

Bit-exact specification shared across C99, Python, Apple Silicon Metal, NVIDIA CUDA,
and AMD ROCm/HIP:
  - ZERO external LUT file (`pw_v5_tables.bin` eliminated).
  - Decorrelated Irwin-Hall n=4 (IH-4) pure-ALU SWAR codebook with nothing-up-my-sleeve
    odd prime-sqrt multipliers (`TFQ6_M0[4]`, `TFQ6_M1[4]`) and 18-bit open-start seed
    `TFQ6_SEED = 0x9E375A5A` (low 18 bits = `0x35A5A`).
  - Exact zero-centered signed int8 weights in `[-125, +125]` across ALL 10 half-bit rates
    (`rate_x2 = 3..12` -> `1.5..6.0 bpw` in `0.5 bpw` steps).
  - Row-major 16x16 tiles (`64` steps x `4` weights) packed into `W_c` coarse `u32` words
    (MSB-first `kS_c in {6, 8}`) + `W_f = 8 * f_bits` planar byte-lane SWAR fine `u32` words.
  - 128x128 2D FWHT super-blocks (`8*tc8 + tr8` tile order), per-block `fp16` scale `S_blk`,
    optional `su`/`sv` equilibration (`FLAG_HAS_SU`, `FLAG_HAS_SV`), optional per-128-row-block
    mixed rates (`FLAG_PER_ROWBLK_RATE`), and normative `A16` + `A8` (`FLAG_A8_HADAMARD`) GEMM.
"""
from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MAGIC_TFP6 = 0x36504654  # "TFP6"
FORMAT_VER = 6
ALIGN_16K = 16384

TFQ6_L = 18
TFQ6_MASK = 0x3FFFF
TFQ6_SEED = 0x9E375A5A
TFQ6_M0 = (0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B)
TFQ6_M1 = (0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19)

TFQ6_VALID_RATES_X2 = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12)

TFQ6_FLAG_HAS_SU = 1 << 0
TFQ6_FLAG_HAS_SV = 1 << 1
TFQ6_FLAG_PER_ROWBLK_RATE = 1 << 2
TFQ6_FLAG_A8_HADAMARD = 1 << 3
TFQ6_FLAG_KV4 = 1 << 4
TFQ6_FLAG_KVT = 1 << 5  # its rate_x2 in bits 8..11
TFQ6_KV4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
TFQ6_KV4_TIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
TFQ6_VALID_META_FLAGS = (
    TFQ6_FLAG_HAS_SU
    | TFQ6_FLAG_HAS_SV
    | TFQ6_FLAG_PER_ROWBLK_RATE
    | TFQ6_FLAG_A8_HADAMARD
)
TFQ6_NO_VEC = 0xFFFFFFFF

# rate_x2 -> (kS_c, f_bits, a_mul, b_mul, bias_byte, w_c, w_f, w_tot, unit_f32)
TFQ6_RATE_TABLE: Dict[int, Tuple[int, int, int, int, int, int, int, int, float]] = {
    3:  (6, 0, 1, 0, 98, 12,  0, 12, float(np.float32(0.1025))),
    4:  (8, 0, 1, 0, 98, 16,  0, 16, float(np.float32(0.1120))),
    5:  (6, 1, 1, 6, 92, 12,  8, 20, float(np.float32(0.0975))),
    6:  (8, 1, 1, 5, 93, 16,  8, 24, float(np.float32(0.1060))),
    7:  (6, 2, 1, 3, 89, 12, 16, 28, float(np.float32(0.1000))),
    8:  (8, 2, 2, 5, 53, 16, 16, 32, float(np.float32(0.0520))),
    9:  (6, 3, 3, 5,  3, 12, 24, 36, float(np.float32(0.0310))),
    10: (8, 3, 3, 5,  3, 16, 24, 40, float(np.float32(0.0310))),
    11: (6, 4, 3, 2,  8, 12, 32, 44, float(np.float32(0.0360))),
    12: (8, 4, 3, 2,  8, 16, 32, 48, float(np.float32(0.0368))),
}


def xxh64(data: bytes, seed: int = 0) -> int:
    """Exact XXH64 matching src/converters/tfq_xxh64.hpp (bit-identical)."""
    P1 = 0x9E3779B185EBCA87
    P2 = 0xC2B2AE3D27D4EB4F
    P3 = 0x165667B19E3779F9
    P4 = 0x85EBCA77C2B2AE63
    P5 = 0x27D4EB2F165667C5
    M64 = 0xFFFFFFFFFFFFFFFF

    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (64 - r))) & M64

    def rnd(acc: int, inp: int) -> int:
        acc = (acc + (inp * P2 & M64)) & M64
        acc = rotl(acc, 31)
        return (acc * P1) & M64

    def merge(acc: int, val: int) -> int:
        val = rnd(0, val)
        acc ^= val
        return ((acc * P1 & M64) + P4) & M64

    n = len(data)
    p = 0
    if n >= 32:
        v1 = (seed + P1 + P2) & M64
        v2 = (seed + P2) & M64
        v3 = seed & M64
        v4 = (seed - P1) & M64
        lim = n - 32
        while p <= lim:
            k1, k2, k3, k4 = struct.unpack_from("<4Q", data, p)
            v1 = rnd(v1, k1)
            v2 = rnd(v2, k2)
            v3 = rnd(v3, k3)
            v4 = rnd(v4, k4)
            p += 32
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M64
        h = merge(h, v1)
        h = merge(h, v2)
        h = merge(h, v3)
        h = merge(h, v4)
    else:
        h = (seed + P5) & M64

    h = (h + n) & M64
    while p + 8 <= n:
        k1 = struct.unpack_from("<Q", data, p)[0]
        k1 = rnd(0, k1)
        h ^= k1
        h = ((rotl(h, 27) * P1 & M64) + P4) & M64
        p += 8
    if p + 4 <= n:
        k1 = struct.unpack_from("<I", data, p)[0]
        h ^= (k1 * P1) & M64
        h = ((rotl(h, 23) * P2 & M64) + P3) & M64
        p += 4
    while p < n:
        h ^= (data[p] * P5) & M64
        h = (rotl(h, 11) * P1) & M64
        p += 1

    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    h ^= h >> 32
    return h


def rate_params(rate_x2: int) -> Tuple[int, int, int, int, int, int, int, int, float]:
    if rate_x2 not in TFQ6_RATE_TABLE:
        raise ValueError(f"Invalid TFQ6 rate_x2={rate_x2}, expected one of {TFQ6_VALID_RATES_X2}")
    return TFQ6_RATE_TABLE[rate_x2]


def ror18_7(x: int) -> int:
    return (((x >> 7) | (x << 11)) & TFQ6_MASK)


def pack_tile_tfq6(coarse_syms: np.ndarray, fine_vals: Optional[np.ndarray], rate_x2: int) -> np.ndarray:
    """Pack 64 coarse symbols (`kS_c` bits MSB-first) and optional `[64, 4]` fine values into `4*rate_x2` u32 words."""
    kS_c, f_bits, _, _, _, w_c, _, w_tot, _ = rate_params(rate_x2)
    cs = np.asarray(coarse_syms, dtype=np.uint32).reshape(64)
    words = np.zeros(w_tot, dtype="<u4")

    # 1. Pack coarse symbols MSB-first into words[0..w_c-1]
    bit_pos = 0
    for t in range(64):
        sym = int(cs[t]) & ((1 << kS_c) - 1)
        for b in range(kS_c - 1, -1, -1):
            if (sym >> b) & 1:
                words[bit_pos >> 5] |= np.uint32(1 << (31 - (bit_pos & 31)))
            bit_pos += 1
    assert bit_pos == 64 * kS_c

    # 2. Pack planar byte-lane SWAR fine values into words[w_c..w_tot-1]
    if f_bits > 0:
        assert fine_vals is not None
        fv = np.asarray(fine_vals, dtype=np.uint32).reshape(64, 4)
        f_mask = (1 << f_bits) - 1
        # s_syms[t] = f0 | (f1<<8) | (f2<<16) | (f3<<24)
        s_syms = (
            (fv[:, 0] & f_mask)
            | ((fv[:, 1] & f_mask) << 8)
            | ((fv[:, 2] & f_mask) << 16)
            | ((fv[:, 3] & f_mask) << 24)
        ).astype(np.uint32)
        if f_bits == 1:
            for wi in range(8):
                w = 0
                for k in range(8):
                    w |= int(s_syms[wi * 8 + k]) << k
                words[w_c + wi] = np.uint32(w)
        elif f_bits == 2:
            for wi in range(16):
                w = 0
                for k in range(4):
                    w |= int(s_syms[wi * 4 + k]) << (k * 2)
                words[w_c + wi] = np.uint32(w)
        elif f_bits == 3:
            for p in range(3):
                for wi in range(8):
                    w = 0
                    for k in range(8):
                        w |= ((int(s_syms[wi * 8 + k]) >> p) & 0x01010101) << k
                    words[w_c + p * 8 + wi] = np.uint32(w)
        elif f_bits == 4:
            for wi in range(32):
                words[w_c + wi] = np.uint32(int(s_syms[wi * 2]) | (int(s_syms[wi * 2 + 1]) << 4))
    return words


def decode_tile_states_seq(words: np.ndarray, rate_x2: int) -> np.ndarray:
    """Sequential open-start 18-bit shift-register state extractor (64 steps)."""
    kS_c, _, _, _, _, _, _, w_tot, _ = rate_params(rate_x2)
    w = np.asarray(words, dtype=np.uint32).reshape(w_tot)
    states = np.empty(64, dtype=np.uint32)
    st = TFQ6_SEED & TFQ6_MASK
    bit_pos = 0
    for t in range(64):
        sym = 0
        for _ in range(kS_c):
            bit = (int(w[bit_pos >> 5]) >> (31 - (bit_pos & 31))) & 1
            sym = (sym << 1) | bit
            bit_pos += 1
        st = ((st << kS_c) | sym) & TFQ6_MASK
        states[t] = st
    return states


def decode_tile_states_lane(words: np.ndarray, rate_x2: int) -> np.ndarray:
    """Exact 32-lane uint64 branchless window extractor matching GPU inference kernels."""
    kS_c, _, _, _, _, w_c, _, w_tot, _ = rate_params(rate_x2)
    w = np.asarray(words, dtype=np.uint32).reshape(w_tot)
    states = np.empty(64, dtype=np.uint32)
    M64 = 0xFFFFFFFFFFFFFFFF
    b0_base = 32 - 18 + kS_c
    win_sh = 64 - (18 + kS_c)
    for l in range(32):
        b0 = b0_base + (2 * kS_c) * l
        widx = b0 >> 5
        off = b0 & 31
        t0w = TFQ6_SEED if widx == 0 else int(w[widx - 1])
        t1w = int(w[widx]) if widx < w_c else 0
        win = ((((t0w << 32) | t1w) << off) & M64) >> win_sh
        states[2 * l] = (win >> kS_c) & TFQ6_MASK
        states[2 * l + 1] = win & TFQ6_MASK
    return states


def decode_tile_i8(words: np.ndarray, rate_x2: int, verify_lane: bool = True) -> np.ndarray:
    """Normative pure-ALU SWAR decode of a 16x16 tile -> int8[16, 16] in [-125, +125]."""
    _, f_bits, a_mul, b_mul, bias_byte, w_c, _, w_tot, _ = rate_params(rate_x2)
    w = np.asarray(words, dtype=np.uint32).reshape(w_tot)
    states = decode_tile_states_seq(w, rate_x2)
    if verify_lane:
        st_lane = decode_tile_states_lane(w, rate_x2)
        if not np.array_equal(states, st_lane):
            raise AssertionError(f"Sequential vs 32-lane state mismatch at rate_x2={rate_x2}")

    b2 = 2 * b_mul
    bias_swar = bias_byte * 0x01010101
    out = np.empty(256, dtype=np.int8)

    for t in range(64):
        x = int(states[t])
        A = (x * TFQ6_M0[t & 3]) & 0xFFFFFFFF
        B = (ror18_7(x) * TFQ6_M1[t & 3]) & 0xFFFFFFFF
        s4 = (
            (A & 0x0F0F0F0F)
            + ((A >> 4) & 0x0F0F0F0F)
            + (B & 0x0F0F0F0F)
            + ((B >> 4) & 0x0F0F0F0F)
        )
        u = s4 * a_mul
        if f_bits == 1:
            f = (int(w[w_c + (t >> 3)]) >> (t & 7)) & 0x01010101
            u += f * b2
        elif f_bits == 2:
            f = (int(w[w_c + (t >> 2)]) >> ((t & 3) * 2)) & 0x03030303
            u += f * b2
        elif f_bits == 3:
            wi, sh = t >> 3, t & 7
            p0 = (int(w[w_c + wi]) >> sh) & 0x01010101
            p1 = (int(w[w_c + wi + 8]) >> sh) & 0x01010101
            p2 = (int(w[w_c + wi + 16]) >> sh) & 0x01010101
            u += (p0 | (p1 << 1) | (p2 << 2)) * b2
        elif f_bits == 4:
            f = (int(w[w_c + (t >> 1)]) >> ((t & 1) * 4)) & 0x0F0F0F0F
            u += f * b2

        pk = ((u + bias_swar) & 0xFFFFFFFF) ^ 0x80808080
        for v in range(4):
            bval = (pk >> (8 * v)) & 0xFF
            out[t * 4 + v] = np.int8(bval - 256 if bval >= 128 else bval)

    return out.reshape(16, 16)


def fwht128_vec_f64(x: np.ndarray) -> np.ndarray:
    """Exact orthonormal Sylvester FWHT-128 matching C99 butterfly order."""
    v = np.asarray(x, dtype=np.float64).copy().reshape(128)
    h = 1
    while h < 128:
        for i in range(0, 128, 2 * h):
            a = v[i : i + h].copy()
            b = v[i + h : i + 2 * h].copy()
            v[i : i + h] = a + b
            v[i + h : i + 2 * h] = a - b
        h <<= 1
    inv = 1.0 / math.sqrt(128.0)
    v *= inv
    return v


def fwht128_2d_i32(block: np.ndarray) -> np.ndarray:
    """Exact unnormalized integer 2D Sylvester FWHT-128 (zero rounding error)."""
    v = np.asarray(block, dtype=np.int32).copy().reshape(128, 128)
    h = 1
    while h < 128:
        v = v.reshape(128, -1, 2, h)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        v = v.reshape(128, 128)
        h <<= 1
    h = 1
    while h < 128:
        v = v.reshape(-1, 2, h, 128)
        a = v[:, 0, :, :].copy()
        b = v[:, 1, :, :].copy()
        v[:, 0, :, :] = a + b
        v[:, 1, :, :] = a - b
        v = v.reshape(128, 128)
        h <<= 1
    return v


def fwht128_2d_f64(block: np.ndarray) -> np.ndarray:
    out = np.empty((128, 128), dtype=np.float64)
    for r in range(128):
        out[r] = fwht128_vec_f64(block[r])
    for c in range(128):
        out[:, c] = fwht128_vec_f64(out[:, c])
    return out


def rowblk_meta_bytes(nbr: int) -> int:
    if nbr <= 0:
        raise ValueError(f"nbr must be positive, got {nbr}")
    return ((nbr + 7) & ~7) + (nbr + 1) * 8


def pack_rowblk_meta(rowblk_rates: Sequence[int] | np.ndarray, nbc: int) -> Tuple[bytes, int]:
    rates = [int(r) for r in np.asarray(rowblk_rates).reshape(-1).tolist()]
    nbr = len(rates)
    if nbr <= 0 or nbc <= 0:
        raise ValueError(f"Invalid nbr={nbr}, nbc={nbc}")
    for r in rates:
        if r not in TFQ6_VALID_RATES_X2:
            raise ValueError(f"Invalid rowblk rate_x2={r}, expected one of {TFQ6_VALID_RATES_X2}")
    pad = (8 - (nbr & 7)) & 7
    offs: List[int] = [0]
    cur = 0
    for r in rates:
        cur += nbc * 256 * r
        offs.append(cur)
    payload = bytes(rates) + bytes(pad) + struct.pack(f"<{nbr + 1}Q", *offs)
    assert len(payload) == rowblk_meta_bytes(nbr)
    return payload, cur


def parse_rowblk_meta(
    buf: bytes | memoryview,
    nbr: int,
    nbc: int,
    expected_word_count: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    need = rowblk_meta_bytes(nbr)
    if len(buf) < need:
        raise ValueError(f"Truncated rowblk_meta: {len(buf)} < {need}")
    pad = (8 - (nbr & 7)) & 7
    mv = memoryview(buf)
    if pad and any(b != 0 for b in mv[nbr : nbr + pad]):
        raise ValueError("Non-zero padding byte in rowblk_meta")
    rates = np.frombuffer(mv[:nbr], dtype=np.uint8).copy()
    offs = np.frombuffer(mv[nbr + pad : need], dtype="<u8").copy()
    if int(offs[0]) != 0:
        raise ValueError(f"rowblk_word_offs[0] must be 0, got {int(offs[0])}")
    cur = 0
    for br in range(nbr):
        r = int(rates[br])
        if r not in TFQ6_VALID_RATES_X2:
            raise ValueError(f"Invalid rowblk_rates[{br}]={r}")
        if int(offs[br]) != cur:
            raise ValueError(f"rowblk_word_offs[{br}]={int(offs[br])} != expected {cur}")
        cur += nbc * 256 * r
        if int(offs[br + 1]) != cur:
            raise ValueError(f"rowblk_word_offs[{br + 1}]={int(offs[br + 1])} != expected {cur}")
    if expected_word_count is not None and cur != int(expected_word_count):
        raise ValueError(f"rowblk_word_offs[{nbr}]={cur} != expected word_count={expected_word_count}")
    return rates, offs


def decode_matrix_i8(
    words: np.ndarray,
    R: int,
    C: int,
    rowblk_rates: Sequence[int],
    rowblk_word_offs: Sequence[int],
) -> np.ndarray:
    """Decode packed TFP6 weight stream into raw rotated signed int8[R, C] (in [-125, +125])."""
    nbr, nbc = R // 128, C // 128
    W_i8 = np.empty((R, C), dtype=np.int8)
    for br in range(nbr):
        r2 = int(rowblk_rates[br])
        tw = 4 * r2
        rb_off = int(rowblk_word_offs[br])
        for bc in range(nbc):
            blk_off = rb_off + bc * 64 * tw
            for tc8 in range(8):
                for tr8 in range(8):
                    t_off = blk_off + (8 * tc8 + tr8) * tw
                    tile = decode_tile_i8(words[t_off : t_off + tw], r2)
                    W_i8[
                        128 * br + 16 * tr8 : 128 * br + 16 * (tr8 + 1),
                        128 * bc + 16 * tc8 : 128 * bc + 16 * (tc8 + 1),
                    ] = tile
    return W_i8


def dequantize_tfq6_matrix_mixed(
    words: np.ndarray,
    scales_fp16: np.ndarray,
    R: int,
    C: int,
    rowblk_rates: Sequence[int] | np.ndarray,
    su_fp16: Optional[np.ndarray] = None,
    sv_fp16: Optional[np.ndarray] = None,
    rowblk_word_offs: Optional[Sequence[int] | np.ndarray] = None,
) -> np.ndarray:
    """Exact CPU reference dequantization of a TFP6 [R, C] tensor -> float32[R, C]."""
    assert R % 128 == 0 and C % 128 == 0
    nbr, nbc = R // 128, C // 128
    rates = [int(r) for r in np.asarray(rowblk_rates).reshape(-1).tolist()]
    if len(rates) != nbr:
        raise ValueError(f"rowblk_rates length {len(rates)} != R/128 ({nbr})")
    offs = [0]
    for r in rates:
        rate_params(r)
        offs.append(offs[-1] + nbc * 256 * r)
    if rowblk_word_offs is not None:
        given = [int(x) for x in np.asarray(rowblk_word_offs).reshape(-1).tolist()]
        if given != offs:
            raise ValueError(f"rowblk_word_offs mismatch: got {given}, expected {offs}")
    assert words.size == offs[-1]
    scales = np.asarray(scales_fp16, dtype=np.float16).reshape(nbr, nbc).astype(np.float64)

    W_i8 = decode_matrix_i8(words, R, C, rates, offs)
    W = np.empty((R, C), dtype=np.float64)
    for br in range(nbr):
        unit = float(rate_params(rates[br])[8])
        for bc in range(nbc):
            sc_u_inv = scales[br, bc] * unit * 0.0078125  # 1/128 exact
            blk_i8 = W_i8[128 * br : 128 * (br + 1), 128 * bc : 128 * (bc + 1)]
            W[128 * br : 128 * (br + 1), 128 * bc : 128 * (bc + 1)] = (
                fwht128_2d_i32(blk_i8).astype(np.float64) * sc_u_inv
            )

    if sv_fp16 is not None:
        W *= np.asarray(sv_fp16, dtype=np.float16).astype(np.float64)[:, None]
    if su_fp16 is not None:
        W *= np.asarray(su_fp16, dtype=np.float16).astype(np.float64)[None, :]
    return W.astype(np.float32)


def dequantize_tfq6_matrix(
    words: np.ndarray,
    scales_fp16: np.ndarray,
    R: int,
    C: int,
    rate_x2: int,
    su_fp16: Optional[np.ndarray] = None,
    sv_fp16: Optional[np.ndarray] = None,
) -> np.ndarray:
    return dequantize_tfq6_matrix_mixed(
        words, scales_fp16, R, C, [rate_x2] * (R // 128), su_fp16=su_fp16, sv_fp16=sv_fp16
    )


def tfq6_gemm_a16_ref(
    X_f32: np.ndarray,
    words: np.ndarray,
    scales_fp16: np.ndarray,
    R: int,
    C: int,
    orig_R: int,
    orig_C: int,
    rowblk_rates: Sequence[int],
    rowblk_word_offs: Sequence[int],
    su_fp16: Optional[np.ndarray] = None,
    sv_fp16: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Normative A16 (FP16/BF16/FP32 unquantized-activation) reference GEMM: Y = X @ W^T in rotated domain."""
    X = np.asarray(X_f32, dtype=np.float32)
    M = X.shape[0]
    assert X.shape == (M, orig_C)
    nbr, nbc = R // 128, C // 128
    scales = np.asarray(scales_fp16, dtype=np.float16).reshape(nbr, nbc).astype(np.float64)
    su = np.asarray(su_fp16, dtype=np.float16).astype(np.float64) if su_fp16 is not None else None
    sv = np.asarray(sv_fp16, dtype=np.float16).astype(np.float64) if sv_fp16 is not None else None
    W_i8 = decode_matrix_i8(words, R, C, rowblk_rates, rowblk_word_offs)

    # 1. X_rot[m, bc*128..+128] = FWHT-128((X_pad[m] * su)[bc*128..+128])
    X_rot = np.zeros((M, C), dtype=np.float64)
    for m in range(M):
        for bc in range(nbc):
            v = np.zeros(128, dtype=np.float64)
            c0 = bc * 128
            for j in range(128):
                c = c0 + j
                xv = float(X[m, c]) if c < orig_C else 0.0
                if su is not None:
                    xv *= float(su[c])
                v[j] = xv
            X_rot[m, c0 : c0 + 128] = fwht128_vec_f64(v)

    # 2. Rotated-domain GEMM per 128x128 super-block
    Y = np.empty((M, orig_R), dtype=np.float32)
    for m in range(M):
        y_full = np.empty(R, dtype=np.float64)
        for br in range(nbr):
            unit = float(rate_params(int(rowblk_rates[br]))[8])
            y_rot = np.zeros(128, dtype=np.float64)
            for bc in range(nbc):
                sc_u = scales[br, bc] * unit
                xr = X_rot[m, bc * 128 : (bc + 1) * 128]
                w_blk = W_i8[br * 128 : (br + 1) * 128, bc * 128 : (bc + 1) * 128]
                for rr in range(128):
                    acc = 0.0
                    for cc in range(128):
                        acc += xr[cc] * float(w_blk[rr, cc])
                    y_rot[rr] += acc * sc_u
            y_out = fwht128_vec_f64(y_rot)
            if sv is not None:
                y_out *= sv[br * 128 : (br + 1) * 128]
            y_full[br * 128 : (br + 1) * 128] = y_out
        Y[m] = y_full[:orig_R].astype(np.float32)
    return Y


def tfq6_gemm_a8_ref(
    X_f32: np.ndarray,
    words: np.ndarray,
    scales_fp16: np.ndarray,
    R: int,
    C: int,
    orig_R: int,
    orig_C: int,
    rowblk_rates: Sequence[int],
    rowblk_word_offs: Sequence[int],
    su_fp16: Optional[np.ndarray] = None,
    sv_fp16: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Normative A8 (FLAG_A8_HADAMARD) INT8-activation reference GEMM:
      1. X_rot = FWHT-128(X * su) per 128-col group
      2. Dynamic symmetric per-row-group INT8 quantization:
           amax = max|X_rot|, x_sc = amax / 127.0, x_i8 = clamp(rint(X_rot / x_sc), -127, 127)
      3. Exact int32 dot product sum_{j=0..127} int32(x_i8) * int32(w_i8) (0 offset correction!)
      4. Scale by x_sc * S_blk * unit(rate_x2), accumulate across bc, inv-FWHT-128, multiply sv.
    """
    X = np.asarray(X_f32, dtype=np.float32)
    M = X.shape[0]
    assert X.shape == (M, orig_C)
    nbr, nbc = R // 128, C // 128
    scales = np.asarray(scales_fp16, dtype=np.float16).reshape(nbr, nbc).astype(np.float64)
    su = np.asarray(su_fp16, dtype=np.float16).astype(np.float64) if su_fp16 is not None else None
    sv = np.asarray(sv_fp16, dtype=np.float16).astype(np.float64) if sv_fp16 is not None else None
    W_i8 = decode_matrix_i8(words, R, C, rowblk_rates, rowblk_word_offs)

    X_i8 = np.zeros((M, C), dtype=np.int8)
    X_sc = np.zeros((M, nbc), dtype=np.float64)
    for m in range(M):
        for bc in range(nbc):
            v = np.zeros(128, dtype=np.float64)
            c0 = bc * 128
            for j in range(128):
                c = c0 + j
                xv = float(X[m, c]) if c < orig_C else 0.0
                if su is not None:
                    xv *= float(su[c])
                v[j] = xv
            vr = fwht128_vec_f64(v)
            amax = float(np.max(np.abs(vr)))
            if amax > 0.0:
                sc = amax / 127.0
                X_sc[m, bc] = sc
                inv_sc = 1.0 / sc
                q = np.clip(np.rint(vr * inv_sc), -127.0, 127.0).astype(np.int8)
                X_i8[m, c0 : c0 + 128] = q
            else:
                X_sc[m, bc] = 0.0
                X_i8[m, c0 : c0 + 128] = 0

    Y = np.empty((M, orig_R), dtype=np.float32)
    for m in range(M):
        y_full = np.empty(R, dtype=np.float64)
        for br in range(nbr):
            unit = float(rate_params(int(rowblk_rates[br]))[8])
            y_rot = np.zeros(128, dtype=np.float64)
            for bc in range(nbc):
                sc_tot = X_sc[m, bc] * (scales[br, bc] * unit)
                xi = X_i8[m, bc * 128 : (bc + 1) * 128].astype(np.int32)
                w_blk = W_i8[br * 128 : (br + 1) * 128, bc * 128 : (bc + 1) * 128].astype(np.int32)
                dots = w_blk @ xi  # exact int32 (|dot| <= 128*127*125 = 2,032,000)
                y_rot += dots.astype(np.float64) * sc_tot
            y_out = fwht128_vec_f64(y_rot)
            if sv is not None:
                y_out *= sv[br * 128 : (br + 1) * 128]
            y_full[br * 128 : (br + 1) * 128] = y_out
        Y[m] = y_full[:orig_R].astype(np.float32)
    return Y


def valid_hdr_flags(flags: int) -> bool:
    """A header names no cache, KV4, or KVT with a rate; the rate bits are 0 without FLAG_KVT."""
    r2 = (flags >> 8) & 15
    if flags & ~(TFQ6_FLAG_A8_HADAMARD | TFQ6_FLAG_KV4 | TFQ6_FLAG_KVT | 0xF00):
        return False
    return 3 <= r2 <= 12 and not flags & TFQ6_FLAG_KV4 if flags & TFQ6_FLAG_KVT else r2 == 0


def _e4m3(v: np.ndarray) -> np.ndarray:
    """binary32 values, |v| <= 448, to the nearest E4M3 value (ties to even), as binary32."""
    a = np.abs(v).astype(np.float32)
    ulp = np.ldexp(np.float32(1), np.maximum(np.frexp(a)[1] - 1, -6) - 3).astype(np.float32)
    return np.copysign(np.rint(a / ulp) * ulp, v).astype(np.float32)


def _kv_row_scale(x: np.ndarray) -> np.ndarray:
    """[rows, n] finite BF16 values (as binary32) -> each row's power-of-two scale [rows, 1]."""
    if not np.isfinite(x).all() or (x.view(np.uint32) & 0xFFFF).any():
        raise ValueError("KV4 rows hold finite BF16 values")
    amax = np.abs(x).max(axis=1, keepdims=True)
    m, e = np.frexp(amax)
    e = np.where(m == 0.5, e - 1, e)  # ceil(log2(amax))
    return np.where(amax > 0, np.ldexp(np.float32(1), np.maximum(e - 8, -126)), 1).astype(np.float32)


def tfq6_kv4_segment_ref(x: np.ndarray) -> np.ndarray:
    """Normative KV4 (FLAG_KV4) segment, FORMAT_TFP6.md 5.4: what attention reads back for rows x [rows, n]."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape[1] % 16:
        raise ValueError("a KV4 segment's width divides by 16")
    s = _kv_row_scale(x)
    z = (x / s).reshape(x.shape[0], -1, 16)
    b = _e4m3(np.abs(z).max(axis=2, keepdims=True) / np.float32(6))
    y = np.abs(z / np.where(b > 0, b, 1).astype(np.float32))
    code = np.searchsorted(np.array(TFQ6_KV4_TIES, np.float32), y, side="right") * (b > 0)
    mag = np.array(TFQ6_KV4_MAGNITUDES, np.float32)[code]
    return ((np.where(z < 0, -mag, mag) * b).reshape(x.shape) * s + np.float32(0)).astype(np.float32)


def tfq6_kv8_segment_ref(x: np.ndarray) -> np.ndarray:
    """Normative KV8 segment (rotary and index keys of a FLAG_KV4 pack), FORMAT_TFP6.md 5.4."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    s = _kv_row_scale(x)
    return (_e4m3(x / s) * s + np.float32(0)).astype(np.float32)


def tfq6_ki8_segment_ref(x: np.ndarray) -> np.ndarray:
    """Normative KI8 segment (rotary and index keys of a FLAG_KVT pack), FORMAT_TFP6.md 5.5."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    s = _kv_row_scale(x) * np.float32(2)
    return (np.clip(np.rint(x / s), -127, 127) * s + np.float32(0)).astype(np.float32)


def tfq6_kvt_segment_ref(words: np.ndarray, s: np.ndarray, rate_x2: int) -> np.ndarray:
    """Normative KVT (FLAG_KVT) segment, FORMAT_TFP6.md 5.5: words [rows, tiles, 4 rate_x2] and scales [rows] as BF16 values, turned."""
    w_i8 = np.stack([[decode_tile_i8(t, rate_x2).reshape(256) for t in row] for row in words]).reshape(len(words), -1)
    with np.errstate(over="ignore"):
        y = w_i8.astype(np.float32) * np.asarray(s, np.float32)[:, None]
    u = np.ascontiguousarray(y).view(np.uint32).astype(np.uint64)
    out = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("a KVT row reads back finite BF16 values")
    return out + np.float32(0)
