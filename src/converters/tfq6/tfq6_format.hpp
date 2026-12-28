#pragma once
// ============================================================================
// TFQ Cross-Platform Binary Format (TFP6 v6, 1.5..6.0 bpw, Zero-LUT Pure-ALU)
//   - Byte-identical across Apple Silicon Metal, NVIDIA CUDA, AMD ROCm/HIP, CPU
//   - Zero external codebook / LUT file (eliminates pw_v5_tables.bin)
//   - Decorrelated Irwin-Hall n=4 (IH-4) pure-ALU SWAR Gaussian trellis:
//       ror18_7(x) = ((x >> 7) | (x << 11)) & 0x3FFFFu
//       A = x * TFQ6_M0[t & 3], B = ror18_7(x) * TFQ6_M1[t & 3]
//       s4 = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)
//          + (B & 0x0F0F0F0F) + ((B >> 4) & 0x0F0F0F0F)
//   - Exact zero-centered signed int8 in [-125, +125] across all 10 rates
//     (rate_x2 in {3..12} -> 1.5..6.0 bpw in 0.5 bpw steps)
//   - Unified L=18 open-start bitstream (TFQ6_SEED = 0x9E375A5Au) + planar
//     byte-lane SWAR fine bits (f_bits in {0..4})
//   - 128x128 2D FWHT super-blocks (br-major, tc8-major 8*tc8 + tr8 tiles),
//     per-block fp16 scale S_blk, optional su/sv fp16 equilibration,
//     optional FLAG_PER_ROWBLK_RATE, optional FLAG_A8_HADAMARD
// ============================================================================
#include "../tfq_xxh64.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace tfq6 {

static constexpr uint32_t MAGIC_TFP6          = 0x36504654u; // "TFP6"
static constexpr uint32_t FORMAT_VER          = 6u;
static constexpr size_t   ALIGN_16K           = 16384;

static constexpr uint32_t TRELLIS_L           = 18u;
static constexpr uint32_t TRELLIS_MASK        = 0x3FFFFu;
static constexpr uint32_t SEED_INIT           = 0x9E375A5Au; // low 18 bits = 0x35A5Au
static constexpr uint32_t MIN_RATE_X2         = 3u;          // 1.5 bpw
static constexpr uint32_t MAX_RATE_X2         = 12u;         // 6.0 bpw

// Nothing-up-my-sleeve odd multipliers: floor(frac(sqrt(prime_i)) * 2^32) | 1
//   M0: primes 2, 3, 5, 7      M1: primes 11, 13, 17, 19
static constexpr uint32_t M0[4] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu
};
static constexpr uint32_t M1[4] = {
    0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u
};

static constexpr uint32_t FLAG_HAS_SU          = 1u << 0;
static constexpr uint32_t FLAG_HAS_SV          = 1u << 1;
static constexpr uint32_t FLAG_PER_ROWBLK_RATE = 1u << 2;
static constexpr uint32_t FLAG_A8_HADAMARD     = 1u << 3;
static constexpr uint32_t FLAG_KV4             = 1u << 4; // header only: FORMAT_TFP6.md 5.4
static constexpr uint32_t FLAG_KVT             = 1u << 5; // header only, its rate_x2 in bits 8..11: FORMAT_TFP6.md 5.5
static constexpr uint32_t KV_FLAGS_MASK        = FLAG_KV4 | FLAG_KVT | 0xF00u;
static constexpr uint32_t VALID_HDR_FLAGS_MASK = FLAG_A8_HADAMARD | KV_FLAGS_MASK;
// A header names no cache, KV4, or KVT with a rate; the rate bits are 0 without FLAG_KVT.
static constexpr bool valid_hdr_flags(uint32_t f) {
    return (f & ~VALID_HDR_FLAGS_MASK) == 0u &&
        ((f & FLAG_KVT) ? (f & FLAG_KV4) == 0u && ((f >> 8) & 15u) >= 3u && ((f >> 8) & 15u) <= 12u : (f >> 8) == 0u);
}
// --kvt BPW as header flags; valid_hdr_flags refuses them when BPW is not one of the ten rates.
static constexpr uint32_t kvt_flags(double bpw) {
    const double r2 = 2.0 * bpw;
    return FLAG_KVT | ((r2 >= 3.0 && r2 <= 12.0 && r2 == (double)(int)r2) ? (uint32_t)(int)r2 << 8 : 0u);
}
static constexpr uint32_t VALID_META_FLAGS_MASK =
    FLAG_HAS_SU | FLAG_HAS_SV | FLAG_PER_ROWBLK_RATE | FLAG_A8_HADAMARD;
static constexpr uint32_t NO_VEC               = 0xFFFFFFFFu;

struct Tfp6Header {
    uint32_t magic;              // 0x36504654 ("TFP6")
    uint32_t version;            // 6
    uint32_t num_tensors;
    uint32_t flags;              // 0 or FLAG_A8_HADAMARD (0x08)
    uint64_t off_meta;
    uint64_t off_scales;
    uint64_t off_su_sv;
    uint64_t off_weights;
    uint64_t total_scale_halfs;
    uint64_t total_weight_words;
};
static_assert(sizeof(Tfp6Header) == 64, "Tfp6Header must be 64 bytes");

struct Tfp6TensorMeta {
    char     name[56];
    uint32_t R;              // padded multiple of 128
    uint32_t C;              // padded multiple of 128
    uint32_t orig_R;
    uint32_t orig_C;
    uint32_t rate_x2;        // 3..12 (1.5..6.0 bpw), or 0 for FLAG_PER_ROWBLK_RATE
    uint32_t flags;          // bit0=HAS_SU, bit1=HAS_SV, bit2=PER_ROWBLK_RATE, bit3=A8_HADAMARD
    uint32_t sc_off;         // offset in fp16 scales array
    uint32_t su_off;         // offset in fp16 su_sv array (C halfs), NO_VEC if none
    uint32_t sv_off;         // offset in fp16 su_sv array (R halfs), NO_VEC if none
    float    snr_db;
    uint64_t word_off;       // offset in uint32_t words
    uint64_t word_count;     // total uint32_t words
    uint64_t weight_xxh64;   // XXH64(seed=0) of weight words
    uint64_t block_meta_off; // absolute 8-byte-aligned offset if FLAG_PER_ROWBLK_RATE, 0 if uniform
};
static_assert(sizeof(Tfp6TensorMeta) == 128, "Tfp6TensorMeta must be 128 bytes");

struct RateParams {
    uint32_t rate_x2;
    uint32_t kS_c;       // 6 or 8
    uint32_t f_bits;     // 0..4
    uint32_t a_mul;      // 1, 2, or 3
    uint32_t b_mul;      // 0, 2, 3, 5, or 6
    uint32_t bias_byte;  // 128 - (30*a + b*(2^f - 1))
    uint32_t w_c;        // coarse uint32 words/tile (12 or 16)
    uint32_t w_f;        // fine uint32 words/tile (8 * f_bits)
    uint32_t w_tot;      // total uint32 words/tile (4 * rate_x2)
    float    unit;       // canonical unit scale per int8 step
};

// Indexed by rate_x2 in [0..12]; valid entries are 3..12.
static constexpr RateParams RATE_TABLE[13] = {
    { 0, 0, 0, 0, 0,   0u,  0,  0,  0, 0.0f   },
    { 1, 0, 0, 0, 0,   0u,  0,  0,  0, 0.0f   },
    { 2, 0, 0, 0, 0,   0u,  0,  0,  0, 0.0f   },
    { 3, 6, 0, 1, 0,  98u, 12,  0, 12, 0.1025f}, // 1.5 bpw: max|w|=30
    { 4, 8, 0, 1, 0,  98u, 16,  0, 16, 0.1120f}, // 2.0 bpw: max|w|=30
    { 5, 6, 1, 1, 6,  92u, 12,  8, 20, 0.0975f}, // 2.5 bpw: max|w|=36
    { 6, 8, 1, 1, 5,  93u, 16,  8, 24, 0.1060f}, // 3.0 bpw: max|w|=35
    { 7, 6, 2, 1, 3,  89u, 12, 16, 28, 0.1000f}, // 3.5 bpw: max|w|=39
    { 8, 8, 2, 2, 5,  53u, 16, 16, 32, 0.0520f}, // 4.0 bpw: max|w|=75
    { 9, 6, 3, 3, 5,   3u, 12, 24, 36, 0.0310f}, // 4.5 bpw: max|w|=125
    {10, 8, 3, 3, 5,   3u, 16, 24, 40, 0.0310f}, // 5.0 bpw: max|w|=125
    {11, 6, 4, 3, 2,   8u, 12, 32, 44, 0.0360f}, // 5.5 bpw: max|w|=120
    {12, 8, 4, 3, 2,   8u, 16, 32, 48, 0.0368f}, // 6.0 bpw: max|w|=120
};

static inline uint64_t align_up_8(uint64_t x) {
    return (x + 7ull) & ~7ull;
}

static inline uint64_t align_up_16k(uint64_t x) {
    return (x + (uint64_t)ALIGN_16K - 1ull) & ~((uint64_t)ALIGN_16K - 1ull);
}

static inline bool valid_rate_x2(uint32_t r) {
    return r >= MIN_RATE_X2 && r <= MAX_RATE_X2;
}

static inline const RateParams& rate_params(uint32_t r) {
    return RATE_TABLE[valid_rate_x2(r) ? r : 0u];
}

static inline uint32_t tile_u32_words(uint32_t r) { return 4u * r; }
static inline uint32_t block128_u32_words(uint32_t r) { return 256u * r; }

static inline uint64_t tensor_u32_words(uint32_t pad_R, uint32_t pad_C, uint32_t rate_x2) {
    return (uint64_t)(pad_R / 128u) * (uint64_t)(pad_C / 128u) * (uint64_t)block128_u32_words(rate_x2);
}

static inline uint32_t ror18_7(uint32_t x) {
    return ((x >> 7u) | (x << 11u)) & TRELLIS_MASK;
}

// ============================================================================
// Normative Pure-ALU SWAR Tile Decoder (Exact signed int8 in [-125, +125])
//   out_i8[row * 16 + col] for row in 0..15, col in 0..15 (row-major 16x16)
// ============================================================================
static inline void decode_tile_i8(const uint32_t* words, uint32_t rate_x2, int8_t out_i8[256]) {
    const RateParams& rp = rate_params(rate_x2);
    const uint32_t kS = rp.kS_c;
    const uint32_t W_c = rp.w_c;
    const uint32_t fb = rp.f_bits;
    const uint32_t a_mul = rp.a_mul;
    const uint32_t b2 = 2u * rp.b_mul;
    const uint32_t bias_swar = rp.bias_byte * 0x01010101u;

    for (uint32_t t = 0u; t < 64u; ++t) {
        const int end_pos = (int)((t + 1u) * kS);
        uint32_t x = 0u;
        for (int i = 0; i < 18; ++i) {
            const int pos = end_pos - 18 + i;
            const uint32_t bit = (pos < 0)
                ? ((SEED_INIT >> (uint32_t)(-1 - pos)) & 1u)
                : ((words[pos >> 5] >> (31 - (pos & 31))) & 1u);
            x = (x << 1) | bit;
        }
        x &= TRELLIS_MASK;

        const uint32_t A = x * M0[t & 3u];
        const uint32_t B = ror18_7(x) * M1[t & 3u];
        const uint32_t s4 = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
                          + (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
        uint32_t u = s4 * a_mul;
        if (fb == 1u) {
            const uint32_t f = (words[W_c + (t >> 3)] >> (t & 7u)) & 0x01010101u;
            u += f * b2;
        } else if (fb == 2u) {
            const uint32_t f = (words[W_c + (t >> 2)] >> ((t & 3u) * 2u)) & 0x03030303u;
            u += f * b2;
        } else if (fb == 3u) {
            const uint32_t wi = t >> 3, sh = t & 7u;
            const uint32_t p0 = (words[W_c + wi] >> sh) & 0x01010101u;
            const uint32_t p1 = (words[W_c + wi + 8u] >> sh) & 0x01010101u;
            const uint32_t p2 = (words[W_c + wi + 16u] >> sh) & 0x01010101u;
            u += (p0 | (p1 << 1) | (p2 << 2)) * b2;
        } else if (fb == 4u) {
            const uint32_t f = (words[W_c + (t >> 1)] >> ((t & 1u) * 4u)) & 0x0F0F0F0Fu;
            u += f * b2;
        }
        const uint32_t pk = (u + bias_swar) ^ 0x80808080u;
        for (uint32_t v = 0u; v < 4u; ++v) {
            out_i8[t * 4u + v] = static_cast<int8_t>((pk >> (8u * v)) & 0xFFu);
        }
    }
}

static inline void decode_tile_f32(const uint32_t* words, uint32_t rate_x2, float out_f32[256]) {
    int8_t qi[256];
    decode_tile_i8(words, rate_x2, qi);
    const float u = rate_params(rate_x2).unit;
    for (uint32_t i = 0u; i < 256u; ++i) {
        out_f32[i] = static_cast<float>(qi[i]) * u;
    }
}

// ============================================================================
// Locked FLAG_PER_ROWBLK_RATE Binary ABI Helpers (rates in 3..12)
// ============================================================================
static inline uint64_t rowblk_meta_pad_bytes(uint32_t nbr) {
    return (8ull - ((uint64_t)nbr & 7ull)) & 7ull;
}

static inline uint64_t rowblk_meta_bytes(uint32_t nbr) {
    return align_up_8((uint64_t)nbr) + ((uint64_t)nbr + 1ull) * sizeof(uint64_t);
}

static inline uint64_t write_rowblk_meta(
    const uint8_t* rowblk_rates,
    uint32_t nbr,
    uint32_t nbc,
    uint8_t* dst,
    uint64_t* out_total_words = nullptr
) {
    const uint64_t pad = rowblk_meta_pad_bytes(nbr);
    const uint64_t offs_off = (uint64_t)nbr + pad;
    if (nbr > 0u) std::memcpy(dst, rowblk_rates, nbr);
    if (pad > 0ull) std::memset(dst + nbr, 0, (size_t)pad);
    uint64_t cur = 0ull;
    for (uint32_t br = 0u; br < nbr; ++br) {
        std::memcpy(dst + offs_off + (uint64_t)br * sizeof(uint64_t), &cur, sizeof(uint64_t));
        cur += (uint64_t)nbc * 256ull * (uint64_t)rowblk_rates[br];
    }
    std::memcpy(dst + offs_off + (uint64_t)nbr * sizeof(uint64_t), &cur, sizeof(uint64_t));
    if (out_total_words) *out_total_words = cur;
    return rowblk_meta_bytes(nbr);
}

static inline bool validate_rowblk_meta(
    const uint8_t* buf,
    size_t buf_bytes,
    uint32_t nbr,
    uint32_t nbc,
    uint64_t expected_word_count,
    uint8_t* out_rates = nullptr,
    uint64_t* out_word_offs = nullptr
) {
    if (!buf || nbr == 0u || nbc == 0u) return false;
    const uint64_t need = rowblk_meta_bytes(nbr);
    if (buf_bytes < need) return false;
    const uint64_t pad = rowblk_meta_pad_bytes(nbr);
    const uint64_t offs_off = (uint64_t)nbr + pad;
    for (uint64_t i = 0ull; i < pad; ++i) {
        if (buf[nbr + i] != 0u) return false;
    }
    uint64_t o0 = 0ull;
    std::memcpy(&o0, buf + offs_off, sizeof(uint64_t));
    if (o0 != 0ull) return false;
    if (out_word_offs) out_word_offs[0] = 0ull;

    uint64_t cur = 0ull;
    for (uint32_t br = 0u; br < nbr; ++br) {
        const uint8_t r = buf[br];
        if (!valid_rate_x2(r)) return false;
        uint64_t o_cur = 0ull, o_next = 0ull;
        std::memcpy(&o_cur,  buf + offs_off + (uint64_t)br * sizeof(uint64_t), sizeof(uint64_t));
        std::memcpy(&o_next, buf + offs_off + (uint64_t)(br + 1u) * sizeof(uint64_t), sizeof(uint64_t));
        if (o_cur != cur) return false;
        const uint64_t step = (uint64_t)nbc * 256ull * (uint64_t)r;
        if (step == 0ull || cur > UINT64_MAX - step) return false;
        cur += step;
        if (o_next != cur) return false;
        if (out_rates) out_rates[br] = r;
        if (out_word_offs) out_word_offs[br + 1u] = o_next;
    }
    return cur == expected_word_count;
}

// IEEE-754 binary32 <-> binary16 (round-to-nearest-even)
static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t m10 = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (m10 & 1u))) ++m10;
        return (uint16_t)(sign | m10);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t rem = mant & 0x1FFFu;
    uint32_t m10 = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (m10 & 1u))) {
        if (++m10 == 0x400u) {
            m10 = 0;
            if (++exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m10);
}

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            out = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

} // namespace tfq6
