// Zero-dependency TFQ3 / TFQ4 / TFQ5 / TFQ6 binary shard validator and inspector.
// Supports pw_v3_tables.bin ("PWV3"), pw_v4_e8p_tables.bin ("PWV4"),
// pw_v5_tables.bin ("PWV5"), dense/non-MoE shards ("TFPN"), MoE shards ("TFPW"),
// 2-bit E8P shards ("TFP4"), 1.5..5.0 bpw Trellis shards ("TFP5"), and
// zero-LUT pure-ALU 1.5..6.0 bpw Trellis shards ("TFP6").
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <unordered_set>
#include <vector>
#include "../converters/tfq_xxh64.hpp"
#include "../converters/tfq/tfq5_format.hpp"
#include "../converters/tfq6/tfq6_format.hpp"

static constexpr uint32_t MAGIC_PWV3 = 0x33565750u;
static constexpr uint32_t MAGIC_PWV4 = 0x34565750u;
static constexpr uint32_t MAGIC_TFPN = 0x4E504654u;
static constexpr uint32_t MAGIC_TFPW = 0x57504654u;
static constexpr uint32_t MAGIC_TFP4 = 0x34504654u;
static constexpr uint32_t FORMAT_VER = 3u;
static constexpr uint32_t TFQ4_VER   = 4u;
static constexpr uint64_t ALIGN_16K  = 16384ULL;

struct TfpnHeader {
    uint32_t magic, version, num_tensors, pad0;
    uint64_t off_meta, off_scales, off_weights, total_scale_halfs, total_weight_words, pad1;
};
static_assert(sizeof(TfpnHeader) == 64, "TfpnHeader must be 64 bytes");

struct TfpnTensorMeta {
    char name[80];
    uint32_t R, C, b_bits, sc_off;
    uint64_t word_off, word_count;
    float snr_db;
    uint32_t pad[3];
};
static_assert(sizeof(TfpnTensorMeta) == 128, "TfpnTensorMeta must be 128 bytes");

struct TfpwHeader {
    uint32_t magic, version, layer_idx, num_experts, num_tensors, hidden_size, moe_inter, reserved0;
    uint64_t raw_fp8_bytes, stream_words, scale_halfs, off_meta, off_scales, off_weights;
    uint64_t reserved1[4];
    char meta_tag[32];
};
static_assert(sizeof(TfpwHeader) == 144, "TfpwHeader must be 144 bytes");

struct TfpwExpertMeta {
    uint32_t b_bits, heat_rank;
    uint64_t gate_word_off, up_word_off, down_word_off;
    uint32_t gate_sc_off, up_sc_off, down_sc_off;
    float gate_snr_db, up_snr_db, down_snr_db;
    uint32_t reserved[2];
};
static_assert(sizeof(TfpwExpertMeta) == 64, "TfpwExpertMeta must be 64 bytes");

static uint64_t file_size(const std::string& path) {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) return 0;
    return (uint64_t)st.st_size;
}

static bool is_dir(const std::string& path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static bool f16_is_finite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

static bool f16_is_nonneg_finite(uint16_t h) {
    if (!f16_is_finite(h)) return false;
    return (h & 0x8000u) == 0u || (h & 0x7FFFu) == 0u;
}

static bool check_range(uint64_t off, uint64_t len, uint64_t total) {
    return off <= total && len <= total - off;
}

// Element count -> byte count; false if the product does not fit in 64 bits.
static bool checked_bytes(uint64_t count, uint64_t elem, uint64_t& out) {
    if (count > UINT64_MAX / elem) return false;
    out = count * elem;
    return true;
}

// pad[0]/pad[1] hold orig_R/orig_C (0 = unpadded); padding is to the next multiple of 128.
static bool check_orig_dim(uint32_t orig, uint32_t padded) {
    return orig == 0 || (orig <= padded && padded - orig < 128u);
}

static bool extract_tensor_name(const char raw[80], std::string& out) {
    size_t len = 0;
    while (len < 80 && raw[len] != '\0') ++len;
    if (len == 0 || len == 80) return false;
    out.assign(raw, len);
    return true;
}

static bool inspect_tables(const std::string& path) {
    uint64_t sz = file_size(path);
    if (sz < 10816ULL) {
        fprintf(stderr, "FAIL %s: truncated (%llu bytes)\n", path.c_str(), (unsigned long long)sz);
        return false;
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    uint8_t buf[10816];
    if (fread(buf, 1, sizeof(buf), f) != sizeof(buf)) {
        fclose(f);
        fprintf(stderr, "FAIL %s: short read\n", path.c_str());
        return false;
    }
    fclose(f);

    uint32_t hdr[2];
    float ab[6];
    std::memcpy(hdr, buf, 8);
    std::memcpy(ab, buf + 8, 24);
    if (hdr[0] != MAGIC_PWV3 || hdr[1] != FORMAT_VER) {
        fprintf(stderr, "FAIL %s: bad magic/version (0x%08x v%u)\n", path.c_str(), hdr[0], hdr[1]);
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        if (!std::isfinite(ab[i])) {
            fprintf(stderr, "FAIL %s: non-finite table scale\n", path.c_str());
            return false;
        }
    }
    // Row-sign declaration at bytes 32..39: zero = unmarked (legacy), "TRS1" + 1 = absolute rows per tensor.
    uint32_t rs[2];
    std::memcpy(rs, buf + 32, 8);
    const char* row_signs = (rs[0] == 0u && rs[1] == 0u) ? "unmarked"
                          : (rs[0] == 0x31535254u && rs[1] == 1u) ? "absolute" : nullptr;
    if (!row_signs) {
        fprintf(stderr, "FAIL %s: unknown row-sign declaration (0x%08x, %u)\n", path.c_str(), rs[0], rs[1]);
        return false;
    }
    const size_t n_halfs = (10816 - 64) / 2;
    for (size_t i = 0; i < n_halfs; ++i) {
        uint16_t h;
        std::memcpy(&h, buf + 64 + i * 2, 2);
        if (!f16_is_finite(h)) {
            fprintf(stderr, "FAIL %s: non-finite fp16 entry in PWV3 LUT/c64 at half[%zu]\n", path.c_str(), i);
            return false;
        }
    }
    printf("OK   %-42s PWV3 v%u | %llu bytes | 3b(a=%.3f,b=%.3f) 4b(a=%.3f,b=%.3f) 5b(a=%.3f,b=%.3f) | row_signs=%s\n",
           path.c_str(), hdr[1], (unsigned long long)sz, ab[0], ab[1], ab[2], ab[3], ab[4], ab[5], row_signs);
    return true;
}

static bool inspect_tfpn(const std::string& path, bool verbose, std::unordered_set<std::string>* seen_names) {
    uint64_t sz = file_size(path);
    if (sz < sizeof(TfpnHeader)) { fprintf(stderr, "FAIL %s: too small\n", path.c_str()); return false; }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    TfpnHeader h{};
    if (fread(&h, sizeof(h), 1, f) != 1) {
        fclose(f); fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false;
    }
    if (h.magic != MAGIC_TFPN || h.version != FORMAT_VER) {
        fclose(f); fprintf(stderr, "FAIL %s: bad magic/version\n", path.c_str()); return false;
    }
    if ((h.off_scales % ALIGN_16K) != 0 || (h.off_weights % ALIGN_16K) != 0 || (sz % ALIGN_16K) != 0) {
        fclose(f); fprintf(stderr, "FAIL %s: scales/weights/file end not 16 KiB aligned\n", path.c_str()); return false;
    }
    uint64_t meta_bytes = (uint64_t)h.num_tensors * sizeof(TfpnTensorMeta);
    uint64_t sc_bytes = 0, w_bytes = 0;
    if (!checked_bytes(h.total_scale_halfs, 2ULL, sc_bytes) || !checked_bytes(h.total_weight_words, 4ULL, w_bytes) ||
        h.off_meta < sizeof(TfpnHeader) ||
        !check_range(h.off_meta, meta_bytes, h.off_scales) ||
        !check_range(h.off_scales, sc_bytes, h.off_weights) ||
        !check_range(h.off_weights, w_bytes, sz)) {
        fclose(f); fprintf(stderr, "FAIL %s: section overlap or truncation\n", path.c_str()); return false;
    }
    std::vector<TfpnTensorMeta> metas(h.num_tensors);
    if (fseeko(f, static_cast<off_t>(h.off_meta), SEEK_SET) != 0 ||
        (h.num_tensors > 0 && fread(metas.data(), sizeof(TfpnTensorMeta), h.num_tensors, f) != h.num_tensors)) {
        fclose(f); fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false;
    }
    if ((h.pad0 & tfq_xxh64::FLAG_XXH64_PRESENT) != 0u) {
        tfq_xxh64::State st(0ULL);
        st.update(metas.data(), static_cast<size_t>(meta_bytes));
        if (!tfq_xxh64::update_from_file(f, h.off_scales, sc_bytes, st) ||
            !tfq_xxh64::update_from_file(f, h.off_weights, w_bytes, st)) {
            fclose(f); fprintf(stderr, "FAIL %s: short read during XXH64 verification\n", path.c_str()); return false;
        }
        const uint64_t got = st.digest();
        if (got != h.pad1) {
            fclose(f);
            fprintf(stderr, "FAIL %s: TFPN XXH64 checksum mismatch (got 0x%016llx, expected 0x%016llx)\n",
                    path.c_str(), (unsigned long long)got, (unsigned long long)h.pad1);
            return false;
        }
    }
    fclose(f);

    std::unordered_set<std::string> local_seen;
    uint64_t params_total = 0;
    uint64_t cnt[6] = {};
    double snr_sum[6] = {};
    for (const auto& m : metas) {
        std::string tname;
        if (!extract_tensor_name(m.name, tname)) {
            fprintf(stderr, "FAIL %s: empty or unterminated tensor name\n", path.c_str());
            return false;
        }
        if (!local_seen.insert(tname).second || (seen_names && !seen_names->insert(tname).second)) {
            fprintf(stderr, "FAIL %s: duplicate tensor name '%s'\n", path.c_str(), tname.c_str());
            return false;
        }
        if ((m.b_bits != 3u && m.b_bits != 4u && m.b_bits != 5u) || m.R == 0 || m.C == 0 || (m.R % 128u) || (m.C % 128u) ||
            !check_orig_dim(m.pad[0], m.R) || !check_orig_dim(m.pad[1], m.C)) {
            fprintf(stderr, "FAIL %s: invalid tensor %s [%u,%u] %ub\n", path.c_str(), tname.c_str(), m.R, m.C, m.b_bits);
            return false;
        }
        if (!std::isfinite(m.snr_db)) {
            fprintf(stderr, "FAIL %s: non-finite SNR for tensor %s\n", path.c_str(), tname.c_str());
            return false;
        }
        uint64_t expect_words = (uint64_t)(m.R / 16u) * (m.C / 128u) * (m.b_bits * 2u) * 32ULL;
        uint64_t expect_sc = (uint64_t)(m.R / 128u) * (m.C / 128u);
        if (m.word_count != expect_words ||
            !check_range(m.word_off, m.word_count, h.total_weight_words) ||
            !check_range((uint64_t)m.sc_off, expect_sc, h.total_scale_halfs)) {
            fprintf(stderr, "FAIL %s: out-of-bounds tensor %s\n", path.c_str(), tname.c_str());
            return false;
        }
        params_total += (uint64_t)m.R * m.C;
        cnt[m.b_bits]++;
        snr_sum[m.b_bits] += m.snr_db;
        if (verbose) {
            uint32_t orig_r = m.pad[0] ? m.pad[0] : m.R;
            uint32_t orig_c = m.pad[1] ? m.pad[1] : m.C;
            if (orig_r != m.R || orig_c != m.C) {
                printf("  %-52s [%6u, %5u] (pad %ux%u) %ub  SNR=%5.2f dB\n",
                       tname.c_str(), orig_r, orig_c, m.R, m.C, m.b_bits, m.snr_db);
            } else {
                printf("  %-52s [%6u, %5u] %ub  SNR=%5.2f dB\n", tname.c_str(), m.R, m.C, m.b_bits, m.snr_db);
            }
        }
    }
    double bpw = params_total ? (double)(h.total_weight_words * 32ULL + h.total_scale_halfs * 16ULL) / (double)params_total : 0.0;
    printf("OK   %-42s TFPN v%u | %3u tensors | %6.3f GiB | %.3f bpw | 3b:%llu(%.2fdB) 4b:%llu(%.2fdB) 5b:%llu(%.2fdB)\n",
           path.c_str(), h.version, h.num_tensors, (double)sz / (double)(1ULL << 30), bpw,
           (unsigned long long)cnt[3], cnt[3] ? snr_sum[3] / cnt[3] : 0.0,
           (unsigned long long)cnt[4], cnt[4] ? snr_sum[4] / cnt[4] : 0.0,
           (unsigned long long)cnt[5], cnt[5] ? snr_sum[5] / cnt[5] : 0.0);
    return true;
}

static bool inspect_tfpw(const std::string& path) {
    uint64_t sz = file_size(path);
    if (sz < sizeof(TfpwHeader)) { fprintf(stderr, "FAIL %s: too small\n", path.c_str()); return false; }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    TfpwHeader h{};
    if (fread(&h, sizeof(h), 1, f) != 1) {
        fclose(f); fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false;
    }
    if (h.magic != MAGIC_TFPW || h.version != FORMAT_VER) {
        fclose(f); fprintf(stderr, "FAIL %s: bad magic/version\n", path.c_str()); return false;
    }
    if ((h.off_scales % ALIGN_16K) != 0 || (h.off_weights % ALIGN_16K) != 0 || (sz % ALIGN_16K) != 0) {
        fclose(f); fprintf(stderr, "FAIL %s: scales/weights/file end not 16 KiB aligned\n", path.c_str()); return false;
    }
    if (h.num_tensors != 3ULL * h.num_experts) {
        fclose(f); fprintf(stderr, "FAIL %s: num_tensors %u != 3 * num_experts %u\n", path.c_str(), h.num_tensors, h.num_experts); return false;
    }
    if (h.hidden_size == 0 || h.moe_inter == 0 || (h.hidden_size % 128u) || (h.moe_inter % 128u)) {
        fclose(f); fprintf(stderr, "FAIL %s: invalid MoE dims H=%u I=%u\n", path.c_str(), h.hidden_size, h.moe_inter); return false;
    }
    uint64_t meta_bytes = (uint64_t)h.num_experts * sizeof(TfpwExpertMeta);
    uint64_t sc_bytes = 0, w_bytes = 0;
    if (!checked_bytes(h.scale_halfs, 2ULL, sc_bytes) || !checked_bytes(h.stream_words, 4ULL, w_bytes) ||
        h.off_meta < sizeof(TfpwHeader) ||
        !check_range(h.off_meta, meta_bytes, h.off_scales) ||
        !check_range(h.off_scales, sc_bytes, h.off_weights) ||
        !check_range(h.off_weights, w_bytes, sz)) {
        fclose(f); fprintf(stderr, "FAIL %s: section overlap or truncation\n", path.c_str()); return false;
    }
    std::vector<TfpwExpertMeta> metas(h.num_experts);
    if (fseeko(f, static_cast<off_t>(h.off_meta), SEEK_SET) != 0 ||
        (h.num_experts > 0 && fread(metas.data(), sizeof(TfpwExpertMeta), h.num_experts, f) != h.num_experts)) {
        fclose(f); fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false;
    }
    if ((h.reserved0 & tfq_xxh64::FLAG_XXH64_PRESENT) != 0u) {
        const uint64_t got_meta = tfq_xxh64::hash(metas.data(), static_cast<size_t>(meta_bytes));
        if (got_meta != h.reserved1[0]) {
            fclose(f);
            fprintf(stderr, "FAIL %s: TFPW XXH64 meta checksum mismatch (got 0x%016llx, expected 0x%016llx)\n",
                    path.c_str(), (unsigned long long)got_meta, (unsigned long long)h.reserved1[0]);
            return false;
        }
        uint64_t got_sc = 0ULL, got_w = 0ULL;
        if (!tfq_xxh64::hash_file_slice(f, h.off_scales, sc_bytes, got_sc) ||
            !tfq_xxh64::hash_file_slice(f, h.off_weights, w_bytes, got_w)) {
            fclose(f); fprintf(stderr, "FAIL %s: short read during XXH64 verification\n", path.c_str()); return false;
        }
        if (got_sc != h.reserved1[1]) {
            fclose(f);
            fprintf(stderr, "FAIL %s: TFPW XXH64 scales checksum mismatch (got 0x%016llx, expected 0x%016llx)\n",
                    path.c_str(), (unsigned long long)got_sc, (unsigned long long)h.reserved1[1]);
            return false;
        }
        if (got_w != h.reserved1[2]) {
            fclose(f);
            fprintf(stderr, "FAIL %s: TFPW XXH64 weights checksum mismatch (got 0x%016llx, expected 0x%016llx)\n",
                    path.c_str(), (unsigned long long)got_w, (unsigned long long)h.reserved1[2]);
            return false;
        }
    }
    fclose(f);

    // Bucket index: 0=2b, 1=2.25b, 2=3b, 3=4b, 4=5b
    uint64_t cnt[5] = {};
    double snr_sum[5] = {};
    const uint64_t exp_sc = (uint64_t)(h.moe_inter / 128u) * (h.hidden_size / 128u);
    for (const auto& m : metas) {
        int bkt = -1;
        uint64_t gu_words = 0, dn_words = 0;
        if (m.b_bits == 2u) {
            bkt = 0;
            gu_words = (uint64_t)h.moe_inter * (h.hidden_size / 16u);
            dn_words = (uint64_t)h.hidden_size * (h.moe_inter / 16u);
        } else if (m.b_bits == 225u) {
            bkt = 1;
            gu_words = (uint64_t)h.moe_inter * (h.hidden_size / 128u) * 9ULL;
            dn_words = (uint64_t)h.hidden_size * (h.moe_inter / 128u) * 9ULL;
        } else if (m.b_bits == 3u || m.b_bits == 4u || m.b_bits == 5u) {
            bkt = (int)(m.b_bits - 1u);
            gu_words = (uint64_t)(h.moe_inter / 16u) * (h.hidden_size / 128u) * (m.b_bits * 2u) * 32ULL;
            dn_words = (uint64_t)(h.hidden_size / 16u) * (h.moe_inter / 128u) * (m.b_bits * 2u) * 32ULL;
        } else {
            fprintf(stderr, "FAIL %s: invalid expert bits (%u)\n", path.c_str(), m.b_bits);
            return false;
        }
        if (!std::isfinite(m.gate_snr_db) || !std::isfinite(m.up_snr_db) || !std::isfinite(m.down_snr_db)) {
            fprintf(stderr, "FAIL %s: non-finite expert SNR\n", path.c_str());
            return false;
        }
        if (!check_range(m.gate_word_off, gu_words, h.stream_words) ||
            !check_range(m.up_word_off, gu_words, h.stream_words) ||
            !check_range(m.down_word_off, dn_words, h.stream_words) ||
            !check_range((uint64_t)m.gate_sc_off, exp_sc, h.scale_halfs) ||
            !check_range((uint64_t)m.up_sc_off, exp_sc, h.scale_halfs) ||
            !check_range((uint64_t)m.down_sc_off, exp_sc, h.scale_halfs)) {
            fprintf(stderr, "FAIL %s: expert weight or scale out of bounds\n", path.c_str());
            return false;
        }
        cnt[bkt]++;
        snr_sum[bkt] += (m.gate_snr_db + m.up_snr_db + m.down_snr_db) / 3.0;
    }
    uint64_t params = (uint64_t)h.num_experts * 3ULL * h.hidden_size * h.moe_inter;
    double bpw = params ? (double)(h.stream_words * 32ULL + h.scale_halfs * 16ULL) / (double)params : 0.0;
    printf("OK   %-42s TFPW v%u | L%02u E=%u H=%u I=%u | %6.3f GiB | %.3f bpw |",
           path.c_str(), h.version, h.layer_idx, h.num_experts, h.hidden_size, h.moe_inter,
           (double)sz / (double)(1ULL << 30), bpw);
    if (cnt[0]) printf(" 2b:%llu(%.2fdB)", (unsigned long long)cnt[0], snr_sum[0] / cnt[0]);
    if (cnt[1]) printf(" 2.25b:%llu(%.2fdB)", (unsigned long long)cnt[1], snr_sum[1] / cnt[1]);
    printf(" 3b:%llu(%.2fdB) 4b:%llu(%.2fdB) 5b:%llu(%.2fdB)\n",
           (unsigned long long)cnt[2], cnt[2] ? snr_sum[2] / cnt[2] : 0.0,
           (unsigned long long)cnt[3], cnt[3] ? snr_sum[3] / cnt[3] : 0.0,
           (unsigned long long)cnt[4], cnt[4] ? snr_sum[4] / cnt[4] : 0.0);
    return true;
}

static float f16_to_f32_local(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) out = sign;
        else {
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
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static bool inspect_pwv4(const std::string& path) {
    uint64_t sz = file_size(path);
    if (sz != 16384ULL && sz != 32768ULL) {
        fprintf(stderr, "FAIL %s: expected 16384 or 32768 bytes (%llu)\n", path.c_str(), (unsigned long long)sz);
        return false;
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    std::vector<uint8_t> buf((size_t)sz);
    bool ok = (fread(buf.data(), 1, buf.size(), f) == buf.size());
    fclose(f);
    if (!ok) { fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false; }

    uint32_t hdr[5];
    std::memcpy(hdr, buf.data(), 20);
    if (hdr[0] != MAGIC_PWV4 || hdr[1] != TFQ4_VER || hdr[3] != 8u) {
        fprintf(stderr, "FAIL %s: bad PWV4 header\n", path.c_str());
        return false;
    }
    const uint32_t k_codes = hdr[2];
    const uint32_t table_kind = hdr[4];
    if (table_kind > 3u) {
        fprintf(stderr, "FAIL %s: unknown PWV4 table_kind %u (supported: 0/1=trained, 2=true-E8P, 3=true-E8P-1024)\n",
                path.c_str(), table_kind);
        return false;
    }
    if (table_kind == 3u) {
        if (sz != 32768ULL || k_codes != 1024u) {
            fprintf(stderr, "FAIL %s: PWV4 table_kind 3 requires 32768 bytes and k_codes=1024 (got %llu bytes, k_codes=%u)\n",
                    path.c_str(), (unsigned long long)sz, k_codes);
            return false;
        }
    } else {
        if (sz != 16384ULL || k_codes != 256u) {
            fprintf(stderr, "FAIL %s: PWV4 table_kind %u requires 16384 bytes and k_codes=256 (got %llu bytes, k_codes=%u)\n",
                    path.c_str(), table_kind, (unsigned long long)sz, k_codes);
            return false;
        }
    }
    for (size_t i = 0; i < (size_t)k_codes * 8u; ++i) {
        uint16_t h;
        std::memcpy(&h, buf.data() + 64 + i * 2, 2);
        if (!f16_is_nonneg_finite(h)) {
            fprintf(stderr, "FAIL %s: invalid PWV4 e8p_lut entry [%zu][%zu] (0x%04x)\n", path.c_str(), i / 8, i % 8, h);
            return false;
        }
        if (table_kind == 2u || table_kind == 3u) {
            float v = f16_to_f32_local(h);
            float two_v = v * 2.0f;
            float r = std::round(two_v);
            if (v < 0.5f || std::fabs(two_v - r) > 1e-3f || (((int)r) & 1) == 0) {
                fprintf(stderr, "FAIL %s: invalid true-E8P half-integer LUT entry [%zu][%zu] (%g)\n",
                        path.c_str(), i / 8, i % 8, v);
                return false;
            }
        }
    }
    const char* kind_lbl = (table_kind == 3u)
        ? "true-E8P-1024 (E8+1/4)"
        : ((table_kind == 2u) ? "true-E8P (E8+1/4)" : "trained-256x8");
    const uint32_t lut_kib = (k_codes * 8u * 2u) / 1024u;
    printf("OK   %-42s PWV4 v%u | %llu bytes | kind=%u (%s) %ux%uD (%u KiB LUT)\n",
           path.c_str(), hdr[1], (unsigned long long)sz, table_kind, kind_lbl, k_codes, hdr[3], lut_kib);
    return true;
}

static bool inspect_tfp4(const std::string& path, bool verbose, std::unordered_set<std::string>* seen_names) {
    uint64_t sz = file_size(path);
    if (sz < sizeof(TfpnHeader)) { fprintf(stderr, "FAIL %s: too small\n", path.c_str()); return false; }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    TfpnHeader h{};
    if (fread(&h, sizeof(h), 1, f) != 1) { fclose(f); fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false; }
    if (h.magic != MAGIC_TFP4 || h.version != TFQ4_VER ||
        (h.off_scales % ALIGN_16K) != 0 || (h.off_weights % ALIGN_16K) != 0 || (sz % ALIGN_16K) != 0) {
        fclose(f);
        fprintf(stderr, "FAIL %s: bad TFP4 header or 16 KiB alignment\n", path.c_str());
        return false;
    }
    uint64_t meta_bytes = (uint64_t)h.num_tensors * sizeof(TfpnTensorMeta);
    uint64_t sc_bytes = 0, w_bytes = 0;
    if (!checked_bytes(h.total_scale_halfs, 2ULL, sc_bytes) || !checked_bytes(h.total_weight_words, 4ULL, w_bytes) ||
        h.off_meta < sizeof(TfpnHeader) ||
        !check_range(h.off_meta, meta_bytes, h.off_scales) ||
        !check_range(h.off_scales, sc_bytes, h.off_weights) ||
        !check_range(h.off_weights, w_bytes, sz)) {
        fclose(f);
        fprintf(stderr, "FAIL %s: TFP4 section overlap or truncation\n", path.c_str());
        return false;
    }
    std::vector<TfpnTensorMeta> metas(h.num_tensors);
    if (fseeko(f, static_cast<off_t>(h.off_meta), SEEK_SET) != 0 ||
        (h.num_tensors > 0 && fread(metas.data(), sizeof(TfpnTensorMeta), h.num_tensors, f) != h.num_tensors)) {
        fclose(f);
        fprintf(stderr, "FAIL %s: short read\n", path.c_str());
        return false;
    }
    if ((h.pad0 & tfq_xxh64::FLAG_XXH64_PRESENT) != 0u) {
        tfq_xxh64::State st(0ULL);
        st.update(metas.data(), static_cast<size_t>(meta_bytes));
        if (!tfq_xxh64::update_from_file(f, h.off_scales, sc_bytes, st) ||
            !tfq_xxh64::update_from_file(f, h.off_weights, w_bytes, st)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: short read during XXH64 verification\n", path.c_str());
            return false;
        }
        const uint64_t got = st.digest();
        if (got != h.pad1) {
            fclose(f);
            fprintf(stderr, "FAIL %s: TFP4 XXH64 checksum mismatch (got 0x%016llx, expected 0x%016llx)\n",
                    path.c_str(), (unsigned long long)got, (unsigned long long)h.pad1);
            return false;
        }
    }
    fclose(f);

    std::unordered_set<std::string> local_seen;
    uint64_t params_total = 0;
    uint64_t cnt_20 = 0, cnt_225 = 0;
    double snr_20 = 0.0, snr_225 = 0.0;
    for (const auto& m : metas) {
        std::string tname;
        if (!extract_tensor_name(m.name, tname)) {
            fprintf(stderr, "FAIL %s: empty or unterminated TFP4 tensor name\n", path.c_str());
            return false;
        }
        if (!local_seen.insert(tname).second || (seen_names && !seen_names->insert(tname).second)) {
            fprintf(stderr, "FAIL %s: duplicate TFP4 tensor name '%s'\n", path.c_str(), tname.c_str());
            return false;
        }
        if (!std::isfinite(m.snr_db)) {
            fprintf(stderr, "FAIL %s: non-finite SNR for TFP4 tensor %s\n", path.c_str(), tname.c_str());
            return false;
        }
        if ((m.b_bits != 2u && m.b_bits != 225u) || m.R == 0 || m.C == 0 || (m.R % 128u) || (m.C % 128u)) {
            fprintf(stderr, "FAIL %s: invalid TFP4 tensor %s [%u,%u] bits=%u\n", path.c_str(), tname.c_str(), m.R, m.C, m.b_bits);
            return false;
        }
        uint64_t exp_w = (m.b_bits == 225u)
            ? ((uint64_t)m.R * (m.C / 128u) * 9ULL)
            : ((uint64_t)m.R * (m.C / 16u));
        uint64_t exp_s = (uint64_t)(m.R / 128u) * (m.C / 128u);
        if (m.word_count != exp_w ||
            !check_orig_dim(m.pad[0], m.R) || !check_orig_dim(m.pad[1], m.C) ||
            !check_range(m.word_off, m.word_count, h.total_weight_words) ||
            !check_range((uint64_t)m.sc_off, exp_s, h.total_scale_halfs)) {
            fprintf(stderr, "FAIL %s: invalid TFP4 tensor %s\n", path.c_str(), tname.c_str());
            return false;
        }
        params_total += (uint64_t)m.R * m.C;
        if (m.b_bits == 225u) { cnt_225++; snr_225 += m.snr_db; }
        else                  { cnt_20++;  snr_20  += m.snr_db; }
        if (verbose) {
            const char* tag = (m.b_bits == 225u) ? "2.25b-E8P1024" : "2b-E8P";
            uint32_t orig_r = m.pad[0] ? m.pad[0] : m.R, orig_c = m.pad[1] ? m.pad[1] : m.C;
            if (orig_r != m.R || orig_c != m.C)
                printf("  %-52s [%6u, %5u] (pad %ux%u) %s SNR=%5.2f dB\n", tname.c_str(), orig_r, orig_c, m.R, m.C, tag, m.snr_db);
            else
                printf("  %-52s [%6u, %5u] %s SNR=%5.2f dB\n", tname.c_str(), m.R, m.C, tag, m.snr_db);
        }
    }
    double bpw = params_total ? (double)(h.total_weight_words * 32ULL + h.total_scale_halfs * 16ULL) / (double)params_total : 0.0;
    printf("OK   %-42s TFP4 v%u | %3u tensors | %6.3f GiB | %.3f bpw |",
           path.c_str(), h.version, h.num_tensors, (double)sz / (double)(1ULL << 30), bpw);
    if (cnt_20 || !cnt_225) printf(" E8P-2b:%llu(%.2fdB)", (unsigned long long)cnt_20, cnt_20 ? snr_20 / cnt_20 : 0.0);
    if (cnt_225) printf(" E8P-2.25b:%llu(%.2fdB)", (unsigned long long)cnt_225, snr_225 / cnt_225);
    printf("\n");
    return true;
}

static bool inspect_pwv5(const std::string& path) {
    uint64_t sz = file_size(path);
    if (sz != tfq5::ALIGN_16K) {
        fprintf(stderr, "FAIL %s: expected %zu bytes for PWV5 (got %llu)\n",
                path.c_str(), tfq5::ALIGN_16K, (unsigned long long)sz);
        return false;
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    tfq5::PwV5Tables t{};
    bool ok = (fread(&t, 1, sizeof(t), f) == sizeof(t));
    fclose(f);
    if (!ok) { fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false; }
    if (t.magic != tfq5::MAGIC_PWV5 || t.version != tfq5::FORMAT_VER) {
        fprintf(stderr, "FAIL %s: bad PWV5 magic/version (0x%08x v%u)\n", path.c_str(), t.magic, t.version);
        return false;
    }
    if (t.lut_size != tfq5::LUT_SIZE || t.mul_const != tfq5::MUL_CONST ||
        t.seed_init != tfq5::SEED_INIT || t.lut_shift != tfq5::LUT_SHIFT) {
        fprintf(stderr, "FAIL %s: unsupported PWV5 params (lut=%u mul=0x%08x seed=0x%04x shift=%u)\n",
                path.c_str(), t.lut_size, t.mul_const, t.seed_init, t.lut_shift);
        return false;
    }
    const uint64_t got_payload = tfq_xxh64::hash(&t.lut_fp16[0], sizeof(t.lut_fp16) + sizeof(t.lut_e4m3));
    if (got_payload != t.payload_xxh64) {
        fprintf(stderr, "FAIL %s: PWV5 payload XXH64 mismatch (got 0x%016llx, expected 0x%016llx)\n",
                path.c_str(), (unsigned long long)got_payload, (unsigned long long)t.payload_xxh64);
        return false;
    }
    for (size_t i = 0; i < tfq5::LUT_SIZE; ++i) {
        if (!f16_is_finite(t.lut_fp16[i])) {
            fprintf(stderr, "FAIL %s: non-finite PWV5 lut_fp16[%zu] (0x%04x)\n", path.c_str(), i, t.lut_fp16[i]);
            return false;
        }
    }
    for (size_t i = 0; i < tfq5::LUT_SIZE / 2; ++i) {
        if (t.lut_fp16[i] != static_cast<uint16_t>(t.lut_fp16[tfq5::LUT_SIZE - 1 - i] ^ 0x8000u)) {
            fprintf(stderr, "FAIL %s: PWV5 lut_fp16 not strictly antisymmetric at %zu\n", path.c_str(), i);
            return false;
        }
    }
    const uint64_t file_xxh = tfq_xxh64::hash(&t, sizeof(t));
    printf("OK   %-42s PWV5 v%u | %llu bytes | 2048 fp16+e4m3 | xxh64=0x%016llx\n",
           path.c_str(), t.version, (unsigned long long)sz, (unsigned long long)file_xxh);
    return true;
}

static bool extract_tfp5_name(const char raw[56], std::string& out) {
    size_t len = 0;
    while (len < 56 && raw[len] != '\0') ++len;
    if (len == 0 || len == 56) return false;
    out.assign(raw, len);
    return true;
}

static bool inspect_tfp5(const std::string& path, bool verbose, std::unordered_set<std::string>* seen_names) {
    uint64_t sz = file_size(path);
    if (sz < sizeof(tfq5::Tfp5Header)) { fprintf(stderr, "FAIL %s: too small\n", path.c_str()); return false; }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    tfq5::Tfp5Header h{};
    if (fread(&h, sizeof(h), 1, f) != 1) { fclose(f); fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false; }
    if (h.magic != tfq5::MAGIC_TFP5 || h.version != tfq5::FORMAT_VER ||
        (h.off_scales % ALIGN_16K) != 0 || (h.off_su_sv % ALIGN_16K) != 0 ||
        (h.off_weights % ALIGN_16K) != 0 || (sz % ALIGN_16K) != 0) {
        fclose(f);
        fprintf(stderr, "FAIL %s: bad TFP5 header or 16 KiB alignment\n", path.c_str());
        return false;
    }
    uint64_t meta_bytes = (uint64_t)h.num_tensors * sizeof(tfq5::Tfp5TensorMeta);
    uint64_t sc_bytes = 0, w_bytes = 0;
    if (!checked_bytes(h.total_scale_halfs, 2ULL, sc_bytes) ||
        !checked_bytes(h.total_weight_words, 4ULL, w_bytes) ||
        h.off_meta < sizeof(tfq5::Tfp5Header) ||
        !check_range(h.off_meta, meta_bytes, h.off_scales) ||
        !check_range(h.off_scales, sc_bytes, h.off_su_sv) ||
        h.off_su_sv > h.off_weights ||
        !check_range(h.off_weights, w_bytes, sz)) {
        fclose(f);
        fprintf(stderr, "FAIL %s: TFP5 section overlap or truncation\n", path.c_str());
        return false;
    }
    const uint64_t susv_cap_halfs = (h.off_weights - h.off_su_sv) / 2ULL;

    std::vector<tfq5::Tfp5TensorMeta> metas(h.num_tensors);
    if (fseeko(f, static_cast<off_t>(h.off_meta), SEEK_SET) != 0 ||
        (h.num_tensors > 0 && fread(metas.data(), sizeof(tfq5::Tfp5TensorMeta), h.num_tensors, f) != h.num_tensors)) {
        fclose(f);
        fprintf(stderr, "FAIL %s: short read on TFP5 metadata\n", path.c_str());
        return false;
    }

    std::unordered_set<std::string> local_seen;
    uint64_t params_total = 0;
    uint64_t rate_cnt[11] = {};
    double rate_snr[11] = {};
    uint64_t mixed_cnt = 0;
    double mixed_snr = 0.0;
    uint64_t total_susv_used = 0;
    uint64_t max_susv_end_byte = h.off_su_sv;
    uint64_t min_block_meta_off = h.off_weights;

    // First pass over su/sv ranges so block_meta overlap check is exact regardless of tensor order.
    for (const auto& m : metas) {
        if ((m.flags & tfq5::FLAG_HAS_SU) != 0u) {
            if (m.su_off == tfq5::NO_VEC || !check_range((uint64_t)m.su_off, m.C, susv_cap_halfs)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: out-of-bounds TFP5 su vector\n", path.c_str());
                return false;
            }
            max_susv_end_byte = std::max<uint64_t>(max_susv_end_byte, h.off_su_sv + ((uint64_t)m.su_off + (uint64_t)m.C) * (uint64_t)2);
        }
        if ((m.flags & tfq5::FLAG_HAS_SV) != 0u) {
            if (m.sv_off == tfq5::NO_VEC || !check_range((uint64_t)m.sv_off, m.R, susv_cap_halfs)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: out-of-bounds TFP5 sv vector\n", path.c_str());
                return false;
            }
            max_susv_end_byte = std::max<uint64_t>(max_susv_end_byte, h.off_su_sv + ((uint64_t)m.sv_off + (uint64_t)m.R) * (uint64_t)2);
        }
    }

    for (const auto& m : metas) {
        std::string tname;
        if (!extract_tfp5_name(m.name, tname)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: empty or unterminated TFP5 tensor name\n", path.c_str());
            return false;
        }
        if (!local_seen.insert(tname).second || (seen_names && !seen_names->insert(tname).second)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: duplicate TFP5 tensor name '%s'\n", path.c_str(), tname.c_str());
            return false;
        }
        if (!std::isfinite(m.snr_db)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: non-finite SNR for TFP5 tensor %s\n", path.c_str(), tname.c_str());
            return false;
        }
        if (m.R == 0 || m.C == 0 || (m.R % 128u) || (m.C % 128u) ||
            !check_orig_dim(m.orig_R, m.R) || !check_orig_dim(m.orig_C, m.C)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: invalid TFP5 tensor dims %s [%u,%u]\n", path.c_str(), tname.c_str(), m.R, m.C);
            return false;
        }
        const uint32_t nbr = m.R / 128u;
        const uint32_t nbc = m.C / 128u;
        const bool per_rowblk = (m.flags & tfq5::FLAG_PER_ROWBLK_RATE) != 0u;
        double tensor_avg_bpw = m.rate_x2 * 0.5;
        uint32_t rb_min_r2 = m.rate_x2, rb_max_r2 = m.rate_x2;
        if (!per_rowblk) {
            if (!tfq5::valid_rate_x2(m.rate_x2)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: invalid TFP5 rate_x2=%u on %s\n", path.c_str(), m.rate_x2, tname.c_str());
                return false;
            }
            if (m.block_meta_off != 0ull) {
                fclose(f);
                fprintf(stderr, "FAIL %s: uniform TFP5 tensor %s has non-zero block_meta_off=%llu\n",
                        path.c_str(), tname.c_str(), (unsigned long long)m.block_meta_off);
                return false;
            }
            uint64_t exp_w = tfq5::tensor_u32_words(m.R, m.C, m.rate_x2);
            if (m.word_count != exp_w) {
                fclose(f);
                fprintf(stderr, "FAIL %s: TFP5 word_count mismatch on %s (got %llu, expected %llu)\n",
                        path.c_str(), tname.c_str(), (unsigned long long)m.word_count, (unsigned long long)exp_w);
                return false;
            }
        } else {
            if (m.rate_x2 != 0u) {
                fclose(f);
                fprintf(stderr, "FAIL %s: mixed-rowblk TFP5 tensor %s must have rate_x2==0 (got %u)\n",
                        path.c_str(), tname.c_str(), m.rate_x2);
                return false;
            }
            const uint64_t bm_bytes = tfq5::rowblk_meta_bytes(nbr);
            if (m.block_meta_off == 0ull || (m.block_meta_off & 7ull) != 0ull ||
                m.block_meta_off < max_susv_end_byte ||
                !check_range(m.block_meta_off, bm_bytes, h.off_weights)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: invalid TFP5 block_meta_off=%llu (bytes=%llu, su_sv_end=%llu, off_weights=%llu) on %s\n",
                        path.c_str(), (unsigned long long)m.block_meta_off, (unsigned long long)bm_bytes,
                        (unsigned long long)max_susv_end_byte, (unsigned long long)h.off_weights, tname.c_str());
                return false;
            }
            min_block_meta_off = std::min(min_block_meta_off, m.block_meta_off);
            std::vector<uint8_t> bm_buf((size_t)bm_bytes);
            if (fseeko(f, static_cast<off_t>(m.block_meta_off), SEEK_SET) != 0 ||
                fread(bm_buf.data(), 1, bm_buf.size(), f) != bm_buf.size()) {
                fclose(f);
                fprintf(stderr, "FAIL %s: short read on TFP5 block_meta for %s\n", path.c_str(), tname.c_str());
                return false;
            }
            std::vector<uint8_t> rb_rates(nbr);
            if (!tfq5::validate_rowblk_meta(bm_buf.data(), bm_buf.size(), nbr, nbc, m.word_count, rb_rates.data(), nullptr)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: corrupt or invalid TFP5 rowblk_meta on %s\n", path.c_str(), tname.c_str());
                return false;
            }
            uint64_t rsum = 0ull;
            rb_min_r2 = 10u; rb_max_r2 = 3u;
            for (uint32_t br = 0u; br < nbr; ++br) {
                rsum += rb_rates[br];
                rb_min_r2 = std::min<uint32_t>(rb_min_r2, rb_rates[br]);
                rb_max_r2 = std::max<uint32_t>(rb_max_r2, rb_rates[br]);
            }
            tensor_avg_bpw = (double)rsum / (2.0 * (double)nbr);
        }
        uint64_t exp_sc = (uint64_t)nbr * (uint64_t)nbc;
        if (!check_range(m.word_off, m.word_count, h.total_weight_words) ||
            !check_range((uint64_t)m.sc_off, exp_sc, h.total_scale_halfs)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: out-of-bounds TFP5 tensor %s\n", path.c_str(), tname.c_str());
            return false;
        }
        if ((m.flags & tfq5::FLAG_HAS_SU) != 0u) total_susv_used += m.C;
        if ((m.flags & tfq5::FLAG_HAS_SV) != 0u) total_susv_used += m.R;
        uint64_t got_xxh = 0ULL;
        uint64_t slice_off = 0ULL, slice_len = 0ULL;
        if (!checked_bytes(m.word_off, 4ULL, slice_off) ||
            !checked_bytes(m.word_count, 4ULL, slice_len) ||
            !tfq_xxh64::hash_file_slice(f, h.off_weights + slice_off, slice_len, got_xxh)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: short read during TFP5 XXH64 verification of %s\n", path.c_str(), tname.c_str());
            return false;
        }
        if (got_xxh != m.weight_xxh64) {
            fclose(f);
            fprintf(stderr, "FAIL %s: TFP5 XXH64 mismatch on %s (got 0x%016llx, expected 0x%016llx)\n",
                    path.c_str(), tname.c_str(), (unsigned long long)got_xxh, (unsigned long long)m.weight_xxh64);
            return false;
        }

        params_total += (uint64_t)m.R * m.C;
        if (per_rowblk) {
            mixed_cnt++;
            mixed_snr += m.snr_db;
        } else if (m.rate_x2 <= 10u) {
            rate_cnt[m.rate_x2]++;
            rate_snr[m.rate_x2] += m.snr_db;
        }
        if (verbose) {
            uint32_t orig_r = m.orig_R ? m.orig_R : m.R;
            uint32_t orig_c = m.orig_C ? m.orig_C : m.C;
            const char* eq_tag = ((m.flags & (tfq5::FLAG_HAS_SU | tfq5::FLAG_HAS_SV)) != 0u) ? "+su/sv" : "";
            char rate_lbl[48];
            if (per_rowblk) {
                snprintf(rate_lbl, sizeof(rate_lbl), "mix[%.1f..%.1fb,avg=%.2fb]", rb_min_r2 * 0.5, rb_max_r2 * 0.5, tensor_avg_bpw);
            } else {
                snprintf(rate_lbl, sizeof(rate_lbl), "%.1fb", m.rate_x2 * 0.5);
            }
            if (orig_r != m.R || orig_c != m.C) {
                printf("  %-52s [%6u, %5u] (pad %ux%u) %s%s SNR=%5.2f dB xxh=0x%016llx\n",
                       tname.c_str(), orig_r, orig_c, m.R, m.C, rate_lbl, eq_tag, m.snr_db,
                       (unsigned long long)m.weight_xxh64);
            } else {
                printf("  %-52s [%6u, %5u] %s%s SNR=%5.2f dB xxh=0x%016llx\n",
                       tname.c_str(), m.R, m.C, rate_lbl, eq_tag, m.snr_db,
                       (unsigned long long)m.weight_xxh64);
            }
        }
    }
    (void)min_block_meta_off;
    fclose(f);

    double bpw = params_total
        ? (double)(h.total_weight_words * 32ULL + h.total_scale_halfs * 16ULL + total_susv_used * 16ULL) / (double)params_total
        : 0.0;
    printf("OK   %-42s TFP5 v%u | %3u tensors | %6.3f GiB | %.3f bpw |",
           path.c_str(), h.version, h.num_tensors, (double)sz / (double)(1ULL << 30), bpw);
    for (uint32_t r2 = 3u; r2 <= 10u; ++r2) {
        if (rate_cnt[r2]) {
            printf(" %.1fb:%llu(%.2fdB)", r2 * 0.5, (unsigned long long)rate_cnt[r2], rate_snr[r2] / rate_cnt[r2]);
        }
    }
    if (mixed_cnt) {
        printf(" mix:%llu(%.2fdB)", (unsigned long long)mixed_cnt, mixed_snr / mixed_cnt);
    }
    printf(" [XXH64 verified]\n");
    return true;
}

static bool inspect_tfp6(const std::string& path, bool verbose, std::unordered_set<std::string>* seen_names) {
    uint64_t sz = file_size(path);
    if (sz < sizeof(tfq6::Tfp6Header)) { fprintf(stderr, "FAIL %s: too small\n", path.c_str()); return false; }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    tfq6::Tfp6Header h{};
    if (fread(&h, sizeof(h), 1, f) != 1) { fclose(f); fprintf(stderr, "FAIL %s: short read\n", path.c_str()); return false; }
    if (h.magic != tfq6::MAGIC_TFP6 || h.version != tfq6::FORMAT_VER ||
        !tfq6::valid_hdr_flags(h.flags) ||
        (h.off_scales % ALIGN_16K) != 0 || (h.off_su_sv % ALIGN_16K) != 0 ||
        (h.off_weights % ALIGN_16K) != 0 || (sz % ALIGN_16K) != 0) {
        fclose(f);
        fprintf(stderr, "FAIL %s: bad TFP6 header, flags, or 16 KiB alignment\n", path.c_str());
        return false;
    }
    uint64_t meta_bytes = (uint64_t)h.num_tensors * sizeof(tfq6::Tfp6TensorMeta);
    uint64_t sc_bytes = 0, w_bytes = 0;
    if (!checked_bytes(h.total_scale_halfs, 2ULL, sc_bytes) ||
        !checked_bytes(h.total_weight_words, 4ULL, w_bytes) ||
        h.off_meta < sizeof(tfq6::Tfp6Header) ||
        !check_range(h.off_meta, meta_bytes, h.off_scales) ||
        !check_range(h.off_scales, sc_bytes, h.off_su_sv) ||
        h.off_su_sv > h.off_weights ||
        !check_range(h.off_weights, w_bytes, sz)) {
        fclose(f);
        fprintf(stderr, "FAIL %s: TFP6 section overlap or truncation\n", path.c_str());
        return false;
    }
    const uint64_t susv_cap_halfs = (h.off_weights - h.off_su_sv) / 2ULL;

    std::vector<tfq6::Tfp6TensorMeta> metas(h.num_tensors);
    if (fseeko(f, static_cast<off_t>(h.off_meta), SEEK_SET) != 0 ||
        (h.num_tensors > 0 && fread(metas.data(), sizeof(tfq6::Tfp6TensorMeta), h.num_tensors, f) != h.num_tensors)) {
        fclose(f);
        fprintf(stderr, "FAIL %s: short read on TFP6 metadata\n", path.c_str());
        return false;
    }

    // Verify fp16 finiteness of scales
    if (h.total_scale_halfs > 0ULL) {
        std::vector<uint16_t> sc_buf((size_t)h.total_scale_halfs);
        if (fseeko(f, static_cast<off_t>(h.off_scales), SEEK_SET) != 0 ||
            fread(sc_buf.data(), sizeof(uint16_t), sc_buf.size(), f) != sc_buf.size()) {
            fclose(f);
            fprintf(stderr, "FAIL %s: short read on TFP6 scales\n", path.c_str());
            return false;
        }
        for (size_t i = 0; i < sc_buf.size(); ++i) {
            if (!f16_is_finite(sc_buf[i])) {
                fclose(f);
                fprintf(stderr, "FAIL %s: non-finite TFP6 scale[%zu] (0x%04x)\n", path.c_str(), i, sc_buf[i]);
                return false;
            }
        }
    }

    std::unordered_set<std::string> local_seen;
    uint64_t params_total = 0;
    uint64_t rate_cnt[13] = {};
    double rate_snr[13] = {};
    uint64_t mixed_cnt = 0;
    double mixed_snr = 0.0;
    uint64_t max_susv_end_byte = h.off_su_sv;
    bool any_a8 = ((h.flags & tfq6::FLAG_A8_HADAMARD) != 0u);

    for (const auto& m : metas) {
        if ((m.flags & ~tfq6::VALID_META_FLAGS_MASK) != 0u) {
            fclose(f);
            fprintf(stderr, "FAIL %s: unknown TFP6 tensor flags=0x%08x\n", path.c_str(), m.flags);
            return false;
        }
        if ((m.flags & tfq6::FLAG_A8_HADAMARD) != 0u) any_a8 = true;
        if ((m.flags & tfq6::FLAG_HAS_SU) != 0u) {
            if (m.su_off == tfq6::NO_VEC || !check_range((uint64_t)m.su_off, m.C, susv_cap_halfs)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: out-of-bounds TFP6 su vector\n", path.c_str());
                return false;
            }
            max_susv_end_byte = std::max<uint64_t>(max_susv_end_byte, h.off_su_sv + ((uint64_t)m.su_off + (uint64_t)m.C) * 2ULL);
        }
        if ((m.flags & tfq6::FLAG_HAS_SV) != 0u) {
            if (m.sv_off == tfq6::NO_VEC || !check_range((uint64_t)m.sv_off, m.R, susv_cap_halfs)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: out-of-bounds TFP6 sv vector\n", path.c_str());
                return false;
            }
            max_susv_end_byte = std::max<uint64_t>(max_susv_end_byte, h.off_su_sv + ((uint64_t)m.sv_off + (uint64_t)m.R) * 2ULL);
        }
    }

    const uint64_t unique_susv_halfs = (max_susv_end_byte - h.off_su_sv) / 2ULL;
    if (unique_susv_halfs > 0ULL) {
        std::vector<uint16_t> susv_buf((size_t)unique_susv_halfs);
        if (fseeko(f, static_cast<off_t>(h.off_su_sv), SEEK_SET) != 0 ||
            fread(susv_buf.data(), sizeof(uint16_t), susv_buf.size(), f) != susv_buf.size()) {
            fclose(f);
            fprintf(stderr, "FAIL %s: short read on TFP6 su_sv\n", path.c_str());
            return false;
        }
        for (size_t i = 0; i < susv_buf.size(); ++i) {
            if (!f16_is_finite(susv_buf[i])) {
                fclose(f);
                fprintf(stderr, "FAIL %s: non-finite TFP6 su_sv[%zu] (0x%04x)\n", path.c_str(), i, susv_buf[i]);
                return false;
            }
        }
    }

    for (const auto& m : metas) {
        std::string tname;
        if (!extract_tfp5_name(m.name, tname)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: empty or unterminated TFP6 tensor name\n", path.c_str());
            return false;
        }
        if (!local_seen.insert(tname).second || (seen_names && !seen_names->insert(tname).second)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: duplicate TFP6 tensor name '%s'\n", path.c_str(), tname.c_str());
            return false;
        }
        if (!std::isfinite(m.snr_db)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: non-finite SNR for TFP6 tensor %s\n", path.c_str(), tname.c_str());
            return false;
        }
        if (m.R == 0 || m.C == 0 || (m.R % 128u) || (m.C % 128u) ||
            !check_orig_dim(m.orig_R, m.R) || !check_orig_dim(m.orig_C, m.C)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: invalid TFP6 tensor dims %s [%u,%u]\n", path.c_str(), tname.c_str(), m.R, m.C);
            return false;
        }
        const uint32_t nbr = m.R / 128u;
        const uint32_t nbc = m.C / 128u;
        const bool per_rowblk = (m.flags & tfq6::FLAG_PER_ROWBLK_RATE) != 0u;
        double tensor_avg_bpw = m.rate_x2 * 0.5;
        uint32_t rb_min_r2 = m.rate_x2, rb_max_r2 = m.rate_x2;
        if (!per_rowblk) {
            if (!tfq6::valid_rate_x2(m.rate_x2)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: invalid TFP6 rate_x2=%u on %s\n", path.c_str(), m.rate_x2, tname.c_str());
                return false;
            }
            if (m.block_meta_off != 0ull) {
                fclose(f);
                fprintf(stderr, "FAIL %s: uniform TFP6 tensor %s has non-zero block_meta_off=%llu\n",
                        path.c_str(), tname.c_str(), (unsigned long long)m.block_meta_off);
                return false;
            }
            uint64_t exp_w = tfq6::tensor_u32_words(m.R, m.C, m.rate_x2);
            if (m.word_count != exp_w) {
                fclose(f);
                fprintf(stderr, "FAIL %s: TFP6 word_count mismatch on %s (got %llu, expected %llu)\n",
                        path.c_str(), tname.c_str(), (unsigned long long)m.word_count, (unsigned long long)exp_w);
                return false;
            }
        } else {
            if (m.rate_x2 != 0u) {
                fclose(f);
                fprintf(stderr, "FAIL %s: mixed-rowblk TFP6 tensor %s must have rate_x2==0 (got %u)\n",
                        path.c_str(), tname.c_str(), m.rate_x2);
                return false;
            }
            const uint64_t bm_bytes = tfq6::rowblk_meta_bytes(nbr);
            if (m.block_meta_off == 0ull || (m.block_meta_off & 7ull) != 0ull ||
                m.block_meta_off < max_susv_end_byte ||
                !check_range(m.block_meta_off, bm_bytes, h.off_weights)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: invalid TFP6 block_meta_off=%llu on %s\n",
                        path.c_str(), (unsigned long long)m.block_meta_off, tname.c_str());
                return false;
            }
            std::vector<uint8_t> bm_buf((size_t)bm_bytes);
            if (fseeko(f, static_cast<off_t>(m.block_meta_off), SEEK_SET) != 0 ||
                fread(bm_buf.data(), 1, bm_buf.size(), f) != bm_buf.size()) {
                fclose(f);
                fprintf(stderr, "FAIL %s: short read on TFP6 block_meta for %s\n", path.c_str(), tname.c_str());
                return false;
            }
            std::vector<uint8_t> rb_rates(nbr);
            if (!tfq6::validate_rowblk_meta(bm_buf.data(), bm_buf.size(), nbr, nbc, m.word_count, rb_rates.data(), nullptr)) {
                fclose(f);
                fprintf(stderr, "FAIL %s: corrupt or invalid TFP6 rowblk_meta on %s\n", path.c_str(), tname.c_str());
                return false;
            }
            uint64_t rsum = 0ull;
            rb_min_r2 = 12u; rb_max_r2 = 3u;
            for (uint32_t br = 0u; br < nbr; ++br) {
                rsum += rb_rates[br];
                rb_min_r2 = std::min<uint32_t>(rb_min_r2, rb_rates[br]);
                rb_max_r2 = std::max<uint32_t>(rb_max_r2, rb_rates[br]);
            }
            tensor_avg_bpw = (double)rsum / (2.0 * (double)nbr);
        }
        uint64_t exp_sc = (uint64_t)nbr * (uint64_t)nbc;
        if (!check_range(m.word_off, m.word_count, h.total_weight_words) ||
            !check_range((uint64_t)m.sc_off, exp_sc, h.total_scale_halfs)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: out-of-bounds TFP6 tensor %s\n", path.c_str(), tname.c_str());
            return false;
        }
        uint64_t got_xxh = 0ULL;
        uint64_t slice_off = 0ULL, slice_len = 0ULL;
        if (!checked_bytes(m.word_off, 4ULL, slice_off) ||
            !checked_bytes(m.word_count, 4ULL, slice_len) ||
            !tfq_xxh64::hash_file_slice(f, h.off_weights + slice_off, slice_len, got_xxh)) {
            fclose(f);
            fprintf(stderr, "FAIL %s: short read during TFP6 XXH64 verification of %s\n", path.c_str(), tname.c_str());
            return false;
        }
        if (got_xxh != m.weight_xxh64) {
            fclose(f);
            fprintf(stderr, "FAIL %s: TFP6 XXH64 mismatch on %s (got 0x%016llx, expected 0x%016llx)\n",
                    path.c_str(), tname.c_str(), (unsigned long long)got_xxh, (unsigned long long)m.weight_xxh64);
            return false;
        }

        params_total += (uint64_t)m.R * m.C;
        if (per_rowblk) {
            mixed_cnt++;
            mixed_snr += m.snr_db;
        } else if (m.rate_x2 <= 12u) {
            rate_cnt[m.rate_x2]++;
            rate_snr[m.rate_x2] += m.snr_db;
        }
        if (verbose) {
            uint32_t orig_r = m.orig_R ? m.orig_R : m.R;
            uint32_t orig_c = m.orig_C ? m.orig_C : m.C;
            const char* eq_tag = ((m.flags & (tfq6::FLAG_HAS_SU | tfq6::FLAG_HAS_SV)) != 0u) ? "+su/sv" : "";
            const char* a8_tag = ((m.flags & tfq6::FLAG_A8_HADAMARD) != 0u) ? "+A8" : "";
            char rate_lbl[48];
            if (per_rowblk) {
                snprintf(rate_lbl, sizeof(rate_lbl), "mix[%.1f..%.1fb,avg=%.2fb]", rb_min_r2 * 0.5, rb_max_r2 * 0.5, tensor_avg_bpw);
            } else {
                snprintf(rate_lbl, sizeof(rate_lbl), "%.1fb", m.rate_x2 * 0.5);
            }
            if (orig_r != m.R || orig_c != m.C) {
                printf("  %-52s [%6u, %5u] (pad %ux%u) %s%s%s SNR=%5.2f dB xxh=0x%016llx\n",
                       tname.c_str(), orig_r, orig_c, m.R, m.C, rate_lbl, eq_tag, a8_tag, m.snr_db,
                       (unsigned long long)m.weight_xxh64);
            } else {
                printf("  %-52s [%6u, %5u] %s%s%s SNR=%5.2f dB xxh=0x%016llx\n",
                       tname.c_str(), m.R, m.C, rate_lbl, eq_tag, a8_tag, m.snr_db,
                       (unsigned long long)m.weight_xxh64);
            }
        }
    }
    fclose(f);

    double bpw = params_total
        ? (double)(h.total_weight_words * 32ULL + h.total_scale_halfs * 16ULL + unique_susv_halfs * 16ULL) / (double)params_total
        : 0.0;
    printf("OK   %-42s TFP6 v%u | %3u tensors | %6.3f GiB | %.3f bpw |",
           path.c_str(), h.version, h.num_tensors, (double)sz / (double)(1ULL << 30), bpw);
    for (uint32_t r2 = 3u; r2 <= 12u; ++r2) {
        if (rate_cnt[r2]) {
            printf(" %.1fb:%llu(%.2fdB)", r2 * 0.5, (unsigned long long)rate_cnt[r2], rate_snr[r2] / rate_cnt[r2]);
        }
    }
    if (mixed_cnt) {
        printf(" mix:%llu(%.2fdB)", (unsigned long long)mixed_cnt, mixed_snr / mixed_cnt);
    }
    if (any_a8) printf(" [A8]");
    printf(" [XXH64 verified]\n");
    return true;
}

static bool inspect_file(const std::string& path, bool verbose, std::unordered_set<std::string>* seen_names) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL %s: cannot open\n", path.c_str()); return false; }
    uint32_t magic = 0;
    size_t n = fread(&magic, 4, 1, f);
    fclose(f);
    if (n != 1) { fprintf(stderr, "FAIL %s: empty file\n", path.c_str()); return false; }
    if (magic == MAGIC_PWV3) return inspect_tables(path);
    if (magic == MAGIC_PWV4) return inspect_pwv4(path);
    if (magic == tfq5::MAGIC_PWV5) return inspect_pwv5(path);
    if (magic == MAGIC_TFPN) return inspect_tfpn(path, verbose, seen_names);
    if (magic == MAGIC_TFPW) return inspect_tfpw(path);
    if (magic == MAGIC_TFP4) return inspect_tfp4(path, verbose, seen_names);
    if (magic == tfq5::MAGIC_TFP5) return inspect_tfp5(path, verbose, seen_names);
    if (magic == tfq6::MAGIC_TFP6) return inspect_tfp6(path, verbose, seen_names);
    fprintf(stderr, "FAIL %s: unknown magic 0x%08x\n", path.c_str(), magic);
    return false;
}

int main(int argc, char** argv) {
    bool verbose = false;
    std::vector<std::string> targets;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-v" || a == "--verbose") verbose = true;
        else if (a == "-h" || a == "--help") { targets.clear(); break; }
        else targets.push_back(a);
    }
    if (targets.empty()) {
        fprintf(stderr, "Usage: %s [-v|--verbose] <shard.tffpw | shard.tffp4 | shard.tffp5 | shard.tffp6 | pw_v*_tables.bin | checkpoint_dir> [...]\n", argv[0]);
        return 1;
    }
    bool all_ok = true;
    for (const auto& t : targets) {
        if (is_dir(t)) {
            DIR* d = opendir(t.c_str());
            if (!d) { fprintf(stderr, "FAIL %s: cannot open dir\n", t.c_str()); return 1; }
            std::vector<std::string> files;
            while (auto* ent = readdir(d)) {
                std::string nm = ent->d_name;
                if (nm == "pw_v3_tables.bin" || nm == "pw_v4_e8p_tables.bin" || nm == "pw_v5_tables.bin" ||
                    (nm.size() > 6 && (nm.substr(nm.size() - 6) == ".tffpw" ||
                                       nm.substr(nm.size() - 6) == ".tffp4" ||
                                       nm.substr(nm.size() - 6) == ".tffp5" ||
                                       nm.substr(nm.size() - 6) == ".tffp6"))) {
                    files.push_back(t + "/" + nm);
                }
            }
            closedir(d);
            std::sort(files.begin(), files.end());
            if (files.empty()) {
                fprintf(stderr, "FAIL %s: no TFQ3/TFQ4/TFQ5/TFQ6 table or shard files found\n", t.c_str());
                return 1;
            }
            std::unordered_set<std::string> dir_seen;
            for (const auto& fp : files) {
                size_t sl = fp.find_last_of('/');
                std::string base = (sl == std::string::npos) ? fp : fp.substr(sl + 1);
                bool is_moe_layer_shard = (base.rfind("moe_L", 0) == 0 && base.size() > 6 &&
                                           (base.substr(base.size() - 6) == ".tffp5" ||
                                            base.substr(base.size() - 6) == ".tffp6"));
                all_ok &= inspect_file(fp, verbose, is_moe_layer_shard ? nullptr : &dir_seen);
            }
        } else {
            all_ok &= inspect_file(t, verbose, nullptr);
        }
    }
    return all_ok ? 0 : 1;
}
