// ============================================================================
// TFQ (TFP6, Zero-LUT Pure-ALU Decorrelated IH-4 Trellis, 1.5..6.0 bpw)
// Model-Agnostic Apple Silicon Metal GPU Converter
//
// 100% SHA-256 byte-identical .tffp6 shards with CUDA & AMD ROCm/HIP!
// Zero external table file (eliminates pw_v5_tables.bin).
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>
#include "tfq6_common.hpp"

namespace fs = std::filesystem;
using namespace tfq6_conv;

struct Tfq6MatParams   { uint32_t R, C; };
struct Tfq6ScaleParams { uint32_t n_blocks; };
struct Tfq6EncParams {
    uint32_t n_tiles, keep, use_hcol, write_q;
    float unit, inv_unit, unit_sq;
    uint32_t pad0;
};

static std::string default_metallib(const char* name) {
    uint32_t sz = 0; _NSGetExecutablePath(nullptr, &sz);
    std::string exe(sz, '\0');
    if (_NSGetExecutablePath(&exe[0], &sz) == 0) {
        size_t sl = exe.find_last_of('/');
        if (sl != std::string::npos) return exe.substr(0, sl + 1) + name;
    }
    return name;
}

static size_t tfq6_bp_bytes_per_tile(uint32_t quality_mode, uint32_t min_r2, uint32_t max_r2) {
    if (quality_mode != 0u) return 64ull * 128ull * sizeof(uint32_t);
    bool has_ks6 = false;
    for (uint32_t r = min_r2; r <= max_r2; ++r) {
        if ((r & 1u) != 0u) has_ks6 = true;
    }
    return 63ull * (has_ks6 ? 4096ull : 1024ull);
}

static std::string dense_su_group_key(const std::string& tfp6_name) {
    auto ends_with = [](const std::string& s, const char* suf) {
        size_t sl = std::strlen(suf);
        return s.size() > sl && s.compare(s.size() - sl, sl, suf) == 0;
    };
    for (const char* suf : {".q_proj", ".k_proj", ".v_proj"}) {
        if (ends_with(tfp6_name, suf)) return tfp6_name.substr(0, tfp6_name.size() - std::strlen(suf)) + ".qkv";
    }
    for (const char* suf : {".gate_proj", ".up_proj", ".gate", ".up"}) {
        if (ends_with(tfp6_name, suf)) return tfp6_name.substr(0, tfp6_name.size() - std::strlen(suf)) + ".gu";
    }
    return "";
}

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: tfq6-convert --input DIR_OR_FILE --output DIR\n"
        "                    [--bits 1.5|2|2.5|3|3.5|4|4.5|5|5.5|6]\n"
        "                    [--quality exact|fast|turbo]\n"
        "                    [--eq none|signs|sinkhorn] [--hessian-dir DIR] [--damp 0.01]\n"
        "                    [--rate-plan JSON] [--target-bpw F] [--target-gib F]\n"
        "                    [--mixed-rowblk] [--min-bits 1.5] [--max-bits 6.0]\n"
        "                    [--polish | --no-polish] [--polish-su | --no-polish-su]\n"
        "                    [--share-su-groups] [--a8] [--kv4 | --kvt BPW]\n"
        "                    [--head-bits 0|1.5..6] [--max-shard-gib 3.4]\n"
        "                    [--quantize-embed] [--quantize-vision] [--quantize-drafter]\n"
        "                    [--max-tensors N] [--dry-run]\n");
}

int main(int argc, char** argv) {
    @autoreleasepool {
        tfq_generic::GenericOptions opt;
        opt.default_bits = 3;
        opt.head_bits = 0;
        uint32_t rate_x2 = 6u; // 3.0 bpw default
        uint32_t min_rate_x2 = 3u, max_rate_x2 = 12u;
        double target_bpw = 0.0, target_gib = 0.0;
        bool mixed_rowblk = false;
        std::string rate_plan_path;
        int polish_opt = -1;
        int polish_su_opt = -1;
        bool share_su_groups = false;
        bool flag_a8 = false;
        bool flag_kv4 = false;
        uint32_t flags_kvt = 0u;
        std::string quality = "exact";
        std::string eq_mode = "signs";
        std::string hessian_dir;
        double damp_frac = 0.01;
        double max_shard_gib = 3.4;
        uint32_t max_tensors = 0u;
        std::string metallib = default_metallib("tfq6-convert.metallib");

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "--input" || a == "--model" || a == "-m" || a == "-i") && i + 1 < argc) opt.model_dir = argv[++i];
            else if ((a == "--output" || a == "--out" || a == "-o") && i + 1 < argc) opt.out_dir = argv[++i];
            else if (a == "--metallib" && i + 1 < argc) metallib = argv[++i];
            else if (a == "--bits" && i + 1 < argc) {
                std::string bv = argv[++i];
                if (!parse_bits_to_rate_x2(bv, rate_x2)) {
                    fprintf(stderr, "tfq6-convert: invalid --bits '%s' (expected 1.5..6.0)\n", bv.c_str());
                    return 2;
                }
            }
            else if (a == "--min-bits" && i + 1 < argc) {
                std::string bv = argv[++i];
                if (!parse_bits_to_rate_x2(bv, min_rate_x2)) {
                    fprintf(stderr, "tfq6-convert: invalid --min-bits '%s'\n", bv.c_str());
                    return 2;
                }
            }
            else if (a == "--max-bits" && i + 1 < argc) {
                std::string bv = argv[++i];
                if (!parse_bits_to_rate_x2(bv, max_rate_x2)) {
                    fprintf(stderr, "tfq6-convert: invalid --max-bits '%s'\n", bv.c_str());
                    return 2;
                }
            }
            else if (a == "--target-bpw" && i + 1 < argc) target_bpw = std::stod(argv[++i]);
            else if (a == "--target-gib" && i + 1 < argc) target_gib = std::stod(argv[++i]);
            else if (a == "--mixed-rowblk") mixed_rowblk = true;
            else if (a == "--rate-plan" && i + 1 < argc) rate_plan_path = argv[++i];
            else if (a == "--polish") polish_opt = 1;
            else if (a == "--no-polish") polish_opt = 0;
            else if (a == "--polish-su") polish_su_opt = 1;
            else if (a == "--no-polish-su") polish_su_opt = 0;
            else if (a == "--share-su-groups") share_su_groups = true;
            else if (a == "--a8") flag_a8 = true;
            else if (a == "--kv4") flag_kv4 = true;
            else if (a == "--kvt" && i + 1 < argc) flags_kvt = tfq6::kvt_flags(atof(argv[++i]));
            else if (a == "--quality" && i + 1 < argc) {
                quality = argv[++i];
                if (quality != "exact" && quality != "fast" && quality != "turbo") {
                    fprintf(stderr, "tfq6-convert: invalid --quality '%s' (expected exact|fast|turbo)\n", quality.c_str());
                    return 2;
                }
            }
            else if (a == "--eq" && i + 1 < argc) {
                eq_mode = argv[++i];
                if (eq_mode != "none" && eq_mode != "signs" && eq_mode != "sinkhorn") {
                    fprintf(stderr, "tfq6-convert: invalid --eq '%s' (expected none|signs|sinkhorn)\n", eq_mode.c_str());
                    return 2;
                }
            }
            else if ((a == "--hessian-dir" || a == "--hessians" || a == "--hessian") && i + 1 < argc) hessian_dir = argv[++i];
            else if (a == "--damp" && i + 1 < argc) damp_frac = std::stod(argv[++i]);
            else if (a == "--head-bits" && i + 1 < argc) {
                std::string hv = argv[++i];
                if (hv == "0") opt.head_bits = 0u;
                else {
                    uint32_t hr = 0u;
                    if (!parse_bits_to_rate_x2(hv, hr)) {
                        fprintf(stderr, "tfq6-convert: invalid --head-bits '%s'\n", hv.c_str());
                        return 2;
                    }
                    opt.head_bits = hr;
                }
            }
            else if (a == "--max-shard-gib" && i + 1 < argc) max_shard_gib = std::stod(argv[++i]);
            else if (a == "--max-tensors" && i + 1 < argc) max_tensors = (uint32_t)std::stoul(argv[++i]);
            else if (a == "--quantize-embed") opt.quantize_embed = true;
            else if (a == "--quantize-vision") opt.quantize_vision = true;
            else if (a == "--quantize-drafter") opt.quantize_drafter = true;
            else if (a == "--dry-run") opt.dry_run = true;
            else if (a == "-h" || a == "--help") { print_usage(stdout); return 0; }
            else {
                fprintf(stderr, "tfq6-convert: unknown argument '%s'\n", a.c_str());
                print_usage(stderr);
                return 2;
            }
        }
        if (opt.model_dir.empty() || opt.out_dir.empty()) { print_usage(stderr); return 2; }
        if (min_rate_x2 > max_rate_x2) {
            fprintf(stderr, "tfq6-convert: --min-bits exceeds --max-bits\n");
            return 2;
        }

        const bool has_su_sv = (eq_mode != "none");
        const uint32_t qual_mode = (quality == "exact") ? 0u : ((quality == "fast") ? 1u : 2u);
        const uint32_t beam_keep = (qual_mode == 1u) ? 128u : 64u;
        const uint32_t hdr_flags = (flag_a8 ? tfq6::FLAG_A8_HADAMARD : 0u) | (flag_kv4 ? tfq6::FLAG_KV4 : 0u) | flags_kvt;
        if (!tfq6::valid_hdr_flags(hdr_flags)) {
            fprintf(stderr, "--kvt takes 1.5 to 6.0 in steps of 0.5, and not with --kv4\n");
            return 2;
        }
        const uint64_t max_shard_bytes = (uint64_t)std::max(1.0 * (double)(1ULL << 20), max_shard_gib * (double)(1ULL << 30));

        tfq_generic::SafetensorsDir st;
        init_safetensors_input(st, opt.model_dir);
        opt.model_dir = st.dir;

        auto plan = tfq_generic::build_plan(st, opt);
        if (plan.jobs.empty()) {
            fprintf(stderr, "No quantizable 2D float tensors found\n");
            return 1;
        }
        if (max_tensors > 0u && plan.jobs.size() > max_tensors) {
            for (size_t i = max_tensors; i < plan.jobs.size(); ++i) {
                plan.residual_names.push_back(plan.jobs[i].weight_name);
                plan.residual_bytes += st.tensors.at(plan.jobs[i].weight_name).len;
            }
            plan.jobs.resize(max_tensors);
        }
        for (auto& j : plan.jobs) j.tfpn_name = make_tfp6_name(j.weight_name);

        HessianStore hstore;
        if (!hessian_dir.empty()) hstore.init(hessian_dir);

        const bool do_polish = (polish_opt == 1) || (polish_opt == -1 && (eq_mode == "sinkhorn" || hstore.loaded));
        const bool do_polish_su = (polish_su_opt == 1) || (polish_su_opt < 0 && do_polish && hstore.loaded && has_su_sv);

        std::vector<TensorRateSpec> rate_specs(plan.jobs.size());
        RatePlan rplan;
        if (!rate_plan_path.empty()) {
            rplan = load_rate_plan_json(rate_plan_path);
            for (size_t i = 0; i < plan.jobs.size(); ++i) {
                const auto& j = plan.jobs[i];
                const RatePlanEntry* e = rplan.lookup(j.weight_name, j.tfpn_name);
                if (e != nullptr) {
                    if (e->mixed_rowblk || (!e->rowblk_rates.empty() && e->rate_x2 == 0u)) {
                        rate_specs[i] = TensorRateSpec::make_mixed(j.pad_R, j.pad_C, e->rowblk_rates, e->mixed_rowblk);
                    } else if (tfq6::valid_rate_x2(e->rate_x2)) {
                        rate_specs[i] = TensorRateSpec::make_uniform(j.pad_R, j.pad_C, e->rate_x2);
                    } else {
                        rate_specs[i] = TensorRateSpec::make_uniform(j.pad_R, j.pad_C, rate_x2);
                    }
                } else {
                    rate_specs[i] = TensorRateSpec::make_uniform(j.pad_R, j.pad_C, rate_x2);
                }
            }
        } else if (target_bpw > 0.0 || target_gib > 0.0) {
            auto ks = solve_tfq6_knapsack(
                st, plan.jobs, hstore, has_su_sv, mixed_rowblk, target_bpw, target_gib,
                min_rate_x2, max_rate_x2, rate_specs
            );
            printf("TFQ6 Knapsack (%s, hessian=%s): achieved=%.4f bpw, proxy distortion -%.2f%% vs uniform\n",
                   mixed_rowblk ? "rowblk128" : "tensor",
                   ks.hessian_used ? "yes" : "no",
                   ks.achieved_bpw, ks.dist_reduction_pct);
        } else {
            for (size_t i = 0; i < plan.jobs.size(); ++i) {
                uint32_t r2_use = rate_x2;
                if (opt.head_bits > 0u && plan.jobs[i].weight_name.find("lm_head") != std::string::npos) {
                    r2_use = opt.head_bits;
                }
                rate_specs[i] = TensorRateSpec::make_uniform(plan.jobs[i].pad_R, plan.jobs[i].pad_C, r2_use);
            }
        }

        uint64_t est_bytes = 0;
        uint32_t min_r2_used = 12u, max_r2_used = 3u;
        uint64_t tot_pad_elems = 0;
        double weighted_bpw_sum = 0.0;
        size_t n_mixed_tensors = 0;
        for (size_t i = 0; i < plan.jobs.size(); ++i) {
            auto& j = plan.jobs[i];
            const auto& sp = rate_specs[i];
            j.bits = sp.mixed_rowblk ? 0u : sp.uniform_rate_x2;
            est_bytes += tfp6_tensor_est_bytes(j.pad_R, j.pad_C, sp, has_su_sv);
            if (sp.mixed_rowblk) ++n_mixed_tensors;
            for (uint8_t r : sp.rowblk_rates) {
                min_r2_used = std::min(min_r2_used, (uint32_t)r);
                max_r2_used = std::max(max_r2_used, (uint32_t)r);
            }
            uint64_t pe = (uint64_t)j.pad_R * (uint64_t)j.pad_C;
            tot_pad_elems += pe;
            weighted_bpw_sum += sp.avg_bpw() * (double)pe;
        }
        double mean_bpw = (tot_pad_elems > 0) ? (weighted_bpw_sum / (double)tot_pad_elems) : (rate_x2 * 0.5);
        plan.tfq_bytes = est_bytes;
        auto shards = partition_tfq6_shards(plan.jobs, rate_specs, has_su_sv, max_shard_bytes);

        printf("TFQ6 Metal (avg %.2f bpw, range %.1f..%.1f, mixed=%zu/%zu, quality=%s, eq=%s%s%s%s%s) Plan: %zu tensor(s) (%.3f GiB across %zu shard(s)) + %zu residual (%.3f GiB)\n",
               mean_bpw, min_r2_used * 0.5, max_r2_used * 0.5, n_mixed_tensors, plan.jobs.size(),
               quality.c_str(), eq_mode.c_str(),
               hstore.loaded ? ", LDLQ-H" : "",
               do_polish ? ", polish2" : "",
               share_su_groups ? ", share-su" : "",
               flag_a8 ? ", A8" : "",
               plan.jobs.size(), est_bytes / (double)(1ULL << 30), shards.size(),
               plan.residual_names.size(), plan.residual_bytes / (double)(1ULL << 30));
        if (opt.dry_run) return 0;

        auto t_start = std::chrono::steady_clock::now();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Apple Metal device\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]] error:&err];
        if (!lib) {
            fprintf(stderr, "metallib error (%s): %s\n", metallib.c_str(), [[err localizedDescription] UTF8String]);
            return 1;
        }
        auto mk = [&](const char* nm) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing Metal kernel %s\n", nm); std::exit(1); }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { fprintf(stderr, "PSO error %s: %s\n", nm, [[err localizedDescription] UTF8String]); std::exit(1); }
            return pso;
        };
        id<MTLComputePipelineState> p_rfwht   = mk("tfq6_row_fwht");
        id<MTLComputePipelineState> p_cfwht   = mk("tfq6_col_fwht_ss");
        id<MTLComputePipelineState> p_fsc     = mk("tfq6_finalize_scales");
        id<MTLComputePipelineState> p_extract = mk("tfq6_extract_tiles");
        id<MTLComputePipelineState> p_enc[13] = {};
        for (uint32_t r2 = min_r2_used; r2 <= max_r2_used; ++r2) {
            char kname[64];
            snprintf(kname, sizeof(kname), (qual_mode == 0u) ? "tfq6_vit18_r%u" : "tfq6_beam18_r%u", r2);
            p_enc[r2] = mk(kname);
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        fs::create_directories(opt.out_dir);

        uint32_t max_pad_C = 128u, max_pad_R = 128u;
        for (const auto& j : plan.jobs) {
            max_pad_C = std::max(max_pad_C, j.pad_C);
            max_pad_R = std::max(max_pad_R, j.pad_R);
        }
        const uint32_t MAX_CHUNK_R = std::min(4096u, max_pad_R);
        const size_t MAX_ELEMS = (size_t)MAX_CHUNK_R * max_pad_C;
        const size_t MAX_BLK   = (size_t)(MAX_CHUNK_R / 128u) * (max_pad_C / 128u);
        const size_t MAX_TILES = MAX_BLK * 64ull;

        const uint32_t max_tw = tfq6::tile_u32_words(max_r2_used);
        const size_t max_per_tile_bp = tfq6_bp_bytes_per_tile(qual_mode, min_r2_used, max_r2_used);
        const size_t bp_cap = std::min<size_t>(512ull << 20, MAX_TILES * max_per_tile_bp);
        const uint32_t vit_batch = (uint32_t)std::max<size_t>(1ull, std::min<size_t>(MAX_TILES, bp_cap / max_per_tile_bp));
        const size_t max_hcol_tiles = std::max<size_t>(vit_batch, MAX_CHUNK_R / 16u);

        id<MTLBuffer> b_in    = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tmp   = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_rot   = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ss    = [dev newBufferWithLength:MAX_BLK * 128ull * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_sc    = [dev newBufferWithLength:MAX_BLK * 2ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tiles = [dev newBufferWithLength:MAX_TILES * 256ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hcol  = [dev newBufferWithLength:max_hcol_tiles * 16ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bp    = [dev newBufferWithLength:(size_t)vit_batch * max_per_tile_bp options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_wout  = [dev newBufferWithLength:(size_t)vit_batch * max_tw * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_qout  = [dev newBufferWithLength:(size_t)vit_batch * 256ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_stats = [dev newBufferWithLength:(size_t)vit_batch * 3ull * 4ull options:MTLResourceStorageModeShared];

        auto run_encode_batch = [&](uint32_t r2_cur, uint32_t n_tiles, uint32_t tile_off_elems, uint32_t hcol_off_elems, bool use_hcol, bool write_q) {
            const float unit = tfq6::rate_params(r2_cur).unit;
            Tfq6EncParams ep{n_tiles, beam_keep, use_hcol ? 1u : 0u, write_q ? 1u : 0u, unit, 1.0f / unit, unit * unit, 0u};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_enc[r2_cur]];
                [enc setBuffer:b_tiles offset:(size_t)tile_off_elems * 4ull atIndex:0];
                [enc setBuffer:b_hcol  offset:(size_t)hcol_off_elems * 4ull atIndex:1];
                [enc setBuffer:b_bp    offset:0 atIndex:2];
                [enc setBuffer:b_wout  offset:0 atIndex:3];
                [enc setBuffer:b_qout  offset:0 atIndex:4];
                [enc setBuffer:b_stats offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        };

        std::vector<float> host_chunk, orig_chunk;
        std::vector<std::string> shard_names;
        double snr_sum = 0.0;
        uint64_t total_written = 0;
        PolishStats global_polish{};

        for (size_t si = 0; si < shards.size(); ++si) {
            const auto& idxs = shards[si];
            std::vector<tfq6::Tfp6TensorMeta> metas;
            metas.reserve(idxs.size());
            std::vector<uint16_t> all_scales;
            std::vector<uint16_t> all_su_sv;
            std::vector<uint32_t> all_words;
            std::vector<uint8_t> all_block_meta;
            std::vector<uint64_t> rel_bmeta_offs;
            rel_bmeta_offs.reserve(idxs.size());

            std::map<std::string, uint32_t> grp_su_off;
            std::map<std::string, std::vector<size_t>> grp_meta_idxs;
            std::vector<std::vector<float>> shard_W_full;
            std::vector<std::vector<float>> shard_sv_f32;
            std::vector<std::vector<uint16_t>> shard_sv_f16;
            std::vector<std::vector<double>> shard_H_raw;
            std::vector<bool> shard_has_H;
            if (share_su_groups && has_su_sv) {
                shard_W_full.resize(idxs.size());
                shard_sv_f32.resize(idxs.size());
                shard_sv_f16.resize(idxs.size());
                shard_H_raw.resize(idxs.size());
                shard_has_H.assign(idxs.size(), false);
            }

            for (size_t loc_i = 0; loc_i < idxs.size(); ++loc_i) {
                size_t ji = idxs[loc_i];
                auto& j = plan.jobs[ji];
                const auto& spec = rate_specs[ji];
                const uint32_t R = j.pad_R, C = j.pad_C;
                const uint32_t n_br_tot = R / 128u;
                const uint32_t n_bc = C / 128u;
                const uint32_t n_sc_tot = n_br_tot * n_bc;
                const uint64_t n_w_tot = spec.total_words;

                std::string gkey = (share_su_groups && has_su_sv) ? dense_su_group_key(j.tfpn_name) : "";
                std::vector<uint16_t> su_f16, sv_f16;
                std::vector<float> su_f32, sv_f32;
                if (!gkey.empty() && eq_mode == "signs") {
                    compute_equilibration(st, j, "signs", MAX_CHUNK_R, su_f16, sv_f16, su_f32, sv_f32);
                } else if (!gkey.empty() && grp_su_off.count(gkey)) {
                    compute_equilibration(st, j, eq_mode, MAX_CHUNK_R, su_f16, sv_f16, su_f32, sv_f32);
                    uint32_t existing_off = grp_su_off[gkey];
                    su_f16.assign(all_su_sv.begin() + existing_off, all_su_sv.begin() + existing_off + C);
                    for (uint32_t c = 0; c < C; ++c) su_f32[c] = tfq6::f16_bits_to_f32(su_f16[c]);
                } else {
                    compute_equilibration(st, j, eq_mode, MAX_CHUNK_R, su_f16, sv_f16, su_f32, sv_f32);
                }

                tfq6::Tfp6TensorMeta m{};
                std::strncpy(m.name, j.tfpn_name.c_str(), sizeof(m.name) - 1);
                m.R          = R;
                m.C          = C;
                m.orig_R     = j.orig_R;
                m.orig_C     = j.orig_C;
                m.rate_x2    = spec.mixed_rowblk ? 0u : spec.uniform_rate_x2;
                m.flags      = (has_su_sv ? (tfq6::FLAG_HAS_SU | tfq6::FLAG_HAS_SV) : 0u)
                             | (spec.mixed_rowblk ? tfq6::FLAG_PER_ROWBLK_RATE : 0u)
                             | (flag_a8 ? tfq6::FLAG_A8_HADAMARD : 0u);
                m.sc_off     = (uint32_t)all_scales.size();
                if (has_su_sv) {
                    if (!gkey.empty() && grp_su_off.count(gkey)) {
                        m.su_off = grp_su_off[gkey];
                    } else {
                        m.su_off = (uint32_t)all_su_sv.size();
                        all_su_sv.insert(all_su_sv.end(), su_f16.begin(), su_f16.end());
                        if (!gkey.empty()) grp_su_off[gkey] = m.su_off;
                    }
                    m.sv_off = (uint32_t)all_su_sv.size();
                    all_su_sv.insert(all_su_sv.end(), sv_f16.begin(), sv_f16.end());
                } else {
                    m.su_off = tfq6::NO_VEC;
                    m.sv_off = tfq6::NO_VEC;
                }
                m.word_off   = (uint64_t)all_words.size();
                m.word_count = n_w_tot;
                m.block_meta_off = 0ull;

                if (spec.mixed_rowblk) {
                    uint64_t rel_off = (uint64_t)all_block_meta.size();
                    uint64_t bm_bytes = tfq6::rowblk_meta_bytes(n_br_tot);
                    all_block_meta.resize(all_block_meta.size() + (size_t)bm_bytes, 0u);
                    tfq6::write_rowblk_meta(spec.rowblk_rates.data(), n_br_tot, n_bc, &all_block_meta[(size_t)rel_off]);
                    rel_bmeta_offs.push_back(rel_off);
                } else {
                    rel_bmeta_offs.push_back(UINT64_MAX);
                }

                all_scales.resize(all_scales.size() + n_sc_tot, 0u);
                all_words.resize(all_words.size() + n_w_tot, 0u);

                PreparedHessian ph;
                bool use_ldlq = false;
                if (hstore.loaded) {
                    std::string hkey = hstore.resolve_key(j.weight_name);
                    std::vector<double> H_raw;
                    if (!hkey.empty() && hstore.load_matrix(hkey, j.orig_C, C, H_raw)) {
                        prepare_rotated_hessian(H_raw, su_f32, C, ph, damp_frac);
                        use_ldlq = true;
                    }
                }

                double tot_sig = 0.0, tot_err = 0.0;
                PolishStats t_polish{};
                const bool need_full_W = do_polish_su && use_ldlq && has_su_sv;
                std::vector<float> W_full;
                if (need_full_W) W_full.resize((size_t)R * C);

                for (uint32_t r0 = 0; r0 < R; r0 += MAX_CHUNK_R) {
                    const uint32_t rc = std::min(MAX_CHUNK_R, R - r0);
                    const uint32_t n_br = rc / 128u;
                    const uint32_t n_blk = n_br * n_bc;
                    const uint32_t br_base = r0 / 128u;

                    tfq_generic::decode_chunk_to_f32(st, j, r0, rc, host_chunk);
                    if (need_full_W) {
                        std::memcpy(&W_full[(size_t)r0 * C], host_chunk.data(), host_chunk.size() * sizeof(float));
                    }
                    if (do_polish) orig_chunk = host_chunk;
                    if (has_su_sv) {
                        for (uint32_t r = 0; r < rc; ++r) {
                            double sv = (double)sv_f32[r0 + r];
                            float* row = host_chunk.data() + (size_t)r * C;
                            for (uint32_t c = 0; c < C; ++c) {
                                row[c] = (float)((double)row[c] / (sv * (double)su_f32[c]));
                            }
                        }
                    }
                    std::memcpy([b_in contents], host_chunk.data(), host_chunk.size() * sizeof(float));

                    Tfq6MatParams mp{rc, C};
                    Tfq6ScaleParams sp{n_blk};
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_rfwht];
                        [enc setBuffer:b_in offset:0 atIndex:0]; [enc setBuffer:b_tmp offset:0 atIndex:1];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_bc, rc, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:p_cfwht];
                        [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBuffer:b_rot offset:0 atIndex:1];
                        [enc setBuffer:b_ss offset:0 atIndex:2];  [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(C, n_br, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:p_fsc];
                        [enc setBuffer:b_ss offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        if (!use_ldlq && !spec.mixed_rowblk) {
                            [enc setComputePipelineState:p_extract];
                            [enc setBuffer:b_rot offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
                            [enc setBuffer:b_tiles offset:0 atIndex:2];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(n_blk * 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }

                    std::vector<uint16_t> sc_init(n_blk);
                    std::memcpy(sc_init.data(), [b_sc contents], (size_t)n_blk * sizeof(uint16_t));

                    if (!use_ldlq) {
                        if (!spec.mixed_rowblk) {
                            const uint32_t r2 = spec.uniform_rate_x2;
                            const uint32_t tw = tfq6::tile_u32_words(r2);
                            const uint32_t total_tiles = n_blk * 64u;
                            std::vector<float> all_stats((size_t)total_tiles * 3ull);
                            for (uint32_t t0 = 0; t0 < total_tiles; t0 += vit_batch) {
                                uint32_t nt = std::min(vit_batch, total_tiles - t0);
                                run_encode_batch(r2, nt, t0 * 256u, 0u, false, false);
                                uint64_t dst_w = m.word_off + ((uint64_t)br_base * n_bc * 64ull + t0) * tw;
                                std::memcpy(&all_words[dst_w], [b_wout contents], (size_t)nt * tw * sizeof(uint32_t));
                                std::memcpy(&all_stats[(size_t)t0 * 3ull], [b_stats contents], (size_t)nt * 3ull * sizeof(float));
                            }
                            for (uint32_t bi = 0; bi < n_blk; ++bi) {
                                float s_init = tfq6::f16_bits_to_f32(sc_init[bi]);
                                double sum_xx = 0.0, sum_xq = 0.0, sum_qq = 0.0;
                                for (uint32_t t = 0; t < 64u; ++t) {
                                    size_t off = ((size_t)bi * 64ull + t) * 3ull;
                                    sum_xx += (double)all_stats[off + 0];
                                    sum_xq += (double)all_stats[off + 1];
                                    sum_qq += (double)all_stats[off + 2];
                                }
                                uint16_t sc_fin_u16 = sc_init[bi];
                                if (s_init > 0.0f && sum_qq > 1e-18 && sum_xq > 0.0) {
                                    double s_opt = (double)s_init * (sum_xq / sum_qq);
                                    if (std::isfinite(s_opt) && s_opt > 0.0) {
                                        sc_fin_u16 = tfq6::f32_to_f16_bits((float)std::min(s_opt, 65504.0));
                                    }
                                }
                                all_scales[m.sc_off + (size_t)br_base * n_bc + bi] = sc_fin_u16;
                                double si = (double)s_init;
                                double sf = (double)tfq6::f16_bits_to_f32(sc_fin_u16);
                                tot_sig += si * si * sum_xx;
                                tot_err += std::max(si * si * sum_xx - 2.0 * si * sf * sum_xq + sf * sf * sum_qq, 0.0);
                            }
                        } else {
                            const uint32_t rb_tiles = n_bc * 64u;
                            std::vector<float> rb_stats((size_t)rb_tiles * 3ull);
                            for (uint32_t br = 0; br < n_br; ++br) {
                                const uint32_t br_glob = br_base + br;
                                const uint32_t r2 = (uint32_t)spec.rowblk_rates[br_glob];
                                const uint32_t tw = tfq6::tile_u32_words(r2);
                                Tfq6MatParams mp_rb{128u, C};
                                @autoreleasepool {
                                    id<MTLCommandBuffer> cb = [q commandBuffer];
                                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                    [enc setComputePipelineState:p_extract];
                                    [enc setBuffer:b_rot offset:(size_t)br * 128ull * C * 4ull atIndex:0];
                                    [enc setBuffer:b_sc  offset:(size_t)br * n_bc * 2ull atIndex:1];
                                    [enc setBuffer:b_tiles offset:0 atIndex:2];
                                    [enc setBytes:&mp_rb length:sizeof(mp_rb) atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake(rb_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [enc endEncoding];
                                    [cb commit];
                                    [cb waitUntilCompleted];
                                }
                                const uint64_t rb_w_base = m.word_off + spec.rowblk_word_offs[br_glob];
                                for (uint32_t t0 = 0; t0 < rb_tiles; t0 += vit_batch) {
                                    uint32_t nt = std::min(vit_batch, rb_tiles - t0);
                                    run_encode_batch(r2, nt, t0 * 256u, 0u, false, false);
                                    std::memcpy(&all_words[rb_w_base + (uint64_t)t0 * tw], [b_wout contents], (size_t)nt * tw * sizeof(uint32_t));
                                    std::memcpy(&rb_stats[(size_t)t0 * 3ull], [b_stats contents], (size_t)nt * 3ull * sizeof(float));
                                }
                                for (uint32_t bc = 0; bc < n_bc; ++bc) {
                                    float s_init = tfq6::f16_bits_to_f32(sc_init[(size_t)br * n_bc + bc]);
                                    double sum_xx = 0.0, sum_xq = 0.0, sum_qq = 0.0;
                                    for (uint32_t t = 0; t < 64u; ++t) {
                                        size_t off = ((size_t)bc * 64ull + t) * 3ull;
                                        sum_xx += (double)rb_stats[off + 0];
                                        sum_xq += (double)rb_stats[off + 1];
                                        sum_qq += (double)rb_stats[off + 2];
                                    }
                                    uint16_t sc_fin_u16 = sc_init[(size_t)br * n_bc + bc];
                                    if (s_init > 0.0f && sum_qq > 1e-18 && sum_xq > 0.0) {
                                        double s_opt = (double)s_init * (sum_xq / sum_qq);
                                        if (std::isfinite(s_opt) && s_opt > 0.0) {
                                            sc_fin_u16 = tfq6::f32_to_f16_bits((float)std::min(s_opt, 65504.0));
                                        }
                                    }
                                    all_scales[m.sc_off + (size_t)br_glob * n_bc + bc] = sc_fin_u16;
                                    double si = (double)s_init;
                                    double sf = (double)tfq6::f16_bits_to_f32(sc_fin_u16);
                                    tot_sig += si * si * sum_xx;
                                    tot_err += std::max(si * si * sum_xx - 2.0 * si * sf * sum_xq + sf * sf * sum_qq, 0.0);
                                }
                            }
                        }
                    } else {
                        std::vector<uint32_t> active_rates;
                        std::vector<uint32_t> rate_brs[13];
                        for (uint32_t br = 0; br < n_br; ++br) {
                            uint32_t r2 = (uint32_t)spec.rowblk_rates[br_base + br];
                            if (rate_brs[r2].empty()) active_rates.push_back(r2);
                            rate_brs[r2].push_back(br);
                        }
                        std::sort(active_rates.begin(), active_rates.end());

                        const float* w_rot_orig = (const float*)[b_rot contents];
                        std::vector<float> E((size_t)rc * C, 0.0f);
                        std::vector<float> Q_blk((size_t)rc * 128ull, 0.0f);
                        std::vector<float> EG((size_t)rc * 16ull, 0.0f);
                        std::vector<float> G;
                        float* tiles_ptr = (float*)[b_tiles contents];
                        float* hcol_ptr  = (float*)[b_hcol contents];

                        for (int bc_i = (int)n_bc - 1; bc_i >= 0; --bc_i) {
                            const uint32_t bc = (uint32_t)bc_i;
                            std::fill(Q_blk.begin(), Q_blk.end(), 0.0f);

                            for (int tc8_i = 7; tc8_i >= 0; --tc8_i) {
                                const uint32_t tc8 = (uint32_t)tc8_i;
                                const uint32_t c0 = bc * 128u + tc8 * 16u;
                                const uint32_t rem_c = C - (c0 + 16u);
                                if (rem_c > 0u) {
                                    double inv16[16][16];
                                    invert_lower16(ph.C_chol.data(), C, c0, inv16);
                                    G.assign((size_t)rem_c * 16ull, 0.0f);
                                    for (uint32_t k = 0; k < rem_c; ++k) {
                                        const double* ck = &ph.C_chol[(size_t)(c0 + 16u + k) * C + c0];
                                        for (uint32_t jj = 0; jj < 16u; ++jj) {
                                            double s = 0.0;
                                            for (uint32_t m_i = jj; m_i < 16u; ++m_i) s += ck[m_i] * inv16[m_i][jj];
                                            G[(size_t)k * 16ull + jj] = (float)s;
                                        }
                                    }
                                    ldlq_matmul_EG_f32(E.data(), rc, C, c0, G.data(), EG.data());
                                } else {
                                    std::fill(EG.begin(), EG.end(), 0.0f);
                                }

                                for (uint32_t r2 : active_rates) {
                                    const uint32_t tw = tfq6::tile_u32_words(r2);
                                    const auto& brs = rate_brs[r2];
                                    const uint32_t n_tiles_grp = (uint32_t)brs.size() * 8u;

                                    for (uint32_t gi = 0; gi < n_tiles_grp; ++gi) {
                                        uint32_t br = brs[gi / 8u];
                                        uint32_t tr8 = gi % 8u;
                                        uint32_t bi = br * n_bc + bc;
                                        float sc = tfq6::f16_bits_to_f32(sc_init[bi]);
                                        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

                                        for (uint32_t rr = 0; rr < 16u; ++rr) {
                                            uint32_t r = (br * 8u + tr8) * 16u + rr;
                                            const float* wrow = w_rot_orig + (size_t)r * C + c0;
                                            const float* egrow = &EG[(size_t)r * 16ull];
                                            float* tdst = tiles_ptr + (size_t)gi * 256ull + rr * 16u;
                                            for (uint32_t cc = 0; cc < 16u; ++cc) tdst[cc] = (wrow[cc] + egrow[cc]) * inv_sc;
                                        }
                                        for (uint32_t cc = 0; cc < 16u; ++cc) hcol_ptr[(size_t)gi * 16ull + cc] = ph.h_col[c0 + cc];
                                    }

                                    for (uint32_t t0 = 0; t0 < n_tiles_grp; t0 += vit_batch) {
                                        uint32_t nt = std::min(vit_batch, n_tiles_grp - t0);
                                        run_encode_batch(r2, nt, t0 * 256u, t0 * 16u, true, true);
                                        const uint32_t* wout = (const uint32_t*)[b_wout contents];
                                        const float* qout = (const float*)[b_qout contents];
                                        for (uint32_t dt = 0; dt < nt; ++dt) {
                                            uint32_t gi = t0 + dt;
                                            uint32_t br = brs[gi / 8u];
                                            uint32_t tr8 = gi % 8u;
                                            uint32_t bi = br * n_bc + bc;
                                            float sc = tfq6::f16_bits_to_f32(sc_init[bi]);
                                            uint64_t rb_w_base = m.word_off + spec.rowblk_word_offs[br_base + br];
                                            uint64_t dst_w = rb_w_base + ((uint64_t)bc * 64ull + 8ull * tc8 + tr8) * tw;
                                            std::memcpy(&all_words[dst_w], &wout[(size_t)dt * tw], tw * sizeof(uint32_t));
                                            for (uint32_t rr = 0; rr < 16u; ++rr) {
                                                uint32_t r = (br * 8u + tr8) * 16u + rr;
                                                const float* qsrc = qout + (size_t)dt * 256ull + rr * 16u;
                                                float* qdst = &Q_blk[(size_t)r * 128ull + tc8 * 16u];
                                                float* edst = &E[(size_t)r * C + c0];
                                                const float* wrow = w_rot_orig + (size_t)r * C + c0;
                                                for (uint32_t cc = 0; cc < 16u; ++cc) {
                                                    float qv = qsrc[cc];
                                                    qdst[cc] = qv;
                                                    edst[cc] = wrow[cc] - sc * qv;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            std::vector<uint16_t> chunk_scales(n_blk, 0u);
                            ldlq_refit_block_scales_H_f32(
                                w_rot_orig, Q_blk.data(), E.data(), ph.H_rot_f32.data(),
                                rc, C, bc, sc_init.data(), chunk_scales.data(), tot_sig, tot_err
                            );
                            for (uint32_t br = 0; br < n_br; ++br) {
                                all_scales[m.sc_off + (size_t)(br_base + br) * n_bc + bc] = chunk_scales[(size_t)br * n_bc + bc];
                            }
                        }
                    }

                    if (do_polish) {
                        polish_chunk_2step(
                            orig_chunk.data(), r0, rc, j.orig_R, C, spec,
                            has_su_sv, has_su_sv, su_f32, sv_f16, sv_f32,
                            all_scales, m.sc_off, all_words, m.word_off,
                            use_ldlq ? ph.H_raw.data() : nullptr, t_polish,
                            nullptr, nullptr, use_ldlq ? ph.H_raw_f32.data() : nullptr
                        );
                    }
                }

                if (do_polish && do_polish_su && use_ldlq && has_su_sv && gkey.empty()) {
                    if (polish_su_exact_H(
                            W_full.data(), R, j.orig_R, C, spec, true,
                            su_f16, su_f32, sv_f32,
                            &all_scales[m.sc_off], &all_words[m.word_off], ph.H_raw.data())) {
                        std::memcpy(&all_su_sv[m.su_off], su_f16.data(), su_f16.size() * sizeof(uint16_t));
                        PolishStats ps2{};
                        polish_chunk_2step(
                            W_full.data(), 0u, R, j.orig_R, C, spec,
                            true, true, su_f32, sv_f16, sv_f32,
                            all_scales, m.sc_off, all_words, m.word_off,
                            ph.H_raw.data(), ps2, nullptr, nullptr, ph.H_raw_f32.data()
                        );
                        t_polish.err_frob_after = ps2.err_frob_after;
                        t_polish.err_h_after = ps2.err_h_after;
                    }
                }

                if (do_polish && has_su_sv) {
                    std::memcpy(&all_su_sv[m.sv_off], sv_f16.data(), sv_f16.size() * sizeof(uint16_t));
                }
                if (share_su_groups && has_su_sv && !gkey.empty()) {
                    grp_meta_idxs[gkey].push_back(loc_i);
                    if (need_full_W) {
                        shard_W_full[loc_i] = std::move(W_full);
                        shard_sv_f32[loc_i] = std::move(sv_f32);
                        shard_sv_f16[loc_i] = std::move(sv_f16);
                        shard_H_raw[loc_i] = std::move(ph.H_raw);
                        shard_has_H[loc_i] = true;
                    }
                }

                if (do_polish) {
                    global_polish.sig_frob        += t_polish.sig_frob;
                    global_polish.err_frob_before += t_polish.err_frob_before;
                    global_polish.err_frob_after  += t_polish.err_frob_after;
                    global_polish.err_h_before    += t_polish.err_h_before;
                    global_polish.err_h_after     += t_polish.err_h_after;
                    if (t_polish.has_h) global_polish.has_h = true;
                }

                m.weight_xxh64 = tfq_xxh64::hash(&all_words[m.word_off], (size_t)(m.word_count * sizeof(uint32_t)));
                float snr = do_polish
                    ? (float)t_polish.snr_after_db()
                    : ((tot_sig > 0.0) ? (float)(10.0 * std::log10(tot_sig / std::max(tot_err, 1e-18))) : 0.0f);
                j.snr_db = snr;
                m.snr_db = snr;
                snr_sum += snr;
                metas.push_back(m);
            }

            if (share_su_groups && do_polish && do_polish_su && has_su_sv) {
                for (const auto& kv : grp_meta_idxs) {
                    const auto& members = kv.second;
                    if (members.empty()) continue;
                    bool all_have_h = true;
                    uint32_t C_grp = metas[members[0]].C;
                    for (size_t loc_i : members) {
                        if (!shard_has_H[loc_i] || metas[loc_i].C != C_grp) { all_have_h = false; break; }
                    }
                    if (!all_have_h) continue;
                    uint32_t su_off = metas[members[0]].su_off;
                    std::vector<uint16_t> su_f16(all_su_sv.begin() + su_off, all_su_sv.begin() + su_off + C_grp);
                    std::vector<float> su_f32(C_grp);
                    for (uint32_t c = 0; c < C_grp; ++c) su_f32[c] = tfq6::f16_bits_to_f32(su_f16[c]);

                    int K = (int)members.size();
                    std::vector<const float*> ws(K);
                    std::vector<uint32_t> prs(K), ors(K);
                    std::vector<const TensorRateSpec*> sps(K);
                    std::vector<const std::vector<float>*> svs(K);
                    std::vector<const uint16_t*> scs(K);
                    std::vector<const uint32_t*> wds(K);
                    for (int k = 0; k < K; ++k) {
                        size_t loc_i = members[k];
                        ws[k]  = shard_W_full[loc_i].data();
                        prs[k] = metas[loc_i].R;
                        ors[k] = metas[loc_i].orig_R;
                        sps[k] = &rate_specs[idxs[loc_i]];
                        svs[k] = &shard_sv_f32[loc_i];
                        scs[k] = &all_scales[metas[loc_i].sc_off];
                        wds[k] = &all_words[metas[loc_i].word_off];
                    }
                    if (polish_su_group_exact_H(
                            K, ws.data(), prs.data(), ors.data(), C_grp, sps.data(), true,
                            su_f16, su_f32, svs.data(), scs.data(), wds.data(), shard_H_raw[members[0]].data())) {
                        std::memcpy(&all_su_sv[su_off], su_f16.data(), su_f16.size() * sizeof(uint16_t));
                        for (int k = 0; k < K; ++k) {
                            size_t loc_i = members[k];
                            PolishStats ps2{};
                            polish_chunk_2step(
                                shard_W_full[loc_i].data(), 0u, metas[loc_i].R, metas[loc_i].orig_R, C_grp,
                                rate_specs[idxs[loc_i]], true, true, su_f32, shard_sv_f16[loc_i], shard_sv_f32[loc_i],
                                all_scales, metas[loc_i].sc_off, all_words, metas[loc_i].word_off,
                                shard_H_raw[loc_i].data(), ps2
                            );
                            std::memcpy(&all_su_sv[metas[loc_i].sv_off], shard_sv_f16[loc_i].data(), shard_sv_f16[loc_i].size() * sizeof(uint16_t));
                            snr_sum -= metas[loc_i].snr_db;
                            metas[loc_i].snr_db = (float)ps2.snr_after_db();
                            plan.jobs[idxs[loc_i]].snr_db = metas[loc_i].snr_db;
                            snr_sum += metas[loc_i].snr_db;
                        }
                    }
                }
            }

            char fn[96];
            snprintf(fn, sizeof(fn), "tfq6-%05zu-of-%05zu.tffp6", si + 1, shards.size());
            shard_names.push_back(fn);
            uint64_t sz = write_tfp6_shard(
                (fs::path(opt.out_dir) / fn).string(),
                metas, all_scales, all_su_sv, all_words, all_block_meta, rel_bmeta_offs, hdr_flags
            );
            total_written += sz;
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            printf("  wrote %s (%zu tensor(s), %.3f GiB) [%.1fs]\n", fn, metas.size(), sz / (double)(1ULL << 30), dt);
            fflush(stdout);
        }

        plan.tfq_bytes = total_written;
        tfq_generic::package_residuals_and_manifest(
            st, opt, plan, shard_names, "TFQ6", tfq6::FORMAT_VER, "", "tfq6_manifest.json"
        );
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        printf("TFQ6 Metal DONE: %zu tensor(s) -> %.3f GiB (%zu shard(s), avg %.2f bpw, %s, eq=%s%s%s) | mean SNR=%.2f dB | %.1fs -> %s\n",
               plan.jobs.size(), total_written / (double)(1ULL << 30), shards.size(),
               mean_bpw, quality.c_str(), eq_mode.c_str(),
               do_polish ? ", polish2" : "", flag_a8 ? ", A8" : "",
               snr_sum / plan.jobs.size(), secs, opt.out_dir.c_str());
    }
    return 0;
}
