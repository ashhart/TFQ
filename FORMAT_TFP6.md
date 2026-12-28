# TFQ Open Binary Format Specification (`TFP6`)

**Status:** Normative Specification (Format Version `6`)  
**Scope:** Self-contained, zero-LUT, engine-agnostic wire specification for **TFQ** (`TFP6`) quantized checkpoints (`*.tffp6` dense shards and `moe_L{ll}.tffp6` MoE shards), covering all **10 half-bit rates (`1.5–6.0 bpw`)**, per-128-row-block mixed precision (`FLAG_PER_ROWBLK_RATE`), equilibrated `su`/`sv` vectors (`FLAG_HAS_SU`, `FLAG_HAS_SV`), and normative **`A16` (FP16/BF16)** and **`A8` (`FLAG_A8_HADAMARD`, exact INT8)** execution math.  
**Verification:** Run `python3 check_spec_tfp6.py FORMAT_TFP6.md` and `python3 check_spec_tfp6.py --plant-fault FORMAT_TFP6.md` to extract, compile, and verify the embedded ISO C99 reference implementation and test vectors.

---

## 1. Design Principles & Binary Conventions

TFQ (`TFP6`) is a single, self-contained, engine-agnostic binary format shared unmodified across Apple Silicon (Metal), NVIDIA GPUs (CUDA), AMD GPUs (ROCm/HIP), and CPU runtimes:

1. **Zero external codebook file:** `TFP6` completely eliminates `pw_v5_tables.bin`. Every weight is synthesized purely in integer ALU registers using a decorrelated Irwin-Hall $n = 4$ (`IH-4`) SWAR formula with 8 nothing-up-my-sleeve prime-root constants.
2. **Exact zero-centered signed `int8` across ALL 10 rates:** Every rate `rate_x2 ∈ {3, 4, ..., 12}` (`1.5` to `6.0 bpw` in `0.5 bpw` steps) decodes directly into an exact, zero-centered signed integer $w_{\text{i8}} \in [-125, +125] \subset [-127, +127]$ with zero overflow, zero clamping, and zero runtime `sum(x)` bias correction on INT8 Tensor Cores (`mma.sync.s8` / `wmma` / `mfma_i32` / Metal 4 `matmul2d`).
3. **Byte order:** All multi-byte integers (`uint16_t`, `uint32_t`, `uint64_t`) and IEEE-754 floating-point values (`binary16`, `binary32`) are **little-endian**.
4. **16 KiB zero-copy alignment:** Every GPU-mapped payload section (`scales`, `su_sv`, `weights`) and the total `.tffp6` file size MUST be aligned to `ALIGN_16K = 16,384` bytes (`16 KiB`). All inter-section padding bytes MUST be `0x00`.
5. **Stateless 128×128 super-blocks:** Every tensor is padded to `[R, C]` where `R` and `C` are positive multiples of `128`. Each `128×128` super-block consists of `64` independent `16×16` tiles (`8*tc8 + tr8` column-tile-major order) and one `binary16` scale `S_blk`, enabling zero-repack Column-TP and Row-TP sharding along any 128-aligned split.
6. **Per-tensor integrity:** Every tensor's packed weight payload is protected by an exact `XXH64` (`seed = 0`) digest stored in its 128-byte metadata entry.

---

## 2. Normative Constants & `IH-4` Pure-ALU Multipliers

| Constant | Value | Meaning |
|---|---:|---|
| `MAGIC_TFP6` | `0x36504654` (`"TFP6"`) | Weight shard file magic (bytes `54 46 50 36`) |
| `FORMAT_VER` | `6` | Format version number |
| `ALIGN_16K` | `16384` | Mandatory section & file-end alignment in bytes |
| `TFQ6_L` | `18` | Open-start trellis window length in bits |
| `TFQ6_MASK` | `0x0003FFFF` | 18-bit window mask (`(1 << 18) - 1`) |
| `TFQ6_SEED` | `0x9E375A5A` | 32-bit open-start seed word (low 18 bits = `0x35A5A`) |
| `FLAG_HAS_SU` | `0x00000001` (`1 << 0`) | Tensor has input-column equilibration vector `su[C]` (`binary16`) |
| `FLAG_HAS_SV` | `0x00000002` (`1 << 1`) | Tensor has output-row equilibration vector `sv[R]` (`binary16`) |
| `FLAG_PER_ROWBLK_RATE` | `0x00000004` (`1 << 2`) | Tensor uses per-128-row-block rates at `block_meta_off` (`rate_x2 == 0`) |
| `FLAG_A8_HADAMARD` | `0x00000008` (`1 << 3`) | Shard/tensor targets normative `A8` Hadamard INT8 activation execution |
| `FLAG_KV4` | `0x00000010` (`1 << 4`) | Pack targets the normative 4-bit attention cache rows of §5.4 (header only) |
| `FLAG_KVT` | `0x00000020` (`1 << 5`) | Pack targets the normative `TFP6`-tile attention cache rows of §5.5 at the rate in bits `8..11` (header only) |
| `NO_VEC` | `0xFFFFFFFF` | Sentinel offset indicating absence of `su` or `sv` |

### 2.1 Nothing-Up-My-Sleeve Multipliers

Derived deterministically from the first 8 prime numbers via $\lfloor \operatorname{frac}(\sqrt{p_i}) \cdot 2^{32} \rfloor \mid 1$:

| Phase `t & 3` | Prime (`M0`) | `TFQ6_M0[ph]` | Prime (`M1`) | `TFQ6_M1[ph]` |
|---:|---:|---|---:|---|
| `0` | `2` | `0x6A09E667u` | `11` | `0x510E527Fu` |
| `1` | `3` | `0xBB67AE85u` | `13` | `0x9B05688Du` |
| `2` | `5` | `0x3C6EF373u` | `17` | `0x1F83D9ABu` |
| `3` | `7` | `0xA54FF53Bu` | `19` | `0x5BE0CD19u` |

---

## 3. Weight Shard Container (`*.tffp6`, `TFP6` v6)

### 3.1 Section Layout

```text
Offset                                  Section
------------------------------------------------------------------------------
[0 .. 64)                               Tfp6Header (64 bytes)
[off_meta .. off_meta + N*128)          Tfp6TensorMeta[num_tensors] (128 B each)
[... 0x00 padding to 16 KiB ...]
[off_scales .. off_scales + S*2)        uint16_t scales[total_scale_halfs] (fp16)
[... 0x00 padding to 16 KiB ...]
[off_su_sv .. off_su_sv + U*2)          uint16_t su_sv[] (fp16 su/sv vectors)
[... 0x00 padding to 8 bytes ...]
[bmeta_off .. bmeta_off + B)            Optional FLAG_PER_ROWBLK_RATE block_meta records
[... 0x00 padding to 16 KiB ...]
[off_weights .. off_weights + W*4)      uint32_t words[total_weight_words]
[... 0x00 padding to 16 KiB ...]        file_size % 16384 == 0
```

When no tensor sets `FLAG_PER_ROWBLK_RATE`, `block_meta` is empty and `off_weights = align_up_16k(off_su_sv + su_sv_bytes)`.

### 3.2 `Tfp6Header` (64 bytes)

| Byte Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | `4` | `uint32_t` | `magic` | `0x36504654` (`"TFP6"`) |
| `4` | `4` | `uint32_t` | `version` | `6` |
| `8` | `4` | `uint32_t` | `num_tensors` | Number of `Tfp6TensorMeta` entries |
| `12` | `4` | `uint32_t` | `flags` | Bitmask of `FLAG_A8_HADAMARD` (`0x08`) and one of `FLAG_KV4` (`0x10`) or `FLAG_KVT` (`0x20`); bits `8..11` = `kvt_rate_x2` (`3..12`) with `FLAG_KVT`, else `0`; all other bits MUST be `0` |
| `16` | `8` | `uint64_t` | `off_meta` | Byte offset of metadata array (`>= 64`, canonically `64`) |
| `24` | `8` | `uint64_t` | `off_scales` | Byte offset of `scales` section (`% 16384 == 0`) |
| `32` | `8` | `uint64_t` | `off_su_sv` | Byte offset of `su_sv` section (`% 16384 == 0`) |
| `40` | `8` | `uint64_t` | `off_weights` | Byte offset of `weights` section (`% 16384 == 0`) |
| `48` | `8` | `uint64_t` | `total_scale_halfs` | Total `uint16_t` (`binary16`) elements in `scales` |
| `56` | `8` | `uint64_t` | `total_weight_words` | Total `uint32_t` words in `weights` |

### 3.3 `Tfp6TensorMeta` (128 bytes)

| Byte Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | `56` | `char[56]` | `name` | NUL-terminated UTF-8 tensor name (1..55 non-NUL bytes, unique within shard) |
| `56` | `4` | `uint32_t` | `R` | Padded output rows (`R > 0`, `R % 128 == 0`) |
| `60` | `4` | `uint32_t` | `C` | Padded input columns (`C > 0`, `C % 128 == 0`) |
| `64` | `4` | `uint32_t` | `orig_R` | Unpadded output rows (`0` means `R`; else `0 < orig_R <= R` and `R - orig_R < 128`) |
| `68` | `4` | `uint32_t` | `orig_C` | Unpadded input columns (`0` means `C`; else `0 < orig_C <= C` and `C - orig_C < 128`) |
| `72` | `4` | `uint32_t` | `rate_x2` | `3..12` for uniform tensors; MUST be `0` when `flags & FLAG_PER_ROWBLK_RATE` |
| `76` | `4` | `uint32_t` | `flags` | Bitmask: `bit 0 = HAS_SU`, `bit 1 = HAS_SV`, `bit 2 = PER_ROWBLK_RATE`, `bit 3 = A8_HADAMARD`; bits `4..31` MUST be `0` |
| `80` | `4` | `uint32_t` | `sc_off` | Element offset in `scales[]` (`(R/128) * (C/128)` consecutive `binary16` values) |
| `84` | `4` | `uint32_t` | `su_off` | Element offset in `su_sv[]` (`C` consecutive `binary16` values), or `0xFFFFFFFF` if none |
| `88` | `4` | `uint32_t` | `sv_off` | Element offset in `su_sv[]` (`R` consecutive `binary16` values), or `0xFFFFFFFF` if none |
| `92` | `4` | `float` | `snr_db` | Encoder-reported SNR in dB (MUST be finite) |
| `96` | `8` | `uint64_t` | `word_off` | Element offset in `uint32_t weights[]` |
| `104` | `8` | `uint64_t` | `word_count` | Exact number of `uint32_t` weight words belonging to this tensor |
| `112` | `8` | `uint64_t` | `weight_xxh64` | `XXH64(seed=0)` over exact bytes `[off_weights + word_off*4 .. + word_count*4)` |
| `120` | `8` | `uint64_t` | `block_meta_off` | Absolute 8-byte-aligned file offset of `rowblk_meta` if `flags & 4`; MUST be `0` if uniform |

> **Dense & MoE Shard Naming Conventions:**
> - Dense checkpoints store sharded layers as `tfq6-00001-of-NNNNN.tffp6` using HF tensor stems (`.weight` stripped).
> - MoE checkpoints store one shard per MoE layer as `moe_L{ll}.tffp6`:
>   - 3-projection MoE (GLM / DeepSeek / Inkling / Mixtral): routed tensors `e{eee}.gate`, `e{eee}.up`, `e{eee}.down`, plus optional `shared.gate`, `shared.up`, `shared.down`.
>   - 2-projection MoE (Ergo): routed tensors `e{eee}.up`, `e{eee}.down`.
> - **Shared `su_off` aliasing (`--share-su-groups`):** Multiple tensors sharing an identical input vector `X` (e.g. `e{eee}.gate` and `e{eee}.up`, or `q_proj`/`k_proj`/`v_proj`) MAY reference the exact same `su_off` slice inside `su_sv[]`, allowing inference engines to execute a single `X * su` + `FWHT-128` across the group.

### 3.4 Mixed-Row-Block Metadata (`FLAG_PER_ROWBLK_RATE`, `flags & 4`)

Identical ABI to TFQ v5, generalized to all 10 rates `rowblk_rates[br] ∈ {3..12}`:

Let `nbr = R / 128`, `nbc = C / 128`, and `pad = (8 - (nbr & 7)) & 7`.  
Total record length is `rowblk_meta_bytes(nbr) = ((nbr + 7) & ~7) + (nbr + 1) * 8` bytes, located at an 8-byte-aligned offset `block_meta_off` strictly after all `su_sv` data and strictly before `off_weights`:

| Relative Offset | Size (bytes) | Type | Field | Normative Constraint |
|---:|---:|---|---|---|
| `0` | `nbr` | `uint8_t[nbr]` | `rowblk_rates` | Each `rowblk_rates[br] ∈ {3..12}` |
| `nbr` | `pad` | `uint8_t[pad]` | `zero_pad` | Every byte MUST be `0x00` |
| `nbr + pad` | `(nbr + 1) * 8` | `uint64_t[nbr + 1]` | `rowblk_word_offs` | Cumulative `uint32_t` word offsets relative to `meta.word_off` |

`rowblk_word_offs` MUST satisfy `rowblk_word_offs[0] == 0`, `rowblk_word_offs[br + 1] == rowblk_word_offs[br] + nbc * 256 * rowblk_rates[br]`, and `rowblk_word_offs[nbr] == meta.word_count`.

---

## 4. Canonical 10-Rate Schedule, `IH-4` ALU & Planar SWAR Tile Layout

Every `16 × 16` tile (`256` weights, stored in **row-major** order `tile[row * 16 + col]`) consists of `64` trellis steps `t = 0..63`, each emitting `4` weights `v ∈ {0, 1, 2, 3}` at `(row = t >> 2, col = (t & 3)*4 + v)`.

### 4.1 10-Rate Schedule (`rate_x2 ∈ {3..12}`)

For each `rate_x2`:
- `kS_c = (rate_x2 & 1) ? 6 : 8` (`W_c = 12` or `16` coarse `uint32_t` words/tile)
- `f_bits = (rate_x2 - 3) >> 1 ∈ {0, 1, 2, 3, 4}` (`W_f = 8 * f_bits` fine `uint32_t` words/tile)
- `W_tot = W_c + W_f = 4 * rate_x2` `uint32_t` words/tile (`16 * rate_x2` bytes/tile, `256 * rate_x2` words per `128×128` block)

| `rate_x2` | bpw | `kS_c` | `f_bits` | `(a, b)` | `BIAS_BYTE` | `max\|w_i8\|` | `W_c` | `W_f` | `W_tot` | `unit` (`binary32` / IEEE hex) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `3` | `1.5` | `6` | `0` | `(1, 0)` | `98` (`0x62`) | `30` | `12` | `0` | `12` | `0.1025f` (`0x3DD1EB85`) |
| `4` | `2.0` | `8` | `0` | `(1, 0)` | `98` (`0x62`) | `30` | `16` | `0` | `16` | `0.1120f` (`0x3DE56042`) |
| `5` | `2.5` | `6` | `1` | `(1, 6)` | `92` (`0x5C`) | `36` | `12` | `8` | `20` | `0.0975f` (`0x3DC7AE14`) |
| `6` | `3.0` | `8` | `1` | `(1, 5)` | `93` (`0x5D`) | `35` | `16` | `8` | `24` | `0.1060f` (`0x3DD91687`) |
| `7` | `3.5` | `6` | `2` | `(1, 3)` | `89` (`0x59`) | `39` | `12` | `16` | `28` | `0.1000f` (`0x3DCCCCCD`) |
| `8` | `4.0` | `8` | `2` | `(2, 5)` | `53` (`0x35`) | `75` | `16` | `16` | `32` | `0.0520f` (`0x3D54FDF4`) |
| `9` | `4.5` | `6` | `3` | `(3, 5)` | `3` (`0x03`) | `125` | `12` | `24` | `36` | `0.0310f` (`0x3CFDF3B6`) |
| `10` | `5.0` | `8` | `3` | `(3, 5)` | `3` (`0x03`) | `125` | `16` | `24` | `40` | `0.0310f` (`0x3CFDF3B6`) |
| `11` | `5.5` | `6` | `4` | `(3, 2)` | `8` (`0x08`) | `120` | `12` | `32` | `44` | `0.0360f` (`0x3D1374BC`) |
| `12` | `6.0` | `8` | `4` | `(3, 2)` | `8` (`0x08`) | `120` | `16` | `32` | `48` | `0.0368f` (`0x3D16BB99`) |

### 4.2 Open-Start Coarse Bitstream (`w[0 .. W_c - 1]`)

`64` coarse symbols of width `kS_c ∈ {6, 8}` bits are packed MSB-first into `w[0 .. W_c - 1]` (bit `pos` resides at `(w[pos >> 5] >> (31 - (pos & 31))) & 1`).

1. **Sequential definition:** Starting from `st = TFQ6_SEED & 0x3FFFFu` (`0x35A5Au`), for `t = 0..63`, read the next `kS_c` bits MSB-first into `sym_t` and update:
   ```c
   st = ((st << kS_c) | sym_t) & 0x3FFFFu;
   ```
   The 18-bit window for step `t` is `x_t = st`.
2. **Equivalent 32-lane branchless `uint64_t` extraction:** For lane `l ∈ {0..31}` decoding `t0 = 2*l` and `t1 = 2*l + 1`:
   ```c
   uint32_t b0   = (32u - 18u + kS_c) + (2u * kS_c) * l;
   uint32_t widx = b0 >> 5;
   uint32_t off  = b0 & 31u;
   uint32_t t0w  = (widx == 0u) ? TFQ6_SEED : w[widx - 1u];
   uint32_t t1w  = (widx < W_c) ? w[widx] : 0u;
   uint32_t win  = (uint32_t)(((((uint64_t)t0w << 32) | (uint64_t)t1w) << off) >> (64u - 18u - kS_c));
   uint32_t x0   = (win >> kS_c) & 0x3FFFFu;
   uint32_t x1   = win & 0x3FFFFu;
   ```
   Both extractors are bit-identical for every `t ∈ {0..63}` and every `kS_c ∈ {6, 8}`.

### 4.3 Decorrelated `IH-4` Coarse ALU & Planar Byte-Lane Fine Unpacking

At step `t ∈ {0..63}` with 18-bit window `x`:

```c
uint32_t ror18_7(uint32_t x) { return ((x >> 7u) | (x << 11u)) & 0x3FFFFu; }

uint32_t A  = x * TFQ6_M0[t & 3u];
uint32_t B  = ror18_7(x) * TFQ6_M1[t & 3u];
uint32_t s4 = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
            + (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
```

Each byte of `s4` lies in `[0, 60]` (exact integer center `30`). Fine residual bits for the 4 lanes `v ∈ {0, 1, 2, 3}` are packed planarly into byte `v` of `w[W_c .. W_tot - 1]`:

- `f_bits = 0`: `f_swar = 0`
- `f_bits = 1` (`8` words): `f_swar = (w[W_c + (t >> 3)] >> (t & 7u)) & 0x01010101u`
- `f_bits = 2` (`16` words): `f_swar = (w[W_c + (t >> 2)] >> ((t & 3u) * 2u)) & 0x03030303u`
- `f_bits = 3` (`24` words, 3 bit-planes):
  ```c
  uint32_t wi = t >> 3, sh = t & 7u;
  uint32_t p0 = (w[W_c + wi]       >> sh) & 0x01010101u;
  uint32_t p1 = (w[W_c + wi + 8u]  >> sh) & 0x01010101u;
  uint32_t p2 = (w[W_c + wi + 16u] >> sh) & 0x01010101u;
  uint32_t f_swar = p0 | (p1 << 1) | (p2 << 2);
  ```
- `f_bits = 4` (`32` words): `f_swar = (w[W_c + (t >> 1)] >> ((t & 1u) * 4u)) & 0x0F0F0F0Fu`

Combining coarse and fine in 32-bit unsigned SWAR arithmetic (guaranteed `<= 250 < 256` per byte, zero inter-byte carry):

```c
uint32_t u  = a * s4 + (2u * b) * f_swar;
uint32_t pk = (u + BIAS_BYTE * 0x01010101u) ^ 0x80808080u;
int8_t w_i8[v] = (int8_t)((pk >> (8u * v)) & 0xFFu); // exact [-125, +125]
```

Equivalently per weight: $w_{\text{i8}} = a \cdot (s - 30) + b \cdot (2f - (2^{f_{\text{bits}}} - 1))$.

---

## 5. Super-Block Dequantization, Normative `A16` & Normative `A8` GEMM Math

### 5.1 Matrix Dequantization (`tfq6_dequant_matrix_f32`)

For each super-block `(br, bc)` (`br ∈ [0..R/128 - 1]`, `bc ∈ [0..C/128 - 1]`) with rate `r2` and `S_blk = f16_to_f64(scales[sc_off + br * nbc + bc])`:

1. Decode the `64` tiles in `tc8`-major order (`t_idx = 8 * tc8 + tr8`):
   ```text
   Q_blk[16 * tr8 + rr, 16 * tc8 + cc] = (double)w_i8[rr * 16 + cc] * (S_blk * (double)unit(r2))
   ```
2. Apply orthonormal 2D Sylvester `FWHT-128` (1D `FWHT-128` along all 128 rows, then along all 128 columns, dividing each 1D transform by $\sqrt{128}$).
3. Apply `sv` and `su` equilibration if `FLAG_HAS_SV` / `FLAG_HAS_SU` is set:
   $$W = \operatorname{diag}(s_v)\, H_{128}\, \bigl(S_{\text{blk}} \cdot \operatorname{unit}(r_2) \cdot W_{\text{i8}}\bigr)\, H_{128}^T\, \operatorname{diag}(s_u)$$
4. Crop to `[eff_R, eff_C]` (`eff_R = orig_R ? orig_R : R`, `eff_C = orig_C ? orig_C : C`).

### 5.2 Normative `A16` (Unquantized Activation) Reference GEMM (`tfq6_gemm_a16_ref`)

For input activations $X \in \mathbb{R}^{M \times \text{orig\_C}}$ (zero-padded to $[M, C]$):
1. For each row $m$ and column block $bc$: multiply $X[m, bc \cdot 128 : +128]$ elementwise by `su` (if `FLAG_HAS_SU`) and apply orthonormal 1D `FWHT-128` $\rightarrow X_{\text{rot}}[m, bc \cdot 128 : +128]$.
2. For each row block $br$:
   $$Y_{\text{rot}}[m, br \cdot 128 + r] = \sum_{bc=0}^{nbc-1} \bigl(S_{\text{blk}}[br, bc] \cdot \operatorname{unit}(r_{2,br})\bigr) \sum_{j=0}^{127} X_{\text{rot}}[m, bc \cdot 128 + j] \cdot w_{\text{i8}}[br \cdot 128 + r, bc \cdot 128 + j]$$
3. Apply orthonormal 1D `FWHT-128` to each 128-element output block $Y_{\text{rot}}[m, br \cdot 128 : +128]$, multiply by `sv` (if `FLAG_HAS_SV`), and crop to $[M, \text{orig\_R}]$.

### 5.3 Normative `A8` (`FLAG_A8_HADAMARD`) INT8 Activation Reference GEMM (`tfq6_gemm_a8_ref`)

When `FLAG_A8_HADAMARD` (`0x08`) is enabled, activations are quantized dynamically per 128-element Hadamard group to symmetric signed `int8 ∈ [-127, +127]`:

1. **Input equilibration & `FWHT-128`:** For each row $m \in [0..M-1]$ and 128-element column block $bc \in [0..nbc-1]$, compute $v_{\text{rot}} = H_{128} \bigl((X_{\text{pad}}[m] \odot s_u)[bc \cdot 128 : +128]\bigr)$.
2. **Dynamic per-row-group symmetric INT8 quantization:**
   - Let $\text{amax} = \max_{j \in [0..127]} |v_{\text{rot}}[j]|$.
   - If $\text{amax} == 0$: set $x_{\text{sc}}[m, bc] = 0$ and $x_{\text{i8}}[m, bc \cdot 128 + j] = 0$.
   - Else: set $x_{\text{sc}}[m, bc] = \text{amax} / 127.0$, $\text{inv\_sc} = 1.0 / x_{\text{sc}}[m, bc]$, and
     $$x_{\text{i8}}[m, bc \cdot 128 + j] = \operatorname{clamp}\bigl(\operatorname{rint}(v_{\text{rot}}[j] \cdot \text{inv\_sc}), -127, +127\bigr)$$
     where $\operatorname{rint}$ is IEEE-754 round-to-nearest-even.
3. **Exact `int32` inner product (zero offset correction):**
   $$\text{acc}_{i32} = \sum_{j=0}^{127} \operatorname{int32}\!\bigl(x_{\text{i8}}[m, bc \cdot 128 + j]\bigr) \cdot \operatorname{int32}\!\bigl(w_{\text{i8}}[br \cdot 128 + r, bc \cdot 128 + j]\bigr)$$
   Because $|x_{\text{i8}}| \le 127$ and $|w_{\text{i8}}| \le 125$, $|\text{acc}_{i32}| \le 2{,}032{,}000 \ll 2^{31} - 1$ (zero overflow, zero `sum(x)` correction).
4. **Rescale, accumulate, inverse `FWHT-128`, `sv`, and crop:**
   $$Y_{\text{rot}}[m, br \cdot 128 + r] \mathrel{+}= \text{double}(\text{acc}_{i32}) \cdot \bigl(x_{\text{sc}}[m, bc] \cdot (S_{\text{blk}}[br, bc] \cdot \operatorname{unit}(r_{2,br}))\bigr)$$
   Apply orthonormal 1D `FWHT-128` per 128-element output block $br$, multiply by `sv` (if `FLAG_HAS_SV`), and crop to $[M, \text{orig\_R}]$.

### 5.4 Normative `KV4` (`FLAG_KV4`) Attention Cache Rows (`tfq6_kv4_segment_ref` / `tfq6_kv8_segment_ref`)

When `FLAG_KV4` (`0x10`) is set, the pack targets a 4-bit attention cache. Weight payloads and their decoding (§4, §5.1–§5.3) are unchanged by the flag. It is defined for **multi-head latent attention (MLA)** models, whose cached row is a latent vector, a rotary key and, with sparse attention, an index key:

| Segment of a cached row | Stored as | Codes + scales for the usual width |
|---|---|---|
| Latent (after its norm), width divisible by 16 | `KV4`: `E2M1` codes, one `E4M3` scale per 16 values, one row scale | 512 values: `256 + 32 + 4` bytes (`BF16`: 1,024) |
| Rotary key; index key | `KV8`: `E4M3` codes, one row scale | 64 values: `64 + 4` bytes; 128 values: `128 + 4` bytes |

A pack sets the flag on every shard or on none, and a reader MUST refuse a pack that mixes them. An engine that does not implement this section MUST NOT silently substitute another cache format. The flag states what the pack targets; it does not state that the model was trained with a 4-bit cache. A publisher SHOULD say which it is and publish long-context quality against the `BF16` cache.

Inputs are finite `BF16` values; a writer MUST refuse a non-finite one. All steps are IEEE-754 `binary32`, round-to-nearest-even, without contraction. For each segment $x$ of a row:

1. **Row scale (both kinds):** let $\text{amax} = \max_j |x_j|$. If $\text{amax} = 0$, $s = 1$. Else $s = \max(2^{e-8}, 2^{-126})$ with $e$ the smallest integer such that $\text{amax} \le 2^e$. Set $z_j = x_j / s$, which is exact, with $|z_j| \le 256$.
2. **`KV4` codes:** for each block of 16 values, $b = \operatorname{E4M3}(\max |z_j| / 6)$. If $b = 0$ all 16 codes are 0. Else code $j$ is the magnitude in $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$ nearest to $|z_j / b|$, a tie taking the larger one and larger values taking 6, with the sign of $z_j$ (a zero magnitude has no sign).
3. **`KV8` codes:** code $j$ is $\operatorname{E4M3}(z_j)$, subnormals included.
4. **Read:** $\hat{x}_j = (\text{magnitude}_j \cdot b) \cdot s$ for `KV4` and $\hat{x}_j = \text{code}_j \cdot s$ for `KV8`. Before $s$, both products are exact in `BF16`, so attention over $\hat{x}$ is the `BF16` cache's own arithmetic.

The values $\hat{x}$ are normative; how an engine packs codes and scales in memory is its own choice. A row's codes depend on that row alone, so drafted, resumed and batched runs store what a plain run stores.

`KV4` rows follow the FP4 latent cache of [MiaAI-Lab's Full GLM-5.3 recipe](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold) (Apache-2.0).

### 5.5 Normative `KVT` (`FLAG_KVT`) Attention Cache Rows (`tfq6_kvt_segment_ref` / `tfq6_ki8_segment_ref`)

When `FLAG_KVT` (`0x20`) is set, the pack targets an attention cache whose latent rows are `TFP6` tiles, at the rate `kvt_rate_x2 ∈ {3..12}` in header flag bits `8..11`. A pack sets `FLAG_KV4` or `FLAG_KVT`, never both. Everything §5.4 says of `FLAG_KV4` holds here, except how a row is stored: which models it is defined for, every shard carrying the same flags, no silent substitution, what a publisher states, and finite `BF16` inputs.

| Latent of 512 values | Bytes a row |
|---|---|
| `KVT` at `4.5` bits | `288 + 4`, the size of a `KV4` row |
| `KVT` at `6.0` bits | `384 + 4` |
| `KV8` | `512 + 4` |
| `BF16` | `1,024` |

**Rotary and index keys** are `KI8`: one `int8` code a value and one row scale, the bytes of `KV8`. With $s$ twice the row scale of §5.4 step 1, code $j$ is $\operatorname{clamp}(\operatorname{rint}(x_j / s), -127, +127)$, ties to even, and $\hat{x}_j = \text{code}_j \cdot s$, which is exact in `BF16`. A key's values are of similar size, so even steps lose less than `E4M3`'s.

**The latent's** width $n$ is a power of two and at least `256`. A row is stored as $n / 256$ tiles of §4 at `kvt_rate_x2`, and one finite `binary32` scale $s \ge 0$:

1. **Read:** value $256k + 16r + c$ is $y = \operatorname{BF16}(w_{\text{i8}} \cdot s)$, with $w_{\text{i8}}$ at row $r$, column $c$ of tile $k$. The product is `binary32`, and both roundings are to nearest even. A writer MUST choose $s$ so that every $y$ is finite.
2. **Turned space:** $y$ stands for the latent turned by the orthonormal Sylvester transform, $\hat{x} = H_n\, y$. $H_n$ is symmetric and its own inverse, so $q \cdot \hat{x} = (H_n q) \cdot y$: an engine turns the query's side, or the weights that read the latent, once, and reads $y$ as it stands.
3. **Write:** the tiles and $s$ encode $H_n x$. The search is the encoder's own choice, as it is for weights. It MUST depend on that row alone, so that drafted, resumed and batched runs store what a plain run stores.

The values $y$ are normative for given words and scale; how an engine packs them in memory is its own choice.

An encoder needs time to search, so an engine MAY read the newest rows from `BF16` until they are encoded. Which rows it reads that way MUST depend only on their distance from the reading position, so that every way of running a prompt reads the same values.

---

## 6. Integrity Verification (`XXH64`) & Mandatory Reader Checks

A compliant `TFP6` reader MUST reject any file violating ANY of:
1. File truncation, `magic != 0x36504654`, `version != 6`, unknown header flag bits `(hdr.flags & ~0xF38u) != 0`, `FLAG_KV4` together with `FLAG_KVT`, `FLAG_KVT` without a rate in `3..12`, or a rate without `FLAG_KVT`.
2. Any of `off_scales`, `off_su_sv`, `off_weights`, or `file_size` not divisible by `16,384`.
3. Any overlapping sections or 64-bit integer overflow in offset/length calculations.
4. Empty, unterminated, or duplicate tensor names within a shard.
5. Invalid dimensions (`R == 0`, `C == 0`, `R % 128 != 0`, `C % 128 != 0`, or invalid `orig_R` / `orig_C`), non-finite `snr_db`, or unknown tensor flag bits `(meta.flags & ~0x0Fu) != 0`.
6. Out-of-bounds `sc_off`, `su_off`, `sv_off`, `word_off`, or `word_count`, or `NO_VEC` when `FLAG_HAS_SU` / `FLAG_HAS_SV` is set.
7. Uniform tensor with `rate_x2 ∉ {3..12}`, `block_meta_off != 0`, or `word_count != (R/128)*(C/128)*256*rate_x2`.
8. Mixed-row-block tensor with `rate_x2 != 0`, misaligned or out-of-bounds `block_meta_off` (including overlap with `su_sv`), non-zero padding in `rowblk_meta`, any `rowblk_rates[br] ∉ {3..12}`, or non-exact `rowblk_word_offs`.
9. Any `XXH64` mismatch in any tensor's weight stream, or any non-finite `binary16` entry in `scales`, `su`, or `sv`.

---

## 7. Normative ISO C99 Reference Implementation

The standalone ISO C99 program below is normative and compiles cleanly with `cc -std=c99 -O2 -Wall -Wextra -Werror -lm` with **0 warnings**.

<!-- spec-c:begin -->
```c
/* TFQ (TFP6) Normative Reference Validator, Decoder & A16/A8 GEMM (ISO C99).
 * Compile: cc -std=c99 -O2 -Wall -Wextra -Werror tfq6_ref_decoder.c -lm -o tfq6_ref_decoder
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC_TFP6  0x36504654u
#define FORMAT_VER  6u
#define ALIGN_16K   16384u

#define TFQ6_L      18u
#define TFQ6_MASK   0x3FFFFu
#define TFQ6_SEED   0x9E375A5Au

#define FLAG_HAS_SU          (1u << 0)
#define FLAG_HAS_SV          (1u << 1)
#define FLAG_PER_ROWBLK_RATE (1u << 2)
#define FLAG_A8_HADAMARD     (1u << 3)
#define FLAG_KV4             (1u << 4)
#define FLAG_KVT             (1u << 5) /* its rate_x2 in bits 8..11 */
#define VALID_HDR_FLAGS      (FLAG_A8_HADAMARD | FLAG_KV4 | FLAG_KVT | 0xF00u)
#define VALID_META_FLAGS     (FLAG_HAS_SU | FLAG_HAS_SV | FLAG_PER_ROWBLK_RATE | FLAG_A8_HADAMARD)
#define NO_VEC               0xFFFFFFFFu

static const uint32_t TFQ6_M0[4] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu
};
static const uint32_t TFQ6_M1[4] = {
    0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u
};

typedef struct {
    uint32_t kS_c;
    uint32_t f_bits;
    uint32_t a_mul;
    uint32_t b_mul;
    uint32_t bias_byte;
    uint32_t w_c;
    uint32_t w_tot;
    uint32_t unit_u32; /* exact IEEE-754 binary32 bit pattern */
} Tfq6RateSpec;

static const Tfq6RateSpec TFQ6_RATES[13] = {
    { 0u, 0u, 0u, 0u,  0u,  0u,  0u, 0x00000000u },
    { 0u, 0u, 0u, 0u,  0u,  0u,  0u, 0x00000000u },
    { 0u, 0u, 0u, 0u,  0u,  0u,  0u, 0x00000000u },
    { 6u, 0u, 1u, 0u, 98u, 12u, 12u, 0x3DD1EB85u }, /* 1.5 bpw: 0.1025f */
    { 8u, 0u, 1u, 0u, 98u, 16u, 16u, 0x3DE56042u }, /* 2.0 bpw: 0.1120f */
    { 6u, 1u, 1u, 6u, 92u, 12u, 20u, 0x3DC7AE14u }, /* 2.5 bpw: 0.0975f */
    { 8u, 1u, 1u, 5u, 93u, 16u, 24u, 0x3DD91687u }, /* 3.0 bpw: 0.1060f */
    { 6u, 2u, 1u, 3u, 89u, 12u, 28u, 0x3DCCCCCDu }, /* 3.5 bpw: 0.1000f */
    { 8u, 2u, 2u, 5u, 53u, 16u, 32u, 0x3D54FDF4u }, /* 4.0 bpw: 0.0520f */
    { 6u, 3u, 3u, 5u,  3u, 12u, 36u, 0x3CFDF3B6u }, /* 4.5 bpw: 0.0310f */
    { 8u, 3u, 3u, 5u,  3u, 16u, 40u, 0x3CFDF3B6u }, /* 5.0 bpw: 0.0310f */
    { 6u, 4u, 3u, 2u,  8u, 12u, 44u, 0x3D1374BCu }, /* 5.5 bpw: 0.0360f */
    { 8u, 4u, 3u, 2u,  8u, 16u, 48u, 0x3D16BB99u }  /* 6.0 bpw: 0.0368f */
};

static float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t f32_to_u32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static uint16_t read_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t read_le64(const uint8_t *p) {
    return (uint64_t)read_le32(p) | ((uint64_t)read_le32(p + 4) << 32);
}

static float read_f32_le(const uint8_t *p) {
    return u32_to_f32(read_le32(p));
}

static void write_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* ---- Exact XXH64 (seed = 0) ---- */
static uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static uint64_t xxh64_round(uint64_t acc, uint64_t inp) {
    static const uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static const uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    acc += inp * P2;
    acc = rotl64(acc, 31);
    acc *= P1;
    return acc;
}

static uint64_t xxh64_merge(uint64_t acc, uint64_t val) {
    static const uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static const uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    val = xxh64_round(0ULL, val);
    acc ^= val;
    acc = acc * P1 + P4;
    return acc;
}

static uint64_t xxh64(const uint8_t *data, size_t len, uint64_t seed) {
    static const uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static const uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    static const uint64_t P3 = 0x165667B19E3779F9ULL;
    static const uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    static const uint64_t P5 = 0x27D4EB2F165667C5ULL;
    const uint8_t *p = data;
    const uint8_t *end = data + len;
    uint64_t h;

    if (len >= 32u) {
        const uint8_t *lim = end - 32u;
        uint64_t v1 = seed + P1 + P2;
        uint64_t v2 = seed + P2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - P1;
        while (p <= lim) {
            v1 = xxh64_round(v1, read_le64(p));      p += 8;
            v2 = xxh64_round(v2, read_le64(p));      p += 8;
            v3 = xxh64_round(v3, read_le64(p));      p += 8;
            v4 = xxh64_round(v4, read_le64(p));      p += 8;
        }
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = xxh64_merge(h, v1);
        h = xxh64_merge(h, v2);
        h = xxh64_merge(h, v3);
        h = xxh64_merge(h, v4);
    } else {
        h = seed + P5;
    }

    h += (uint64_t)len;
    while (p + 8 <= end) {
        uint64_t k1 = xxh64_round(0ULL, read_le64(p));
        h ^= k1;
        h = rotl64(h, 27) * P1 + P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h ^= (uint64_t)read_le32(p) * P1;
        h = rotl64(h, 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h ^= (uint64_t)(*p) * P5;
        h = rotl64(h, 11) * P1;
        p += 1;
    }

    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

static bool f16_is_finite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

static float f16_to_f32(uint16_t h) {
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
    return u32_to_f32(out);
}

static bool valid_rate_x2(uint32_t r2) {
    return r2 >= 3u && r2 <= 12u;
}

static bool valid_hdr_flags(uint32_t f) {
    uint32_t r2 = (f >> 8) & 15u;
    if ((f & ~VALID_HDR_FLAGS) != 0u) return false;
    return (f & FLAG_KVT) != 0u ? (f & FLAG_KV4) == 0u && valid_rate_x2(r2) : r2 == 0u;
}

static uint32_t ror18_7(uint32_t x) {
    return ((x >> 7u) | (x << 11u)) & TFQ6_MASK;
}

/* ---- Normative Pure-ALU SWAR Tile Decoder (seq == 32-lane cross-checked) ---- */
static bool tfq6_decode_tile_i8(
    const uint32_t *words,
    uint32_t rate_x2,
    int8_t out_i8[256],
    uint32_t out_states[64]
) {
    if (!valid_rate_x2(rate_x2)) return false;
    const Tfq6RateSpec rp = TFQ6_RATES[rate_x2];
    const uint32_t kS = rp.kS_c;
    const uint32_t W_c = rp.w_c;
    const uint32_t fb = rp.f_bits;
    const uint32_t a_mul = rp.a_mul;
    const uint32_t b2 = 2u * rp.b_mul;
    const uint32_t bias_swar = rp.bias_byte * 0x01010101u;

    /* 1. Sequential open-start 18-bit shift register */
    uint32_t st_seq[64];
    uint32_t st = TFQ6_SEED & TFQ6_MASK;
    uint32_t bit_pos = 0u;
    for (uint32_t t = 0u; t < 64u; ++t) {
        uint32_t sym = 0u;
        for (uint32_t b = 0u; b < kS; ++b) {
            uint32_t bit = (words[bit_pos >> 5] >> (31u - (bit_pos & 31u))) & 1u;
            sym = (sym << 1) | bit;
            ++bit_pos;
        }
        st = ((st << kS) | sym) & TFQ6_MASK;
        st_seq[t] = st;
    }

    /* 2. Equivalent 32-lane branchless uint64 window extractor */
    const uint32_t b0_base = 32u - TFQ6_L + kS;
    const uint32_t win_sh  = 64u - (TFQ6_L + kS);
    for (uint32_t l = 0u; l < 32u; ++l) {
        uint32_t b0   = b0_base + (2u * kS) * l;
        uint32_t widx = b0 >> 5;
        uint32_t off  = b0 & 31u;
        uint32_t t0w  = (widx == 0u) ? TFQ6_SEED : words[widx - 1u];
        uint32_t t1w  = (widx < W_c) ? words[widx] : 0u;
        uint32_t win  = (uint32_t)(((((uint64_t)t0w << 32) | (uint64_t)t1w) << off) >> win_sh);
        uint32_t x0   = (win >> kS) & TFQ6_MASK;
        uint32_t x1   = win & TFQ6_MASK;
        if (x0 != st_seq[2u * l] || x1 != st_seq[2u * l + 1u]) {
            fprintf(stderr, "ERROR: seq vs 32-lane state mismatch at lane %u\n", l);
            return false;
        }
    }

    /* 3. Pure-ALU IH-4 SWAR + planar byte-lane fine unpack */
    for (uint32_t t = 0u; t < 64u; ++t) {
        uint32_t x = st_seq[t];
        if (out_states) out_states[t] = x;
        uint32_t A = x * TFQ6_M0[t & 3u];
        uint32_t B = ror18_7(x) * TFQ6_M1[t & 3u];
        uint32_t s4 = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
                    + (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
        uint32_t u = s4 * a_mul;
        if (fb == 1u) {
            uint32_t f = (words[W_c + (t >> 3)] >> (t & 7u)) & 0x01010101u;
            u += f * b2;
        } else if (fb == 2u) {
            uint32_t f = (words[W_c + (t >> 2)] >> ((t & 3u) * 2u)) & 0x03030303u;
            u += f * b2;
        } else if (fb == 3u) {
            uint32_t wi = t >> 3, sh = t & 7u;
            uint32_t p0 = (words[W_c + wi]       >> sh) & 0x01010101u;
            uint32_t p1 = (words[W_c + wi + 8u]  >> sh) & 0x01010101u;
            uint32_t p2 = (words[W_c + wi + 16u] >> sh) & 0x01010101u;
            u += (p0 | (p1 << 1) | (p2 << 2)) * b2;
        } else if (fb == 4u) {
            uint32_t f = (words[W_c + (t >> 1)] >> ((t & 1u) * 4u)) & 0x0F0F0F0Fu;
            u += f * b2;
        }
        uint32_t pk = (u + bias_swar) ^ 0x80808080u;
        for (uint32_t v = 0u; v < 4u; ++v) {
            int8_t wv = (int8_t)((pk >> (8u * v)) & 0xFFu);
            if (wv < -125 || wv > 125) {
                fprintf(stderr, "ERROR: decoded int8 weight %d out of [-125, +125]\n", (int)wv);
                return false;
            }
            out_i8[t * 4u + v] = wv;
        }
    }
    return true;
}

/* ---- Orthonormal 1D / 2D Sylvester FWHT-128 ---- */
static void fwht128_1d(double x[128]) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                double a = x[i + j];
                double b = x[i + j + h];
                x[i + j]     = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    const double inv = 1.0 / sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

static void fwht128_1d_i32(int32_t x[128]) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                int32_t a = x[i + j];
                int32_t b = x[i + j + h];
                x[i + j]     = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
}

static void fwht128_2d_i32(int32_t blk[128 * 128]) {
    for (int r = 0; r < 128; ++r) fwht128_1d_i32(&blk[r * 128]);
    int32_t col[128];
    for (int c = 0; c < 128; ++c) {
        for (int r = 0; r < 128; ++r) col[r] = blk[r * 128 + c];
        fwht128_1d_i32(col);
        for (int r = 0; r < 128; ++r) blk[r * 128 + c] = col[r];
    }
}

/* ---- TFP6 Container Structures & Helpers ---- */
typedef struct {
    char     name[56];
    uint32_t R, C, orig_R, orig_C;
    uint32_t rate_x2, flags;
    uint32_t sc_off, su_off, sv_off;
    float    snr_db;
    uint64_t word_off, word_count, weight_xxh64, block_meta_off;
} Tfp6Meta;

typedef struct {
    uint8_t  *buf;
    size_t    sz;
    uint32_t  num_tensors;
    uint32_t  hdr_flags;
    uint64_t  off_meta, off_scales, off_su_sv, off_weights;
    uint64_t  tot_scales, tot_words;
    uint64_t  max_susv_end_byte;
    Tfp6Meta *metas;
} Tfp6Shard;

static uint8_t *read_entire_file(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static bool write_f32_file(const char *path, const float *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    uint8_t *tmp = (uint8_t *)malloc(n * 4u);
    if (!tmp) { fclose(f); return false; }
    for (size_t i = 0; i < n; ++i) write_le32(tmp + i * 4u, f32_to_u32(data[i]));
    bool ok = (fwrite(tmp, 1u, n * 4u, f) == n * 4u);
    free(tmp);
    fclose(f);
    return ok;
}

static bool check_range_u64(uint64_t off, uint64_t len, uint64_t limit) {
    return off <= limit && len <= limit - off;
}

static bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b != 0ULL && a > UINT64_MAX / b) return false;
    *out = a * b;
    return true;
}

static uint64_t rowblk_meta_pad(uint32_t nbr) {
    return (8ULL - ((uint64_t)nbr & 7ULL)) & 7ULL;
}

static uint64_t rowblk_meta_bytes(uint32_t nbr) {
    return ((uint64_t)nbr + rowblk_meta_pad(nbr)) + ((uint64_t)nbr + 1ULL) * 8ULL;
}

static void print_json_escaped(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\') { putchar('\\'); putchar((int)*p); }
        else if (*p < 0x20u) printf("\\u%04x", (unsigned)*p);
        else putchar((int)*p);
    }
    putchar('"');
}

static void tfp6_free_shard(Tfp6Shard *sh) {
    free(sh->metas);
    free(sh->buf);
    memset(sh, 0, sizeof(*sh));
}

static bool tfp6_open_and_validate(const char *path, Tfp6Shard *sh) {
    memset(sh, 0, sizeof(*sh));
    sh->buf = read_entire_file(path, &sh->sz);
    if (!sh->buf) return false;
    if (sh->sz < 64u || (sh->sz % ALIGN_16K) != 0u) {
        fprintf(stderr, "ERROR: TFP6 file size %zu not 16 KiB aligned or truncated\n", sh->sz);
        tfp6_free_shard(sh);
        return false;
    }

    uint32_t magic = read_le32(sh->buf + 0);
    uint32_t ver   = read_le32(sh->buf + 4);
    sh->num_tensors = read_le32(sh->buf + 8);
    sh->hdr_flags   = read_le32(sh->buf + 12);
    sh->off_meta    = read_le64(sh->buf + 16);
    sh->off_scales  = read_le64(sh->buf + 24);
    sh->off_su_sv   = read_le64(sh->buf + 32);
    sh->off_weights = read_le64(sh->buf + 40);
    sh->tot_scales  = read_le64(sh->buf + 48);
    sh->tot_words   = read_le64(sh->buf + 56);

    if (magic != MAGIC_TFP6 || ver != FORMAT_VER) {
        fprintf(stderr, "ERROR: bad TFP6 header magic=0x%08x ver=%u\n", magic, ver);
        tfp6_free_shard(sh);
        return false;
    }
    if (!valid_hdr_flags(sh->hdr_flags)) {
        fprintf(stderr, "ERROR: unknown or contradictory TFP6 header flags=0x%08x\n", sh->hdr_flags);
        tfp6_free_shard(sh);
        return false;
    }
    if ((sh->off_scales % ALIGN_16K) != 0ULL || (sh->off_su_sv % ALIGN_16K) != 0ULL ||
        (sh->off_weights % ALIGN_16K) != 0ULL) {
        fprintf(stderr, "ERROR: TFP6 section offset not 16 KiB aligned\n");
        tfp6_free_shard(sh);
        return false;
    }

    uint64_t meta_bytes = 0ULL, sc_bytes = 0ULL, w_bytes = 0ULL;
    if (!checked_mul_u64((uint64_t)sh->num_tensors, 128ULL, &meta_bytes) ||
        !checked_mul_u64(sh->tot_scales, 2ULL, &sc_bytes) ||
        !checked_mul_u64(sh->tot_words, 4ULL, &w_bytes) ||
        sh->off_meta < 64ULL ||
        !check_range_u64(sh->off_meta, meta_bytes, sh->off_scales) ||
        !check_range_u64(sh->off_scales, sc_bytes, sh->off_su_sv) ||
        sh->off_su_sv > sh->off_weights ||
        !check_range_u64(sh->off_weights, w_bytes, (uint64_t)sh->sz)) {
        fprintf(stderr, "ERROR: TFP6 section overlap or out of bounds\n");
        tfp6_free_shard(sh);
        return false;
    }

    sh->metas = (Tfp6Meta *)calloc(sh->num_tensors ? sh->num_tensors : 1u, sizeof(Tfp6Meta));
    if (!sh->metas) { tfp6_free_shard(sh); return false; }

    uint64_t susv_cap_halfs = (sh->off_weights - sh->off_su_sv) / 2ULL;
    sh->max_susv_end_byte = sh->off_su_sv;

    for (uint32_t i = 0u; i < sh->num_tensors; ++i) {
        const uint8_t *p = sh->buf + sh->off_meta + (uint64_t)i * 128ULL;
        Tfp6Meta *m = &sh->metas[i];
        memcpy(m->name, p, 56u);
        size_t nlen = 0u;
        while (nlen < 56u && m->name[nlen] != '\0') ++nlen;
        if (nlen == 0u || nlen == 56u) {
            fprintf(stderr, "ERROR: empty or unterminated tensor name at %u\n", i);
            tfp6_free_shard(sh);
            return false;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (strcmp(sh->metas[j].name, m->name) == 0) {
                fprintf(stderr, "ERROR: duplicate tensor name '%s'\n", m->name);
                tfp6_free_shard(sh);
                return false;
            }
        }
        m->R              = read_le32(p + 56);
        m->C              = read_le32(p + 60);
        m->orig_R         = read_le32(p + 64);
        m->orig_C         = read_le32(p + 68);
        m->rate_x2        = read_le32(p + 72);
        m->flags          = read_le32(p + 76);
        m->sc_off         = read_le32(p + 80);
        m->su_off         = read_le32(p + 84);
        m->sv_off         = read_le32(p + 88);
        m->snr_db         = read_f32_le(p + 92);
        m->word_off       = read_le64(p + 96);
        m->word_count     = read_le64(p + 104);
        m->weight_xxh64   = read_le64(p + 112);
        m->block_meta_off = read_le64(p + 120);

        if ((m->flags & ~VALID_META_FLAGS) != 0u || !isfinite(m->snr_db)) {
            fprintf(stderr, "ERROR: invalid flags=0x%x or non-finite snr_db on '%s'\n", m->flags, m->name);
            tfp6_free_shard(sh);
            return false;
        }
        if (m->R == 0u || m->C == 0u || (m->R % 128u) != 0u || (m->C % 128u) != 0u ||
            (m->orig_R != 0u && (m->orig_R > m->R || m->R - m->orig_R >= 128u)) ||
            (m->orig_C != 0u && (m->orig_C > m->C || m->C - m->orig_C >= 128u))) {
            fprintf(stderr, "ERROR: invalid dims on '%s'\n", m->name);
            tfp6_free_shard(sh);
            return false;
        }
        if (m->flags & FLAG_HAS_SU) {
            if (m->su_off == NO_VEC || !check_range_u64((uint64_t)m->su_off, (uint64_t)m->C, susv_cap_halfs)) {
                fprintf(stderr, "ERROR: invalid su_off on '%s'\n", m->name);
                tfp6_free_shard(sh);
                return false;
            }
            uint64_t end_b = sh->off_su_sv + ((uint64_t)m->su_off + (uint64_t)m->C) * 2ULL;
            if (end_b > sh->max_susv_end_byte) sh->max_susv_end_byte = end_b;
        }
        if (m->flags & FLAG_HAS_SV) {
            if (m->sv_off == NO_VEC || !check_range_u64((uint64_t)m->sv_off, (uint64_t)m->R, susv_cap_halfs)) {
                fprintf(stderr, "ERROR: invalid sv_off on '%s'\n", m->name);
                tfp6_free_shard(sh);
                return false;
            }
            uint64_t end_b = sh->off_su_sv + ((uint64_t)m->sv_off + (uint64_t)m->R) * 2ULL;
            if (end_b > sh->max_susv_end_byte) sh->max_susv_end_byte = end_b;
        }
    }
    return true;
}

static bool tfp6_validate_tensor_meta_and_xxh(
    const Tfp6Shard *sh,
    const Tfp6Meta *m,
    uint8_t *rb_rates,
    uint64_t *rb_offs
) {
    uint32_t nbr = m->R / 128u;
    uint32_t nbc = m->C / 128u;
    bool per_rb = (m->flags & FLAG_PER_ROWBLK_RATE) != 0u;

    if (!per_rb) {
        if (!valid_rate_x2(m->rate_x2) || m->block_meta_off != 0ULL) {
            fprintf(stderr, "ERROR: invalid uniform rate_x2=%u or block_meta_off on '%s'\n", m->rate_x2, m->name);
            return false;
        }
        uint64_t exp_w = (uint64_t)nbr * (uint64_t)nbc * 256ULL * (uint64_t)m->rate_x2;
        if (m->word_count != exp_w) {
            fprintf(stderr, "ERROR: uniform word_count mismatch on '%s'\n", m->name);
            return false;
        }
        rb_offs[0] = 0ULL;
        for (uint32_t br = 0u; br < nbr; ++br) {
            rb_rates[br] = (uint8_t)m->rate_x2;
            rb_offs[br + 1u] = rb_offs[br] + (uint64_t)nbc * 256ULL * (uint64_t)m->rate_x2;
        }
    } else {
        uint64_t bm_bytes = rowblk_meta_bytes(nbr);
        if (m->rate_x2 != 0u ||
            m->block_meta_off == 0ULL ||
            (m->block_meta_off & 7ULL) != 0ULL ||
            m->block_meta_off < sh->max_susv_end_byte ||
            !check_range_u64(m->block_meta_off, bm_bytes, sh->off_weights)) {
            fprintf(stderr, "ERROR: invalid mixed block_meta_off or rate_x2 on '%s'\n", m->name);
            return false;
        }
        const uint8_t *bm = sh->buf + m->block_meta_off;
        uint64_t pad = rowblk_meta_pad(nbr);
        for (uint64_t pi = 0ULL; pi < pad; ++pi) {
            if (bm[nbr + pi] != 0u) {
                fprintf(stderr, "ERROR: non-zero padding in block_meta on '%s'\n", m->name);
                return false;
            }
        }
        uint64_t offs_pos = (uint64_t)nbr + pad;
        uint64_t cur = 0ULL;
        rb_offs[0] = read_le64(bm + offs_pos);
        if (rb_offs[0] != 0ULL) {
            fprintf(stderr, "ERROR: rowblk_word_offs[0] != 0 on '%s'\n", m->name);
            return false;
        }
        for (uint32_t br = 0u; br < nbr; ++br) {
            uint8_t r = bm[br];
            if (!valid_rate_x2(r)) {
                fprintf(stderr, "ERROR: invalid rowblk_rates[%u]=%u on '%s'\n", br, r, m->name);
                return false;
            }
            rb_rates[br] = r;
            cur += (uint64_t)nbc * 256ULL * (uint64_t)r;
            uint64_t nxt = read_le64(bm + offs_pos + (uint64_t)(br + 1u) * 8ULL);
            if (nxt != cur) {
                fprintf(stderr, "ERROR: rowblk_word_offs[%u] mismatch on '%s'\n", br + 1u, m->name);
                return false;
            }
            rb_offs[br + 1u] = nxt;
        }
        if (cur != m->word_count) {
            fprintf(stderr, "ERROR: rowblk_word_offs[%u] != word_count on '%s'\n", nbr, m->name);
            return false;
        }
    }

    uint64_t n_sc = (uint64_t)nbr * (uint64_t)nbc;
    if (!check_range_u64((uint64_t)m->sc_off, n_sc, sh->tot_scales) ||
        !check_range_u64(m->word_off, m->word_count, sh->tot_words)) {
        fprintf(stderr, "ERROR: scale or weight range out of bounds on '%s'\n", m->name);
        return false;
    }

    const uint8_t *w_ptr = sh->buf + sh->off_weights + m->word_off * 4ULL;
    uint64_t got_xxh = xxh64(w_ptr, (size_t)(m->word_count * 4ULL), 0ULL);
    if (got_xxh != m->weight_xxh64) {
        fprintf(stderr, "ERROR: weight XXH64 mismatch on '%s': got 0x%016llx, expected 0x%016llx\n",
                m->name, (unsigned long long)got_xxh, (unsigned long long)m->weight_xxh64);
        return false;
    }
    return true;
}

static bool tfq6_decode_matrix_i8(
    const Tfp6Shard *sh,
    const Tfp6Meta *m,
    const uint8_t *rb_rates,
    const uint64_t *rb_offs,
    int8_t *W_i8
) {
    uint32_t nbr = m->R / 128u, nbc = m->C / 128u;
    const uint8_t *w_ptr = sh->buf + sh->off_weights + m->word_off * 4ULL;
    uint32_t tile_w[48];
    int8_t tile_i8[256];

    for (uint32_t br = 0u; br < nbr; ++br) {
        uint32_t r2 = rb_rates[br];
        uint32_t tw = 4u * r2;
        uint64_t rb_base = rb_offs[br];
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            uint64_t blk_base = rb_base + (uint64_t)bc * 64ULL * (uint64_t)tw;
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                for (uint32_t tr8 = 0u; tr8 < 8u; ++tr8) {
                    uint64_t t_base = blk_base + (uint64_t)(8u * tc8 + tr8) * (uint64_t)tw;
                    for (uint32_t wi = 0u; wi < tw; ++wi) {
                        tile_w[wi] = read_le32(w_ptr + (t_base + wi) * 4ULL);
                    }
                    if (!tfq6_decode_tile_i8(tile_w, r2, tile_i8, NULL)) return false;
                    for (uint32_t rr = 0u; rr < 16u; ++rr) {
                        int8_t *dst = W_i8 + (size_t)(br * 128u + tr8 * 16u + rr) * (size_t)m->C
                                           + (size_t)(bc * 128u + tc8 * 16u);
                        memcpy(dst, tile_i8 + rr * 16u, 16u);
                    }
                }
            }
        }
    }
    return true;
}

/* ---- Normative Full-Matrix Dequantization -> float32[orig_R, orig_C] ---- */
static bool tfq6_dequant_matrix_f32(
    const Tfp6Shard *sh,
    const Tfp6Meta *m,
    const uint8_t *rb_rates,
    const uint64_t *rb_offs,
    float *W_out_f32
) {
    uint32_t nbr = m->R / 128u, nbc = m->C / 128u;
    uint32_t eff_R = m->orig_R ? m->orig_R : m->R;
    uint32_t eff_C = m->orig_C ? m->orig_C : m->C;

    int8_t *W_i8 = (int8_t *)malloc((size_t)m->R * (size_t)m->C);
    double *W_f64 = (double *)malloc((size_t)m->R * (size_t)m->C * sizeof(double));
    if (!W_i8 || !W_f64) { free(W_i8); free(W_f64); return false; }

    if (!tfq6_decode_matrix_i8(sh, m, rb_rates, rb_offs, W_i8)) {
        free(W_i8); free(W_f64); return false;
    }

    int32_t blk[128 * 128];
    for (uint32_t br = 0u; br < nbr; ++br) {
        double unit = (double)u32_to_f32(TFQ6_RATES[rb_rates[br]].unit_u32);
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            uint16_t sc_h = read_le16(sh->buf + sh->off_scales + ((uint64_t)m->sc_off + (uint64_t)br * nbc + bc) * 2ULL);
            if (!f16_is_finite(sc_h)) {
                fprintf(stderr, "ERROR: non-finite scale on '%s'\n", m->name);
                free(W_i8); free(W_f64); return false;
            }
            double sc_u_inv = (double)f16_to_f32(sc_h) * unit * 0.0078125; /* 1/128 exact */
            for (uint32_t rr = 0u; rr < 128u; ++rr) {
                const int8_t *srow = W_i8 + (size_t)(br * 128u + rr) * (size_t)m->C + (size_t)(bc * 128u);
                for (uint32_t cc = 0u; cc < 128u; ++cc) {
                    blk[(size_t)rr * 128u + cc] = (int32_t)srow[cc];
                }
            }
            fwht128_2d_i32(blk);
            for (uint32_t rr = 0u; rr < 128u; ++rr) {
                double *drow = W_f64 + (size_t)(br * 128u + rr) * (size_t)m->C + (size_t)(bc * 128u);
                for (uint32_t cc = 0u; cc < 128u; ++cc) {
                    drow[cc] = (double)blk[(size_t)rr * 128u + cc] * sc_u_inv;
                }
            }
        }
    }

    if (m->flags & FLAG_HAS_SV) {
        for (uint32_t r = 0u; r < m->R; ++r) {
            uint16_t sv_h = read_le16(sh->buf + sh->off_su_sv + ((uint64_t)m->sv_off + r) * 2ULL);
            if (!f16_is_finite(sv_h)) {
                fprintf(stderr, "ERROR: non-finite sv on '%s'\n", m->name);
                free(W_i8); free(W_f64); return false;
            }
            double sv = (double)f16_to_f32(sv_h);
            double *row = W_f64 + (size_t)r * (size_t)m->C;
            for (uint32_t c = 0u; c < m->C; ++c) row[c] *= sv;
        }
    }
    if (m->flags & FLAG_HAS_SU) {
        for (uint32_t c = 0u; c < m->C; ++c) {
            uint16_t su_h = read_le16(sh->buf + sh->off_su_sv + ((uint64_t)m->su_off + c) * 2ULL);
            if (!f16_is_finite(su_h)) {
                fprintf(stderr, "ERROR: non-finite su on '%s'\n", m->name);
                free(W_i8); free(W_f64); return false;
            }
            double su = (double)f16_to_f32(su_h);
            for (uint32_t r = 0u; r < m->R; ++r) W_f64[(size_t)r * (size_t)m->C + c] *= su;
        }
    }

    for (uint32_t r = 0u; r < eff_R; ++r) {
        for (uint32_t c = 0u; c < eff_C; ++c) {
            W_out_f32[(size_t)r * (size_t)eff_C + c] = (float)W_f64[(size_t)r * (size_t)m->C + c];
        }
    }
    free(W_i8);
    free(W_f64);
    return true;
}

/* ---- Normative A16 (Unquantized Activation) Rotated-Domain Reference GEMM ---- */
static bool tfq6_gemm_a16_ref(
    const Tfp6Shard *sh,
    const Tfp6Meta *m,
    const uint8_t *rb_rates,
    const uint64_t *rb_offs,
    const float *X_f32,
    uint32_t M,
    float *Y_out_f32
) {
    uint32_t nbr = m->R / 128u, nbc = m->C / 128u;
    uint32_t eff_R = m->orig_R ? m->orig_R : m->R;
    uint32_t eff_C = m->orig_C ? m->orig_C : m->C;

    int8_t *W_i8 = (int8_t *)malloc((size_t)m->R * (size_t)m->C);
    double *X_rot = (double *)malloc((size_t)M * (size_t)m->C * sizeof(double));
    double *su = NULL, *sv = NULL;
    if (!W_i8 || !X_rot) { free(W_i8); free(X_rot); return false; }
    if (!tfq6_decode_matrix_i8(sh, m, rb_rates, rb_offs, W_i8)) {
        free(W_i8); free(X_rot); return false;
    }

    if (m->flags & FLAG_HAS_SU) {
        su = (double *)malloc((size_t)m->C * sizeof(double));
        for (uint32_t c = 0u; c < m->C; ++c) {
            uint16_t h = read_le16(sh->buf + sh->off_su_sv + ((uint64_t)m->su_off + c) * 2ULL);
            if (!f16_is_finite(h)) { free(su); free(W_i8); free(X_rot); return false; }
            su[c] = (double)f16_to_f32(h);
        }
    }
    if (m->flags & FLAG_HAS_SV) {
        sv = (double *)malloc((size_t)m->R * sizeof(double));
        for (uint32_t r = 0u; r < m->R; ++r) {
            uint16_t h = read_le16(sh->buf + sh->off_su_sv + ((uint64_t)m->sv_off + r) * 2ULL);
            if (!f16_is_finite(h)) { free(su); free(sv); free(W_i8); free(X_rot); return false; }
            sv[r] = (double)f16_to_f32(h);
        }
    }

    for (uint32_t row = 0u; row < M; ++row) {
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            double v[128];
            uint32_t c0 = bc * 128u;
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint32_t c = c0 + j;
                double xv = (c < eff_C) ? (double)X_f32[(size_t)row * eff_C + c] : 0.0;
                if (su) xv *= su[c];
                v[j] = xv;
            }
            fwht128_1d(v);
            memcpy(X_rot + (size_t)row * m->C + c0, v, 128u * sizeof(double));
        }
    }

    for (uint32_t row = 0u; row < M; ++row) {
        for (uint32_t br = 0u; br < nbr; ++br) {
            double unit = (double)u32_to_f32(TFQ6_RATES[rb_rates[br]].unit_u32);
            double y_rot[128];
            for (uint32_t rr = 0u; rr < 128u; ++rr) y_rot[rr] = 0.0;
            for (uint32_t bc = 0u; bc < nbc; ++bc) {
                uint16_t sc_h = read_le16(sh->buf + sh->off_scales + ((uint64_t)m->sc_off + (uint64_t)br * nbc + bc) * 2ULL);
                if (!f16_is_finite(sc_h)) { free(su); free(sv); free(W_i8); free(X_rot); return false; }
                double sc_u = (double)f16_to_f32(sc_h) * unit;
                const double *xr = X_rot + (size_t)row * m->C + bc * 128u;
                for (uint32_t rr = 0u; rr < 128u; ++rr) {
                    const int8_t *wr = W_i8 + (size_t)(br * 128u + rr) * m->C + bc * 128u;
                    double acc = 0.0;
                    for (uint32_t cc = 0u; cc < 128u; ++cc) acc += xr[cc] * (double)wr[cc];
                    y_rot[rr] += acc * sc_u;
                }
            }
            fwht128_1d(y_rot);
            for (uint32_t rr = 0u; rr < 128u; ++rr) {
                uint32_t gr = br * 128u + rr;
                double yv = sv ? (y_rot[rr] * sv[gr]) : y_rot[rr];
                if (gr < eff_R) Y_out_f32[(size_t)row * eff_R + gr] = (float)yv;
            }
        }
    }

    free(su);
    free(sv);
    free(W_i8);
    free(X_rot);
    return true;
}

/* ---- Normative A8 (FLAG_A8_HADAMARD) INT8-Activation Reference GEMM ---- */
static bool tfq6_gemm_a8_ref(
    const Tfp6Shard *sh,
    const Tfp6Meta *m,
    const uint8_t *rb_rates,
    const uint64_t *rb_offs,
    const float *X_f32,
    uint32_t M,
    float *Y_out_f32
) {
    uint32_t nbr = m->R / 128u, nbc = m->C / 128u;
    uint32_t eff_R = m->orig_R ? m->orig_R : m->R;
    uint32_t eff_C = m->orig_C ? m->orig_C : m->C;

    int8_t *W_i8 = (int8_t *)malloc((size_t)m->R * (size_t)m->C);
    int8_t *X_i8 = (int8_t *)malloc((size_t)M * (size_t)m->C);
    double *X_sc = (double *)malloc((size_t)M * (size_t)nbc * sizeof(double));
    double *su = NULL, *sv = NULL;
    if (!W_i8 || !X_i8 || !X_sc) { free(W_i8); free(X_i8); free(X_sc); return false; }
    if (!tfq6_decode_matrix_i8(sh, m, rb_rates, rb_offs, W_i8)) {
        free(W_i8); free(X_i8); free(X_sc); return false;
    }

    if (m->flags & FLAG_HAS_SU) {
        su = (double *)malloc((size_t)m->C * sizeof(double));
        for (uint32_t c = 0u; c < m->C; ++c) {
            uint16_t h = read_le16(sh->buf + sh->off_su_sv + ((uint64_t)m->su_off + c) * 2ULL);
            if (!f16_is_finite(h)) { free(su); free(W_i8); free(X_i8); free(X_sc); return false; }
            su[c] = (double)f16_to_f32(h);
        }
    }
    if (m->flags & FLAG_HAS_SV) {
        sv = (double *)malloc((size_t)m->R * sizeof(double));
        for (uint32_t r = 0u; r < m->R; ++r) {
            uint16_t h = read_le16(sh->buf + sh->off_su_sv + ((uint64_t)m->sv_off + r) * 2ULL);
            if (!f16_is_finite(h)) { free(su); free(sv); free(W_i8); free(X_i8); free(X_sc); return false; }
            sv[r] = (double)f16_to_f32(h);
        }
    }

    /* 1. FWHT-128(X * su) -> dynamic per-row-group symmetric INT8 quantization */
    for (uint32_t row = 0u; row < M; ++row) {
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            double v[128];
            uint32_t c0 = bc * 128u;
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint32_t c = c0 + j;
                double xv = (c < eff_C) ? (double)X_f32[(size_t)row * eff_C + c] : 0.0;
                if (su) xv *= su[c];
                v[j] = xv;
            }
            fwht128_1d(v);
            double amax = 0.0;
            for (uint32_t j = 0u; j < 128u; ++j) {
                double av = fabs(v[j]);
                if (av > amax) amax = av;
            }
            int8_t *xdst = X_i8 + (size_t)row * m->C + c0;
            if (amax > 0.0) {
                double sc = amax / 127.0;
                double inv_sc = 1.0 / sc;
                X_sc[(size_t)row * nbc + bc] = sc;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    double q = rint(v[j] * inv_sc);
                    if (q < -127.0) q = -127.0;
                    if (q >  127.0) q =  127.0;
                    xdst[j] = (int8_t)((int)q);
                }
            } else {
                X_sc[(size_t)row * nbc + bc] = 0.0;
                memset(xdst, 0, 128u);
            }
        }
    }

    /* 2. Exact int32 dot product -> scale -> inv-FWHT-128 -> sv */
    for (uint32_t row = 0u; row < M; ++row) {
        for (uint32_t br = 0u; br < nbr; ++br) {
            double unit = (double)u32_to_f32(TFQ6_RATES[rb_rates[br]].unit_u32);
            double y_rot[128];
            for (uint32_t rr = 0u; rr < 128u; ++rr) y_rot[rr] = 0.0;
            for (uint32_t bc = 0u; bc < nbc; ++bc) {
                uint16_t sc_h = read_le16(sh->buf + sh->off_scales + ((uint64_t)m->sc_off + (uint64_t)br * nbc + bc) * 2ULL);
                if (!f16_is_finite(sc_h)) { free(su); free(sv); free(W_i8); free(X_i8); free(X_sc); return false; }
                double sc_tot = X_sc[(size_t)row * nbc + bc] * ((double)f16_to_f32(sc_h) * unit);
                const int8_t *xi = X_i8 + (size_t)row * m->C + bc * 128u;
                for (uint32_t rr = 0u; rr < 128u; ++rr) {
                    const int8_t *wr = W_i8 + (size_t)(br * 128u + rr) * m->C + bc * 128u;
                    int32_t dot_i32 = 0;
                    for (uint32_t cc = 0u; cc < 128u; ++cc) {
                        dot_i32 += (int32_t)wr[cc] * (int32_t)xi[cc];
                    }
                    y_rot[rr] += (double)dot_i32 * sc_tot;
                }
            }
            fwht128_1d(y_rot);
            for (uint32_t rr = 0u; rr < 128u; ++rr) {
                uint32_t gr = br * 128u + rr;
                double yv = sv ? (y_rot[rr] * sv[gr]) : y_rot[rr];
                if (gr < eff_R) Y_out_f32[(size_t)row * eff_R + gr] = (float)yv;
            }
        }
    }

    free(su);
    free(sv);
    free(W_i8);
    free(X_i8);
    free(X_sc);
    return true;
}

/* ---- Normative KV4 (FLAG_KV4) Attention Cache Rows ---- */
static uint8_t e4m3_from_f32(float v) { /* round to nearest even, |v| <= 256 */
    float a = fabsf(v);
    uint32_t mag;
    if (a < 0.015625f) {
        mag = (uint32_t)rintf(a * 512.0f);
    } else {
        int k = 0;
        uint32_t q = (uint32_t)rintf(frexpf(a, &k) * 16.0f); /* 8..16: a carry moves the exponent by itself */
        mag = ((uint32_t)(k + 5) << 3) + q;
    }
    return (uint8_t)(mag | ((v < 0.0f && mag != 0u) ? 0x80u : 0u));
}

static float e4m3_to_f32(uint8_t c) {
    uint32_t e = (c >> 3) & 15u, m = c & 7u;
    float a = e ? ldexpf((float)(8u + m), (int)e - 10) : (float)m / 512.0f;
    return (c & 0x80u) ? -a : a;
}

static bool kv_row_scale(const float *x, uint32_t n, float *s) {
    float amax = 0.0f;
    for (uint32_t j = 0u; j < n; ++j) {
        if (!isfinite(x[j]) || (f32_to_u32(x[j]) & 0xFFFFu) != 0u) return false; /* a finite BF16 value */
        if (fabsf(x[j]) > amax) amax = fabsf(x[j]);
    }
    *s = 1.0f;
    if (amax > 0.0f) {
        int e = 0;
        if (frexpf(amax, &e) == 0.5f) --e; /* ceil(log2(amax)) */
        *s = ldexpf(1.0f, e - 8 < -126 ? -126 : e - 8);
    }
    return true;
}

static bool tfq6_kv4_segment_ref(const float *x, uint32_t n, float *out) {
    static const float mags[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    static const float ties[7] = { 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f };
    float s;
    if (n % 16u != 0u || !kv_row_scale(x, n, &s)) return false;
    for (uint32_t b0 = 0u; b0 < n; b0 += 16u) {
        float bmax = 0.0f;
        for (uint32_t j = b0; j < b0 + 16u; ++j) if (fabsf(x[j] / s) > bmax) bmax = fabsf(x[j] / s);
        float b = e4m3_to_f32(e4m3_from_f32(bmax / 6.0f));
        for (uint32_t j = b0; j < b0 + 16u; ++j) {
            float y = b > 0.0f ? fabsf((x[j] / s) / b) : 0.0f;
            uint32_t c = 0u;
            while (c < 7u && y >= ties[c]) ++c;
            out[j] = c == 0u ? 0.0f : (x[j] < 0.0f ? -(mags[c] * b) * s : (mags[c] * b) * s);
        }
    }
    return true;
}

static bool tfq6_kv8_segment_ref(const float *x, uint32_t n, float *out) {
    float s;
    if (!kv_row_scale(x, n, &s)) return false;
    for (uint32_t j = 0u; j < n; ++j) out[j] = e4m3_to_f32(e4m3_from_f32(x[j] / s)) * s;
    return true;
}

/* ---- Normative KVT (FLAG_KVT) Attention Cache Rows ---- */
static bool tfq6_ki8_segment_ref(const float *x, uint32_t n, float *out) {
    float s;
    if (!kv_row_scale(x, n, &s)) return false;
    s *= 2.0f;
    for (uint32_t j = 0u; j < n; ++j) out[j] = fminf(fmaxf(rintf(x[j] / s), -127.0f), 127.0f) * s + 0.0f;
    return true;
}

static float bf16_rn(float v) { /* binary32 to the nearest BF16 value, ties to even; a zero has no sign */
    uint32_t u = f32_to_u32(v);
    return u32_to_f32((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u) + 0.0f;
}

static bool tfq6_kvt_segment_ref(const uint32_t *words, uint32_t n, uint32_t rate_x2, float s, float *out) {
    int8_t w_i8[256];
    if (n < 256u || (n & (n - 1u)) != 0u || !isfinite(s) || s < 0.0f) return false;
    for (uint32_t k = 0u; k < n / 256u; ++k) {
        if (!tfq6_decode_tile_i8(words + (size_t)k * 4u * rate_x2, rate_x2, w_i8, NULL)) return false;
        for (uint32_t j = 0u; j < 256u; ++j) {
            out[k * 256u + j] = bf16_rn((float)w_i8[j] * s);
            if (!isfinite(out[k * 256u + j])) return false;
        }
    }
    return true;
}

static uint64_t hash_f32_le(const float *arr, size_t n) {
    uint8_t *tmp = (uint8_t *)malloc(n * 4u);
    if (!tmp) return 0ULL;
    for (size_t i = 0; i < n; ++i) write_le32(tmp + i * 4u, f32_to_u32(arr[i]));
    uint64_t h = xxh64(tmp, n * 4u, 0ULL);
    free(tmp);
    return h;
}

static int cmd_decode_tile(uint32_t rate_x2, int n_hex, char **hex_args) {
    if (!valid_rate_x2(rate_x2)) {
        fprintf(stderr, "ERROR: invalid rate_x2=%u\n", rate_x2);
        return 1;
    }
    uint32_t tw = 4u * rate_x2;
    if ((uint32_t)n_hex != tw) {
        fprintf(stderr, "ERROR: expected %u words for rate_x2=%u, got %d\n", tw, rate_x2, n_hex);
        return 1;
    }
    uint32_t words[48];
    for (uint32_t i = 0u; i < tw; ++i) words[i] = (uint32_t)strtoul(hex_args[i], NULL, 0);

    int8_t tile_i8[256];
    uint32_t states[64];
    if (!tfq6_decode_tile_i8(words, rate_x2, tile_i8, states)) return 1;

    int max_abs = 0;
    int64_t sum_i64 = 0, l2_i64 = 0;
    float tile_f32[256];
    float unit = u32_to_f32(TFQ6_RATES[rate_x2].unit_u32);
    for (uint32_t i = 0u; i < 256u; ++i) {
        int v = (int)tile_i8[i];
        int av = v < 0 ? -v : v;
        if (av > max_abs) max_abs = av;
        sum_i64 += (int64_t)v;
        l2_i64  += (int64_t)v * (int64_t)v;
        tile_f32[i] = (float)v * unit;
    }
    uint64_t i8_xxh  = xxh64((const uint8_t *)tile_i8, 256u, 0ULL);
    uint64_t f32_xxh = hash_f32_le(tile_f32, 256u);

    printf("{\"rate_x2\":%u,\"max_abs_i8\":%d,\"tile_i8_xxh64\":\"0x%016llx\","
           "\"tile_f32_xxh64\":\"0x%016llx\",\"tile_sum_i64\":%" PRId64 ",\"tile_l2_i64\":%" PRId64 ","
           "\"first8_states\":[",
           rate_x2, max_abs, (unsigned long long)i8_xxh, (unsigned long long)f32_xxh, sum_i64, l2_i64);
    for (int i = 0; i < 8; ++i) printf("%s%u", i ? "," : "", states[i]);
    printf("],\"last8_states\":[");
    for (int i = 56; i < 64; ++i) printf("%s%u", (i > 56) ? "," : "", states[i]);
    printf("]}\n");
    return 0;
}

static int cmd_decode_shard(const char *shard_path, const char *dump_dir) {
    Tfp6Shard sh;
    if (!tfp6_open_and_validate(shard_path, &sh)) return 1;

    printf("{\"num_tensors\":%u,\"hdr_flags\":%u,\"tensors\":[", sh.num_tensors, sh.hdr_flags);
    for (uint32_t ti = 0u; ti < sh.num_tensors; ++ti) {
        const Tfp6Meta *m = &sh.metas[ti];
        uint32_t nbr = m->R / 128u;
        uint32_t eff_R = m->orig_R ? m->orig_R : m->R;
        uint32_t eff_C = m->orig_C ? m->orig_C : m->C;
        uint8_t *rb_rates = (uint8_t *)malloc(nbr);
        uint64_t *rb_offs = (uint64_t *)malloc((size_t)(nbr + 1u) * sizeof(uint64_t));
        float *W = (float *)malloc((size_t)eff_R * (size_t)eff_C * sizeof(float));
        if (!rb_rates || !rb_offs || !W ||
            !tfp6_validate_tensor_meta_and_xxh(&sh, m, rb_rates, rb_offs) ||
            !tfq6_dequant_matrix_f32(&sh, m, rb_rates, rb_offs, W)) {
            free(rb_rates); free(rb_offs); free(W);
            tfp6_free_shard(&sh);
            return 1;
        }

        if (dump_dir) {
            char pbuf[1024];
            snprintf(pbuf, sizeof(pbuf), "%s/tensor_%u.f32", dump_dir, ti);
            if (!write_f32_file(pbuf, W, (size_t)eff_R * (size_t)eff_C)) {
                fprintf(stderr, "ERROR: failed writing dump %s\n", pbuf);
                free(rb_rates); free(rb_offs); free(W);
                tfp6_free_shard(&sh);
                return 1;
            }
        }

        double sum_f64 = 0.0, l2_sq = 0.0;
        for (size_t idx = 0u; idx < (size_t)eff_R * (size_t)eff_C; ++idx) {
            double vd = (double)W[idx];
            sum_f64 += vd;
            l2_sq += vd * vd;
        }
        uint64_t w_f32_xxh = hash_f32_le(W, (size_t)eff_R * (size_t)eff_C);
        uint32_t sr[5] = { 0u, 0u, eff_R / 2u, eff_R - 1u, (eff_R * 3u) / 4u };
        uint32_t sc_idx[5] = { 0u, eff_C - 1u, eff_C / 2u, eff_C - 1u, eff_C / 3u };

        if (ti > 0u) putchar(',');
        printf("{\"name\":");
        print_json_escaped(m->name);
        printf(",\"R\":%u,\"C\":%u,\"orig_R\":%u,\"orig_C\":%u,"
               "\"rate_x2\":%u,\"flags\":%u,\"weight_xxh64\":\"0x%016llx\","
               "\"w_f32_xxh64\":\"0x%016llx\",\"l2_norm_f64\":%.17g,\"sum_f64\":%.17g,\"samples\":[",
               m->R, m->C, eff_R, eff_C, m->rate_x2, m->flags,
               (unsigned long long)m->weight_xxh64, (unsigned long long)w_f32_xxh,
               sqrt(l2_sq), sum_f64);
        for (int s = 0; s < 5; ++s) {
            float sv = W[(size_t)sr[s] * (size_t)eff_C + (size_t)sc_idx[s]];
            printf("%s[%u,%u,%.9g]", s ? "," : "", sr[s], sc_idx[s], (double)sv);
        }
        printf("]}");

        free(rb_rates);
        free(rb_offs);
        free(W);
    }
    printf("]}\n");
    tfp6_free_shard(&sh);
    return 0;
}

static int cmd_gemm_ref(
    const char *shard_path, const char *tname, const char *x_path, uint32_t M,
    const char *dump_a16, const char *dump_a8
) {
    Tfp6Shard sh;
    if (!tfp6_open_and_validate(shard_path, &sh)) return 1;
    const Tfp6Meta *m = NULL;
    for (uint32_t i = 0u; i < sh.num_tensors; ++i) {
        if (strcmp(sh.metas[i].name, tname) == 0) { m = &sh.metas[i]; break; }
    }
    if (!m) {
        fprintf(stderr, "ERROR: tensor '%s' not found in %s\n", tname, shard_path);
        tfp6_free_shard(&sh);
        return 1;
    }
    uint32_t nbr = m->R / 128u;
    uint32_t eff_R = m->orig_R ? m->orig_R : m->R;
    uint32_t eff_C = m->orig_C ? m->orig_C : m->C;
    uint8_t *rb_rates = (uint8_t *)malloc(nbr);
    uint64_t *rb_offs = (uint64_t *)malloc((size_t)(nbr + 1u) * sizeof(uint64_t));
    if (!rb_rates || !rb_offs || !tfp6_validate_tensor_meta_and_xxh(&sh, m, rb_rates, rb_offs)) {
        free(rb_rates); free(rb_offs); tfp6_free_shard(&sh); return 1;
    }

    size_t x_bytes = 0u;
    uint8_t *x_raw = read_entire_file(x_path, &x_bytes);
    if (!x_raw || x_bytes != (size_t)M * (size_t)eff_C * 4u) {
        fprintf(stderr, "ERROR: X file size mismatch (%zu vs %zu)\n", x_bytes, (size_t)M * eff_C * 4u);
        free(x_raw); free(rb_rates); free(rb_offs); tfp6_free_shard(&sh); return 1;
    }
    float *X = (float *)malloc((size_t)M * (size_t)eff_C * sizeof(float));
    float *Y16 = (float *)malloc((size_t)M * (size_t)eff_R * sizeof(float));
    float *Y8  = (float *)malloc((size_t)M * (size_t)eff_R * sizeof(float));
    if (!X || !Y16 || !Y8) {
        free(X); free(Y16); free(Y8); free(x_raw); free(rb_rates); free(rb_offs); tfp6_free_shard(&sh); return 1;
    }
    for (size_t i = 0u; i < (size_t)M * eff_C; ++i) X[i] = read_f32_le(x_raw + i * 4u);
    free(x_raw);

    bool ok16 = tfq6_gemm_a16_ref(&sh, m, rb_rates, rb_offs, X, M, Y16);
    bool ok8  = tfq6_gemm_a8_ref(&sh, m, rb_rates, rb_offs, X, M, Y8);
    if (!ok16 || !ok8) {
        free(X); free(Y16); free(Y8); free(rb_rates); free(rb_offs); tfp6_free_shard(&sh); return 1;
    }
    if (dump_a16 && !write_f32_file(dump_a16, Y16, (size_t)M * eff_R)) return 1;
    if (dump_a8  && !write_f32_file(dump_a8,  Y8,  (size_t)M * eff_R)) return 1;

    size_t n_out = (size_t)M * eff_R;
    double l16 = 0.0, l8 = 0.0, dot = 0.0;
    for (size_t i = 0u; i < n_out; ++i) {
        double a = (double)Y16[i], b = (double)Y8[i];
        l16 += a * a; l8 += b * b; dot += a * b;
    }
    double cos_sim = (l16 > 0.0 && l8 > 0.0) ? (dot / sqrt(l16 * l8)) : 0.0;
    uint64_t h16 = hash_f32_le(Y16, n_out);
    uint64_t h8  = hash_f32_le(Y8,  n_out);

    printf("{\"tensor\":");
    print_json_escaped(tname);
    printf(",\"M\":%u,\"orig_R\":%u,\"orig_C\":%u,"
           "\"a16_xxh64\":\"0x%016llx\",\"a8_xxh64\":\"0x%016llx\","
           "\"a16_l2_f64\":%.17g,\"a8_l2_f64\":%.17g,\"a8_vs_a16_cos\":%.12f}\n",
           M, eff_R, eff_C, (unsigned long long)h16, (unsigned long long)h8,
           sqrt(l16), sqrt(l8), cos_sim);

    free(X); free(Y16); free(Y8); free(rb_rates); free(rb_offs);
    tfp6_free_shard(&sh);
    return 0;
}

static int cmd_kv4_ref(const char *x_path, uint32_t rows, uint32_t n4, uint32_t n8, const char *dump) {
    size_t n = (size_t)n4 + n8, bytes = 0u;
    uint8_t *raw = read_entire_file(x_path, &bytes);
    float *x = (float *)malloc((size_t)rows * n * sizeof(float) + 1u);
    float *y = (float *)malloc((size_t)rows * n * sizeof(float) + 1u);
    bool ok = raw && x && y && bytes == (size_t)rows * n * 4u;
    for (size_t i = 0u; ok && i < (size_t)rows * n; ++i) x[i] = read_f32_le(raw + i * 4u);
    for (size_t r = 0u; ok && r < rows; ++r) {
        ok = tfq6_kv4_segment_ref(x + r * n, n4, y + r * n) && tfq6_kv8_segment_ref(x + r * n + n4, n8, y + r * n + n4);
    }
    if (ok && dump) ok = write_f32_file(dump, y, (size_t)rows * n);
    if (ok) printf("{\"rows\":%u,\"kv4_xxh64\":\"0x%016llx\"}\n", rows, (unsigned long long)hash_f32_le(y, (size_t)rows * n));
    else fprintf(stderr, "ERROR: KV4 rows: bad size, a width not divisible by 16, or a value that is not finite BF16\n");
    free(raw); free(x); free(y);
    return ok ? 0 : 1;
}

static int cmd_ki8_ref(const char *x_path, uint32_t rows, uint32_t n, const char *dump) {
    size_t all = (size_t)rows * n, bytes = 0u;
    uint8_t *raw = read_entire_file(x_path, &bytes);
    float *x = (float *)malloc(all * sizeof(float) + 1u);
    float *y = (float *)malloc(all * sizeof(float) + 1u);
    bool ok = raw && x && y && bytes == all * 4u;
    for (size_t i = 0u; ok && i < all; ++i) x[i] = read_f32_le(raw + i * 4u);
    for (size_t r = 0u; ok && r < rows; ++r) ok = tfq6_ki8_segment_ref(x + r * n, n, y + r * n);
    if (ok && dump) ok = write_f32_file(dump, y, all);
    if (ok) printf("{\"rows\":%u,\"ki8_xxh64\":\"0x%016llx\"}\n", rows, (unsigned long long)hash_f32_le(y, all));
    else fprintf(stderr, "ERROR: KI8 rows: bad size, or a value that is not finite BF16\n");
    free(raw); free(x); free(y);
    return ok ? 0 : 1;
}

static int cmd_kvt_ref(const char *path, uint32_t rate_x2, uint32_t rows, uint32_t n, const char *dump) {
    size_t w = (size_t)(n / 256u) * 4u * rate_x2, bytes = 0u; /* a row: its tiles' words, then its scale */
    uint8_t *raw = read_entire_file(path, &bytes);
    uint32_t *words = (uint32_t *)malloc(w * 4u + 1u);
    float *y = (float *)malloc((size_t)rows * n * sizeof(float) + 1u);
    bool ok = raw && words && y && valid_rate_x2(rate_x2) && bytes == rows * (w + 1u) * 4u;
    for (size_t r = 0u; ok && r < rows; ++r) {
        const uint8_t *row = raw + r * (w + 1u) * 4u;
        for (size_t i = 0u; i < w; ++i) words[i] = read_le32(row + i * 4u);
        ok = tfq6_kvt_segment_ref(words, n, rate_x2, read_f32_le(row + w * 4u), y + r * n);
    }
    if (ok && dump) ok = write_f32_file(dump, y, (size_t)rows * n);
    if (ok) printf("{\"rows\":%u,\"kvt_xxh64\":\"0x%016llx\"}\n", rows, (unsigned long long)hash_f32_le(y, (size_t)rows * n));
    else fprintf(stderr, "ERROR: KVT rows: bad size, rate or width, or a scale that is negative or reads back a value past BF16\n");
    free(raw); free(words); free(y);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "--decode-tile") == 0) {
        uint32_t rate_x2 = (uint32_t)strtoul(argv[2], NULL, 10);
        return cmd_decode_tile(rate_x2, argc - 3, argv + 3);
    }
    if (argc >= 3 && strcmp(argv[1], "--decode-shard") == 0) {
        const char *dump_dir = NULL;
        for (int i = 3; i + 1 < argc; ++i) {
            if (strcmp(argv[i], "--dump-dir") == 0) dump_dir = argv[++i];
        }
        return cmd_decode_shard(argv[2], dump_dir);
    }
    if (argc >= 6 && strcmp(argv[1], "--gemm-ref") == 0) {
        const char *dump16 = NULL, *dump8 = NULL;
        for (int i = 6; i + 1 < argc; ++i) {
            if (strcmp(argv[i], "--dump-a16") == 0) dump16 = argv[++i];
            else if (strcmp(argv[i], "--dump-a8") == 0) dump8 = argv[++i];
        }
        return cmd_gemm_ref(argv[2], argv[3], argv[4], (uint32_t)strtoul(argv[5], NULL, 10), dump16, dump8);
    }
    if (argc >= 6 && strcmp(argv[1], "--kv4-ref") == 0) {
        return cmd_kv4_ref(argv[2], (uint32_t)strtoul(argv[3], NULL, 10), (uint32_t)strtoul(argv[4], NULL, 10),
                           (uint32_t)strtoul(argv[5], NULL, 10), argc >= 7 ? argv[6] : NULL);
    }
    if (argc >= 6 && strcmp(argv[1], "--kvt-ref") == 0) {
        return cmd_kvt_ref(argv[2], (uint32_t)strtoul(argv[3], NULL, 10), (uint32_t)strtoul(argv[4], NULL, 10),
                           (uint32_t)strtoul(argv[5], NULL, 10), argc >= 7 ? argv[6] : NULL);
    }
    if (argc >= 5 && strcmp(argv[1], "--ki8-ref") == 0) {
        return cmd_ki8_ref(argv[2], (uint32_t)strtoul(argv[3], NULL, 10), (uint32_t)strtoul(argv[4], NULL, 10),
                           argc >= 6 ? argv[5] : NULL);
    }
    fprintf(stderr,
            "Usage:\n"
            "  %s --decode-tile <rate_x2> <hex_u32_words...>\n"
            "  %s --decode-shard <shard.tffp6> [--dump-dir DIR]\n"
            "  %s --gemm-ref <shard.tffp6> <tensor> <x_f32.bin> <M> [--dump-a16 F] [--dump-a8 F]\n"
            "  %s --kv4-ref <x_f32.bin> <rows> <kv4_width> <kv8_width> [dump_f32]\n"
            "  %s --kvt-ref <rows.bin> <rate_x2> <rows> <width> [dump_f32]\n"
            "  %s --ki8-ref <x_f32.bin> <rows> <width> [dump_f32]\n",
            argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
    return 2;
}
```
<!-- spec-c:end -->

---

## 8. Normative Embedded Test Vectors

The JSON block below provides deterministic tile-level conformance vectors across all 10 rates (`rate_x2 = 3..12`, `1.5..6.0 bpw`). Full binary `.tffp6` shard fixtures (dense uniform 10-rate, mixed per-rowblk + `su`/`sv` + `FLAG_A8_HADAMARD`, MoE with shared `su_off` + shared experts) and `A16` / `A8` GEMM references live in `spec/tfp6_vectors/` and are verified to `0.00e+00` parity by `check_spec_tfp6.py`.

<!-- spec-vectors:begin -->
```json
{
  "format": "TFQ6",
  "version": 6,
  "seed": "0x9e375a5a",
  "m0": [
    "0x6a09e667",
    "0xbb67ae85",
    "0x3c6ef373",
    "0xa54ff53b"
  ],
  "m1": [
    "0x510e527f",
    "0x9b05688d",
    "0x1f83d9ab",
    "0x5be0cd19"
  ],
  "rate_vectors": [
    {
      "rate_x2": 3,
      "bpw": 1.5,
      "kS_c": 6,
      "f_bits": 0,
      "a_mul": 1,
      "b_mul": 0,
      "bias_byte": 98,
      "tile_words": 12,
      "words_hex": [
        "0xdbfa27b5",
        "0xddfee48f",
        "0x3cfa8610",
        "0x9ccbaca2",
        "0xf6a1b10a",
        "0xf1115a90",
        "0xf774d7f6",
        "0xae7aff1b",
        "0xe43303c2",
        "0xb4afdf01",
        "0x68a0e9ae",
        "0x0a1e0beb"
      ],
      "first8_states": [
        169654,
        110015,
        225256,
        260647,
        166381,
        162653,
        186231,
        122366
      ],
      "last8_states": [
        141370,
        134810,
        239288,
        110090,
        230023,
        41440,
        30767,
        134123
      ],
      "max_abs_i8": 24,
      "tile_i8_xxh64": "0xd0e43863801faa1a",
      "tile_f32_xxh64": "0x2c1a95457ccb9352",
      "tile_sum_i64": 193,
      "tile_l2_i64": 18097
    },
    {
      "rate_x2": 4,
      "bpw": 2.0,
      "kS_c": 8,
      "f_bits": 0,
      "a_mul": 1,
      "b_mul": 0,
      "bias_byte": 98,
      "tile_words": 16,
      "words_hex": [
        "0xa445b598",
        "0x7fd76471",
        "0x83c7d229",
        "0x319e27c3",
        "0xbd5820d4",
        "0xbaf7c0b3",
        "0x9ed2c2d1",
        "0x08b49a2c",
        "0xd1c15ff4",
        "0xa236244e",
        "0x775d9bba",
        "0x09b03c39",
        "0x10253fe3",
        "0xfb4a6017",
        "0x859bdcb7",
        "0xfe416621"
      ],
      "first8_states": [
        154276,
        173125,
        17845,
        112024,
        104575,
        32727,
        251748,
        222321
      ],
      "last8_states": [
        6021,
        230811,
        105436,
        253111,
        47102,
        261697,
        147814,
        91681
      ],
      "max_abs_i8": 27,
      "tile_i8_xxh64": "0x632d0560c2e052fd",
      "tile_f32_xxh64": "0x9f5150fa8bc7c47d",
      "tile_sum_i64": -184,
      "tile_l2_i64": 22046
    },
    {
      "rate_x2": 5,
      "bpw": 2.5,
      "kS_c": 6,
      "f_bits": 1,
      "a_mul": 1,
      "b_mul": 6,
      "bias_byte": 92,
      "tile_words": 20,
      "words_hex": [
        "0x074e9496",
        "0x30123e25",
        "0x4d76b1e6",
        "0x798b3772",
        "0x3877a9b0",
        "0x9cd90ab0",
        "0xefeb31ab",
        "0x161feeb3",
        "0x3f5fa116",
        "0x422bd41d",
        "0x549362eb",
        "0x44592a2f",
        "0xd45b5780",
        "0x7f5cbbf4",
        "0x3cba8668",
        "0x24c58815",
        "0x1dcda988",
        "0x388f7f0f",
        "0xfa427cff",
        "0xd8f1ce6e"
      ],
      "first8_states": [
        169601,
        106612,
        7482,
        216724,
        238885,
        84323,
        153792,
        143378
      ],
      "last8_states": [
        74968,
        79406,
        101293,
        191300,
        184598,
        17810,
        91304,
        76335
      ],
      "max_abs_i8": 31,
      "tile_i8_xxh64": "0xf0ef198420730ece",
      "tile_f32_xxh64": "0x5df70337a0ed911c",
      "tile_sum_i64": 456,
      "tile_l2_i64": 27344
    },
    {
      "rate_x2": 6,
      "bpw": 3.0,
      "kS_c": 8,
      "f_bits": 1,
      "a_mul": 1,
      "b_mul": 5,
      "bias_byte": 93,
      "tile_words": 24,
      "words_hex": [
        "0xb4471ee9",
        "0x1e221489",
        "0x6beba640",
        "0x2ef8611b",
        "0xa6d06ccd",
        "0x9120f0f2",
        "0xaabca900",
        "0x68f99f48",
        "0xa4d6d4b6",
        "0xc5a75ba7",
        "0xd43004b4",
        "0x6f7a945b",
        "0xfabd95f3",
        "0xae279a1c",
        "0x6dcfffc7",
        "0xcc4aae6b",
        "0xf06fae1d",
        "0xe2b644ba",
        "0x319a0392",
        "0xae89d05e",
        "0x2ceb7fb4",
        "0xe852fa26",
        "0xc1170d66",
        "0x47df48a3"
      ],
      "first8_states": [
        154292,
        177223,
        18206,
        204521,
        190750,
        73250,
        139796,
        136329
      ],
      "last8_states": [
        138349,
        28111,
        118783,
        262087,
        247756,
        248906,
        19118,
        175723
      ],
      "max_abs_i8": 28,
      "tile_i8_xxh64": "0x619b50de978e9d4f",
      "tile_f32_xxh64": "0xd490ecb920eb62b7",
      "tile_sum_i64": 198,
      "tile_l2_i64": 26922
    },
    {
      "rate_x2": 7,
      "bpw": 3.5,
      "kS_c": 6,
      "f_bits": 2,
      "a_mul": 1,
      "b_mul": 3,
      "bias_byte": 89,
      "tile_words": 28,
      "words_hex": [
        "0x53f1fa36",
        "0xd6228bc0",
        "0xef0d2938",
        "0x509a2d78",
        "0x1984caf0",
        "0xcf897755",
        "0x2f5328fe",
        "0x8f157028",
        "0x9ed0ce83",
        "0x41f9d273",
        "0xb8d0b091",
        "0x0eeb24b2",
        "0x18d274c6",
        "0x07e29357",
        "0xd87ed945",
        "0xc5dfd366",
        "0x0a8adb6c",
        "0x4093c896",
        "0x4c04e191",
        "0x19190418",
        "0xe4f60995",
        "0x98d00fbb",
        "0x47f0b52f",
        "0xe9dc3852",
        "0x4b24eb53",
        "0xa4d3e556",
        "0x5b07b8e8",
        "0xb4406f89"
      ],
      "first8_states": [
        169620,
        107839,
        85959,
        258554,
        32397,
        238445,
        56152,
        185890
      ],
      "last8_states": [
        144428,
        68361,
        180804,
        37134,
        17338,
        61106,
        240786,
        206002
      ],
      "max_abs_i8": 32,
      "tile_i8_xxh64": "0x76e00733b9d5b629",
      "tile_f32_xxh64": "0x20514d0bfb8c629a",
      "tile_sum_i64": -245,
      "tile_l2_i64": 36037
    },
    {
      "rate_x2": 8,
      "bpw": 4.0,
      "kS_c": 8,
      "f_bits": 2,
      "a_mul": 2,
      "b_mul": 5,
      "bias_byte": 53,
      "tile_words": 32,
      "words_hex": [
        "0x7782a325",
        "0xc022a3ef",
        "0xa0449390",
        "0x8bc35607",
        "0x7cfafa40",
        "0xf9bebf45",
        "0x4c87b8c1",
        "0x00d76532",
        "0x0c8ef153",
        "0xc392382d",
        "0xca01eafa",
        "0xa77cdfbc",
        "0x690901e0",
        "0x79d2f118",
        "0xe0d0b3b0",
        "0xcbb885d9",
        "0x6cb7370a",
        "0x7df14c37",
        "0x011050b1",
        "0x1c8b09c6",
        "0xd3b0f0df",
        "0x9555dfb7",
        "0xc09a9a7d",
        "0x0ce0b910",
        "0xdea2e8b7",
        "0x843cef14",
        "0x002e7e49",
        "0x62fafd4a",
        "0x1cb647d8",
        "0xa10d9037",
        "0xb3216695",
        "0xf98de9ea"
      ],
      "first8_states": [
        154231,
        161666,
        230051,
        172837,
        206272,
        114722,
        8867,
        173039
      ],
      "last8_states": [
        71904,
        57552,
        53427,
        46000,
        241867,
        52152,
        243845,
        34265
      ],
      "max_abs_i8": 57,
      "tile_i8_xxh64": "0xf293aee177a99b73",
      "tile_f32_xxh64": "0xa3db5ebca10dc6ed",
      "tile_sum_i64": 290,
      "tile_l2_i64": 129888
    },
    {
      "rate_x2": 9,
      "bpw": 4.5,
      "kS_c": 6,
      "f_bits": 3,
      "a_mul": 3,
      "b_mul": 5,
      "bias_byte": 3,
      "tile_words": 36,
      "words_hex": [
        "0x4f666a14",
        "0x1cbf1059",
        "0x9485c71a",
        "0x9c2bba72",
        "0x0699b9d0",
        "0x4df06e07",
        "0x840ffa56",
        "0xa382bfec",
        "0xf27fca7c",
        "0x106a447f",
        "0x718cea84",
        "0x499f1068",
        "0x4c983c93",
        "0xcf8dfc1e",
        "0x880866b1",
        "0x4b9d385b",
        "0x6d8dba76",
        "0x476bfd6e",
        "0x36b5030c",
        "0x7c4037d3",
        "0x97838ad1",
        "0x08b84efb",
        "0xbdb28795",
        "0x4c616ade",
        "0x6ae701da",
        "0xf8b21237",
        "0x256991d1",
        "0xf97facb5",
        "0x1523d50a",
        "0x2b1ac477",
        "0xc8c6bf73",
        "0x2fefe9de",
        "0x09f89a0d",
        "0x04240b10",
        "0xb2072374",
        "0x15c53c48"
      ],
      "first8_states": [
        169619,
        107766,
        81305,
        222826,
        105093,
        172353,
        20594,
        7359
      ],
      "last8_states": [
        25402,
        52904,
        240145,
        164937,
        70247,
        39409,
        162881,
        200808
      ],
      "max_abs_i8": 91,
      "tile_i8_xxh64": "0xe572febc9769556f",
      "tile_f32_xxh64": "0x7c48c7f0433c7584",
      "tile_sum_i64": 418,
      "tile_l2_i64": 336630
    },
    {
      "rate_x2": 10,
      "bpw": 5.0,
      "kS_c": 8,
      "f_bits": 3,
      "a_mul": 3,
      "b_mul": 5,
      "bias_byte": 3,
      "tile_words": 40,
      "words_hex": [
        "0xf3d362fa",
        "0x5c391937",
        "0xf647e489",
        "0xd19c9c66",
        "0x29d781ec",
        "0xdb39f605",
        "0xb28f4e10",
        "0x7875ec04",
        "0x44d9e596",
        "0x41269e47",
        "0xcf0dcf4f",
        "0x09b2b668",
        "0xa9da53d2",
        "0x4e769d09",
        "0x0ff403c1",
        "0xe14aa404",
        "0x4ca088de",
        "0xb1f65195",
        "0x232410ec",
        "0x6fcdb06b",
        "0xb28a564a",
        "0xcbb8e8f6",
        "0x118c76a6",
        "0x9d5cafc4",
        "0xd3ea7f21",
        "0x120b1fad",
        "0xbc994a43",
        "0x8f935c5c",
        "0x03e41626",
        "0xf70e80d8",
        "0x09c547d8",
        "0x42240435",
        "0xc1e15f74",
        "0x3b34dd2e",
        "0xd5fdd4de",
        "0x11e598a1",
        "0x1495cdce",
        "0x133b3a6b",
        "0xf72624c1",
        "0x36fd6b68"
      ],
      "first8_states": [
        154355,
        193491,
        250722,
        221946,
        195164,
        154681,
        14617,
        71991
      ],
      "last8_states": [
        67855,
        69620,
        259075,
        961,
        246241,
        123210,
        84644,
        173060
      ],
      "max_abs_i8": 98,
      "tile_i8_xxh64": "0x7dcda53dc34f9998",
      "tile_f32_xxh64": "0x92697e32f9f652b1",
      "tile_sum_i64": -216,
      "tile_l2_i64": 297804
    },
    {
      "rate_x2": 11,
      "bpw": 5.5,
      "kS_c": 6,
      "f_bits": 4,
      "a_mul": 3,
      "b_mul": 2,
      "bias_byte": 8,
      "tile_words": 44,
      "words_hex": [
        "0x033a9234",
        "0x79e8d21a",
        "0xc9549156",
        "0xaf4107a7",
        "0x610de283",
        "0x46519fa7",
        "0xa67a4233",
        "0x5cce1404",
        "0xdc94e0f6",
        "0x53e4d2bf",
        "0xf3e8e726",
        "0xce74492f",
        "0xc7358bd0",
        "0xc70d2402",
        "0x7356d02c",
        "0x63891854",
        "0xff6c14bf",
        "0x26abf88b",
        "0xb3d56a1e",
        "0x520f4473",
        "0x76dc7438",
        "0x75b00f25",
        "0x4eb3b2aa",
        "0x8a3939eb",
        "0x8bd9526f",
        "0x2d221013",
        "0x0152abc7",
        "0xe78633a1",
        "0x837b2b08",
        "0x1e7be240",
        "0x94d0b36b",
        "0x519d83fe",
        "0x115b60bc",
        "0xcbfdfa18",
        "0xcb56197f",
        "0x6b5849d7",
        "0x88656aa9",
        "0xc6304295",
        "0xb5faa0e0",
        "0xec2cbb82",
        "0x58843d98",
        "0x5a676447",
        "0xb9e9b4f7",
        "0x49f3897c"
      ],
      "first8_states": [
        169600,
        106547,
        3306,
        211602,
        173197,
        74567,
        53735,
        31208
      ],
      "last8_states": [
        64057,
        167538,
        236699,
        206542,
        111517,
        59204,
        119076,
        18735
      ],
      "max_abs_i8": 82,
      "tile_i8_xxh64": "0xf9d089906c549e06",
      "tile_f32_xxh64": "0x3ee4c34913140a6f",
      "tile_sum_i64": -18,
      "tile_l2_i64": 248248
    },
    {
      "rate_x2": 12,
      "bpw": 6.0,
      "kS_c": 8,
      "f_bits": 4,
      "a_mul": 3,
      "b_mul": 2,
      "bias_byte": 8,
      "tile_words": 48,
      "words_hex": [
        "0x764cf0ff",
        "0x1669d4ee",
        "0x2a759be9",
        "0x26bf20e2",
        "0x61280e12",
        "0xf0520417",
        "0x3bfdaf1b",
        "0x14fe0de2",
        "0xe250b837",
        "0x2e21cf9c",
        "0xdb0400c4",
        "0x07a7e4b7",
        "0x6a7d501b",
        "0x0b08aa0c",
        "0x014c276f",
        "0x3fe5770e",
        "0x0687004f",
        "0xd7b11da2",
        "0x813de913",
        "0xff0dcea9",
        "0x7fc1e42a",
        "0xa4dabf49",
        "0x7f1540c9",
        "0x23dcd0c1",
        "0x9c3bc16d",
        "0xe606de1b",
        "0x927568ef",
        "0x592008c6",
        "0x937cb9eb",
        "0xfc6ea3fb",
        "0x7d900dec",
        "0x4bd64337",
        "0x8b5856b9",
        "0x60ba2d74",
        "0x3803245b",
        "0xf3396378",
        "0xf478b758",
        "0xb237da3e",
        "0x522e5980",
        "0xe7aa4eb9",
        "0x3f37180d",
        "0xe0c418d6",
        "0x78660ed7",
        "0x989825fe",
        "0x092e5a08",
        "0x32d3aaf5",
        "0xf51c10fe",
        "0x40043f91"
      ],
      "first8_states": [
        154230,
        161356,
        150768,
        61695,
        65302,
        202345,
        158164,
        120046
      ],
      "last8_states": [
        134145,
        332,
        85031,
        10095,
        225087,
        212965,
        255351,
        96014
      ],
      "max_abs_i8": 106,
      "tile_i8_xxh64": "0x570ce70ee3303ac1",
      "tile_f32_xxh64": "0x178debab5176a94d",
      "tile_sum_i64": 303,
      "tile_l2_i64": 281189
    }
  ]
}
```
<!-- spec-vectors:end -->
