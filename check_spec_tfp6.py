#!/usr/bin/env python3
"""
TFQ (`TFP6`) Open Specification Conformance Suite (`check_spec_tfp6.py`).

Extracts the normative ISO C99 reference decoder and embedded test vectors
directly from `FORMAT_TFP6.md`, compiles the C99 decoder with strict flags
(`-std=c99 -O2 -Wall -Wextra -Werror`, zero warnings), and verifies:
  1. Zero external codebook file (`TFP6` is 100% self-contained pure-ALU).
  2. All 10 bitrates (`rate_x2 = 3..12` -> `1.5..6.0 bpw`) tile decoding
     (sequential shift register == 32-lane uint64 window == Python ref, exact
     signed int8 in [-125, +125], 0.00e+00 parity).
  3. Full binary `.tffp6` shard conformance fixtures in `spec/tfp6_vectors/`:
       - `uniform_rates.tffp6` (all 10 rates 1.5..6.0 bpw)
       - `mixed_susv_a8.tffp6` (per-rowblk all 10 rates + odd nbr zero-pad + su/sv + FLAG_A8_HADAMARD)
       - `moe_sample.tffp6` (3-proj GLM/Inkling + shared `su_off` + shared experts + 2-proj Ergo)
     checking EXACT `max_diff == 0.00e+00` between C99 and Python reference AND `EXPECTED.json`.
  4. Normative `A16` (FP16/BF16 unquantized activation) AND `A8` (`FLAG_A8_HADAMARD` INT8
     activation) reference GEMM checking EXACT `max_diff == 0.00e+00` (C99 == Python == EXPECTED.json)
     plus `A16` rotated-domain == explicit `X @ W_dequant^T` identity (`< 1e-5` FP32).
  5. Normative `KV4` (`FLAG_KV4`) and `KVT` (`FLAG_KVT`) attention cache rows: C99 == Python ==
     EXPECTED.json, and the flags leave a shard's tensors as they are.
  6. `--plant-fault`: injects bit, header, checksum, block_meta, fine-bit, multiplier,
     scale, and A8 faults into temporary copies and asserts 100% fail loudly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "reference"))
import tfq6_trellis as ref  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _extract_delimited_block(md_text: str, begin_marker: str, end_marker: str) -> str:
    b_idx = md_text.find(begin_marker)
    if b_idx < 0:
        raise ValueError(f"Missing begin delimiter {begin_marker!r} in specification")
    e_idx = md_text.find(end_marker, b_idx + len(begin_marker))
    if e_idx < 0:
        raise ValueError(f"Missing end delimiter {end_marker!r} in specification")
    inner = md_text[b_idx + len(begin_marker) : e_idx].strip()
    m = re.match(r"^```[a-zA-Z0-9_-]*\r?\n(.*?)\r?\n```$", inner, flags=re.DOTALL)
    if m:
        return m.group(1)
    return inner


def _replace_delimited_block(md_text: str, begin_marker: str, end_marker: str, lang: str, body: str) -> str:
    b_idx = md_text.find(begin_marker)
    e_idx = md_text.find(end_marker, b_idx + len(begin_marker))
    if b_idx < 0 or e_idx < 0:
        raise ValueError(f"Missing delimiters {begin_marker!r} / {end_marker!r}")
    replacement = f"{begin_marker}\n```{lang}\n{body}\n```\n{end_marker}"
    return md_text[:b_idx] + replacement + md_text[e_idx + len(end_marker) :]


def compile_spec_c_src(c_src: str, build_dir: Path, cc: str, name: str = "tfq6_spec_ref_decoder") -> Path:
    src_file = build_dir / f"{name}.c"
    bin_file = build_dir / name
    src_file.write_text(c_src + "\n", encoding="utf-8")

    cmd = [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(src_file), "-lm", "-o", str(bin_file)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"C99 normative decoder failed to compile (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    if proc.stderr.strip():
        raise RuntimeError(f"C99 normative decoder emitted compiler diagnostics:\n{proc.stderr}")
    return bin_file


def compile_spec_c_decoder(spec_path: Path, build_dir: Path, cc: str) -> Path:
    md_text = spec_path.read_text(encoding="utf-8")
    c_src = _extract_delimited_block(md_text, "<!-- spec-c:begin -->", "<!-- spec-c:end -->")
    return compile_spec_c_src(c_src, build_dir, cc)


def _run_c(bin_path: Path, args: List[str], *, expect_ok: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(bin_path), *args], capture_output=True, text=True)
    if expect_ok and proc.returncode != 0:
        raise RuntimeError(
            f"C99 decoder failed (rc={proc.returncode}): {' '.join(args)}\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    if not expect_ok and proc.returncode == 0:
        raise RuntimeError(
            f"C99 decoder unexpectedly succeeded on faulted input: {' '.join(args)}\n"
            f"STDOUT:\n{proc.stdout}"
        )
    return proc


def _align_up_8(x: int) -> int:
    return (x + 7) & ~7


def _align_up_16k(x: int) -> int:
    return (x + ref.ALIGN_16K - 1) & ~(ref.ALIGN_16K - 1)


def _write_tfp6_shard_py(
    path: Path,
    tensor_specs: List[Dict[str, Any]],
    hdr_flags: int = 0,
) -> bytes:
    """Serialize a normative TFP6 v6 shard from tensor descriptors (supports shared su_off)."""
    metas_raw: List[Dict[str, Any]] = []
    all_scales: List[np.ndarray] = []
    all_su_sv: List[np.ndarray] = []
    all_words: List[np.ndarray] = []
    block_meta_chunks: List[bytes] = []
    rel_bmeta_offs: List[Optional[int]] = []
    shared_su_offsets: Dict[str, int] = {}

    sc_cursor = 0
    susv_cursor = 0
    w_cursor = 0
    bmeta_cursor = 0

    for t in tensor_specs:
        name: str = t["name"]
        R, C = int(t["R"]), int(t["C"])
        orig_R, orig_C = int(t["orig_R"]), int(t["orig_C"])
        scales = np.asarray(t["scales_f16"], dtype="<f2").reshape(-1)
        words = np.asarray(t["words_u32"], dtype="<u4").reshape(-1)
        su = t.get("su_f16")
        sv = t.get("sv_f16")
        su_share_group = t.get("su_share_group")
        rowblk_rates = t.get("rowblk_rates")
        snr_db = float(t.get("snr_db", 22.0))
        extra_flags = int(t.get("extra_flags", 0))

        flags = extra_flags
        su_off = ref.TFQ6_NO_VEC
        sv_off = ref.TFQ6_NO_VEC
        if su is not None:
            su_arr = np.asarray(su, dtype="<f2").reshape(-1)
            assert su_arr.size == C
            flags |= ref.TFQ6_FLAG_HAS_SU
            if su_share_group is not None and su_share_group in shared_su_offsets:
                su_off = shared_su_offsets[su_share_group]
            else:
                su_off = susv_cursor
                all_su_sv.append(su_arr)
                susv_cursor += C
                if su_share_group is not None:
                    shared_su_offsets[su_share_group] = su_off
        if sv is not None:
            sv_arr = np.asarray(sv, dtype="<f2").reshape(-1)
            assert sv_arr.size == R
            flags |= ref.TFQ6_FLAG_HAS_SV
            sv_off = susv_cursor
            all_su_sv.append(sv_arr)
            susv_cursor += R

        if rowblk_rates is not None:
            flags |= ref.TFQ6_FLAG_PER_ROWBLK_RATE
            rate_x2 = 0
            bm_blob, tot_w = ref.pack_rowblk_meta(rowblk_rates, C // 128)
            assert words.size == tot_w
            rel_bmeta_offs.append(bmeta_cursor)
            block_meta_chunks.append(bm_blob)
            bmeta_cursor += len(bm_blob)
        else:
            rate_x2 = int(t["rate_x2"])
            assert rate_x2 in ref.TFQ6_VALID_RATES_X2
            assert words.size == (R // 128) * (C // 128) * 256 * rate_x2
            rel_bmeta_offs.append(None)

        w_xxh = ref.xxh64(words.tobytes())
        metas_raw.append(
            {
                "name": name,
                "R": R,
                "C": C,
                "orig_R": orig_R,
                "orig_C": orig_C,
                "rate_x2": rate_x2,
                "flags": flags,
                "sc_off": sc_cursor,
                "su_off": su_off,
                "sv_off": sv_off,
                "snr_db": snr_db,
                "word_off": w_cursor,
                "word_count": words.size,
                "weight_xxh64": w_xxh,
            }
        )
        all_scales.append(scales)
        all_words.append(words)
        sc_cursor += scales.size
        w_cursor += words.size

    scales_bytes = b"".join(a.tobytes() for a in all_scales)
    susv_bytes = b"".join(a.tobytes() for a in all_su_sv)
    bmeta_bytes = b"".join(block_meta_chunks)
    words_bytes = b"".join(a.tobytes() for a in all_words)

    off_meta = 64
    meta_bytes = len(metas_raw) * 128
    off_scales = _align_up_16k(off_meta + meta_bytes)
    off_su_sv = _align_up_16k(off_scales + len(scales_bytes))
    bmeta_off = _align_up_8(off_su_sv + len(susv_bytes))
    off_weights = _align_up_16k(bmeta_off + len(bmeta_bytes))
    total_size = _align_up_16k(off_weights + len(words_bytes))

    hdr = struct.pack(
        "<4I6Q",
        ref.MAGIC_TFP6,
        ref.FORMAT_VER,
        len(metas_raw),
        hdr_flags,
        off_meta,
        off_scales,
        off_su_sv,
        off_weights,
        sc_cursor,
        w_cursor,
    )
    meta_blobs = []
    for i, m in enumerate(metas_raw):
        name_b = m["name"].encode("utf-8")
        assert 1 <= len(name_b) <= 55
        name_field = name_b + bytes(56 - len(name_b))
        bm_abs = (bmeta_off + rel_bmeta_offs[i]) if rel_bmeta_offs[i] is not None else 0
        meta_blobs.append(
            struct.pack(
                "<56s9If4Q",
                name_field,
                m["R"],
                m["C"],
                m["orig_R"],
                m["orig_C"],
                m["rate_x2"],
                m["flags"],
                m["sc_off"],
                m["su_off"],
                m["sv_off"],
                m["snr_db"],
                m["word_off"],
                m["word_count"],
                m["weight_xxh64"],
                bm_abs,
            )
        )

    out = bytearray()
    out.extend(hdr)
    for mb in meta_blobs:
        out.extend(mb)
    out.extend(bytes(off_scales - len(out)))
    out.extend(scales_bytes)
    out.extend(bytes(off_su_sv - len(out)))
    out.extend(susv_bytes)
    if bmeta_bytes:
        out.extend(bytes(bmeta_off - len(out)))
        out.extend(bmeta_bytes)
    out.extend(bytes(off_weights - len(out)))
    out.extend(words_bytes)
    out.extend(bytes(total_size - len(out)))
    assert len(out) == total_size

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(out)
    path.write_bytes(raw)
    return raw


def _decode_shard_python(shard_path: Path) -> Tuple[int, List[Dict[str, Any]]]:
    """Parse, validate XXH64, and dequantize every tensor via reference/tfq6_trellis.py."""
    data = shard_path.read_bytes()
    assert len(data) >= 64 and (len(data) % ref.ALIGN_16K) == 0
    (
        magic,
        ver,
        num_tensors,
        hdr_flags,
        off_meta,
        off_scales,
        off_su_sv,
        off_weights,
        tot_scales,
        tot_words,
    ) = struct.unpack_from("<4I6Q", data, 0)
    assert magic == ref.MAGIC_TFP6 and ver == ref.FORMAT_VER
    assert ref.valid_hdr_flags(hdr_flags)
    assert (off_scales % ref.ALIGN_16K) == 0
    assert (off_su_sv % ref.ALIGN_16K) == 0
    assert (off_weights % ref.ALIGN_16K) == 0

    scales_all = np.frombuffer(data, dtype="<f2", count=tot_scales, offset=off_scales)
    words_all = np.frombuffer(data, dtype="<u4", count=tot_words, offset=off_weights)
    susv_all = np.frombuffer(data, dtype="<f2", count=(off_weights - off_su_sv) // 2, offset=off_su_sv)

    results: List[Dict[str, Any]] = []
    for i in range(num_tensors):
        o = off_meta + i * 128
        (
            raw_name,
            R,
            C,
            orig_R,
            orig_C,
            rate_x2,
            tflags,
            sc_off,
            su_off,
            sv_off,
            _snr_db,
            word_off,
            word_count,
            weight_xxh64,
            block_meta_off,
        ) = struct.unpack_from("<56s9If4Q", data, o)
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
        nbr, nbc = R // 128, C // 128

        w_slice = words_all[word_off : word_off + word_count]
        got_xxh = ref.xxh64(w_slice.tobytes())
        if got_xxh != weight_xxh64:
            raise ValueError(
                f"Python reference XXH64 mismatch on '{name}': "
                f"got 0x{got_xxh:016x}, expected 0x{weight_xxh64:016x}"
            )

        sc = scales_all[sc_off : sc_off + nbr * nbc]
        su = susv_all[su_off : su_off + C] if (tflags & ref.TFQ6_FLAG_HAS_SU) else None
        sv = susv_all[sv_off : sv_off + R] if (tflags & ref.TFQ6_FLAG_HAS_SV) else None

        if tflags & ref.TFQ6_FLAG_PER_ROWBLK_RATE:
            bm_len = ref.rowblk_meta_bytes(nbr)
            rb_rates, rb_offs = ref.parse_rowblk_meta(
                data[block_meta_off : block_meta_off + bm_len],
                nbr,
                nbc,
                expected_word_count=word_count,
            )
            W_full = ref.dequantize_tfq6_matrix_mixed(
                w_slice, sc, R, C, rb_rates, su_fp16=su, sv_fp16=sv, rowblk_word_offs=rb_offs
            )
        else:
            rb_rates = np.full(nbr, rate_x2, dtype=np.uint8)
            rb_offs = np.array([br * nbc * 256 * rate_x2 for br in range(nbr + 1)], dtype=np.uint64)
            W_full = ref.dequantize_tfq6_matrix(w_slice, sc, R, C, rate_x2, su_fp16=su, sv_fp16=sv)

        eff_R = orig_R if orig_R else R
        eff_C = orig_C if orig_C else C
        W = np.ascontiguousarray(W_full[:eff_R, :eff_C], dtype="<f4")
        w_f32_xxh = ref.xxh64(W.tobytes())

        sr = [0, 0, eff_R // 2, eff_R - 1, (eff_R * 3) // 4]
        sc_idx = [0, eff_C - 1, eff_C // 2, eff_C - 1, eff_C // 3]
        samples = [[int(sr[k]), int(sc_idx[k]), float(W[sr[k], sc_idx[k]])] for k in range(5)]

        results.append(
            {
                "name": name,
                "R": int(R),
                "C": int(C),
                "orig_R": int(eff_R),
                "orig_C": int(eff_C),
                "rate_x2": int(rate_x2),
                "flags": int(tflags),
                "weight_xxh64": f"0x{got_xxh:016x}",
                "w_f32_xxh64": f"0x{w_f32_xxh:016x}",
                "l2_norm_f64": float(math.sqrt(float(np.sum(W.astype(np.float64) ** 2)))),
                "sum_f64": float(np.sum(W.astype(np.float64))),
                "samples": samples,
                "_W": W,
                "_words": w_slice,
                "_scales": sc,
                "_su": su,
                "_sv": sv,
                "_rb_rates": rb_rates,
                "_rb_offs": rb_offs,
            }
        )
    return hdr_flags, results


def _pack_random_block_words(rng: np.random.Generator, rate_x2: int, n_blocks: int) -> np.ndarray:
    kS_c, f_bits, _, _, _, _, _, tw, _ = ref.rate_params(rate_x2)
    out = np.empty(n_blocks * 64 * tw, dtype="<u4")
    pos = 0
    for _ in range(n_blocks * 64):
        cs = rng.integers(0, 1 << kS_c, size=64, dtype=np.uint32)
        fv = rng.integers(0, 1 << f_bits, size=(64, 4), dtype=np.uint32) if f_bits > 0 else None
        out[pos : pos + tw] = ref.pack_tile_tfq6(cs, fv, rate_x2)
        pos += tw
    return out


def build_embedded_spec_vectors() -> Dict[str, Any]:
    rng = np.random.default_rng(0x54465136)  # "TFQ6"
    rate_vectors = []
    for r2 in ref.TFQ6_VALID_RATES_X2:
        kS_c, f_bits, a_mul, b_mul, bias_byte, w_c, w_f, w_tot, unit = ref.rate_params(r2)
        cs = rng.integers(0, 1 << kS_c, size=64, dtype=np.uint32)
        fv = rng.integers(0, 1 << f_bits, size=(64, 4), dtype=np.uint32) if f_bits > 0 else None
        words = ref.pack_tile_tfq6(cs, fv, r2)
        st = ref.decode_tile_states_seq(words, r2)
        st_l = ref.decode_tile_states_lane(words, r2)
        assert np.array_equal(st, st_l)
        tile_i8 = ref.decode_tile_i8(words, r2)
        max_abs = int(np.max(np.abs(tile_i8.astype(np.int32))))
        assert max_abs <= 125
        tile_f32 = (tile_i8.astype(np.float32) * np.float32(unit)).astype("<f4")
        rate_vectors.append(
            {
                "rate_x2": r2,
                "bpw": r2 / 2.0,
                "kS_c": kS_c,
                "f_bits": f_bits,
                "a_mul": a_mul,
                "b_mul": b_mul,
                "bias_byte": bias_byte,
                "tile_words": w_tot,
                "words_hex": [f"0x{int(w):08x}" for w in words],
                "first8_states": [int(x) for x in st[:8]],
                "last8_states": [int(x) for x in st[-8:]],
                "max_abs_i8": max_abs,
                "tile_i8_xxh64": f"0x{ref.xxh64(tile_i8.tobytes()):016x}",
                "tile_f32_xxh64": f"0x{ref.xxh64(tile_f32.tobytes()):016x}",
                "tile_sum_i64": int(np.sum(tile_i8.astype(np.int64))),
                "tile_l2_i64": int(np.sum(tile_i8.astype(np.int64) ** 2)),
            }
        )
    return {
        "format": "TFQ6",
        "version": ref.FORMAT_VER,
        "seed": f"0x{ref.TFQ6_SEED:08x}",
        "m0": [f"0x{m:08x}" for m in ref.TFQ6_M0],
        "m1": [f"0x{m:08x}" for m in ref.TFQ6_M1],
        "rate_vectors": rate_vectors,
    }


def _kv4_fixture(vectors_dir: Path) -> Dict[str, Any]:
    """Rows of 128 KV4 + 32 KV8 values: ranges, outliers, exact ties, zero blocks, and BF16's smallest and largest."""
    rng = np.random.default_rng(0x4B5634)
    x = rng.standard_normal((16, 160))
    x[1] *= 1e-3
    x[2] *= np.exp(3 * rng.standard_normal(160))
    x[3, ::37] *= 200
    x[4] = 0
    x[5, 16:48] = 0
    x[6] *= 3e38 / np.abs(x[6]).max()
    x[7] *= 1e-39
    x[8] = np.tile([6, 5, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25, -6, -5, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25], 10)
    x[9] = np.ldexp(1.0, rng.integers(-20, 1, 160))
    x[10, 0], x[10, 1:16] = 256, 2.0 ** -9
    raw = x.astype("<f4").view("<u4") & 0xFFFF0000
    raw[11] = np.where(np.arange(160) % 2, 0x7F7F0000, 0x00010000)  # BF16's largest and smallest magnitudes
    (vectors_dir / "kv4_x_16x160.f32").write_bytes(raw.tobytes())
    y = _kv4_rows(raw.view("<f4"), 128)
    keys = ref.tfq6_ki8_segment_ref(raw.view("<f4")).astype("<f4")  # the same rows as keys beside KVT ones
    return {
        "x_file": "kv4_x_16x160.f32", "x_sha256": _sha256_bytes(raw.tobytes()), "rows": 16, "kv4_width": 128, "kv8_width": 32,
        "kv4_xxh64": f"0x{ref.xxh64(y.tobytes()):016x}", "ki8_xxh64": f"0x{ref.xxh64(keys.tobytes()):016x}",
    }


def _kv4_rows(x: np.ndarray, kv4_width: int) -> np.ndarray:
    return np.hstack([ref.tfq6_kv4_segment_ref(x[:, :kv4_width]), ref.tfq6_kv8_segment_ref(x[:, kv4_width:])]).astype("<f4")


def _kvt_fixture(vectors_dir: Path, rate_x2: int) -> Dict[str, Any]:
    """Rows of 512 values in random tiles (any words decode), at scales whose products tie, lose bits, or end BF16's range."""
    rng = np.random.default_rng(0x4B5654 + rate_x2)
    s = np.array([19.0, 0.0123, 1.7e-3, 0.0, 2.7e36, 1e-40, 2.0 ** -133, 1.0], np.float32)
    words = rng.integers(0, 2**32, (len(s), 8 * rate_x2), dtype=np.uint32)
    raw = np.hstack([words, s.view(np.uint32)[:, None]]).astype("<u4").tobytes()
    name = f"kvt_r{rate_x2}_{len(s)}x512.bin"
    (vectors_dir / name).write_bytes(raw)
    return {"file": name, "sha256": _sha256_bytes(raw), "rate_x2": rate_x2, "rows": len(s), "width": 512, "kvt_xxh64": f"0x{ref.xxh64(_kvt_rows(raw, rate_x2, len(s)).tobytes()):016x}"}


def _kvt_rows(raw: bytes, rate_x2: int, rows: int) -> np.ndarray:
    a = np.frombuffer(raw, "<u4").reshape(rows, -1)
    return ref.tfq6_kvt_segment_ref(a[:, :-1].reshape(rows, -1, 4 * rate_x2), a[:, -1].copy().view("<f4"), rate_x2).astype("<f4")


def generate_conformance_fixtures(vectors_dir: Path, spec_path: Optional[Path] = None) -> None:
    """Deterministically generate `spec/tfp6_vectors/` binary fixtures, `EXPECTED.json`, and optional FORMAT_TFP6.md vectors."""
    vectors_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0x5446513606)

    # 1. uniform_rates.tffp6: 10 tensors (128x128 each), covering ALL 10 rates 1.5..6.0 bpw
    uniform_specs: List[Dict[str, Any]] = []
    for r2 in ref.TFQ6_VALID_RATES_X2:
        bpw_tag = f"{r2 // 2}p{5 if (r2 & 1) else 0}"
        words = _pack_random_block_words(rng, r2, n_blocks=1)
        sc = np.array([0.025 + 0.004 * (r2 - 3)], dtype="<f2")
        uniform_specs.append(
            {
                "name": f"uniform.rate_{bpw_tag}",
                "R": 128,
                "C": 128,
                "orig_R": 128,
                "orig_C": 128,
                "rate_x2": r2,
                "scales_f16": sc,
                "words_u32": words,
                "snr_db": 8.5 + 3.0 * (r2 - 3),
            }
        )
    _write_tfp6_shard_py(vectors_dir / "uniform_rates.tffp6", uniform_specs, hdr_flags=0)

    # 2. mixed_susv_a8.tffp6: FLAG_A8_HADAMARD shard with mixed 10-rate + odd-nbr zero-pad + su-only
    rb_rates_a = list(ref.TFQ6_VALID_RATES_X2)  # 10 rates -> R=1280, nbr=10 (6-byte pad)
    words_a = np.concatenate([_pack_random_block_words(rng, r2, n_blocks=1) for r2 in rb_rates_a])
    sc_a = rng.uniform(0.02, 0.08, size=(10, 1)).astype("<f2")
    su_a = (rng.choice([-1.0, 1.0], size=128) * rng.uniform(0.6, 1.5, size=128)).astype("<f2")
    sv_a = (rng.choice([-1.0, 1.0], size=1280) * rng.uniform(0.5, 1.8, size=1280)).astype("<f2")

    rb_rates_b = [3, 8, 12]  # nbr=3 -> 5-byte pad, nbc=2
    words_b = np.concatenate([_pack_random_block_words(rng, r2, n_blocks=2) for r2 in rb_rates_b])
    sc_b = rng.uniform(0.015, 0.09, size=(3, 2)).astype("<f2")
    su_b = (rng.choice([-1.0, 1.0], size=256) * rng.uniform(0.7, 1.4, size=256)).astype("<f2")
    sv_b = (rng.choice([-1.0, 1.0], size=384) * rng.uniform(0.7, 1.4, size=384)).astype("<f2")

    words_c = _pack_random_block_words(rng, 9, n_blocks=1)  # 4.5 bpw
    sc_c = np.array([0.055], dtype="<f2")
    su_c = (rng.choice([-1.0, 1.0], size=128) * rng.uniform(0.8, 1.25, size=128)).astype("<f2")

    mixed_specs = [
        {
            "name": "mixed_all10_susv_pad",
            "R": 1280,
            "C": 128,
            "orig_R": 1213,
            "orig_C": 113,
            "rowblk_rates": rb_rates_a,
            "scales_f16": sc_a,
            "su_f16": su_a,
            "sv_f16": sv_a,
            "words_u32": words_a,
            "snr_db": 22.5,
            "extra_flags": ref.TFQ6_FLAG_A8_HADAMARD,
        },
        {
            "name": "mixed_odd_nbr_pad",
            "R": 384,
            "C": 256,
            "orig_R": 300,
            "orig_C": 200,
            "rowblk_rates": rb_rates_b,
            "scales_f16": sc_b,
            "su_f16": su_b,
            "sv_f16": sv_b,
            "words_u32": words_b,
            "snr_db": 21.8,
            "extra_flags": ref.TFQ6_FLAG_A8_HADAMARD,
        },
        {
            "name": "uniform_su_only",
            "R": 128,
            "C": 128,
            "orig_R": 128,
            "orig_C": 128,
            "rate_x2": 9,
            "scales_f16": sc_c,
            "su_f16": su_c,
            "words_u32": words_c,
            "snr_db": 26.2,
            "extra_flags": ref.TFQ6_FLAG_A8_HADAMARD,
        },
    ]
    _write_tfp6_shard_py(
        vectors_dir / "mixed_susv_a8.tffp6",
        mixed_specs,
        hdr_flags=ref.TFQ6_FLAG_A8_HADAMARD,
    )

    # 3. moe_sample.tffp6: 3-proj GLM/Inkling (shared su_off on e000.gate+up) + shared.{gate,up,down} + 2-proj Ergo e001.{up,down}
    su_e0 = (rng.choice([-1.0, 1.0], size=128) * rng.uniform(0.7, 1.3, size=128)).astype("<f2")
    moe_specs: List[Dict[str, Any]] = []
    for tnm, r2, share_grp in [
        ("e000.gate", 9, "e000_gu"),
        ("e000.up", 9, "e000_gu"),
        ("e000.down", 9, None),
        ("e001.up", 6, None),
        ("e001.down", 6, None),
        ("shared.gate", 10, "sh_gu"),
        ("shared.up", 10, "sh_gu"),
        ("shared.down", 10, None),
    ]:
        su_vec = su_e0 if share_grp == "e000_gu" else (rng.choice([-1.0, 1.0], size=128) * rng.uniform(0.7, 1.3, size=128)).astype("<f2")
        sv_vec = (rng.choice([-1.0, 1.0], size=128) * rng.uniform(0.7, 1.3, size=128)).astype("<f2")
        moe_specs.append(
            {
                "name": tnm,
                "R": 128,
                "C": 128,
                "orig_R": 128,
                "orig_C": 128,
                "rate_x2": r2,
                "scales_f16": rng.uniform(0.02, 0.06, size=(1, 1)).astype("<f2"),
                "su_f16": su_vec,
                "sv_f16": sv_vec,
                "su_share_group": share_grp,
                "words_u32": _pack_random_block_words(rng, r2, n_blocks=1),
                "snr_db": 26.0,
            }
        )
    _write_tfp6_shard_py(vectors_dir / "moe_sample.tffp6", moe_specs, hdr_flags=0)

    # 4. GEMM reference input X [4, 200] for mixed_odd_nbr_pad (A16 + A8!)
    X_gemm = rng.standard_normal((4, 200)).astype("<f4")
    x_path = vectors_dir / "gemm_x_4x200.f32"
    x_path.write_bytes(X_gemm.tobytes())

    # 5. Build EXPECTED.json
    shards_expected: Dict[str, Any] = {}
    gemm_expected: List[Dict[str, Any]] = []
    for sh_name in ("uniform_rates.tffp6", "mixed_susv_a8.tffp6", "moe_sample.tffp6"):
        sh_path = vectors_dir / sh_name
        hdr_flags, decoded = _decode_shard_python(sh_path)
        tensors_clean = [{k: v for k, v in t.items() if not k.startswith("_")} for t in decoded]
        shards_expected[sh_name] = {
            "bytes": sh_path.stat().st_size,
            "sha256": _sha256_file(sh_path),
            "hdr_flags": int(hdr_flags),
            "num_tensors": len(tensors_clean),
            "tensors": tensors_clean,
        }
        if sh_name == "mixed_susv_a8.tffp6":
            t_b = next(t for t in decoded if t["name"] == "mixed_odd_nbr_pad")
            Y16 = ref.tfq6_gemm_a16_ref(
                X_gemm, t_b["_words"], t_b["_scales"],
                t_b["R"], t_b["C"], t_b["orig_R"], t_b["orig_C"],
                t_b["_rb_rates"], t_b["_rb_offs"],
                su_fp16=t_b["_su"], sv_fp16=t_b["_sv"],
            ).astype("<f4")
            Y8 = ref.tfq6_gemm_a8_ref(
                X_gemm, t_b["_words"], t_b["_scales"],
                t_b["R"], t_b["C"], t_b["orig_R"], t_b["orig_C"],
                t_b["_rb_rates"], t_b["_rb_offs"],
                su_fp16=t_b["_su"], sv_fp16=t_b["_sv"],
            ).astype("<f4")
            # Cross-check A16 rotated-domain GEMM vs explicit X @ W_dequant^T
            Y16_explicit = (X_gemm.astype(np.float64) @ t_b["_W"].astype(np.float64).T).astype(np.float32)
            assert float(np.max(np.abs(Y16 - Y16_explicit))) < 1e-5
            l16 = float(math.sqrt(float(np.sum(Y16.astype(np.float64) ** 2))))
            l8 = float(math.sqrt(float(np.sum(Y8.astype(np.float64) ** 2))))
            cos_sim = float(np.sum(Y16.astype(np.float64) * Y8.astype(np.float64)) / (l16 * l8))
            assert cos_sim > 0.999
            gemm_expected.append(
                {
                    "shard": sh_name,
                    "tensor": "mixed_odd_nbr_pad",
                    "x_file": x_path.name,
                    "x_sha256": _sha256_file(x_path),
                    "M": 4,
                    "orig_R": 300,
                    "orig_C": 200,
                    "a16_xxh64": f"0x{ref.xxh64(Y16.tobytes()):016x}",
                    "a8_xxh64": f"0x{ref.xxh64(Y8.tobytes()):016x}",
                    "a16_l2_f64": l16,
                    "a8_l2_f64": l8,
                    "a8_vs_a16_cos": cos_sim,
                }
            )

    expected = {
        "schema": "tfq6-spec-conformance-v1",
        "format": "TFQ6",
        "version": ref.FORMAT_VER,
        "shards": shards_expected,
        "gemm_cases": gemm_expected,
        "kv4_cases": [_kv4_fixture(vectors_dir)],
        "kvt_cases": [_kvt_fixture(vectors_dir, r) for r in (9, 12)],
    }
    exp_path = vectors_dir / "EXPECTED.json"
    exp_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")

    if spec_path is not None:
        emb = build_embedded_spec_vectors()
        md_text = spec_path.read_text(encoding="utf-8")
        md_new = _replace_delimited_block(
            md_text, "<!-- spec-vectors:begin -->", "<!-- spec-vectors:end -->",
            "json", json.dumps(emb, indent=2),
        )
        spec_path.write_text(md_new, encoding="utf-8")
        print(f"Updated embedded vectors in {spec_path}")

    print(f"Generated deterministic TFQ6 fixtures in {vectors_dir}:")
    for k, v in shards_expected.items():
        print(f"  {k:24s} ({v['bytes']} B, {v['num_tensors']} tensors, hdr_flags=0x{v['hdr_flags']:x}, sha256={v['sha256']})")


def _ki8_dims(kc: Dict[str, Any]) -> list[str]:
    return [str(kc["rows"]), str(kc["kv4_width"] + kc["kv8_width"])]


def _kvt_dims(kc: Dict[str, Any]) -> list[str]:
    return [str(kc[k]) for k in ("rate_x2", "rows", "width")]


def _flagged(vectors_dir: Path, tmp: Path, flags: int) -> Path:
    """A copy of the uniform shard whose header carries `flags`."""
    raw = bytearray((vectors_dir / "uniform_rates.tffp6").read_bytes())
    raw[12:16] = flags.to_bytes(4, "little")
    path = tmp / f"flags_{flags:x}.tffp6"
    path.write_bytes(raw)
    return path


def verify_conformance(spec_path: Path, vectors_dir: Path, cc: str) -> None:
    md_text = spec_path.read_text(encoding="utf-8")
    spec_vec = json.loads(
        _extract_delimited_block(md_text, "<!-- spec-vectors:begin -->", "<!-- spec-vectors:end -->")
    )
    exp_path = vectors_dir / "EXPECTED.json"
    if not exp_path.is_file():
        raise FileNotFoundError(f"Missing conformance manifest: {exp_path}")
    expected = json.loads(exp_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="tfq6_spec_") as tmp_s:
        tmp = Path(tmp_s)
        c_bin = compile_spec_c_decoder(spec_path, tmp, cc)
        print(f"[PASS] Compiled normative C99 decoder from {spec_path.name} with {cc} -std=c99 -O2 -Wall -Wextra -Werror (0 warnings)")

        # 1. Verify all 10 rate tile vectors in FORMAT_TFP6.md
        seen_rates = []
        for rv in spec_vec["rate_vectors"]:
            r2 = int(rv["rate_x2"])
            seen_rates.append(r2)
            out_c = json.loads(_run_c(c_bin, ["--decode-tile", str(r2), *rv["words_hex"]]).stdout)
            assert out_c["first8_states"] == rv["first8_states"], f"rate_x2={r2} first8_states mismatch"
            assert out_c["last8_states"] == rv["last8_states"], f"rate_x2={r2} last8_states mismatch"
            assert out_c["max_abs_i8"] == rv["max_abs_i8"] <= 125, f"rate_x2={r2} max_abs_i8 mismatch"
            assert out_c["tile_i8_xxh64"] == rv["tile_i8_xxh64"], f"rate_x2={r2} tile_i8_xxh64 mismatch"
            assert out_c["tile_f32_xxh64"] == rv["tile_f32_xxh64"], f"rate_x2={r2} tile_f32_xxh64 mismatch"
            assert out_c["tile_sum_i64"] == rv["tile_sum_i64"], f"rate_x2={r2} tile_sum_i64 mismatch"
            assert out_c["tile_l2_i64"] == rv["tile_l2_i64"], f"rate_x2={r2} tile_l2_i64 mismatch"

            # Cross-check against reference/tfq6_trellis.py
            words_np = np.array([int(h, 16) for h in rv["words_hex"]], dtype=np.uint32)
            st_py = ref.decode_tile_states_lane(words_np, r2)
            tile_py = ref.decode_tile_i8(words_np, r2)
            assert [int(x) for x in st_py[:8]] == out_c["first8_states"]
            assert [int(x) for x in st_py[-8:]] == out_c["last8_states"]
            assert f"0x{ref.xxh64(tile_py.tobytes()):016x}" == out_c["tile_i8_xxh64"]

        assert sorted(seen_rates) == list(ref.TFQ6_VALID_RATES_X2), f"Missing rates: {seen_rates}"
        print("[PASS] All 10 embedded tile vectors (1.5..6.0 bpw) bit-exact (seq == 32-lane == Python, max|w_i8|<=125)")

        # 2. Verify all binary .tffp6 shard fixtures with exact 0.00e+00 element-wise diff!
        global_max_diff = 0.0
        for sh_name, sh_exp in expected["shards"].items():
            sh_path = vectors_dir / sh_name
            if not sh_path.is_file():
                raise FileNotFoundError(f"Missing binary fixture shard: {sh_path}")
            assert sh_path.stat().st_size == sh_exp["bytes"], f"{sh_name} byte size mismatch"
            got_sha = _sha256_file(sh_path)
            assert got_sha == sh_exp["sha256"], f"{sh_name} SHA-256 mismatch: {got_sha} != {sh_exp['sha256']}"

            dump_dir = tmp / f"dump_{sh_name}"
            dump_dir.mkdir(parents=True, exist_ok=True)
            c_res = json.loads(_run_c(c_bin, ["--decode-shard", str(sh_path), "--dump-dir", str(dump_dir)]).stdout)
            py_hdr_flags, py_res = _decode_shard_python(sh_path)

            assert c_res["hdr_flags"] == py_hdr_flags == sh_exp["hdr_flags"]
            assert c_res["num_tensors"] == sh_exp["num_tensors"] == len(py_res)
            for idx, (tc, tp, te) in enumerate(zip(c_res["tensors"], py_res, sh_exp["tensors"])):
                tname = te["name"]
                for fld in ("name", "R", "C", "orig_R", "orig_C", "rate_x2", "flags", "weight_xxh64", "w_f32_xxh64"):
                    assert tc[fld] == te[fld], f"{sh_name}[{idx}] ({tname}) C99 mismatch on {fld}: {tc[fld]} != {te[fld]}"
                    assert tp[fld] == te[fld], f"{sh_name}[{idx}] ({tname}) Python mismatch on {fld}: {tp[fld]} != {te[fld]}"
                c_W = np.frombuffer((dump_dir / f"tensor_{idx}.f32").read_bytes(), dtype="<f4").reshape(tp["_W"].shape)
                max_diff = float(np.max(np.abs(c_W - tp["_W"])))
                global_max_diff = max(global_max_diff, max_diff)
                assert max_diff == 0.0, f"{sh_name} ({tname}) C99 vs Python max_diff={max_diff:.3e} != 0.0"

            print(
                f"[PASS] Fixture {sh_name} ({sh_exp['num_tensors']} tensors, sha256={got_sha[:16]}...) "
                f"verified XXH64 + C99 == Python == EXPECTED.json (max_diff={global_max_diff:.2e})"
            )

        # 3. Verify normative A16 & A8 GEMM reference math with exact 0.00e+00 parity!
        for gc in expected["gemm_cases"]:
            sh_path = vectors_dir / gc["shard"]
            x_path = vectors_dir / gc["x_file"]
            assert _sha256_file(x_path) == gc["x_sha256"]
            X = np.frombuffer(x_path.read_bytes(), dtype="<f4").reshape(gc["M"], gc["orig_C"])
            _, py_tensors = _decode_shard_python(sh_path)
            tp = next(t for t in py_tensors if t["name"] == gc["tensor"])

            out_a16_p = tmp / "y_a16.f32"
            out_a8_p = tmp / "y_a8.f32"
            c_gemm = json.loads(
                _run_c(
                    c_bin,
                    [
                        "--gemm-ref", str(sh_path), gc["tensor"], str(x_path), str(gc["M"]),
                        "--dump-a16", str(out_a16_p), "--dump-a8", str(out_a8_p),
                    ],
                ).stdout
            )
            Y16_c = np.frombuffer(out_a16_p.read_bytes(), dtype="<f4").reshape(gc["M"], gc["orig_R"])
            Y8_c = np.frombuffer(out_a8_p.read_bytes(), dtype="<f4").reshape(gc["M"], gc["orig_R"])

            Y16_py = ref.tfq6_gemm_a16_ref(
                X, tp["_words"], tp["_scales"],
                tp["R"], tp["C"], tp["orig_R"], tp["orig_C"],
                tp["_rb_rates"], tp["_rb_offs"], su_fp16=tp["_su"], sv_fp16=tp["_sv"],
            ).astype("<f4")
            Y8_py = ref.tfq6_gemm_a8_ref(
                X, tp["_words"], tp["_scales"],
                tp["R"], tp["C"], tp["orig_R"], tp["orig_C"],
                tp["_rb_rates"], tp["_rb_offs"], su_fp16=tp["_su"], sv_fp16=tp["_sv"],
            ).astype("<f4")

            diff_a16 = float(np.max(np.abs(Y16_c - Y16_py)))
            diff_a8 = float(np.max(np.abs(Y8_c - Y8_py)))
            assert diff_a16 == 0.0, f"A16 GEMM C99 vs Python diff={diff_a16:.3e}"
            assert diff_a8 == 0.0, f"A8 GEMM C99 vs Python diff={diff_a8:.3e}"
            assert c_gemm["a16_xxh64"] == gc["a16_xxh64"]
            assert c_gemm["a8_xxh64"] == gc["a8_xxh64"]
            Y16_mat = (X.astype(np.float64) @ tp["_W"].astype(np.float64).T).astype(np.float32)
            assert float(np.max(np.abs(Y16_c - Y16_mat))) < 1e-5
            print(
                f"[PASS] Normative A16 & A8 GEMM ({gc['shard']}:{gc['tensor']}, M={gc['M']}) "
                f"C99 == Python == EXPECTED.json (A16 diff={diff_a16:.2e}, A8 diff={diff_a8:.2e}, A8/A16 cos={c_gemm['a8_vs_a16_cos']:.6f})"
            )

        # 4. Verify normative KV4 and KVT cache rows, and that their flags change nothing about a shard's weights
        for kc in expected["kv4_cases"]:
            x_path, out_p = vectors_dir / kc["x_file"], tmp / "kv4.f32"
            assert _sha256_file(x_path) == kc["x_sha256"]
            X = np.frombuffer(x_path.read_bytes(), dtype="<f4").reshape(kc["rows"], -1)
            dims = [str(kc[k]) for k in ("rows", "kv4_width", "kv8_width")]
            c_kv = json.loads(_run_c(c_bin, ["--kv4-ref", str(x_path), *dims, str(out_p)]).stdout)
            assert out_p.read_bytes() == _kv4_rows(X, kc["kv4_width"]).tobytes(), "KV4 rows: C99 != Python"
            assert c_kv["kv4_xxh64"] == kc["kv4_xxh64"]
            c_kv = json.loads(_run_c(c_bin, ["--ki8-ref", str(x_path), *_ki8_dims(kc), str(out_p)]).stdout)
            assert out_p.read_bytes() == ref.tfq6_ki8_segment_ref(X).astype("<f4").tobytes(), "KI8 rows: C99 != Python"
            assert c_kv["ki8_xxh64"] == kc["ki8_xxh64"]
        for kc in expected["kvt_cases"]:
            raw, out_p = (vectors_dir / kc["file"]).read_bytes(), tmp / "kvt.f32"
            assert _sha256_bytes(raw) == kc["sha256"]
            c_kv = json.loads(_run_c(c_bin, ["--kvt-ref", str(vectors_dir / kc["file"]), *_kvt_dims(kc), str(out_p)]).stdout)
            assert out_p.read_bytes() == _kvt_rows(raw, kc["rate_x2"], kc["rows"]).tobytes(), "KVT rows: C99 != Python"
            assert c_kv["kvt_xxh64"] == kc["kvt_xxh64"]
        for flags in (ref.TFQ6_FLAG_KV4, ref.TFQ6_FLAG_KVT | 9 << 8):
            flagged_p = _flagged(vectors_dir, tmp, flags)
            c_res = json.loads(_run_c(c_bin, ["--decode-shard", str(flagged_p)]).stdout)
            assert c_res["hdr_flags"] == flags == _decode_shard_python(flagged_p)[0]
            for tc, te in zip(c_res["tensors"], expected["shards"]["uniform_rates.tffp6"]["tensors"]):
                assert tc["w_f32_xxh64"] == te["w_f32_xxh64"], "a cache flag changed a decoded weight"
        print("[PASS] Normative KV4 and KVT cache rows C99 == Python == EXPECTED.json; their flags leave decoded weights unchanged")

        print("CONFORMANCE PASS: FORMAT_TFP6.md C99 decoder, all 10 rates, A16/A8 GEMM, KV4 and KVT rows, and spec/tfp6_vectors/ verified (max_diff = 0.00e+00)!")


def verify_plant_faults(spec_path: Path, vectors_dir: Path, cc: str) -> None:
    """Plant bit, header, checksum, block_meta, fine-bit, multiplier, scale & A8 faults; assert 100% caught."""
    md_text = spec_path.read_text(encoding="utf-8")
    c_src = _extract_delimited_block(md_text, "<!-- spec-c:begin -->", "<!-- spec-c:end -->")
    spec_vec = json.loads(
        _extract_delimited_block(md_text, "<!-- spec-vectors:begin -->", "<!-- spec-vectors:end -->")
    )
    expected = json.loads((vectors_dir / "EXPECTED.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="tfq6_fault_") as tmp_s:
        tmp = Path(tmp_s)
        c_bin = compile_spec_c_src(c_src, tmp, cc, "tfq6_good")
        faults_checked = 0

        # Fault 1: 1-bit flip in uniform_rates.tffp6 weight payload -> C99 AND Python catch XXH64
        uni_raw = bytearray((vectors_dir / "uniform_rates.tffp6").read_bytes())
        off_w_uni = struct.unpack_from("<Q", uni_raw, 40)[0]
        uni_raw[off_w_uni + 19] ^= 0x01
        bad_uni_p = tmp / "bad_uniform_payload.tffp6"
        bad_uni_p.write_bytes(uni_raw)
        r = _run_c(c_bin, ["--decode-shard", str(bad_uni_p)], expect_ok=False)
        assert "XXH64" in r.stderr, f"Expected XXH64 error, got: {r.stderr!r}"
        py_caught = False
        try:
            _decode_shard_python(bad_uni_p)
        except ValueError as exc:
            py_caught = "XXH64" in str(exc)
        assert py_caught, "Python reference failed to catch 1-bit weight flip!"
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in uniform_rates.tffp6 weights -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 2: 1-bit flip in Tfp6Header magic/version
        hdr_bad = bytearray((vectors_dir / "uniform_rates.tffp6").read_bytes())
        hdr_bad[4] ^= 0x01  # version 6 -> 7
        bad_hdr_p = tmp / "bad_version.tffp6"
        bad_hdr_p.write_bytes(hdr_bad)
        r = _run_c(c_bin, ["--decode-shard", str(bad_hdr_p)], expect_ok=False)
        assert "header" in r.stderr.lower() or "ver" in r.stderr.lower()
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in Tfp6Header version -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 3: Reserved header flag bit set (bit 6 = 0x40)
        hdr_flag_bad = bytearray((vectors_dir / "mixed_susv_a8.tffp6").read_bytes())
        hdr_flag_bad[12] |= 0x40
        bad_hflag_p = tmp / "bad_hdr_flags.tffp6"
        bad_hflag_p.write_bytes(hdr_flag_bad)
        r = _run_c(c_bin, ["--decode-shard", str(bad_hflag_p)], expect_ok=False)
        assert "flag" in r.stderr.lower()
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] Unknown reserved bit in Tfp6Header.flags -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 4: 1-bit flip in mixed_susv_a8.tffp6 weight payload
        mix_orig = (vectors_dir / "mixed_susv_a8.tffp6").read_bytes()
        off_meta_m = struct.unpack_from("<Q", mix_orig, 16)[0]
        off_sc_m = struct.unpack_from("<Q", mix_orig, 24)[0]
        off_w_m = struct.unpack_from("<Q", mix_orig, 40)[0]
        m_flip = bytearray(mix_orig)
        m_flip[off_w_m + 4096 + 7] ^= 0x04
        bad_mix_w = tmp / "bad_mixed_weights.tffp6"
        bad_mix_w.write_bytes(m_flip)
        r = _run_c(c_bin, ["--decode-shard", str(bad_mix_w)], expect_ok=False)
        assert "XXH64" in r.stderr
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in mixed_susv_a8.tffp6 weights -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 5: 1-bit flip in block_meta zero-padding byte (mixed_odd_nbr_pad, nbr=3 -> 5 zero pad bytes)
        rec1 = struct.unpack_from("<56s9If4Q", mix_orig, off_meta_m + 128)
        bm_off1 = rec1[14]
        assert bm_off1 > 0
        m_pad = bytearray(mix_orig)
        m_pad[bm_off1 + 3] ^= 0x01
        bad_pad_p = tmp / "bad_mixed_pad.tffp6"
        bad_pad_p.write_bytes(m_pad)
        r = _run_c(c_bin, ["--decode-shard", str(bad_pad_p)], expect_ok=False)
        assert "padding" in r.stderr.lower()
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in block_meta zero-pad -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 6: Corrupt rowblk_word_offs[1] in mixed_odd_nbr_pad
        m_offs = bytearray(mix_orig)
        offs1_pos = bm_off1 + 8 + 8
        cur_o1 = struct.unpack_from("<Q", m_offs, offs1_pos)[0]
        struct.pack_into("<Q", m_offs, offs1_pos, cur_o1 ^ 0x10)
        bad_offs_p = tmp / "bad_mixed_offs.tffp6"
        bad_offs_p.write_bytes(m_offs)
        r = _run_c(c_bin, ["--decode-shard", str(bad_offs_p)], expect_ok=False)
        assert "rowblk_word_offs" in r.stderr
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in rowblk_word_offs -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 7: 1-bit flip in coarse word of embedded 4.5 bpw tile vector (rate_x2=9)
        rv9 = next(v for v in spec_vec["rate_vectors"] if v["rate_x2"] == 9)
        bad_coarse = list(rv9["words_hex"])
        bad_coarse[0] = f"0x{(int(bad_coarse[0], 16) ^ 0x00000001):08x}"
        out_bc = json.loads(_run_c(c_bin, ["--decode-tile", "9", *bad_coarse]).stdout)
        assert out_bc["tile_i8_xxh64"] != rv9["tile_i8_xxh64"]
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in 4.5 bpw coarse stream -> tile_i8_xxh64 changed ({rv9['tile_i8_xxh64']} != {out_bc['tile_i8_xxh64']})")

        # Fault 8: 1-bit flip in planar fine bit-plane word of embedded 4.5 bpw tile vector (word index W_c + 16 = 28)
        bad_fine = list(rv9["words_hex"])
        bad_fine[28] = f"0x{(int(bad_fine[28], 16) ^ 0x00010000):08x}"
        out_bf = json.loads(_run_c(c_bin, ["--decode-tile", "9", *bad_fine]).stdout)
        assert out_bf["tile_i8_xxh64"] != rv9["tile_i8_xxh64"]
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in 4.5 bpw planar fine word -> tile_i8_xxh64 changed ({rv9['tile_i8_xxh64']} != {out_bf['tile_i8_xxh64']})")

        # Fault 9: Planted multiplier fault (1-bit flip in TFQ6_M0[0] in mutated C99 copy)
        assert "0x6A09E667u" in c_src
        c_src_bad_mul = c_src.replace("0x6A09E667u", "0x6A09E665u", 1)
        c_bad_mul = compile_spec_c_src(c_src_bad_mul, tmp, cc, "tfq6_bad_mul")
        out_bm = json.loads(_run_c(c_bad_mul, ["--decode-tile", "9", *rv9["words_hex"]]).stdout)
        assert out_bm["tile_i8_xxh64"] != rv9["tile_i8_xxh64"]
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] Planted 1-bit fault in TFQ6_M0[0] multiplier -> tile_i8_xxh64 changed ({rv9['tile_i8_xxh64']} != {out_bm['tile_i8_xxh64']})")

        # Fault 10: 1-bit flip in fp16 block scale -> decoded W_f32 & L2 diverge
        m_sc = bytearray(mix_orig)
        m_sc[off_sc_m + 0] ^= 0x01
        bad_sc_p = tmp / "bad_mixed_scale.tffp6"
        bad_sc_p.write_bytes(m_sc)
        c_sc_res = json.loads(_run_c(c_bin, ["--decode-shard", str(bad_sc_p)]).stdout)
        exp_t0 = expected["shards"]["mixed_susv_a8.tffp6"]["tensors"][0]
        assert c_sc_res["tensors"][0]["w_f32_xxh64"] != exp_t0["w_f32_xxh64"]
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in fp16 block scale -> w_f32_xxh64 changed ({c_sc_res['tensors'][0]['w_f32_xxh64']} != {exp_t0['w_f32_xxh64']})")

        # Fault 11: Planted A8 quantization fault (mutated A8 denominator 127.0 -> 126.0 in C99 copy)
        assert "double sc = amax / 127.0;" in c_src
        c_src_bad_a8 = c_src.replace("double sc = amax / 127.0;", "double sc = amax / 126.0;", 1)
        c_bad_a8 = compile_spec_c_src(c_src_bad_a8, tmp, cc, "tfq6_bad_a8")
        gc = expected["gemm_cases"][0]
        out_ba8 = json.loads(
            _run_c(
                c_bad_a8,
                ["--gemm-ref", str(vectors_dir / gc["shard"]), gc["tensor"], str(vectors_dir / gc["x_file"]), str(gc["M"])],
            ).stdout
        )
        assert out_ba8["a16_xxh64"] == gc["a16_xxh64"]  # A16 untouched
        assert out_ba8["a8_xxh64"] != gc["a8_xxh64"]    # A8 caught!
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] Planted A8 scale fault (127->126) -> a8_xxh64 changed ({out_ba8['a8_xxh64']} != {gc['a8_xxh64']})")

        # Fault 12: Planted KV4 rounding fault (a tie takes the smaller magnitude in the C99 copy)
        assert "y >= ties[c]" in c_src
        c_bad_kv = compile_spec_c_src(c_src.replace("y >= ties[c]", "y > ties[c]", 1), tmp, cc, "tfq6_bad_kv4")
        kc = expected["kv4_cases"][0]
        dims = [str(kc[k]) for k in ("rows", "kv4_width", "kv8_width")]
        out_bkv = json.loads(_run_c(c_bad_kv, ["--kv4-ref", str(vectors_dir / kc["x_file"]), *dims]).stdout)
        assert out_bkv["kv4_xxh64"] != kc["kv4_xxh64"]
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] Planted KV4 tie fault -> kv4_xxh64 changed ({out_bkv['kv4_xxh64']} != {kc['kv4_xxh64']})")

        # Faults 13-16: header flags that contradict each other: both caches, a cache rate alone, no rate, a rate past 12
        for flags in (ref.TFQ6_FLAG_KV4 | ref.TFQ6_FLAG_KVT | 9 << 8, 9 << 8, ref.TFQ6_FLAG_KVT, ref.TFQ6_FLAG_KVT | 13 << 8):
            r = _run_c(c_bin, ["--decode-shard", str(_flagged(vectors_dir, tmp, flags))], expect_ok=False)
            assert r.returncode != 0 and not ref.valid_hdr_flags(flags)
            faults_checked += 1
            print(f"[FAULT CAUGHT #{faults_checked}] Contradictory header flags 0x{flags:x} -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 17: Planted KVT rounding fault (a tie rounds away from zero in the C99 copy)
        even = "0x7FFFu + ((u >> 16) & 1u)"
        assert even in c_src
        c_bad_kvt = compile_spec_c_src(c_src.replace(even, "0x8000u", 1), tmp, cc, "tfq6_bad_kvt")
        for kc in expected["kvt_cases"]:
            out_bkv = json.loads(_run_c(c_bad_kvt, ["--kvt-ref", str(vectors_dir / kc["file"]), *_kvt_dims(kc)]).stdout)
            assert out_bkv["kvt_xxh64"] != kc["kvt_xxh64"]
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] Planted KVT tie fault -> kvt_xxh64 changed at every rate")

        # Faults 18-19: Planted KI8 faults (a tie rounds away from zero; codes reach 128) in the C99 copy
        for right, wrong in (("rintf(x[j] / s), -127.0f), 127.0f)", "roundf(x[j] / s), -127.0f), 127.0f)"), ("-127.0f), 127.0f) * s", "-128.0f), 128.0f) * s")):
            assert right in c_src
            c_bad_key = compile_spec_c_src(c_src.replace(right, wrong, 1), tmp, cc, "tfq6_bad_ki8")
            kc = expected["kv4_cases"][0]
            out_bkey = json.loads(_run_c(c_bad_key, ["--ki8-ref", str(vectors_dir / kc["x_file"]), *_ki8_dims(kc)]).stdout)
            assert out_bkey["ki8_xxh64"] != kc["ki8_xxh64"]
            faults_checked += 1
            print(f"[FAULT CAUGHT #{faults_checked}] Planted KI8 fault -> ki8_xxh64 changed ({out_bkey['ki8_xxh64']} != {kc['ki8_xxh64']})")

        print(f"PLANT-FAULT PASS: all {faults_checked}/{faults_checked} injected faults failed loudly!")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="check_spec_tfp6.py",
        description="Verify TFQ (TFP6) open specification (FORMAT_TFP6.md), normative C99 decoder, A16/A8 GEMM, and binary fixtures.",
    )
    ap.add_argument("spec", nargs="?", default=str(REPO_ROOT / "FORMAT_TFP6.md"), help="Path to FORMAT_TFP6.md")
    ap.add_argument(
        "--vectors-dir",
        default=None,
        help="Path to binary conformance fixtures directory (default: <spec_dir>/spec/tfp6_vectors)",
    )
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"), help="C99 compiler executable (default: cc)")
    ap.add_argument(
        "--plant-fault",
        action="store_true",
        help="Inject bit/header/checksum/multiplier/A8 faults in temporary copies and assert 100%% caught",
    )
    ap.add_argument(
        "--generate-fixtures",
        action="store_true",
        help="Generate deterministic binary fixtures & EXPECTED.json under --vectors-dir (and update FORMAT_TFP6.md vectors)",
    )
    args = ap.parse_args(argv)

    spec_path = Path(args.spec).resolve()
    vectors_dir = Path(args.vectors_dir).resolve() if args.vectors_dir else (spec_path.parent / "spec" / "tfp6_vectors")

    if args.generate_fixtures:
        generate_conformance_fixtures(vectors_dir, spec_path=spec_path)
        return 0

    if args.plant_fault:
        verify_plant_faults(spec_path, vectors_dir, args.cc)
        return 0

    verify_conformance(spec_path, vectors_dir, args.cc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
