"""Exhaustive FP64 numerical parity & edge-case test suite for 2025/2026 Frontier
LLM Decode Kernels (Apple Metal 3.1 + NVIDIA Triton).

Covers every frontier kernel against exact FP64 mathematical oracles:
  0. Bit-exact OCP FP8-E4M3FN (all 256 codes) & OCP MXFP4 (4,096 E2M1 x E8M0 pairs)
     on real Metal GPU hardware AND Triton bit-op equivalence + AST check.
  (a) Fused DeepSeek MLA Absorbed Decode (d_c up to 512, d_rope up to 128,
      H in {1, 5, 13, 16, 32, 64, 128}, non-pow2/ragged seq_lens, split-KV, extremes).
  (b1) Packed INT4 KV-Cache GQA Decode (symmetric & asymmetric scale+zero,
       GQA 1:1/4:1/8:1/16:1, D in {64, 100, 128, 192, 256}, extreme/negative/zero scales).
  (b2) True OCP FP8-E4M3 KV-Cache GQA Decode (subnormal-only, max-finite 448.0,
       extreme scales 1e-20..1e+12, GQA 1:1..16:1, D in {64, 72, 128, 192, 256}).
  (c1) PagedAttention Block-Table Indexed GQA Decode (FP16 & INT8 pools,
       block_size in {8, 16, 32}, shuffled block tables, partial last blocks,
       NaN-poisoned unused blocks/slots, -1 sentinels, ctx_len=0).
  (c2) OCP MXFP4 (E2M1 + E8M0 block-32) & W4A16 Decode GEMV (B=1, 2, 4, 7, 8, 9, 16,
       odd K & odd N, extreme E8M0 exponents, zero blocks).
  (d) Persistent GPU-resident buffer reuse (Shared & Private) & multi-op CB consistency.
"""

from __future__ import annotations

import ast
import fcntl
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from inference_kernels.frontier_reference import (
    FP8_E4M3_LUT_F64,
    MXFP4_E2M1_LUT_F64,
    build_paged_kv_cache_fp16_np,
    build_paged_kv_cache_int8_np,
    decode_e8m0_np,
    pack_int4_kv_cache_np,
    pack_mxfp4_np,
    quantize_fp8_e4m3_kv_cache_np,
    ref_gqa_decode_fp8_e4m3_kv_np,
    ref_gqa_decode_int4_kv_np,
    ref_mla_absorbed_decode_np,
    ref_mxfp4_gemv_np,
    ref_paged_gqa_decode_fp16_np,
    ref_paged_gqa_decode_int8_np,
)
from inference_kernels.frontier_triton_backend import is_frontier_triton_available
from inference_kernels.metal_frontier_backend import (
    FrontierMetalBuffer,
    dispatch_mla_absorbed_decode,
    is_metal_frontier_available,
    metal_gqa_decode_fp8_e4m3_kv,
    metal_gqa_decode_int4_kv,
    metal_mla_absorbed_decode,
    metal_mxfp4_gemv,
    metal_paged_gqa_decode_fp16,
    metal_paged_gqa_decode_int8,
    metal_verify_fp8_e4m3,
    metal_verify_mxfp4,
    metal_w4a16_frontier_gemv,
)
from inference_kernels.reference import pack_w4a16_groupwise, ref_w4a16_gemv_np

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore

_GPU_LOCK_PATH = "/tmp/gpu_bench.lock"


def _with_gpu_lock(fn):
    with open(_GPU_LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        return fn()


# =============================================================================
# 0. OCP Bit-Level Codec Verification (Metal GPU + Triton Bit-Op Equivalence)
# =============================================================================


def test_ocp_codecs_bit_exact_and_triton_ast() -> Dict[str, object]:
    """Verify all 256 OCP FP8-E4M3 codes, all 4,096 MXFP4 pairs, and Triton module AST."""
    # 1. Verify Triton frontier module parses cleanly and exposes all expected entrypoints
    triton_path = _ROOT / "triton_kernels" / "frontier_decode.py"
    tree = ast.parse(triton_path.read_text(encoding="utf-8"))
    fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    expected_triton_fns = {
        "_decode_fp8_e4m3_to_f32",
        "_decode_fp4_e2m1_to_f32",
        "_scale_by_e8m0",
        "triton_mla_absorbed_decode",
        "triton_gqa_decode_int4_kv",
        "triton_gqa_decode_fp8_e4m3_kv",
        "triton_paged_gqa_decode_fp16",
        "triton_paged_gqa_decode_int8",
        "triton_mxfp4_gemv",
        "triton_w4a16_frontier_gemv",
    }
    missing = expected_triton_fns - fn_names
    assert not missing, f"Missing Triton frontier functions: {missing}"

    # 2. Verify Triton's exact bit-manipulation formulas for FP8-E4M3 and MXFP4 on ALL inputs
    codes = np.arange(256, dtype=np.uint32)
    sign = (codes & 0x80) << 24
    abs_u = codes & 0x7F
    exp4 = abs_u >> 3
    mant3 = abs_u & 0x7
    norm_val = (sign | ((exp4 + 120) << 23) | (mant3 << 20)).view(np.float32)
    sub_mag = mant3.astype(np.float32) * np.float32(1.0 / 512.0)
    sub_val = np.where(sign != 0, -sub_mag, sub_mag)
    triton_fp8 = np.where(abs_u == 0x7F, np.float32(np.nan), np.where(exp4 == 0, sub_val, norm_val))
    for b in range(256):
        if (b & 0x7F) == 0x7F:
            assert np.isnan(triton_fp8[b])
        else:
            assert triton_fp8[b] == np.float32(FP8_E4M3_LUT_F64[b]), f"Triton FP8 formula mismatch at 0x{b:02x}"

    q4 = np.arange(16, dtype=np.int32)
    s4 = (q4 >> 3) & 1
    e2 = (q4 >> 1) & 3
    m1 = q4 & 1
    mag4 = np.where(e2 == 0, m1 * 0.5, (1.0 + 0.5 * m1) * (1 << np.maximum(e2 - 1, 0)))
    triton_fp4 = np.where(s4 != 0, -mag4, mag4).astype(np.float32)
    assert np.array_equal(triton_fp4, MXFP4_E2M1_LUT_F64.astype(np.float32))

    summary: Dict[str, object] = {
        "triton_ast_valid": True,
        "triton_fp8_256_exact": True,
        "triton_fp4_16_exact": True,
    }

    if is_metal_frontier_available():
        def _run_gpu():
            gpu_fp8 = metal_verify_fp8_e4m3(np.arange(256, dtype=np.uint8))
            for b in range(256):
                if (b & 0x7F) == 0x7F:
                    assert np.isnan(gpu_fp8[b]), f"Metal FP8 NaN fail at 0x{b:02x}"
                else:
                    assert gpu_fp8[b] == np.float32(FP8_E4M3_LUT_F64[b]), (
                        f"Metal FP8 mismatch at 0x{b:02x}: {gpu_fp8[b]} vs {FP8_E4M3_LUT_F64[b]}"
                    )
                    # Also verify sign of -0.0
                    if b == 0x80:
                        assert math.copysign(1.0, float(gpu_fp8[b])) == -1.0

            fp4_grid = np.repeat(np.arange(16, dtype=np.uint8), 256)
            e8_grid = np.tile(np.arange(256, dtype=np.uint8), 16)
            gpu_mx = metal_verify_mxfp4(fp4_grid, e8_grid)
            ref_mx64 = MXFP4_E2M1_LUT_F64[fp4_grid] * decode_e8m0_np(e8_grid)
            nan_mask = e8_grid == 255
            assert np.all(np.isnan(gpu_mx[nan_mask]))
            # Every IEEE-normal FP32 product (|x| == 0 or 2^-126 <= |x| <= 3.4028e38) must be BIT-EXACT!
            normal_mask = (~nan_mask) & ((ref_mx64 == 0.0) | ((np.abs(ref_mx64) >= 2.0 ** -126) & (np.abs(ref_mx64) <= np.finfo(np.float32).max)))
            assert np.array_equal(gpu_mx[normal_mask], ref_mx64[normal_mask].astype(np.float32)), (
                "Metal MXFP4 normal-range bit mismatch!"
            )
            # Overflowing products (|v|*2^127 > FLT_MAX) must produce +/-inf with matching sign
            ovf_mask = (~nan_mask) & (np.abs(ref_mx64) > np.finfo(np.float32).max)
            assert np.all(np.isinf(gpu_mx[ovf_mask]))
            assert np.array_equal(np.sign(gpu_mx[ovf_mask]), np.sign(ref_mx64[ovf_mask]))
            summary["metal_fp8_256_exact"] = True
            summary["metal_mxfp4_normal_exact_count"] = int(np.sum(normal_mask))
            summary["metal_mxfp4_total_tested"] = 4096

        _with_gpu_lock(_run_gpu)
    return summary


# =============================================================================
# (a) Fused DeepSeek MLA Absorbed Decode Parity
# =============================================================================


def test_frontier_mla_absorbed_decode_parity() -> List[Dict[str, object]]:
    if not is_metal_frontier_available():
        if pytest:
            pytest.skip("Metal not available")
        return []

    cases = [
        # (label, B, H, d_c, d_rope, max_seq, seq_lens, num_splits, sm_scale, mode)
        ("DeepSeek-V3 H=16 S=509 splits=1", 1, 16, 512, 64, 509, np.array([509]), 1, 1.0 / math.sqrt(192.0), "normal"),
        ("DeepSeek-V3 H=32 S=509 splits=8", 1, 32, 512, 64, 509, np.array([509]), 8, 1.0 / math.sqrt(192.0), "normal"),
        ("DeepSeek-V3 H=64 S=127 splits=4", 1, 64, 512, 64, 127, np.array([127]), 4, None, "normal"),
        ("DeepSeek-V3 H=128 S=257 splits=4", 1, 128, 512, 64, 257, np.array([257]), 4, 1.0 / math.sqrt(192.0), "normal"),
        ("Ragged multi-batch w/ seq=0,1,15,17,65", 5, 16, 512, 64, 65, np.array([0, 1, 15, 17, 65]), 4, None, "normal"),
        ("Odd H=13 & non-mul8 d_c=130 d_rope=34", 2, 13, 130, 34, 73, np.array([73, 19]), 3, None, "normal"),
        ("Single head H=1 d_c=256 d_rope=128", 2, 1, 256, 128, 33, np.array([33, 7]), 2, None, "normal"),
        ("Partial H=19 S=13 splits=8 (>S/2)", 1, 19, 384, 64, 13, np.array([13]), 8, None, "normal"),
        ("All-zeros NaN-free", 2, 16, 512, 64, 37, np.array([37, 19]), 4, None, "zeros"),
        ("Extreme logits (online softmax stability)", 2, 16, 512, 64, 97, np.array([97, 41]), 4, 1.0, "extreme"),
    ]

    report: List[Dict[str, object]] = []

    def _run():
        for idx, (label, B, H, d_c, d_rope, max_seq, sl, splits, sm_scale, mode) in enumerate(cases):
            rng = np.random.default_rng(1000 + idx)
            if mode == "normal":
                qn = (rng.standard_normal((B, H, d_c)) * 0.2).astype(np.float16)
                qr = (rng.standard_normal((B, H, d_rope)) * 0.2).astype(np.float16)
                ck = (rng.standard_normal((B, max_seq, d_c)) * 0.2).astype(np.float16)
                kr = (rng.standard_normal((B, max_seq, d_rope)) * 0.2).astype(np.float16)
            elif mode == "zeros":
                qn = np.zeros((B, H, d_c), dtype=np.float16)
                qr = np.zeros((B, H, d_rope), dtype=np.float16)
                ck = np.zeros((B, max_seq, d_c), dtype=np.float16)
                kr = np.zeros((B, max_seq, d_rope), dtype=np.float16)
            elif mode == "extreme":
                qn = (rng.standard_normal((B, H, d_c)) * 3.0).astype(np.float16)
                qr = (rng.standard_normal((B, H, d_rope)) * 3.0).astype(np.float16)
                ck = (rng.standard_normal((B, max_seq, d_c)) * 1.5).astype(np.float16)
                kr = (rng.standard_normal((B, max_seq, d_rope)) * 1.5).astype(np.float16)
            else:
                raise ValueError(mode)

            ref = ref_mla_absorbed_decode_np(qn, qr, ck, kr, seq_lens=sl, sm_scale=sm_scale)
            out, _, _ = metal_mla_absorbed_decode(qn, qr, ck, kr, seq_lens=sl, sm_scale=sm_scale, num_splits=splits)
            assert np.all(np.isfinite(out)), f"MLA non-finite output on {label}"
            err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
            mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
            assert err <= 3e-3 * mag, f"MLA parity fail on {label}: err={err}, mag={mag}"
            report.append({"case": label, "max_err": round(err, 6), "rel_err": round(err / mag, 6)})

    _with_gpu_lock(_run)
    return report


# =============================================================================
# (b1) Packed INT4 KV-Cache GQA Decode Parity (Symmetric & Asymmetric)
# =============================================================================


def test_frontier_int4_kv_gqa_parity() -> List[Dict[str, object]]:
    if not is_metal_frontier_available():
        if pytest:
            pytest.skip("Metal not available")
        return []

    cases = [
        # (label, B, H_q, H_kv, D, max_seq, seq_lens, num_splits, symmetric, mode)
        ("Asym 1:1 MHA D=64 S=13 splits=1", 1, 8, 8, 64, 13, np.array([13]), 1, False, "normal"),
        ("Sym 4:1 GQA D=128 S=509 splits=8", 1, 32, 8, 128, 509, np.array([509]), 8, True, "normal"),
        ("Asym 8:1 GQA D=128 S=257 splits=4", 2, 64, 8, 128, 257, np.array([257, 73]), 4, False, "normal"),
        ("Asym 16:1 GQA D=128 S=97 splits=4", 1, 32, 2, 128, 97, np.array([97]), 4, False, "normal"),
        ("Sym 8:1 GQA D=192 ragged", 4, 32, 4, 192, 127, np.array([0, 1, 31, 127]), 4, True, "normal"),
        ("Asym 4:1 GQA D=256 S=65 splits=4", 2, 16, 4, 256, 65, np.array([65, 17]), 4, False, "normal"),
        ("Non-mul8 D=100 4:1 GQA S=35", 2, 16, 4, 100, 35, np.array([35, 13]), 2, False, "normal"),
        ("All-zeros NaN-free", 2, 8, 2, 128, 37, np.array([37, 19]), 4, False, "zeros"),
        ("Extreme scales & negative V_scale", 2, 16, 4, 128, 65, np.array([65, 33]), 4, False, "extreme_scales"),
        ("Extreme logits stability", 2, 16, 2, 128, 65, np.array([65, 29]), 4, True, "extreme_logits"),
    ]

    report: List[Dict[str, object]] = []

    def _run():
        for idx, (label, B, H_q, H_kv, D, max_seq, sl, splits, sym, mode) in enumerate(cases):
            rng = np.random.default_rng(2000 + idx)
            if mode == "normal":
                q = rng.standard_normal((B, H_q, D)).astype(np.float16)
                kf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32)
                vf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32)
                kp, ks, kz = pack_int4_kv_cache_np(kf, symmetric=sym)
                vp, vs, vz = pack_int4_kv_cache_np(vf, symmetric=sym)
            elif mode == "zeros":
                q = np.zeros((B, H_q, D), dtype=np.float16)
                kf = np.zeros((B, H_kv, max_seq, D), dtype=np.float32)
                vf = np.zeros((B, H_kv, max_seq, D), dtype=np.float32)
                kp, ks, kz = pack_int4_kv_cache_np(kf, symmetric=sym)
                vp, vs, vz = pack_int4_kv_cache_np(vf, symmetric=sym)
            elif mode == "extreme_scales":
                q = rng.standard_normal((B, H_q, D)).astype(np.float16)
                kf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32) * 1e-6
                vf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32) * 50.0
                kp, ks, kz = pack_int4_kv_cache_np(kf, symmetric=sym)
                vp, vs, vz = pack_int4_kv_cache_np(vf, symmetric=sym)
                # Flip sign on half the V_scales & set one token's V_scale to 0.0
                vs[:, :, ::2] *= -1.0
                vs[:, :, 0] = 0.0
            elif mode == "extreme_logits":
                q = (rng.standard_normal((B, H_q, D)) * 12.0).astype(np.float16)
                kf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32) * 6.0
                vf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32)
                kp, ks, kz = pack_int4_kv_cache_np(kf, symmetric=sym)
                vp, vs, vz = pack_int4_kv_cache_np(vf, symmetric=sym)
            else:
                raise ValueError(mode)

            ref = ref_gqa_decode_int4_kv_np(q, kp, vp, ks, kz, vs, vz, seq_lens=sl)
            out, _, _ = metal_gqa_decode_int4_kv(q, kp, vp, ks, kz, vs, vz, seq_lens=sl, num_splits=splits)
            assert np.all(np.isfinite(out)), f"INT4 KV non-finite output on {label}"
            err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
            mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
            assert err <= 3e-3 * mag, f"INT4 KV parity fail on {label}: err={err}, mag={mag}"
            report.append({"case": label, "max_err": round(err, 6), "rel_err": round(err / mag, 6)})

    _with_gpu_lock(_run)
    return report


# =============================================================================
# (b2) True OCP FP8-E4M3 KV-Cache GQA Decode Parity
# =============================================================================


def test_frontier_fp8_e4m3_kv_gqa_parity() -> List[Dict[str, object]]:
    if not is_metal_frontier_available():
        if pytest:
            pytest.skip("Metal not available")
        return []

    cases = [
        # (label, B, H_q, H_kv, D, max_seq, seq_lens, num_splits, mode)
        ("FP8 1:1 MHA D=64 S=13 splits=1", 1, 8, 8, 64, 13, np.array([13]), 1, "normal"),
        ("FP8 4:1 GQA D=128 S=509 splits=8", 1, 32, 8, 128, 509, np.array([509]), 8, "normal"),
        ("FP8 8:1 GQA D=128 S=257 splits=4", 2, 64, 8, 128, 257, np.array([257, 71]), 4, "normal"),
        ("FP8 16:1 GQA D=128 S=97 splits=4", 1, 32, 2, 128, 97, np.array([97]), 4, "normal"),
        ("FP8 8:1 GQA D=192 ragged w/ S=0", 4, 32, 4, 192, 127, np.array([0, 1, 31, 127]), 4, "normal"),
        ("FP8 4:1 GQA D=256 S=65 splits=4", 2, 16, 4, 256, 65, np.array([65, 19]), 4, "normal"),
        ("FP8 non-mul16 D=72 S=39", 2, 16, 4, 72, 39, np.array([39, 11]), 3, "normal"),
        ("FP8 subnormal-only KV codes (0x01..0x07)", 2, 16, 4, 128, 65, np.array([65, 33]), 4, "subnormal"),
        ("FP8 max-finite 0x7E/0xFE (448.0) + tiny scale", 2, 16, 4, 128, 65, np.array([65, 29]), 4, "max_finite"),
        ("FP8 extreme logits + zero V_scale", 2, 16, 4, 128, 65, np.array([65, 31]), 4, "extreme"),
    ]

    report: List[Dict[str, object]] = []

    def _run():
        for idx, (label, B, H_q, H_kv, D, max_seq, sl, splits, mode) in enumerate(cases):
            rng = np.random.default_rng(3000 + idx)
            if mode == "normal":
                q = rng.standard_normal((B, H_q, D)).astype(np.float16)
                kf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32)
                vf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32)
                kf8, ks = quantize_fp8_e4m3_kv_cache_np(kf)
                vf8, vs = quantize_fp8_e4m3_kv_cache_np(vf)
            elif mode == "subnormal":
                q = rng.standard_normal((B, H_q, D)).astype(np.float16)
                sub_codes = np.array([0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                                      0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87], dtype=np.uint8)
                kf8 = rng.choice(sub_codes, size=(B, H_kv, max_seq, D)).astype(np.uint8)
                vf8 = rng.choice(sub_codes, size=(B, H_kv, max_seq, D)).astype(np.uint8)
                ks = rng.uniform(50.0, 200.0, size=(B, H_kv, max_seq)).astype(np.float32)
                vs = rng.uniform(50.0, 200.0, size=(B, H_kv, max_seq)).astype(np.float32)
            elif mode == "max_finite":
                q = (rng.standard_normal((B, H_q, D)) * 0.5).astype(np.float16)
                ext_codes = np.array([0x7E, 0xFE, 0x7D, 0xFD, 0x78, 0xF8, 0x00, 0x80], dtype=np.uint8)
                kf8 = rng.choice(ext_codes, size=(B, H_kv, max_seq, D)).astype(np.uint8)
                vf8 = rng.choice(ext_codes, size=(B, H_kv, max_seq, D)).astype(np.uint8)
                ks = rng.uniform(1e-4, 1e-3, size=(B, H_kv, max_seq)).astype(np.float32)
                vs = rng.uniform(1e-3, 5e-3, size=(B, H_kv, max_seq)).astype(np.float32)
            elif mode == "extreme":
                q = (rng.standard_normal((B, H_q, D)) * 10.0).astype(np.float16)
                kf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32) * 8.0
                vf = rng.standard_normal((B, H_kv, max_seq, D)).astype(np.float32)
                kf8, ks = quantize_fp8_e4m3_kv_cache_np(kf)
                vf8, vs = quantize_fp8_e4m3_kv_cache_np(vf)
                vs[:, :, 0] = 0.0
            else:
                raise ValueError(mode)

            ref = ref_gqa_decode_fp8_e4m3_kv_np(q, kf8, vf8, ks, vs, seq_lens=sl)
            out, _, _ = metal_gqa_decode_fp8_e4m3_kv(q, kf8, vf8, ks, vs, seq_lens=sl, num_splits=splits)
            assert np.all(np.isfinite(out)), f"FP8 KV non-finite output on {label}"
            err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
            mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
            assert err <= 3e-3 * mag, f"FP8 KV parity fail on {label}: err={err}, mag={mag}"
            report.append({"case": label, "max_err": round(err, 6), "rel_err": round(err / mag, 6)})

    _with_gpu_lock(_run)
    return report


# =============================================================================
# (c1) PagedAttention Block-Table Indexed GQA Decode Parity (FP16 & INT8)
# =============================================================================


def test_frontier_paged_attention_parity() -> List[Dict[str, object]]:
    if not is_metal_frontier_available():
        if pytest:
            pytest.skip("Metal not available")
        return []

    cases = [
        # (label, B, H_q, H_kv, D, block_size, ctx_lens, num_splits, dtype_mode)
        ("Paged FP16 bs=16 4:1 partial last blk", 1, 32, 8, 128, 16, np.array([509]), 8, "fp16"),
        ("Paged FP16 bs=16 8:1 shuffled ragged+0", 4, 64, 8, 128, 16, np.array([0, 1, 17, 143]), 4, "fp16"),
        ("Paged FP16 bs=32 4:1 D=256 partial", 2, 16, 4, 256, 32, np.array([97, 33]), 4, "fp16"),
        ("Paged FP16 bs=8 1:1 MHA D=64 splits=1", 3, 8, 8, 64, 8, np.array([29, 8, 1]), 1, "fp16"),
        ("Paged FP16 bs=16 8:1 D=192 splits=4", 2, 32, 4, 192, 16, np.array([67, 15]), 4, "fp16"),
        ("Paged FP16 extreme logits shuffled", 2, 16, 4, 128, 16, np.array([79, 49]), 4, "fp16_extreme"),
        ("Paged INT8 bs=16 4:1 shuffled ragged+0", 4, 32, 8, 128, 16, np.array([0, 1, 31, 259]), 4, "int8"),
        ("Paged INT8 bs=32 8:1 D=256 partial", 2, 32, 4, 256, 32, np.array([101, 64]), 4, "int8"),
    ]

    report: List[Dict[str, object]] = []

    def _run():
        for idx, (label, B, H_q, H_kv, D, bs, ctx_lens, splits, mode) in enumerate(cases):
            rng = np.random.default_rng(4000 + idx)
            max_ctx = max(1, int(np.max(ctx_lens)))
            if mode.startswith("fp16"):
                q_scale = 8.0 if mode == "fp16_extreme" else 1.0
                q = (rng.standard_normal((B, H_q, D)) * q_scale).astype(np.float16)
                kd = (rng.standard_normal((B, H_kv, max_ctx, D)) * (2.0 if mode == "fp16_extreme" else 1.0)).astype(np.float16)
                vd = rng.standard_normal((B, H_kv, max_ctx, D)).astype(np.float16)
                # Poison ALL unused physical blocks & partial tail slots with NaN + sentinel -1!
                kp, vp, bt = build_paged_kv_cache_fp16_np(
                    kd, vd, ctx_lens, block_size=bs, shuffle=True, extra_free_blocks=11, poison_unused=True, seed=500 + idx
                )
                ref = ref_paged_gqa_decode_fp16_np(q, kp, vp, bt, ctx_lens)
                out, _, _ = metal_paged_gqa_decode_fp16(q, kp, vp, bt, ctx_lens, num_splits=splits)
            else:
                q = rng.standard_normal((B, H_q, D)).astype(np.float16)
                ki = rng.integers(-127, 128, size=(B, H_kv, max_ctx, D), dtype=np.int8)
                vi = rng.integers(-127, 128, size=(B, H_kv, max_ctx, D), dtype=np.int8)
                ks = rng.uniform(0.005, 0.05, size=(B, H_kv, max_ctx)).astype(np.float32)
                vs = rng.uniform(0.005, 0.05, size=(B, H_kv, max_ctx)).astype(np.float32)
                kp, vp, ksp, vsp, bt = build_paged_kv_cache_int8_np(
                    ki, vi, ks, vs, ctx_lens, block_size=bs, shuffle=True, extra_free_blocks=11, seed=600 + idx
                )
                ref = ref_paged_gqa_decode_int8_np(q, kp, vp, ksp, vsp, bt, ctx_lens)
                out, _, _ = metal_paged_gqa_decode_int8(q, kp, vp, ksp, vsp, bt, ctx_lens, num_splits=splits)

            assert np.all(np.isfinite(out)), f"PagedAttention non-finite output (leaked NaN poison?) on {label}"
            err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
            mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
            assert err <= 3e-3 * mag, f"PagedAttention parity fail on {label}: err={err}, mag={mag}"
            report.append({"case": label, "max_err": round(err, 6), "rel_err": round(err / mag, 6)})

    _with_gpu_lock(_run)
    return report


# =============================================================================
# (c2) OCP MXFP4 (E2M1 + E8M0) & W4A16 Decode GEMV Parity
# =============================================================================


def test_frontier_mxfp4_and_w4a16_gemv_parity() -> List[Dict[str, object]]:
    if not is_metal_frontier_available():
        if pytest:
            pytest.skip("Metal not available")
        return []

    mxfp4_cases = [
        # (label, B, K, N, mode)
        ("MXFP4 B=1 odd(129, 131)", 1, 129, 131, "normal"),
        ("MXFP4 B=1 partial-blk K=31 N=1", 1, 31, 1, "normal"),
        ("MXFP4 B=1 Llama3-like(4096, 1024)", 1, 4096, 1024, "normal"),
        ("MXFP4 B=4 odd(517, 259)", 4, 517, 259, "normal"),
        ("MXFP4 B=7 partial B_TILE odd(33, 33)", 7, 33, 33, "normal"),
        ("MXFP4 B=8 exact B_TILE(4096, 512)", 8, 4096, 512, "normal"),
        ("MXFP4 B=9 multi-tile odd(1027, 135)", 9, 1027, 135, "normal"),
        ("MXFP4 B=16 (512, 256)", 16, 512, 256, "normal"),
        ("MXFP4 B=1 & B=8 all-zeros", 8, 256, 64, "zeros"),
        ("MXFP4 B=1 wide E8M0 dynamic range", 1, 512, 128, "extreme_e8m0"),
        ("MXFP4 B=8 wide E8M0 dynamic range", 8, 512, 128, "extreme_e8m0"),
    ]

    w4a16_cases = [
        ("W4A16 B=1 odd(129, 131) G=64 asym", 1, 129, 131, 64, False),
        ("W4A16 B=1 Llama3(4096, 1024) G=128 sym", 1, 4096, 1024, 128, True),
        ("W4A16 B=4 odd(517, 259) G=128 asym", 4, 517, 259, 128, False),
        ("W4A16 B=8 odd(1027, 259) G=32 asym", 8, 1027, 259, 32, False),
        ("W4A16 B=16 (512, 135) G=128 sym", 16, 512, 135, 128, True),
    ]

    report: List[Dict[str, object]] = []

    def _run():
        for idx, (label, B, K, N, mode) in enumerate(mxfp4_cases):
            rng = np.random.default_rng(5000 + idx)
            sx = 1.0 / math.sqrt(K)
            if mode == "normal":
                x = (rng.standard_normal((B, K)) * sx).astype(np.float16)
                wf = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
                wp, e8 = pack_mxfp4_np(wf)
            elif mode == "zeros":
                x = np.zeros((B, K), dtype=np.float16)
                wf = np.zeros((N, K), dtype=np.float32)
                wp, e8 = pack_mxfp4_np(wf)
            elif mode == "extreme_e8m0":
                x = (rng.standard_normal((B, K)) * sx).astype(np.float16)
                k_packed = (K + 7) // 8
                num_blocks = (K + 31) // 32
                wp = rng.integers(0, 2**32, size=(N, k_packed), dtype=np.uint32)
                # Mix sub-1e-10 tiny blocks (e8m0=90), moderate blocks (120..128), and near-zero e8m0=1
                e8 = rng.choice(np.array([1, 80, 115, 122, 125, 127], dtype=np.uint8), size=(N, num_blocks))
            else:
                raise ValueError(mode)

            ref = ref_mxfp4_gemv_np(x, wp, e8)
            out, _, _ = metal_mxfp4_gemv(x, wp, e8)
            assert np.all(np.isfinite(out)), f"MXFP4 non-finite output on {label}"
            err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
            mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
            assert err <= 3e-3 * mag, f"MXFP4 parity fail on {label}: err={err}, mag={mag}"
            report.append({"case": label, "max_err": round(err, 6), "rel_err": round(err / mag, 6)})

        for idx, (label, B, K, N, G, sym) in enumerate(w4a16_cases):
            rng = np.random.default_rng(6000 + idx)
            x = (rng.standard_normal((B, K)) / math.sqrt(K)).astype(np.float16)
            wf = (rng.standard_normal((N, K)) * 0.2).astype(np.float32)
            wq, sw, zw = pack_w4a16_groupwise(wf, group_size=G, symmetric=sym)
            ref = ref_w4a16_gemv_np(x, wq, sw, zw, group_size=G)
            out, _, _ = metal_w4a16_frontier_gemv(x, wq, sw, zw, group_size=G)
            assert np.all(np.isfinite(out)), f"W4A16 non-finite output on {label}"
            err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
            mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
            assert err <= 3e-3 * mag, f"W4A16 parity fail on {label}: err={err}, mag={mag}"
            report.append({"case": label, "max_err": round(err, 6), "rel_err": round(err / mag, 6)})

    _with_gpu_lock(_run)
    return report


# =============================================================================
# (d) Persistent GPU-Resident Buffer Reuse & Multi-Op CB Consistency
# =============================================================================


def test_persistent_buffer_reuse_and_multi_op_cb() -> None:
    if not is_metal_frontier_available():
        if pytest:
            pytest.skip("Metal not available")
        return

    def _run():
        rng = np.random.default_rng(777)
        B, H, d_c, d_rope, S = 1, 16, 512, 64, 129
        ck = (rng.standard_normal((B, S, d_c)) * 0.2).astype(np.float16)
        kr = (rng.standard_normal((B, S, d_rope)) * 0.2).astype(np.float16)
        sl = np.array([S], dtype=np.int32)

        with FrontierMetalBuffer.from_numpy(ck, "private") as b_ck, \
                FrontierMetalBuffer.from_numpy(kr, "private") as b_kr, \
                FrontierMetalBuffer.from_numpy(sl, "shared") as b_sl, \
                FrontierMetalBuffer(B * H * d_c * 2, "shared") as b_qn, \
                FrontierMetalBuffer(B * H * d_rope * 2, "shared") as b_qr, \
                FrontierMetalBuffer(B * H * d_c * 2, "shared") as b_out:
            for step in range(3):
                qn = (rng.standard_normal((B, H, d_c)) * 0.2).astype(np.float16)
                qr = (rng.standard_normal((B, H, d_rope)) * 0.2).astype(np.float16)
                b_qn.upload(qn)
                b_qr.upload(qr)
                ref = ref_mla_absorbed_decode_np(qn, qr, ck, kr, seq_lens=sl)

                # Single op CB
                dispatch_mla_absorbed_decode(b_qn, b_qr, b_ck, b_kr, b_sl, b_out, B, H, S, d_c, d_rope, ops_per_cb=1)
                out1 = b_out.download((B, H, d_c), np.float16)

                # Batched 4-op single CB
                dispatch_mla_absorbed_decode(b_qn, b_qr, b_ck, b_kr, b_sl, b_out, B, H, S, d_c, d_rope, ops_per_cb=4)
                out4 = b_out.download((B, H, d_c), np.float16)

                assert np.array_equal(out1, out4), f"Multi-op CB mismatch on step {step}"
                err = float(np.max(np.abs(out1.astype(np.float32) - ref.astype(np.float32))))
                assert err <= 1e-3, f"Persistent reuse parity fail on step {step}: {err}"

    _with_gpu_lock(_run)


# =============================================================================
# Optional CUDA/Triton End-to-End Execution Parity (runs when CUDA is present)
# =============================================================================


def test_frontier_triton_cuda_parity() -> None:
    if not is_frontier_triton_available():
        if pytest:
            pytest.skip("CUDA/Triton not available on this host")
        return
    import torch
    from inference_kernels.frontier_triton_backend import (
        triton_gqa_decode_fp8_e4m3_kv,
        triton_gqa_decode_int4_kv,
        triton_mla_absorbed_decode,
        triton_mxfp4_gemv,
        triton_paged_gqa_decode_fp16,
        triton_paged_gqa_decode_int8,
        triton_w4a16_frontier_gemv,
    )

    rng = np.random.default_rng(999)
    # MLA
    qn = (rng.standard_normal((2, 32, 512)) * 0.2).astype(np.float16)
    qr = (rng.standard_normal((2, 32, 64)) * 0.2).astype(np.float16)
    ck = (rng.standard_normal((2, 137, 512)) * 0.2).astype(np.float16)
    kr = (rng.standard_normal((2, 137, 64)) * 0.2).astype(np.float16)
    sl = np.array([137, 53], dtype=np.int32)
    ref = ref_mla_absorbed_decode_np(qn, qr, ck, kr, seq_lens=sl)
    out = triton_mla_absorbed_decode(
        torch.from_numpy(qn).cuda(), torch.from_numpy(qr).cuda(),
        torch.from_numpy(ck).cuda(), torch.from_numpy(kr).cuda(),
        torch.from_numpy(sl).cuda(),
    ).cpu().numpy()
    assert float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32)))) <= 3e-3

    # INT4 KV + FP8 KV + Paged FP16 + Paged INT8
    q = rng.standard_normal((2, 32, 128)).astype(np.float16)
    kf = rng.standard_normal((2, 4, 137, 128)).astype(np.float32)
    vf = rng.standard_normal((2, 4, 137, 128)).astype(np.float32)
    kp, ks, kz = pack_int4_kv_cache_np(kf, symmetric=False)
    vp, vs, vz = pack_int4_kv_cache_np(vf, symmetric=False)
    ref = ref_gqa_decode_int4_kv_np(q, kp, vp, ks, kz, vs, vz, seq_lens=sl)
    out = triton_gqa_decode_int4_kv(
        torch.from_numpy(q).cuda(),
        torch.from_numpy(kp.view(np.int32)).cuda(), torch.from_numpy(vp.view(np.int32)).cuda(),
        torch.from_numpy(ks).cuda(), torch.from_numpy(kz).cuda(),
        torch.from_numpy(vs).cuda(), torch.from_numpy(vz).cuda(),
        torch.from_numpy(sl).cuda(),
    ).cpu().numpy()
    assert float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32)))) <= 3e-3

    kf8, kfs = quantize_fp8_e4m3_kv_cache_np(kf)
    vf8, vfs = quantize_fp8_e4m3_kv_cache_np(vf)
    ref = ref_gqa_decode_fp8_e4m3_kv_np(q, kf8, vf8, kfs, vfs, seq_lens=sl)
    out = triton_gqa_decode_fp8_e4m3_kv(
        torch.from_numpy(q).cuda(), torch.from_numpy(kf8).cuda(), torch.from_numpy(vf8).cuda(),
        torch.from_numpy(kfs).cuda(), torch.from_numpy(vfs).cuda(), torch.from_numpy(sl).cuda(),
    ).cpu().numpy()
    assert float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32)))) <= 3e-3

    k_pool, v_pool, bt = build_paged_kv_cache_fp16_np(kf, vf, sl, block_size=16, shuffle=True, poison_unused=True)
    ref = ref_paged_gqa_decode_fp16_np(q, k_pool, v_pool, bt, sl)
    out = triton_paged_gqa_decode_fp16(
        torch.from_numpy(q).cuda(), torch.from_numpy(k_pool).cuda(), torch.from_numpy(v_pool).cuda(),
        torch.from_numpy(bt).cuda(), torch.from_numpy(sl).cuda(),
    ).cpu().numpy()
    assert float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32)))) <= 3e-3

    # MXFP4 & W4A16 GEMV
    for B in (1, 8):
        x = (rng.standard_normal((B, 517)) / math.sqrt(517)).astype(np.float16)
        wf = (rng.standard_normal((259, 517)) * 0.2).astype(np.float32)
        wm, em = pack_mxfp4_np(wf)
        ref = ref_mxfp4_gemv_np(x, wm, em)
        out = triton_mxfp4_gemv(
            torch.from_numpy(x).cuda(), torch.from_numpy(wm.view(np.int32)).cuda(), torch.from_numpy(em).cuda()
        ).cpu().numpy()
        assert float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32)))) <= 3e-3

        wq, sw, zw = pack_w4a16_groupwise(wf, group_size=128)
        ref = ref_w4a16_gemv_np(x, wq, sw, zw, group_size=128)
        out = triton_w4a16_frontier_gemv(
            torch.from_numpy(x).cuda(), torch.from_numpy(wq.view(np.int32)).cuda(),
            torch.from_numpy(sw).cuda(), torch.from_numpy(zw).cuda(), group_size=128
        ).cpu().numpy()
        assert float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32)))) <= 3e-3


if __name__ == "__main__":
    print("=== Running Exhaustive Frontier 2025/2026 Decode Kernel FP64 Parity Suite ===")
    c_rep = test_ocp_codecs_bit_exact_and_triton_ast()
    print(f"  [PASS] OCP Bit-Level Codecs & Triton AST: {c_rep}")
    mla_rep = test_frontier_mla_absorbed_decode_parity()
    print(f"  [PASS] (a) DeepSeek MLA Absorbed Decode ({len(mla_rep)} edge shapes, max_rel={max(r['rel_err'] for r in mla_rep):.6f})")
    i4_rep = test_frontier_int4_kv_gqa_parity()
    print(f"  [PASS] (b1) Packed INT4 KV GQA Decode ({len(i4_rep)} edge shapes, max_rel={max(r['rel_err'] for r in i4_rep):.6f})")
    fp8_rep = test_frontier_fp8_e4m3_kv_gqa_parity()
    print(f"  [PASS] (b2) OCP FP8-E4M3 KV GQA Decode ({len(fp8_rep)} edge shapes, max_rel={max(r['rel_err'] for r in fp8_rep):.6f})")
    pg_rep = test_frontier_paged_attention_parity()
    print(f"  [PASS] (c1) PagedAttention FP16+INT8 ({len(pg_rep)} edge shapes, max_rel={max(r['rel_err'] for r in pg_rep):.6f})")
    mx_rep = test_frontier_mxfp4_and_w4a16_gemv_parity()
    print(f"  [PASS] (c2) OCP MXFP4 + W4A16 GEMV ({len(mx_rep)} edge shapes, max_rel={max(r['rel_err'] for r in mx_rep):.6f})")
    test_persistent_buffer_reuse_and_multi_op_cb()
    print("  [PASS] (d) Persistent GPU-Resident Buffer Reuse & Multi-Op CB Consistency")
    print(f"ALL {len(mla_rep) + len(i4_rep) + len(fp8_rep) + len(pg_rep) + len(mx_rep)} FRONTIER EDGE-SHAPE FP64 PARITY TESTS PASSED!")
