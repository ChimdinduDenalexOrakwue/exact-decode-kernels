"""Exhaustive numerical parity & edge-case tests for Apple Metal fused kernels.

Tests every kernel against the exact FP64 NumPy/PyTorch reference across:
- head_dim in {64, 128, 192, 256}
- GQA ratios 1:1, 4:1, 8:1
- Batch sizes 1, 4, 16, 64
- Non-power-of-2 sequence lengths (0, 1, 7, 13, 127, 509, 2053) and ragged seq_lens
- Odd hidden dims (129, 513, 1539, 4103) and odd output dims (131, 1027)
- Extreme/denormal/all-zero inputs (zero NaN/Inf guarantee)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Ensure local src/ is importable even without editable install
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from inference_kernels.metal_backend import (
    is_metal_available,
    metal_gqa_decode_int8_kv,
    metal_rmsnorm_rope_kv_quant,
    metal_w4a16_gemv,
    metal_w4a16_swiglu_gemv,
)
from inference_kernels.reference import (
    pack_w4a16_groupwise,
    ref_gqa_decode_int8_kv_np,
    ref_rmsnorm_rope_kv_quant_np,
    ref_w4a16_gemv_np,
    ref_w4a16_swiglu_gemv_np,
)

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore


def _make_rope_tables(max_seq: int, D: int, base: float = 500000.0):
    half = D // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
    pos = np.arange(max_seq, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    return np.cos(freqs).astype(np.float16), np.sin(freqs).astype(np.float16)


def _check_rmsnorm_rope_case(B: int, H_q: int, H_kv: int, D: int, max_seq: int, seed: int, mode: str = "normal"):
    rng = np.random.default_rng(seed)
    if mode == "normal":
        q = rng.standard_normal((B, H_q, D)).astype(np.float16)
        k = rng.standard_normal((B, H_kv, D)).astype(np.float16)
        v = rng.standard_normal((B, H_kv, D)).astype(np.float16)
    elif mode == "zeros":
        q = np.zeros((B, H_q, D), dtype=np.float16)
        k = np.zeros((B, H_kv, D), dtype=np.float16)
        v = np.zeros((B, H_kv, D), dtype=np.float16)
    elif mode == "extreme":
        q = (rng.choice([-1.0, 1.0], size=(B, H_q, D)) * 1e4).astype(np.float16)
        k = (rng.choice([-1.0, 1.0], size=(B, H_kv, D)) * 1e4).astype(np.float16)
        v = (rng.choice([-1.0, 1.0], size=(B, H_kv, D)) * 1e4).astype(np.float16)
    elif mode == "denormal":
        # Smallest positive normal/subnormal FP16 values (~1e-4 and ~6e-8)
        q = np.full((B, H_q, D), 6e-5, dtype=np.float16)
        k = np.full((B, H_kv, D), -6e-5, dtype=np.float16)
        v = np.full((B, H_kv, D), 1e-7, dtype=np.float16)
    else:
        raise ValueError(mode)

    w_q = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    w_k = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float16)
    cos, sin = _make_rope_tables(max_seq, D)
    positions = rng.integers(0, max_seq, size=(B,), dtype=np.int32)

    kc_init = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
    vc_init = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
    ks_init = rng.uniform(0.01, 0.5, size=(B, H_kv, max_seq)).astype(np.float32)
    vs_init = rng.uniform(0.01, 0.5, size=(B, H_kv, max_seq)).astype(np.float32)

    q_ref, kc_ref, vc_ref, ks_ref, vs_ref = ref_rmsnorm_rope_kv_quant_np(
        q, k, v, w_q, w_k, cos, sin, positions, kc_init, vc_init, ks_init, vs_init, eps=1e-6
    )
    q_m, kc_m, vc_m, ks_m, vs_m, _, _ = metal_rmsnorm_rope_kv_quant(
        q, k, v, w_q, w_k, cos, sin, positions, kc_init, vc_init, ks_init, vs_init, eps=1e-6
    )

    assert np.all(np.isfinite(q_m)), f"Non-finite Q_out in mode={mode}"
    assert np.all(np.isfinite(ks_m)) and np.all(np.isfinite(vs_m)), f"Non-finite scales in mode={mode}"

    # Tight FP16 parity on Q_out
    q_err = float(np.max(np.abs(q_m.astype(np.float32) - q_ref.astype(np.float32))))
    q_ref_mag = float(np.max(np.abs(q_ref.astype(np.float32)))) + 1.0
    assert q_err <= 2e-3 * q_ref_mag, f"Q_out max err {q_err} (ref_mag={q_ref_mag}) in mode={mode}"

    # Scales exact to FP32 tolerance
    ks_rel = float(np.max(np.abs(ks_m - ks_ref) / np.maximum(np.abs(ks_ref), 1e-12)))
    vs_rel = float(np.max(np.abs(vs_m - vs_ref) / np.maximum(np.abs(vs_ref), 1e-12)))
    assert ks_rel <= 2e-5, f"K_scale rel err {ks_rel} in mode={mode}"
    assert vs_rel <= 2e-5, f"V_scale rel err {vs_rel} in mode={mode}"

    # Quantized INT8 codes must match within at most +/-1 LSB at exact half-integer tie boundaries
    k_diff = np.abs(kc_m.astype(np.int32) - kc_ref.astype(np.int32))
    v_diff = np.abs(vc_m.astype(np.int32) - vc_ref.astype(np.int32))
    assert int(np.max(k_diff)) <= 1, f"K_cache max int8 diff {np.max(k_diff)} > 1 in mode={mode}"
    assert int(np.max(v_diff)) <= 1, f"V_cache max int8 diff {np.max(v_diff)} > 1 in mode={mode}"
    # Unwritten slots must be bit-identical
    b_idx = np.arange(B)
    k_diff_written = k_diff[b_idx, :, positions, :]
    assert float(np.mean(k_diff_written == 0)) >= 0.995, "Too many 1-LSB rounding differences in K_cache"
    mask = np.ones((B, max_seq), dtype=bool)
    mask[b_idx, positions] = False
    for b in range(B):
        unwritten = mask[b]
        assert np.array_equal(kc_m[b, :, unwritten, :], kc_init[b, :, unwritten, :])
        assert np.array_equal(vc_m[b, :, unwritten, :], vc_init[b, :, unwritten, :])
    return {"q_err": q_err, "ks_rel": ks_rel, "vs_rel": vs_rel, "k_max_lsb": int(np.max(k_diff))}


def _check_gqa_case(
    B: int, H_q: int, H_kv: int, D: int, max_seq: int, seq_lens: np.ndarray, num_splits: int, seed: int, mode: str = "normal"
):
    rng = np.random.default_rng(seed)
    if mode == "normal":
        q = rng.standard_normal((B, H_q, D)).astype(np.float16)
        kc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
        vc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
        ks = rng.uniform(0.005, 0.05, size=(B, H_kv, max_seq)).astype(np.float32)
        vs = rng.uniform(0.005, 0.05, size=(B, H_kv, max_seq)).astype(np.float32)
    elif mode == "zeros":
        q = np.zeros((B, H_q, D), dtype=np.float16)
        kc = np.zeros((B, H_kv, max_seq, D), dtype=np.int8)
        vc = np.zeros((B, H_kv, max_seq, D), dtype=np.int8)
        ks = np.ones((B, H_kv, max_seq), dtype=np.float32)
        vs = np.ones((B, H_kv, max_seq), dtype=np.float32)
    elif mode == "extreme":
        # Large logits testing online softmax stability without exp() overflow
        q = (rng.standard_normal((B, H_q, D)) * 20.0).astype(np.float16)
        kc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
        vc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
        ks = rng.uniform(0.5, 1.5, size=(B, H_kv, max_seq)).astype(np.float32)
        vs = rng.uniform(0.01, 0.2, size=(B, H_kv, max_seq)).astype(np.float32)
    else:
        raise ValueError(mode)

    ref = ref_gqa_decode_int8_kv_np(q, kc, vc, ks, vs, seq_lens=seq_lens)
    out, _, _ = metal_gqa_decode_int8_kv(q, kc, vc, ks, vs, seq_lens=seq_lens, num_splits=num_splits)

    assert np.all(np.isfinite(out)), f"Non-finite GQA output in mode={mode}"
    err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
    ref_mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
    assert err <= 3e-3 * ref_mag, (
        f"GQA max err {err} (ref_mag={ref_mag}) for B={B},H_q={H_q},H_kv={H_kv},D={D},sl={seq_lens},splits={num_splits}"
    )
    return {"max_err": err, "ref_mag": ref_mag}


def _check_w4a16_case(
    B: int, K: int, N: int, group_size: int, symmetric: bool, seed: int, mode: str = "normal"
):
    rng = np.random.default_rng(seed)
    scale_x = 1.0 / math.sqrt(K)
    if mode == "normal":
        x = (rng.standard_normal((B, K)) * scale_x).astype(np.float16)
        wg_f = (rng.standard_normal((N, K)) * 0.1).astype(np.float32)
        wu_f = (rng.standard_normal((N, K)) * 0.1).astype(np.float32)
    elif mode == "zeros":
        x = np.zeros((B, K), dtype=np.float16)
        wg_f = np.zeros((N, K), dtype=np.float32)
        wu_f = np.zeros((N, K), dtype=np.float32)
    elif mode == "extreme":
        x = (rng.choice([-1.0, 1.0], size=(B, K)) * 2.0 * scale_x).astype(np.float16)
        wg_f = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
        wu_f = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
    else:
        raise ValueError(mode)

    wg_q, sg, zg = pack_w4a16_groupwise(wg_f, group_size=group_size, symmetric=symmetric)
    wu_q, su, zu = pack_w4a16_groupwise(wu_f, group_size=group_size, symmetric=symmetric)

    # 1. Fused SwiGLU GEMV
    ref_swiglu = ref_w4a16_swiglu_gemv_np(x, wg_q, sg, zg, wu_q, su, zu, group_size=group_size)
    out_swiglu, _, _ = metal_w4a16_swiglu_gemv(x, wg_q, sg, zg, wu_q, su, zu, group_size=group_size)
    assert np.all(np.isfinite(out_swiglu)), f"Non-finite W4A16 SwiGLU in mode={mode}"
    err_swiglu = float(np.max(np.abs(out_swiglu.astype(np.float32) - ref_swiglu.astype(np.float32))))
    mag_swiglu = float(np.max(np.abs(ref_swiglu.astype(np.float32)))) + 1.0
    assert err_swiglu <= 3e-3 * mag_swiglu, (
        f"W4A16 SwiGLU max err {err_swiglu} (mag={mag_swiglu}) for B={B},K={K},N={N},G={group_size}"
    )

    # 2. Standalone W4A16 GEMV
    ref_gemv = ref_w4a16_gemv_np(x, wg_q, sg, zg, group_size=group_size)
    out_gemv, _, _ = metal_w4a16_gemv(x, wg_q, sg, zg, group_size=group_size)
    assert np.all(np.isfinite(out_gemv)), f"Non-finite W4A16 GEMV in mode={mode}"
    err_gemv = float(np.max(np.abs(out_gemv.astype(np.float32) - ref_gemv.astype(np.float32))))
    mag_gemv = float(np.max(np.abs(ref_gemv.astype(np.float32)))) + 1.0
    assert err_gemv <= 3e-3 * mag_gemv, (
        f"W4A16 GEMV max err {err_gemv} (mag={mag_gemv}) for B={B},K={K},N={N},G={group_size}"
    )
    return {"swiglu_err": err_swiglu, "gemv_err": err_gemv}


def test_metal_kernel1_shapes_and_edges():
    if not is_metal_available():
        if pytest:
            pytest.skip("Metal not available")
        return
    cases = [
        # (B, H_q, H_kv, D, max_seq, mode)
        (1, 8, 8, 64, 127, "normal"),     # 1:1 GQA, D=64, non-pow2 max_seq
        (4, 32, 8, 128, 509, "normal"),   # 4:1 GQA, D=128
        (16, 32, 4, 192, 257, "normal"),  # 8:1 GQA, non-pow2 D=192
        (64, 16, 2, 256, 65, "normal"),   # 8:1 GQA, B=64, D=256
        (4, 16, 4, 128, 33, "zeros"),     # All-zero inputs
        (4, 16, 4, 128, 33, "extreme"),   # Extreme 1e4 FP16 inputs
        (4, 16, 4, 192, 33, "denormal"),  # Tiny/denormal inputs
    ]
    for idx, (B, H_q, H_kv, D, max_seq, mode) in enumerate(cases):
        _check_rmsnorm_rope_case(B, H_q, H_kv, D, max_seq, seed=100 + idx, mode=mode)


def test_metal_kernel2_gqa_shapes_and_edges():
    if not is_metal_available():
        if pytest:
            pytest.skip("Metal not available")
        return
    cases = [
        # (B, H_q, H_kv, D, max_seq, seq_lens, num_splits, mode)
        (1, 8, 8, 64, 13, np.array([13]), 1, "normal"),
        (1, 8, 8, 64, 13, np.array([13]), 4, "normal"),  # num_splits with small non-pow2 seq
        (1, 32, 8, 128, 509, np.array([509]), 8, "normal"),
        (4, 32, 4, 192, 127, np.array([1, 7, 63, 127]), 4, "normal"),  # Ragged + D=192 + 8:1 GQA
        (16, 16, 2, 256, 257, np.array([0, 1, 13, 127] * 4), 4, "normal"),  # Includes seq_len=0!
        (64, 8, 2, 64, 65, np.full((64,), 65), 1, "normal"),
        (4, 32, 8, 128, 2053, np.array([2053, 1021, 509, 13]), 16, "normal"),
        (2, 8, 2, 128, 37, np.array([37, 19]), 4, "zeros"),
        (2, 8, 2, 128, 65, np.array([65, 31]), 4, "extreme"),
    ]
    for idx, (B, H_q, H_kv, D, max_seq, sl, splits, mode) in enumerate(cases):
        _check_gqa_case(B, H_q, H_kv, D, max_seq, sl, splits, seed=200 + idx, mode=mode)


def test_metal_kernel3_w4a16_shapes_and_edges():
    if not is_metal_available():
        if pytest:
            pytest.skip("Metal not available")
        return
    cases = [
        # (B, K, N, group_size, symmetric, mode)
        (1, 129, 131, 64, False, "normal"),      # Odd K & odd N, B=1
        (1, 4103, 1027, 128, False, "normal"),   # Odd K=4103 & odd N=1027
        (1, 4096, 1024, 128, True, "normal"),    # Symmetric INT4
        (4, 513, 257, 64, False, "normal"),      # B=4, odd K & N
        (16, 1539, 515, 128, False, "normal"),   # B=16 (> B_TILE=8), odd K & N
        (64, 256, 128, 64, False, "normal"),     # B=64
        (4, 512, 128, 128, False, "zeros"),      # All zeros
        (4, 513, 131, 64, False, "extreme"),     # Extreme inputs
    ]
    for idx, (B, K, N, G, sym, mode) in enumerate(cases):
        _check_w4a16_case(B, K, N, G, sym, seed=300 + idx, mode=mode)


if __name__ == "__main__":
    print("Running exhaustive Apple Metal parity suite...")
    test_metal_kernel1_shapes_and_edges()
    print("  [PASS] Kernel 1 (RMSNorm + RoPE + INT8 KV Quant)")
    test_metal_kernel2_gqa_shapes_and_edges()
    print("  [PASS] Kernel 2 (Split-KV GQA Decode INT8 KV)")
    test_metal_kernel3_w4a16_shapes_and_edges()
    print("  [PASS] Kernel 3 (W4A16 SwiGLU GEMV & Standalone GEMV)")
    print("ALL METAL PARITY TESTS PASSED.")
