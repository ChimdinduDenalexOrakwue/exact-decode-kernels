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
    MetalBuffer,
    MetalCommandBatch,
    MetalGraph,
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


def _check(cond: bool, msg: str = "Metal parity check failed") -> None:
    """Unconditional (-OB-safe) invariant check raising AssertionError on failure."""
    if not cond:
        raise AssertionError(msg)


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

    _check(bool(np.all(np.isfinite(q_m))), f"Non-finite Q_out in mode={mode}")
    _check(
        bool(np.all(np.isfinite(ks_m)) and np.all(np.isfinite(vs_m))),
        f"Non-finite scales in mode={mode}",
    )

    # Tight FP16 parity on Q_out
    q_err = float(np.max(np.abs(q_m.astype(np.float32) - q_ref.astype(np.float32))))
    q_ref_mag = float(np.max(np.abs(q_ref.astype(np.float32)))) + 1.0
    _check(q_err <= 2e-3 * q_ref_mag, f"Q_out max err {q_err} (ref_mag={q_ref_mag}) in mode={mode}")

    # Scales exact to FP32 tolerance
    ks_rel = float(np.max(np.abs(ks_m - ks_ref) / np.maximum(np.abs(ks_ref), 1e-12)))
    vs_rel = float(np.max(np.abs(vs_m - vs_ref) / np.maximum(np.abs(vs_ref), 1e-12)))
    _check(ks_rel <= 2e-5, f"K_scale rel err {ks_rel} in mode={mode}")
    _check(vs_rel <= 2e-5, f"V_scale rel err {vs_rel} in mode={mode}")

    # Quantized INT8 codes must match within at most +/-1 LSB at exact half-integer tie boundaries
    k_diff = np.abs(kc_m.astype(np.int32) - kc_ref.astype(np.int32))
    v_diff = np.abs(vc_m.astype(np.int32) - vc_ref.astype(np.int32))
    _check(int(np.max(k_diff)) <= 1, f"K_cache max int8 diff {np.max(k_diff)} > 1 in mode={mode}")
    _check(int(np.max(v_diff)) <= 1, f"V_cache max int8 diff {np.max(v_diff)} > 1 in mode={mode}")
    # Unwritten slots must be bit-identical
    b_idx = np.arange(B)
    k_diff_written = k_diff[b_idx, :, positions, :]
    _check(float(np.mean(k_diff_written == 0)) >= 0.995, "Too many 1-LSB rounding differences in K_cache")
    mask = np.ones((B, max_seq), dtype=bool)
    mask[b_idx, positions] = False
    for b in range(B):
        unwritten = mask[b]
        _check(
            bool(np.array_equal(kc_m[b, :, unwritten, :], kc_init[b, :, unwritten, :])),
            f"Unwritten K_cache slots mutated for batch {b} in mode={mode}",
        )
        _check(
            bool(np.array_equal(vc_m[b, :, unwritten, :], vc_init[b, :, unwritten, :])),
            f"Unwritten V_cache slots mutated for batch {b} in mode={mode}",
        )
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

    _check(bool(np.all(np.isfinite(out))), f"Non-finite GQA output in mode={mode}")
    err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
    ref_mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
    _check(
        err <= 3e-3 * ref_mag,
        f"GQA max err {err} (ref_mag={ref_mag}) for B={B},H_q={H_q},H_kv={H_kv},D={D},sl={seq_lens},splits={num_splits}",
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
    _check(bool(np.all(np.isfinite(out_swiglu))), f"Non-finite W4A16 SwiGLU in mode={mode}")
    err_swiglu = float(np.max(np.abs(out_swiglu.astype(np.float32) - ref_swiglu.astype(np.float32))))
    mag_swiglu = float(np.max(np.abs(ref_swiglu.astype(np.float32)))) + 1.0
    _check(
        err_swiglu <= 3e-3 * mag_swiglu,
        f"W4A16 SwiGLU max err {err_swiglu} (mag={mag_swiglu}) for B={B},K={K},N={N},G={group_size}",
    )

    # 2. Standalone W4A16 GEMV
    ref_gemv = ref_w4a16_gemv_np(x, wg_q, sg, zg, group_size=group_size)
    out_gemv, _, _ = metal_w4a16_gemv(x, wg_q, sg, zg, group_size=group_size)
    _check(bool(np.all(np.isfinite(out_gemv))), f"Non-finite W4A16 GEMV in mode={mode}")
    err_gemv = float(np.max(np.abs(out_gemv.astype(np.float32) - ref_gemv.astype(np.float32))))
    mag_gemv = float(np.max(np.abs(ref_gemv.astype(np.float32)))) + 1.0
    _check(
        err_gemv <= 3e-3 * mag_gemv,
        f"W4A16 GEMV max err {err_gemv} (mag={mag_gemv}) for B={B},K={K},N={N},G={group_size}",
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


def test_metal_persistent_runtime_and_batched_edges():
    """Verify persistent MetalBuffer (Shared/Private), MetalCommandBatch, MetalGraph,
    E2E glue kernels, and extra batched W4A16 edges (B=2..32, G=64/128, odd K/N)."""
    if not is_metal_available():
        if pytest:
            pytest.skip("Metal not available")
        return

    # 1. Extra batched W4A16 shapes covering all dispatch branches (B<=4, B=5..8, B=9..16, B>16)
    extra_w4a16 = [
        (2, 256, 128, 64, False),
        (3, 513, 131, 64, False),
        (4, 1024, 256, 128, False),
        (5, 512, 128, 64, False),
        (7, 513, 257, 128, False),
        (8, 1024, 512, 128, False),
        (8, 1024, 512, 64, True),
        (9, 513, 257, 64, False),
        (16, 512, 256, 128, False),
        (32, 512, 256, 128, False),
    ]
    for idx, (B, K, N, G, sym) in enumerate(extra_w4a16):
        _check_w4a16_case(B, K, N, G, sym, seed=400 + idx, mode="normal")

    # 2. Persistent MetalBuffer (Private + Shared), MetalCommandBatch, and MetalGraph parity
    rng = np.random.default_rng(777)
    B, H_q, H_kv, D, max_seq = 2, 16, 4, 128, 64
    q = rng.standard_normal((B, H_q, D)).astype(np.float16)
    k = rng.standard_normal((B, H_kv, D)).astype(np.float16)
    v = rng.standard_normal((B, H_kv, D)).astype(np.float16)
    w_q = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float16)
    w_k = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float16)
    cos, sin = _make_rope_tables(max_seq, D)
    pos = np.array([15, 31], dtype=np.int32)
    kc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
    vc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
    ks = rng.uniform(0.01, 0.05, size=(B, H_kv, max_seq)).astype(np.float32)
    vs = rng.uniform(0.01, 0.05, size=(B, H_kv, max_seq)).astype(np.float32)
    seq_lens = (pos + 1).astype(np.int32)

    # Exact FP64 reference for chained K1 -> K2
    q_ref, kc_ref, vc_ref, ks_ref, vs_ref = ref_rmsnorm_rope_kv_quant_np(
        q, k, v, w_q, w_k, cos, sin, pos, kc, vc, ks, vs, eps=1e-6
    )
    out_ref = ref_gqa_decode_int8_kv_np(q_ref, kc_ref, vc_ref, ks_ref, vs_ref, seq_lens=seq_lens)

    for use_private in (False, True):
        b_q = MetalBuffer.from_numpy(q, private=use_private)
        b_k = MetalBuffer.from_numpy(k, private=use_private)
        b_v = MetalBuffer.from_numpy(v, private=use_private)
        b_wq = MetalBuffer.from_numpy(w_q, private=use_private)
        b_wk = MetalBuffer.from_numpy(w_k, private=use_private)
        b_cos = MetalBuffer.from_numpy(cos, private=use_private)
        b_sin = MetalBuffer.from_numpy(sin, private=use_private)
        b_pos = MetalBuffer.from_numpy(pos, private=use_private)
        b_qout = MetalBuffer.empty((B, H_q, D), np.float16, private=use_private)
        b_kc = MetalBuffer.from_numpy(kc, private=use_private)
        b_vc = MetalBuffer.from_numpy(vc, private=use_private)
        b_ks = MetalBuffer.from_numpy(ks, private=use_private)
        b_vs = MetalBuffer.from_numpy(vs, private=use_private)
        b_sl = MetalBuffer.from_numpy(seq_lens, private=use_private)
        b_out = MetalBuffer.empty((B, H_q, D), np.float16, private=use_private)

        with MetalCommandBatch() as batch:
            batch.rmsnorm_rope_kv_quant(
                b_q, b_k, b_v, b_wq, b_wk, b_cos, b_sin, b_pos,
                b_qout, b_kc, b_vc, b_ks, b_vs, eps=1e-6,
            )
            batch.barrier()
            batch.gqa_decode_int8_kv(b_qout, b_kc, b_vc, b_ks, b_vs, b_sl, b_out, num_splits=4)

        out_got = b_out.download()
        err = float(np.max(np.abs(out_got.astype(np.float32) - out_ref.astype(np.float32))))
        _check(err <= 3e-3, f"Chained MetalCommandBatch (private={use_private}) err={err}")

        # Replay via MetalGraph + verify glue kernels (residual_rmsnorm, residual_add)
        x_in = rng.standard_normal((B, D)).astype(np.float16)
        res_in = rng.standard_normal((B, D)).astype(np.float16)
        w_norm = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float16)
        res_ref_f64 = x_in.astype(np.float64) + res_in.astype(np.float64)
        res_ref_f16 = res_ref_f64.astype(np.float16)
        r64 = res_ref_f16.astype(np.float64)
        inv_rms = 1.0 / np.sqrt(np.mean(r64 * r64, axis=-1, keepdims=True) + 1e-6)
        norm_ref = (r64 * inv_rms * w_norm.astype(np.float64)).astype(np.float16)

        b_xin = MetalBuffer.from_numpy(x_in, private=use_private)
        b_rin = MetalBuffer.from_numpy(res_in, private=use_private)
        b_wn = MetalBuffer.from_numpy(w_norm, private=use_private)
        b_rout = MetalBuffer.empty((B, D), np.float16, private=use_private)
        b_nout = MetalBuffer.empty((B, D), np.float16, private=use_private)
        b_add = MetalBuffer.empty((B, D), np.float16, private=use_private)

        g = MetalGraph()
        g.rmsnorm_rope_kv_quant(
            b_q, b_k, b_v, b_wq, b_wk, b_cos, b_sin, b_pos,
            b_qout, b_kc, b_vc, b_ks, b_vs, eps=1e-6,
        )
        g.barrier()
        g.gqa_decode_int8_kv(b_qout, b_kc, b_vc, b_ks, b_vs, b_sl, b_out, num_splits=4)
        g.residual_rmsnorm(b_xin, b_rin, b_wn, b_rout, b_nout, eps=1e-6)
        g.residual_add(b_xin, b_rin, b_add)
        g.run_once()

        _check(
            float(np.max(np.abs(b_out.download().astype(np.float32) - out_ref.astype(np.float32)))) <= 3e-3,
            f"MetalGraph GQA output parity exceeded 3e-3 (private={use_private})",
        )
        _check(
            float(np.max(np.abs(b_rout.download().astype(np.float32) - res_ref_f16.astype(np.float32)))) <= 2e-3,
            f"MetalGraph residual_rmsnorm res_out parity exceeded 2e-3 (private={use_private})",
        )
        _check(
            float(np.max(np.abs(b_nout.download().astype(np.float32) - norm_ref.astype(np.float32)))) <= 3e-3,
            f"MetalGraph residual_rmsnorm norm_out parity exceeded 3e-3 (private={use_private})",
        )
        _check(
            float(np.max(np.abs(b_add.download().astype(np.float32) - res_ref_f16.astype(np.float32)))) <= 2e-3,
            f"MetalGraph residual_add parity exceeded 2e-3 (private={use_private})",
        )

        for buf in (b_q, b_k, b_v, b_wq, b_wk, b_cos, b_sin, b_pos, b_qout, b_kc, b_vc, b_ks, b_vs, b_sl, b_out,
                    b_xin, b_rin, b_wn, b_rout, b_nout, b_add):
            buf.free()
        g.close()


def test_metal_qwen3_32b_asymmetric_qdim_parity():
    """Verify official Qwen3-32B geometry (d_model=5120, n_q=64, n_kv=8, d_head=128 -> q_dim=8192 != d_model)
    across K1 (RMSNorm+RoPE+INT8 KV), K2 (8:1 GQA), W4A16 Q-proj (5120->8192), and W4A16 O-proj (8192->5120)."""
    _check(is_metal_available(), "Apple Metal must be available for Qwen3-32B parity test")
    B, d_model, n_q, n_kv, d_head, G, S = 1, 5120, 64, 8, 128, 128, 64
    q_dim = n_q * d_head  # 8192 != 5120
    _check(q_dim == 8192 and d_model == 5120, f"Unexpected Qwen3-32B dims: q_dim={q_dim}, d_model={d_model}")

    # K1 & K2 at exact Qwen3-32B head layout (64:8 GQA, d_head=128)
    _check_rmsnorm_rope_case(B=B, H_q=n_q, H_kv=n_kv, D=d_head, max_seq=S + 1, seed=9301, mode="normal")
    _check_gqa_case(
        B=B, H_q=n_q, H_kv=n_kv, D=d_head, max_seq=S + 1,
        seq_lens=np.array([S + 1], dtype=np.int32), num_splits=4, seed=9302, mode="normal",
    )

    # Asymmetric W4A16 projections: Q-proj (K=5120 -> N=8192) and O-proj (K=8192 -> N=5120)
    rng = np.random.default_rng(9303)
    for K, N in [(d_model, q_dim), (q_dim, d_model)]:
        x = (rng.standard_normal((B, K)) * 0.1).astype(np.float16)
        w = (rng.standard_normal((N, K)) * 0.02).astype(np.float32)
        q_w, sc, zp = pack_w4a16_groupwise(w, group_size=G, symmetric=False)
        y_ref = ref_w4a16_gemv_np(x, q_w, sc, zp, G)
        y_m, _, _ = metal_w4a16_gemv(x, q_w, sc, zp, G)
        err = float(np.max(np.abs(y_m.astype(np.float32) - y_ref.astype(np.float32))))
        ref_mag = float(np.max(np.abs(y_ref.astype(np.float32)))) + 1.0
        _check(bool(np.all(np.isfinite(y_m))) and err <= 3e-3 * ref_mag, f"Qwen3 W4A16 ({K}->{N}) err={err}")


def test_metal_graph_multi_replay_non_aliasing():
    """Verify multi-layer MetalGraph with separate read-only h_in (h0) and h_out buffers has
    exact 0.0 drift on h_in and exact 0.0 replay-to-replay drift on h_out across 6 replays,
    even with asymmetric q_dim != d_model and live slot-S K/V scatter."""
    _check(is_metal_available(), "Apple Metal must be available for MetalGraph non-aliasing test")
    B, d_model, n_q, n_kv, d_head, G, S = 1, 256, 4, 2, 128, 128, 32
    q_dim = n_q * d_head  # 512 != 256
    kv_dim = n_kv * d_head
    total_layers, res_layers = 4, 2
    rng = np.random.default_rng(9401)

    h0 = (rng.standard_normal((B, d_model)) * 0.15).astype(np.float16)
    cos, sin = _make_rope_tables(S + 1, d_head, base=1000000.0)
    pos = np.full((B,), S, dtype=np.int32)
    seq_lens = np.full((B,), S + 1, dtype=np.int32)

    b_h_in = MetalBuffer.from_numpy(h0, private=False)
    b_h_mid = MetalBuffer.empty((B, d_model), np.float16, private=True)
    b_h_out = MetalBuffer.empty((B, d_model), np.float16, private=False)
    b_xn = MetalBuffer.empty((B, d_model), np.float16, private=True)
    b_q = MetalBuffer.empty((B, n_q, d_head), np.float16, private=True)
    b_k = MetalBuffer.empty((B, n_kv, d_head), np.float16, private=True)
    b_v = MetalBuffer.empty((B, n_kv, d_head), np.float16, private=True)
    b_qout = MetalBuffer.empty((B, n_q, d_head), np.float16, private=True)
    b_attn = MetalBuffer.empty((B, q_dim), np.float16, private=True)
    b_o = MetalBuffer.empty((B, d_model), np.float16, private=True)
    b_cos = MetalBuffer.from_numpy(cos, private=True)
    b_sin = MetalBuffer.from_numpy(sin, private=True)
    b_pos = MetalBuffer.from_numpy(pos, private=True)
    b_sl = MetalBuffer.from_numpy(seq_lens, private=True)

    allocs = [b_h_in, b_h_mid, b_h_out, b_xn, b_q, b_k, b_v, b_qout, b_attn, b_o, b_cos, b_sin, b_pos, b_sl]
    layer_bufs = []
    for _ in range(res_layers):
        n1 = (1.0 + 0.05 * rng.standard_normal(d_model)).astype(np.float16)
        wqh = (1.0 + 0.05 * rng.standard_normal(d_head)).astype(np.float16)
        wkh = (1.0 + 0.05 * rng.standard_normal(d_head)).astype(np.float16)
        wq = pack_w4a16_groupwise((rng.standard_normal((q_dim, d_model)) * 0.04).astype(np.float32), G, False)
        wk = pack_w4a16_groupwise((rng.standard_normal((kv_dim, d_model)) * 0.04).astype(np.float32), G, False)
        wv = pack_w4a16_groupwise((rng.standard_normal((kv_dim, d_model)) * 0.04).astype(np.float32), G, False)
        wo = pack_w4a16_groupwise((rng.standard_normal((d_model, q_dim)) * 0.04).astype(np.float32), G, False)
        kc = rng.integers(-127, 128, size=(B, n_kv, S + 1, d_head), dtype=np.int8)
        vc = rng.integers(-127, 128, size=(B, n_kv, S + 1, d_head), dtype=np.int8)
        ks = rng.uniform(0.01, 0.05, size=(B, n_kv, S + 1)).astype(np.float32)
        vs = rng.uniform(0.01, 0.05, size=(B, n_kv, S + 1)).astype(np.float32)
        kc[:, :, S, :] = 127
        vc[:, :, S, :] = -127
        ks[:, :, S] = 99.0
        vs[:, :, S] = 99.0
        entry = (
            MetalBuffer.from_numpy(n1, private=True),
            MetalBuffer.from_numpy(wqh, private=True),
            MetalBuffer.from_numpy(wkh, private=True),
            tuple(MetalBuffer.from_numpy(a, private=True) for a in wq),
            tuple(MetalBuffer.from_numpy(a, private=True) for a in wk),
            tuple(MetalBuffer.from_numpy(a, private=True) for a in wv),
            tuple(MetalBuffer.from_numpy(a, private=True) for a in wo),
            MetalBuffer.from_numpy(kc, private=False),
            MetalBuffer.from_numpy(vc, private=False),
            MetalBuffer.from_numpy(ks, private=False),
            MetalBuffer.from_numpy(vs, private=False),
        )
        layer_bufs.append(entry)
        for item in entry:
            if isinstance(item, tuple):
                allocs.extend(item)
            else:
                allocs.append(item)

    g = MetalGraph()
    for li in range(total_layers):
        b_n1, b_wqh, b_wkh, b_wq, b_wk, b_wv, b_wo, b_kc, b_vc, b_ks, b_vs = layer_bufs[li % res_layers]
        h_src = b_h_in if li == 0 else b_h_mid
        h_dst = b_h_out if li == total_layers - 1 else b_h_mid
        g.rmsnorm(h_src, b_n1, b_xn, eps=1e-6)
        g.barrier()
        g.w4a16_gemv(b_xn, b_wq[0], b_wq[1], b_wq[2], b_q, group_size=G)
        g.w4a16_gemv(b_xn, b_wk[0], b_wk[1], b_wk[2], b_k, group_size=G)
        g.w4a16_gemv(b_xn, b_wv[0], b_wv[1], b_wv[2], b_v, group_size=G)
        g.barrier()
        g.rmsnorm_rope_kv_quant(
            b_q, b_k, b_v,
            b_wqh, b_wkh, b_cos, b_sin, b_pos, b_qout, b_kc, b_vc, b_ks, b_vs, eps=1e-6,
        )
        g.barrier()
        g.gqa_decode_int8_kv(b_qout, b_kc, b_vc, b_ks, b_vs, b_sl, b_attn, num_splits=4)
        g.barrier()
        g.w4a16_gemv(b_attn, b_wo[0], b_wo[1], b_wo[2], b_o, group_size=G)
        g.barrier()
        g.residual_add(b_o, h_src, h_dst)
        g.barrier()

    g.run_once()
    h_out_first = b_h_out.download().copy()
    for _ in range(5):
        g.run_once()
    h_in_after = b_h_in.download()
    h_out_after = b_h_out.download()

    _check(
        float(np.max(np.abs(h_in_after.astype(np.float32) - h0.astype(np.float32)))) == 0.0,
        "Non-zero h_in drift across MetalGraph replays",
    )
    _check(
        float(np.max(np.abs(h_out_after.astype(np.float32) - h_out_first.astype(np.float32)))) == 0.0,
        "Non-zero h_out replay-to-replay drift across MetalGraph replays",
    )
    _check(bool(np.all(np.isfinite(h_out_after))), "Non-finite h_out after MetalGraph replays")
    # Verify slot-S sentinel was genuinely overwritten in resident KV caches
    _check(
        float(np.max(layer_bufs[0][9].download()[:, :, S])) < 10.0,
        "Slot-S KV sentinel was not overwritten by live K1 scatter",
    )

    g.close()
    for buf in allocs:
        buf.free()


def test_e2e_shared_bit_identical_h0_across_metal_and_mlx():
    """Verify timed E2E MetalGraph and MLX runners share the EXACT bit-identical float16
    starting input tensor `h0_np` (`max|metal_h_in - mlx_h_in| == 0.0`, matching `h0_sha256`),
    both when passed explicitly AND via default deterministic seeding, with 0.0 replay drift."""
    if not is_metal_available():
        if pytest:
            pytest.skip("Metal not available")
        return
    bench_dir = _ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_e2e_decode as bed

    B, S = 1, 64
    d_model, n_q, n_kv, d_head, d_ff, G = 256, 8, 2, 64, 512, 64
    total_layers, res_layers = 4, 2
    h0_np, h0_sha256 = bed._make_shared_h0_np(B=B, d_model=d_model, S=S)

    metal_w = bed.MetalGqaWeightStack(
        resident_layers=res_layers, d_model=d_model, n_q=n_q, n_kv=n_kv, d_head=d_head, d_ff=d_ff, G=G, seed=42
    )
    mlx_w = bed._build_mlx_gqa_weights(res_layers, d_model, n_q, n_kv, d_head, d_ff, G=G) if bed.HAS_MLX else []
    try:
        # Check both explicit shared h0_np AND default deterministic h0_np=None
        for pass_explicit in (True, False):
            cap: dict = {}
            with bed.gpu_lock():
                m_res = bed._bench_metal_stack_point(
                    metal_w, total_layers=total_layers, B=B, S=S,
                    peak_bw=546.0, emp_bw=410.0, warmup=1, iters=4,
                    h0_np=(h0_np if pass_explicit else None), h_in_capture=cap,
                )
                _check(m_res["metal_gpu"]["h_in_max_drift_vs_h0"] == 0.0, "Non-zero Metal h_in drift vs h0")
                _check(m_res["metal_h0_sha256"] == h0_sha256, "Metal h0_sha256 mismatch")
                _check(
                    float(np.max(np.abs(cap["metal_h_in_before"].astype(np.float32) - h0_np.astype(np.float32)))) == 0.0,
                    "Metal h_in_before != h0_np",
                )
                _check(
                    float(np.max(np.abs(cap["metal_h_in_after"].astype(np.float32) - h0_np.astype(np.float32)))) == 0.0,
                    "Metal h_in_after != h0_np",
                )
                if bed.HAS_MLX:
                    mlx_res = bed._bench_mlx_stack_point(
                        mlx_w, total_layers=total_layers, d_model=d_model, n_q=n_q, n_kv=n_kv, d_head=d_head, d_ff=d_ff,
                        B=B, S=S, peak_bw=546.0, emp_bw=410.0, G=G, warmup=1, iters=4,
                        h0_np=(h0_np if pass_explicit else None), h_in_capture=cap,
                    )
                    _check(mlx_res["mlx_fp16_kv"]["h_in_max_drift_vs_h0"] == 0.0, "Non-zero MLX FP16 h_in drift")
                    _check(mlx_res["mlx_int8_kv"]["h_in_max_drift_vs_h0"] == 0.0, "Non-zero MLX INT8 h_in drift")
                    _check(
                        mlx_res["mlx_h0_sha256"] == h0_sha256 == m_res["metal_h0_sha256"],
                        "MLX vs Metal h0_sha256 mismatch",
                    )
                    diff_before = float(np.max(np.abs(cap["metal_h_in_before"].astype(np.float32) - cap["mlx_h_in_before"].astype(np.float32))))
                    diff_after_f16 = float(np.max(np.abs(cap["metal_h_in_after"].astype(np.float32) - cap["mlx_h_in_after_fp16"].astype(np.float32))))
                    diff_after_i8 = float(np.max(np.abs(cap["metal_h_in_after"].astype(np.float32) - cap["mlx_h_in_after_int8"].astype(np.float32))))
                    _check(
                        diff_before == 0.0 and diff_after_f16 == 0.0 and diff_after_i8 == 0.0,
                        f"Metal vs MLX h_in diff non-zero: before={diff_before}, f16={diff_after_f16}, i8={diff_after_i8}",
                    )
    finally:
        metal_w.free()
        if bed.HAS_MLX:
            del mlx_w
            bed._clear_mlx()


def test_e2e_matched_w4a16_nibble_distribution_and_kv_scale_dtypes():
    """Verify timed E2E MetalGraph and MLX W4A16 weight stacks draw from the exact same
    4-bit nibble distribution (all 16 uint4 codes 0..15 across all 8 lanes including lane 7,
    ~50% top-bit rate in first 4,096 packed query words — never 31-bit truncated!), matched
    scales and affine-equivalent zero-point/bias, bit-identical h0 (0.0 diff), and explicitly
    disclosed native INT8 KV scale dtypes (float32 in MetalGraph vs float16 in MLX INT8-KV)."""
    if not is_metal_available():
        if pytest:
            pytest.skip("Metal not available")
        return
    bench_dir = _ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_e2e_decode as bed

    # Test both matched-seed and distinct-seed generators across Llama-like and asymmetric Qwen-like shapes
    for label, (d_m, n_q, n_kv, d_h, d_ff, G, m_seed, x_seed) in [
        ("Llama-like-same-seed", (512, 8, 2, 64, 1024, 128, 42, 42)),
        ("Qwen-like-distinct-seed", (512, 12, 2, 64, 1024, 128, 101, 202)),
    ]:
        mw = bed.MetalGqaWeightStack(
            resident_layers=1, d_model=d_m, n_q=n_q, n_kv=n_kv, d_head=d_h, d_ff=d_ff, G=G, seed=m_seed
        )
        mlx_w = (
            bed._build_mlx_gqa_weights(1, d_m, n_q, n_kv, d_h, d_ff, G=G, seed=x_seed)
            if bed.HAS_MLX
            else []
        )
        try:
            metal_wq = mw.layers[0]["wq"][0].download()
            metal_sc = mw.layers[0]["wq"][1].download()
            metal_zp = mw.layers[0]["wq"][2].download()
            mlx_wq = np.array(mlx_w[0][4], dtype=np.uint32) if bed.HAS_MLX else None
            chk = bed._verify_w4a16_nibble_distribution(metal_wq, mlx_wq, label=label, sample_words=4096)
            _check(chk["metal_all_8_lanes_verified"] is True, "Metal 8-lane check flag false")
            _check(chk["metal_lane_unique_nibbles"] == [16] * 8, "Metal lane unique nibbles != [16]*8")
            _check(chk["matched_distribution_verified"] is bool(bed.HAS_MLX), "matched_distribution_verified mismatch")
            _check(
                0.42 <= chk["metal_topbit_rate"] <= 0.58 and chk["metal_lane7_unique_nibbles"] == 16,
                "Metal top-bit rate or lane 7 coverage out of range",
            )
            if bed.HAS_MLX:
                _check(chk["mlx_all_8_lanes_verified"] is True, "MLX 8-lane check flag false")
                _check(chk["mlx_lane_unique_nibbles"] == [16] * 8, "MLX lane unique nibbles != [16]*8")
                _check(
                    0.42 <= chk["mlx_topbit_rate"] <= 0.58 and chk["mlx_lane7_unique_nibbles"] == 16,
                    "MLX top-bit rate or lane 7 coverage out of range",
                )
                mlx_sc = np.array(mlx_w[0][5], dtype=np.float16)
                mlx_bias = np.array(mlx_w[0][6], dtype=np.float16)
                if m_seed == x_seed:
                    _check(bool(np.array_equal(metal_wq, mlx_wq)), "Same-seed Metal vs MLX wq mismatch")
                    _check(bool(np.array_equal(metal_sc, mlx_sc)), "Same-seed Metal vs MLX scales mismatch")
                    expected_bias = (-metal_zp.astype(np.float32) * metal_sc.astype(np.float32)).astype(np.float16)
                    _check(bool(np.array_equal(mlx_bias, expected_bias)), "Same-seed MLX bias affine mismatch")

            # Verify native INT8 KV scale dtype disclosure matches actual allocated buffers
            B, S = 1, 32
            h0_np, h0_sha256 = bed._make_shared_h0_np(B=B, d_model=d_m, S=S)
            with bed.gpu_lock():
                m_res = bed._bench_metal_stack_point(
                    mw, total_layers=1, B=B, S=S, peak_bw=546.0, emp_bw=410.0, warmup=1, iters=2, h0_np=h0_np
                )
                _check(m_res["metal_gpu"]["kv_scale_dtype"] == "float32", "Metal kv_scale_dtype != float32")
                _check(m_res["metal_h0_sha256"] == h0_sha256, "Metal h0_sha256 mismatch in KV dtype check")
                if bed.HAS_MLX:
                    x_res = bed._bench_mlx_stack_point(
                        mlx_w, total_layers=1, d_model=d_m, n_q=n_q, n_kv=n_kv, d_head=d_h, d_ff=d_ff,
                        B=B, S=S, peak_bw=546.0, emp_bw=410.0, G=G, warmup=1, iters=2, h0_np=h0_np,
                    )
                    _check(x_res["mlx_int8_kv"]["kv_scale_dtype"] == "float16", "MLX kv_scale_dtype != float16")
                    _check(x_res["mlx_h0_sha256"] == h0_sha256, "MLX h0_sha256 mismatch in KV dtype check")
                    # Exact native byte accounting reflects 4-byte float32 vs 2-byte float16 per-head scales
                    m_kv = m_res["metal_gpu"]["logical_kv_bytes"]
                    x_kv = x_res["mlx_int8_kv"]["logical_kv_bytes"]
                    _check(m_kv == 2 * B * n_kv * (S + 1) * (d_h * 1 + 4), f"Metal logical_kv_bytes mismatch: {m_kv}")
                    _check(x_kv == 2 * B * n_kv * (S + 1) * (d_h * 1 + 2), f"MLX logical_kv_bytes mismatch: {x_kv}")
        finally:
            mw.free()
            if bed.HAS_MLX:
                del mlx_w
                bed._clear_mlx()


def test_e2e_w4a16_nibble_distribution_guard_rejects_zero_lanes_and_missing_mlx():
    """Adversarial test:
    `_verify_w4a16_nibble_distribution` MUST:
      (a) inspect ALL 8/8 nibble lanes (0..7) for 16/16 codes and balanced uniformity, rejecting
          a 4,096-word fixture whose lower 7 nibble lanes are all zero (even when matched on MLX)
          as well as single zeroed/skewed/31-bit-truncated lanes; and
      (b) require BOTH Metal and MLX tensors to be non-None and pass all 8-lane checks before
          setting `matched_distribution_verified=True` (`mlx_wq=None` MUST return `False`!).
    """
    bench_dir = _ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_e2e_decode as bed

    rng = np.random.default_rng(7)
    valid_metal = rng.integers(0, 2**32, size=4096, dtype=np.uint32)
    valid_mlx = rng.integers(0, 2**32, size=4096, dtype=np.uint32)

    # 1. Exact Attack A: 4,096 words with ONLY lane 7 uniform (lower 7 nibble lanes all zero), matched on MLX
    lane7_only = rng.integers(0, 16, size=4096, dtype=np.uint32) << np.uint32(28)
    _check(int(np.max(lane7_only & np.uint32(0x0FFFFFFF))) == 0, "lane7_only fixture lower 7 lanes not zero")
    for m_in, x_in, desc in [
        (lane7_only, lane7_only, "lower 7 lanes zero on Metal & MLX"),
        (lane7_only, None, "lower 7 lanes zero on Metal with MLX=None"),
        (valid_metal, lane7_only, "valid Metal with lower 7 lanes zero on MLX"),
    ]:
        raised = False
        try:
            bed._verify_w4a16_nibble_distribution(m_in, x_in, label=desc, sample_words=4096)
        except ValueError as exc:
            raised = True
            _check("lane 0" in str(exc), f"Expected 'lane 0' in ValueError: {exc}")
        _check(raised, f"Distribution guard falsely accepted: {desc}")

    # 2. Exact Attack B: valid Metal tensor with MLX absent (None) MUST return matched_distribution_verified=False!
    res_no_mlx = bed._verify_w4a16_nibble_distribution(valid_metal, None, label="missing_mlx", sample_words=4096)
    _check(res_no_mlx["metal_all_8_lanes_verified"] is True, "res_no_mlx metal_all_8_lanes_verified != True")
    _check(res_no_mlx["metal_lane_unique_nibbles"] == [16] * 8, "res_no_mlx metal_lane_unique_nibbles != [16]*8")
    _check(res_no_mlx["mlx_all_8_lanes_verified"] is False, "res_no_mlx mlx_all_8_lanes_verified != False")
    _check(res_no_mlx["matched_distribution_verified"] is False, "res_no_mlx matched_distribution_verified != False")

    # 3. Single zeroed lane (e.g. lane 3 cleared while lanes 0,1,2,4,5,6,7 stay uniform) -> MUST fail
    lane3_zero = valid_metal & ~np.uint32(0xF << 12)
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(lane3_zero, valid_mlx, label="lane3_zero", sample_words=4096)
    except ValueError as exc:
        raised = True
        _check("lane 3" in str(exc), f"Expected 'lane 3' in ValueError: {exc}")
    _check(raised, "Distribution guard missed zeroed lane 3")

    # 4. Bimodal skewed lane (16/16 codes present and 50% bit rates, yet >99% concentrated on 0x0 and 0xF) -> MUST fail
    skewed_nibs = np.concatenate([
        np.zeros(2041, dtype=np.uint32),
        np.full(2041, 15, dtype=np.uint32),
        np.arange(1, 15, dtype=np.uint32),
    ])
    skewed_lane2 = (valid_metal & ~np.uint32(0xF << 8)) | (skewed_nibs << np.uint32(8))
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(skewed_lane2, valid_mlx, label="skewed_lane2", sample_words=4096)
    except ValueError as exc:
        raised = True
        _check("lane 2" in str(exc) and "chi2" in str(exc), f"Expected lane 2 chi2 error: {exc}")
    _check(raised, "Distribution guard missed bimodal skewed lane 2")

    # 5. 31-bit randint truncation regression -> MUST fail
    trunc31 = rng.integers(0, 2**31 - 1, size=4096, dtype=np.uint32)
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(valid_metal, trunc31, label="trunc31_mlx", sample_words=4096)
    except ValueError as exc:
        raised = True
        _check("lane 7" in str(exc), f"Expected 'lane 7' in ValueError: {exc}")
    _check(raised, "Distribution guard missed 31-bit truncation on MLX")

    # 6. Metal=None -> MUST fail
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(None, valid_mlx, label="none_metal", sample_words=4096)  # type: ignore[arg-type]
    except ValueError:
        raised = True
    _check(raised, "Distribution guard accepted metal_wq_words=None")

    # 7. Real release weight templates (Llama-3-8B seed=42 & Qwen-3-32B seed=101) MUST pass all 8/8 lanes
    for name, (n_out, k_in, seed) in [
        ("Llama-3-8B-release", (4096, 4096, 42)),
        ("Qwen-3-32B-release", (8192, 5120, 101)),
    ]:
        wq_m, _, _, _ = bed._make_w4a16_weight_templates(np.random.default_rng(seed), n_out, k_in, G=128)
        wq_x, _, _, _ = bed._make_w4a16_weight_templates(np.random.default_rng(seed), n_out, k_in, G=128)
        chk = bed._verify_w4a16_nibble_distribution(wq_m, wq_x, label=name, sample_words=4096)
        _check(chk["matched_distribution_verified"] is True, f"{name}: matched_distribution_verified != True")
        _check(
            chk["metal_all_8_lanes_verified"] is True and chk["mlx_all_8_lanes_verified"] is True,
            f"{name}: all_8_lanes_verified != True",
        )
        _check(chk["metal_lane_unique_nibbles"] == [16] * 8, f"{name}: metal lane_unique_nibbles != [16]*8")
        _check(chk["mlx_lane_unique_nibbles"] == [16] * 8, f"{name}: mlx lane_unique_nibbles != [16]*8")


def test_verify_kernels_ob_safety_and_cross_lane_word_diversity_guard():
    """Adversarial test (-OB verifier safety & cross-lane word diversity):
      (A) `verify_kernels.py` MUST have 0 bare `assert` nodes, and tampering K1 byte count
          23,364 -> 0 in `apple_m4_max_metal.json` under `python -OB` MUST exit 1 with
          AssertionError and ZERO `PASSED` / `[PASS]` lines on stdout.
      (B) `_verify_w4a16_nibble_distribution` MUST reject 4,096 distinct Metal words paired
          with 16 repeated MLX patterns whose 8 nibble lanes are forced equal (as well as
          16 distinct rotated patterns and single forced-equal lane pairs), while passing
          real Llama-3-8B and Qwen-3-32B release weight templates.
    """
    import ast
    import json
    import os
    import shutil
    import subprocess
    import tempfile

    # (A1) AST check: zero bare assert statements in verify_kernels.py
    vk_path = _ROOT / "verify_kernels.py"
    tree = ast.parse(vk_path.read_text(encoding="utf-8"))
    assert_lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    _check(assert_lines == [], f"verify_kernels.py contains bare assert(s) at lines {assert_lines}")

    # (A2) Tamper K1 bytes 23,364 -> 0 under `python -OB`
    with tempfile.TemporaryDirectory(prefix="ik_ob_vk_") as tmpdir:
        tmp_root = Path(tmpdir) / "ik"
        tmp_root.mkdir()
        shutil.copy2(vk_path, tmp_root / "verify_kernels.py")
        os.symlink(_ROOT / "src", tmp_root / "src")
        os.symlink(_ROOT / "tests", tmp_root / "tests")
        os.symlink(_ROOT / "metal_kernels", tmp_root / "metal_kernels")
        (tmp_root / "benchmarks").mkdir()
        shutil.copytree(_ROOT / "benchmarks" / "results", tmp_root / "benchmarks" / "results")

        mjson = tmp_root / "benchmarks" / "results" / "apple_m4_max_metal.json"
        mdata = json.loads(mjson.read_text(encoding="utf-8"))
        orig_bytes = mdata["kernel1_rmsnorm_rope_kv_quant"][0]["metal_gpu"]["bytes"]
        _check(orig_bytes == 23364, f"Unexpected K1 byte count: {orig_bytes}")
        mdata["kernel1_rmsnorm_rope_kv_quant"][0]["metal_gpu"]["bytes"] = 0
        mjson.write_text(json.dumps(mdata, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["VECLIB_MAXIMUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-OB", str(tmp_root / "verify_kernels.py")],
            env=env,
            capture_output=True,
            text=True,
        )
        _check(proc.returncode == 1, f"Tampered verify_kernels.py exited {proc.returncode} under -OB:\n{proc.stdout}")
        _check(
            "AssertionError" in proc.stderr and "bytes mismatch" in proc.stderr and "23364" in proc.stderr,
            f"Missing expected AssertionError/bytes mismatch in stderr:\n{proc.stderr}",
        )
        _check(
            "PASSED" not in proc.stdout and "[PASS]" not in proc.stdout,
            f"Tampered verify_kernels.py emitted premature PASS output:\n{proc.stdout}",
        )

    # (B) Cross-lane diversity check: 4,096 distinct Metal words vs 16 forced-equal-lane MLX patterns
    bench_dir = _ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_e2e_decode as bed

    rng = np.random.default_rng(42)
    metal_distinct = rng.integers(0, 2**32, size=4096, dtype=np.uint32)
    mlx_16_equal_lanes = np.tile(np.arange(16, dtype=np.uint32) * np.uint32(0x11111111), 256)
    _check(int(np.unique(metal_distinct).size) == 4096, "metal_distinct did not have 4096 unique words")
    _check(int(np.unique(mlx_16_equal_lanes).size) == 16, "mlx_16_equal_lanes did not have 16 unique words")

    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(
            metal_distinct, mlx_16_equal_lanes, label="div_16_equal_lanes", sample_words=4096
        )
    except ValueError as exc:
        raised = True
        msg = str(exc)
        _check("unique_words=16/4096" in msg and "cross-lane independence" in msg, f"Unexpected error: {msg}")
    _check(raised, "Guard falsely accepted 16 forced-equal-lane MLX patterns!")

    # Also reject 16 repeated patterns even when all 8 lanes differ within each word
    rotated_16 = np.zeros(16, dtype=np.uint32)
    for k in range(16):
        w = np.uint32(0)
        for lane in range(8):
            w |= np.uint32((k + lane) & 0xF) << np.uint32(lane * 4)
        rotated_16[k] = w
    mlx_16_rotated = np.tile(rotated_16, 256)
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(
            metal_distinct, mlx_16_rotated, label="div_16_rotated", sample_words=4096
        )
    except ValueError as exc:
        raised = True
        _check("unique_words=16/4096" in str(exc), f"Unexpected error for 16 rotated: {exc}")
    _check(raised, "Guard falsely accepted 16 repeated rotated patterns!")

    # Also reject 4,096 distinct words where just adjacent lanes (6, 7) are forced equal
    coupled_67 = (metal_distinct & ~np.uint32(0xF << 28)) | (((metal_distinct >> np.uint32(24)) & np.uint32(0xF)) << np.uint32(28))
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(
            metal_distinct, coupled_67, label="div_coupled_67", sample_words=4096
        )
    except ValueError as exc:
        raised = True
        _check("cross-lane independence" in str(exc) and "(6,7)" in str(exc), f"Unexpected error: {exc}")
    _check(raised, "Guard falsely accepted forced-equal lanes (6,7)!")

    # Real Llama-3-8B and Qwen-3-32B templates MUST pass all 8-lane, word-diversity, cross-lane, and exact parity checks
    for name, (n_out, k_in, seed) in [
        ("Llama-3-8B-div", (4096, 4096, 42)),
        ("Qwen-3-32B-div", (8192, 5120, 101)),
    ]:
        wq_m, _, _, _ = bed._make_w4a16_weight_templates(np.random.default_rng(seed), n_out, k_in, G=128)
        wq_x, _, _, _ = bed._make_w4a16_weight_templates(np.random.default_rng(seed), n_out, k_in, G=128)
        chk = bed._verify_w4a16_nibble_distribution(
            wq_m, wq_x, label=name, sample_words=4096, require_exact_words=True
        )
        _check(chk["matched_distribution_verified"] is True, f"{name}: matched_distribution_verified != True")
        _check(chk["sampled_words_exact_equal"] is True, f"{name}: sampled_words_exact_equal != True")
        _check(
            chk["metal_unique_words"] >= 3686 and chk["mlx_unique_words"] >= 3686,
            f"{name}: unique_words below 3686",
        )
        _check(
            chk["metal_max_lane_pair_eq_rate"] <= 0.25 and chk["mlx_max_lane_pair_eq_rate"] <= 0.25,
            f"{name}: eq_rate > 0.25",
        )
        _check(chk["cross_backend_max_lane_tv_dist"] == 0.0, f"{name}: cross_backend_max_lane_tv_dist != 0.0")


def test_live_metal_parity_tamper_fails_under_ob():
    """Adversarial test (live Metal parity `-OB` enforcement):
      (A) ZERO bare `ast.Assert` nodes across `verify_kernels.py`, `tests/test_parity_metal.py`,
          `tests/test_parity_triton.py`, and ALL local modules imported by `verify_kernels.py`.
      (B) Injecting `+1.0` into the live Metal K1 `q_out` result in a scratch workspace and
          running `python -OB verify_kernels.py` MUST exit `1` with `AssertionError` (`Q_out max err`)
          and emit ZERO `PASS` / `PASSED` lines on stdout.
    """
    import ast
    import os
    import shutil
    import subprocess
    import tempfile

    checked_rel_paths = [
        "verify_kernels.py",
        "tests/test_parity_metal.py",
        "tests/test_parity_triton.py",
        "benchmarks/bench_e2e_decode.py",
        "src/inference_kernels/metal_backend.py",
        "src/inference_kernels/reference.py",
        "src/inference_kernels/roofline.py",
        "src/inference_kernels/triton_backend.py",
        "triton_kernels/gqa_decode_int8_kv.py",
        "triton_kernels/rmsnorm_rope_kv_quant.py",
        "triton_kernels/w4a16_swiglu_gemv.py",
    ]
    for rel in checked_rel_paths:
        fpath = _ROOT / rel
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        assert_lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        _check(assert_lines == [], f"{rel} contains bare ast.Assert at lines {assert_lines}")

    if not is_metal_available():
        if pytest:
            pytest.skip("Metal not available")
        return

    with tempfile.TemporaryDirectory(prefix="ik_live_ob_") as tmpdir:
        tmp_root = Path(tmpdir) / "ik"
        tmp_root.mkdir()
        shutil.copy2(_ROOT / "verify_kernels.py", tmp_root / "verify_kernels.py")
        shutil.copytree(
            _ROOT / "src",
            tmp_root / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(
            _ROOT / "tests",
            tmp_root / "tests",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        os.symlink(_ROOT / "metal_kernels", tmp_root / "metal_kernels")
        os.symlink(_ROOT / "benchmarks", tmp_root / "benchmarks")

        # Tamper live Metal K1 `q_out` by +1.0 to confirm -OB enforcement catches runtime parity drift
        mb_path = tmp_root / "src" / "inference_kernels" / "metal_backend.py"
        mb_src = mb_path.read_text(encoding="utf-8")
        needle = "    return q_out, kc_out, vc_out, ks_out, vs_out, gpu_ms, wall_ms"
        _check(needle in mb_src, "Expected return statement not found in metal_backend.py")
        tampered = mb_src.replace(
            needle,
            "    q_out = (q_out.astype(np.float32) + 1.0).astype(np.float16)\n" + needle,
            1,
        )
        mb_path.write_text(tampered, encoding="utf-8")

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["VECLIB_MAXIMUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-OB", str(tmp_root / "verify_kernels.py")],
            env=env,
            capture_output=True,
            text=True,
        )
        _check(
            proc.returncode == 1,
            f"Live +1.0 Metal K1 tamper exited {proc.returncode} under -OB!\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        _check(
            "AssertionError" in proc.stderr and "Q_out max err" in proc.stderr,
            f"Expected AssertionError + Q_out max err in stderr, got:\n{proc.stderr}",
        )
        _check(
            "PASS" not in proc.stdout and "PASSED" not in proc.stdout,
            f"Tampered live Metal run emitted premature PASS/PASSED output:\n{proc.stdout}",
        )


def test_quant_w4a16_cross_lane_mi_nmi_independence_guard():
    """Adversarial test (statistical cross-lane independence via MI/NMI):
    Verifies `_verify_w4a16_nibble_distribution` rejects ANY deterministic cross-lane bijection
    even with 4,096 distinct 32-bit words supplied identically to BOTH Metal and MLX with
    `require_exact_words=True` (where naive equality-rate `P(lane_i == lane_j) == 0.0` failed):
      1. `lane1 = lane0 XOR 1` (`eq_rate == 0.0`, `MI ~ 4.0b`, `NMI == 1.0`)
      2. `lane1 = (lane0 + 1) % 16` (modular shift bijection, `eq_rate == 0.0`, `NMI == 1.0`)
      3. `lane5 = (3 * lane2 + 5) % 16` (affine permutation across non-adjacent lanes)
      4. Reversed equal-lane fixture (`lane_{7-i} = lane_i`) & bit-reversed nibble bijection
      5. Genuine Llama-3-8B (`seed=42`) & Qwen-3-32B (`seed=101`) release weight templates PASS
         with `NMI <= 0.15`, `MI <= 0.40 bits`, `max_joint_cell_frac <= 0.025`, and exact parity.
    """
    bench_dir = _ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_e2e_decode as bed

    rng = np.random.default_rng(2026)
    base_words = rng.integers(0, 2**32, size=4096, dtype=np.uint32)
    lane0 = base_words & np.uint32(0xF)

    # 1. XOR bijection: 4,096 distinct words with lane1 = lane0 XOR 1 on BOTH Metal & MLX (exact-word mode)
    xor1_lane1 = (lane0 ^ np.uint32(1)) & np.uint32(0xF)
    xor1_words = (base_words & ~np.uint32(0xF << 4)) | (xor1_lane1 << np.uint32(4))
    _check(int(np.unique(xor1_words).size) >= 4000, "xor1 fixture did not preserve high word diversity")
    _check(
        float(np.mean((xor1_words & np.uint32(0xF)) == ((xor1_words >> np.uint32(4)) & np.uint32(0xF)))) == 0.0,
        "xor1 fixture unexpectedly had lane0 == lane1 collisions",
    )
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(
            xor1_words, xor1_words, label="mi_lane1_xor1_both", sample_words=4096, require_exact_words=True
        )
    except ValueError as exc:
        raised = True
        msg = str(exc)
        _check(
            "cross-lane independence" in msg and "(0,1)" in msg and "nmi=" in msg and "mi=" in msg,
            f"Unexpected error for lane1=lane0^1: {msg}",
        )
    _check(raised, "Distribution guard falsely accepted 4,096 distinct words with lane1 = lane0 XOR 1!")

    # 2. Additive shift bijection: lane1 = (lane0 + 1) % 16 on BOTH Metal & MLX (exact-word mode)
    add1_lane1 = (lane0 + np.uint32(1)) & np.uint32(0xF)
    add1_words = (base_words & ~np.uint32(0xF << 4)) | (add1_lane1 << np.uint32(4))
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(
            add1_words, add1_words, label="mi_lane1_add1_mod16", sample_words=4096, require_exact_words=True
        )
    except ValueError as exc:
        raised = True
        _check("cross-lane independence" in str(exc) and "(0,1)" in str(exc), f"Unexpected error: {exc}")
    _check(raised, "Distribution guard falsely accepted lane1 = (lane0 + 1) % 16!")

    # 3. Non-adjacent affine bijection: lane5 = (3 * lane2 + 5) % 16 on BOTH Metal & MLX
    lane2 = (base_words >> np.uint32(8)) & np.uint32(0xF)
    aff_lane5 = (lane2 * np.uint32(3) + np.uint32(5)) & np.uint32(0xF)
    aff_words = (base_words & ~np.uint32(0xF << 20)) | (aff_lane5 << np.uint32(20))
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(
            aff_words, aff_words, label="mi_affine_2_5", sample_words=4096, require_exact_words=True
        )
    except ValueError as exc:
        raised = True
        _check("cross-lane independence" in str(exc) and "(2,5)" in str(exc), f"Unexpected error: {exc}")
    _check(raised, "Distribution guard falsely accepted affine bijection lane5 = (3*lane2 + 5) % 16!")

    # 4. Reversed equal-lane fixture (palindromic lanes: lane_{7-i} = lane_i)
    rev_equal = np.zeros(4096, dtype=np.uint32)
    for i in range(4):
        nib = (base_words >> np.uint32(4 * i)) & np.uint32(0xF)
        rev_equal |= nib << np.uint32(4 * i)
        rev_equal |= nib << np.uint32(4 * (7 - i))
    raised = False
    try:
        bed._verify_w4a16_nibble_distribution(
            rev_equal, rev_equal, label="mi_reversed_equal_lanes", sample_words=4096, require_exact_words=True
        )
    except ValueError as exc:
        raised = True
        _check("cross-lane independence" in str(exc) and "(0,7)" in str(exc), f"Unexpected error: {exc}")
    _check(raised, "Distribution guard falsely accepted reversed equal-lane fixture!")

    # 5. Genuine Llama-3-8B and Qwen-3-32B release weight templates MUST pass with tight MI/NMI/cell bounds
    for name, (n_out, k_in, seed) in [
        ("Llama-3-8B-mi", (4096, 4096, 42)),
        ("Qwen-3-32B-mi", (8192, 5120, 101)),
    ]:
        wq_m, _, _, _ = bed._make_w4a16_weight_templates(np.random.default_rng(seed), n_out, k_in, G=128)
        wq_x, _, _, _ = bed._make_w4a16_weight_templates(np.random.default_rng(seed), n_out, k_in, G=128)
        chk = bed._verify_w4a16_nibble_distribution(
            wq_m, wq_x, label=name, sample_words=4096, require_exact_words=True
        )
        _check(chk["matched_distribution_verified"] is True, f"{name}: matched_distribution_verified != True")
        _check(chk["sampled_words_exact_equal"] is True, f"{name}: sampled_words_exact_equal != True")
        _check(chk["metal_max_lane_pair_nmi"] <= 0.15 and chk["mlx_max_lane_pair_nmi"] <= 0.15, f"{name}: NMI > 0.15")
        _check(
            chk["metal_max_lane_pair_mi_bits"] <= 0.40 and chk["mlx_max_lane_pair_mi_bits"] <= 0.40,
            f"{name}: MI > 0.40 bits",
        )
        _check(
            chk["metal_max_lane_pair_joint_cell_frac"] <= 0.025 and chk["mlx_max_lane_pair_joint_cell_frac"] <= 0.025,
            f"{name}: max_joint_cell_frac > 0.025",
        )


def test_quant_w4a16_finite_sample_n256_independence_guard():
    """Adversarial test (finite-sample Miller-Madow MI/NMI calibration at N=256):
      1. 32/32 independent uniform N=256 samples MUST PASS in exact-word mode (both backends
         receiving identical words) AND in distinct-independent-seed mode, with 0 false positives.
      2. ALL dependence & degeneracy attacks (`lane1 = lane0 XOR 1`, `(lane0 + 1) % 16`,
         4-bit reversal `bitrev(lane0)`, non-adjacent affine, equal-lane pair, 16 tiled
         all-equal-lane words, 7 zeroed lower lanes, 31-bit truncation) MUST STILL raise
         `ValueError` at BOTH `N=256` AND `N=4096`.
      3. Under-sized inputs (`N < 256`) MUST raise `ValueError`.
      4. Genuine Llama-3-8B (`seed=42`) & Qwen-3-32B (`seed=101`) release weight templates MUST
         PASS cleanly at BOTH `sample_words=256` and `sample_words=4096` in exact-word mode.
    """
    bench_dir = _ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_e2e_decode as bed

    # 1. 32/32 independent uniform N=256 samples pass (both exact-word AND distinct-seed modes)
    for seed in range(32):
        rng_m = np.random.default_rng(seed)
        w_m = rng_m.integers(0, 2**32, size=256, dtype=np.uint32)
        chk_exact = bed._verify_w4a16_nibble_distribution(
            w_m, w_m, label=f"uniform_n256_exact_s{seed}", sample_words=256, require_exact_words=True
        )
        _check(chk_exact["matched_distribution_verified"] is True, f"seed={seed}: exact N=256 failed")
        _check(chk_exact["sampled_words_exact_equal"] is True, f"seed={seed}: exact flag false")
        _check(
            chk_exact["metal_max_lane_pair_mi_adj_bits"] <= 0.40
            and chk_exact["mlx_max_lane_pair_mi_adj_bits"] <= 0.40,
            f"seed={seed}: mi_adj_bits > 0.40",
        )
        _check(
            chk_exact["metal_max_lane_pair_nmi_adj"] <= 0.15
            and chk_exact["mlx_max_lane_pair_nmi_adj"] <= 0.15,
            f"seed={seed}: nmi_adj > 0.15",
        )

        rng_x = np.random.default_rng(1000 + seed)
        w_x = rng_x.integers(0, 2**32, size=256, dtype=np.uint32)
        chk_dist = bed._verify_w4a16_nibble_distribution(
            w_m, w_x, label=f"uniform_n256_distinct_s{seed}", sample_words=256, require_exact_words=False
        )
        _check(chk_dist["matched_distribution_verified"] is True, f"seed={seed}: distinct N=256 failed")

    # 2. All dependence & degeneracy attacks STILL raise ValueError at BOTH N=256 and N=4096
    bitrev4 = np.array([int(f"{x:04b}"[::-1], 2) for x in range(16)], dtype=np.uint32)
    for n_words in (256, 4096):
        rng = np.random.default_rng(4242 + n_words)
        base = rng.integers(0, 2**32, size=n_words, dtype=np.uint32)
        l0 = base & np.uint32(0xF)
        l2 = (base >> np.uint32(8)) & np.uint32(0xF)
        l6 = (base >> np.uint32(24)) & np.uint32(0xF)

        attacks = [
            ("xor1", (base & ~np.uint32(0xF << 4)) | ((l0 ^ np.uint32(1)) << np.uint32(4)), "(0,1)"),
            ("add1_mod16", (base & ~np.uint32(0xF << 4)) | (((l0 + np.uint32(1)) & np.uint32(0xF)) << np.uint32(4)), "(0,1)"),
            ("bitrev4", (base & ~np.uint32(0xF << 4)) | (bitrev4[l0] << np.uint32(4)), "(0,1)"),
            ("affine_2_5", (base & ~np.uint32(0xF << 20)) | (((l2 * np.uint32(3) + np.uint32(5)) & np.uint32(0xF)) << np.uint32(20)), "(2,5)"),
            ("equal_lane_6_7", (base & ~np.uint32(0xF << 28)) | (l6 << np.uint32(28)), "(6,7)"),
            ("tiled_equal_16", np.tile(np.arange(16, dtype=np.uint32) * np.uint32(0x11111111), n_words // 16), "unique_words"),
            ("zero_lower_7_lanes", rng.integers(0, 16, size=n_words, dtype=np.uint32) << np.uint32(28), "lane 0"),
            ("trunc31", rng.integers(0, 2**31 - 1, size=n_words, dtype=np.uint32), "lane 7"),
        ]
        for atk_name, atk_words, expect_substr in attacks:
            raised = False
            try:
                bed._verify_w4a16_nibble_distribution(
                    atk_words,
                    atk_words,
                    label=f"atk_{atk_name}_n{n_words}",
                    sample_words=n_words,
                    require_exact_words=True,
                )
            except ValueError as exc:
                raised = True
                _check(
                    expect_substr in str(exc),
                    f"Attack {atk_name} at N={n_words} raised unexpected ValueError (wanted {expect_substr!r}): {exc}",
                )
            _check(raised, f"Distribution guard falsely accepted {atk_name} at N={n_words}!")

    # 3. Under-sized inputs (< 256 words) MUST raise ValueError
    tiny = np.random.default_rng(77).integers(0, 2**32, size=128, dtype=np.uint32)
    raised_tiny = False
    try:
        bed._verify_w4a16_nibble_distribution(tiny, tiny, label="too_few_128", sample_words=128)
    except ValueError as exc:
        raised_tiny = "too few packed W4A16 words" in str(exc)
    _check(raised_tiny, "Distribution guard accepted <256 words!")

    # 4. Genuine Llama-3-8B and Qwen-3-32B templates pass at BOTH N=256 and N=4096
    for name, (n_out, k_in, seed) in [
        ("Llama-3-8B-n256", (4096, 4096, 42)),
        ("Qwen-3-32B-n256", (8192, 5120, 101)),
    ]:
        wq_m, _, _, _ = bed._make_w4a16_weight_templates(np.random.default_rng(seed), n_out, k_in, G=128)
        wq_x, _, _, _ = bed._make_w4a16_weight_templates(np.random.default_rng(seed), n_out, k_in, G=128)
        for sw in (256, 4096):
            chk = bed._verify_w4a16_nibble_distribution(
                wq_m, wq_x, label=f"{name}_n{sw}", sample_words=sw, require_exact_words=True
            )
            _check(chk["matched_distribution_verified"] is True, f"{name} N={sw}: matched_distribution_verified != True")
            _check(chk["sampled_words_exact_equal"] is True, f"{name} N={sw}: sampled_words_exact_equal != True")
            _check(
                chk["metal_max_lane_pair_mi_adj_bits"] <= 0.40 and chk["mlx_max_lane_pair_mi_adj_bits"] <= 0.40,
                f"{name} N={sw}: mi_adj_bits > 0.40",
            )
            _check(
                chk["metal_max_lane_pair_nmi_adj"] <= 0.15 and chk["mlx_max_lane_pair_nmi_adj"] <= 0.15,
                f"{name} N={sw}: nmi_adj > 0.15",
            )


if __name__ == "__main__":
    print("Running exhaustive Apple Metal parity suite...")
    test_metal_kernel1_shapes_and_edges()
    print("  [PASS] Kernel 1 (RMSNorm + RoPE + INT8 KV Quant)")
    test_metal_kernel2_gqa_shapes_and_edges()
    print("  [PASS] Kernel 2 (Split-KV GQA Decode INT8 KV)")
    test_metal_kernel3_w4a16_shapes_and_edges()
    print("  [PASS] Kernel 3 (W4A16 SwiGLU GEMV & Standalone GEMV)")
    test_metal_persistent_runtime_and_batched_edges()
    print("  [PASS] Persistent MetalBuffer/CommandBatch/Graph & Extra Batched W4A16 Edges")
    test_metal_qwen3_32b_asymmetric_qdim_parity()
    print("  [PASS] Qwen3-32B Official Asymmetric q_dim=8192 != d_model=5120 Parity")
    test_metal_graph_multi_replay_non_aliasing()
    print("  [PASS] Multi-Replay Non-Aliasing MetalGraph (max|h_in-h0|==0.0)")
    test_e2e_shared_bit_identical_h0_across_metal_and_mlx()
    print("  [PASS] Shared Bit-Identical h0 Across MetalGraph & MLX Timed Runners (max_diff==0.0)")
    test_e2e_matched_w4a16_nibble_distribution_and_kv_scale_dtypes()
    print("  [PASS] Matched W4A16 Nibble Distribution (All 8 Lanes) & Native INT8 KV Scale Dtypes")
    test_e2e_w4a16_nibble_distribution_guard_rejects_zero_lanes_and_missing_mlx()
    print("  [PASS] W4A16 8-Lane Distribution Guard Rejects Zero Lanes & Missing MLX")
    test_verify_kernels_ob_safety_and_cross_lane_word_diversity_guard()
    print("  [PASS] -OB Verifier Safety & Cross-Lane/Word-Diversity Guard")
    test_live_metal_parity_tamper_fails_under_ob()
    print("  [PASS] Live Metal Parity -OB Enforcement & Transitive AST Audit")
    test_quant_w4a16_cross_lane_mi_nmi_independence_guard()
    print("  [PASS] W4A16 Cross-Lane MI/NMI & Max Joint Cell Independence Guard")
    test_quant_w4a16_finite_sample_n256_independence_guard()
    print("  [PASS] Finite-Sample Miller-Madow MI/NMI Calibration (N=256 & N=4096)")
    print("ALL METAL PARITY TESTS PASSED.")
