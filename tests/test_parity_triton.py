"""Exhaustive numerical parity & edge-case tests for NVIDIA Triton fused kernels.

Tests all 3 Triton kernels (plus standalone W4A16 GEMV) against the exact FP64
reference across:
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

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from inference_kernels.reference import (
    pack_w4a16_groupwise,
    ref_gqa_decode_int8_kv_np,
    ref_rmsnorm_rope_kv_quant_np,
    ref_w4a16_gemv_np,
    ref_w4a16_swiglu_gemv_np,
)
from inference_kernels.triton_backend import (
    is_triton_cuda_available,
    triton_gqa_decode_int8_kv,
    triton_rmsnorm_rope_kv_quant,
    triton_w4a16_gemv,
    triton_w4a16_swiglu_gemv,
)

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore


def _check(cond: bool, msg: str = "Triton parity check failed") -> None:
    """Unconditional (-OB-safe) invariant check raising AssertionError on failure."""
    if not cond:
        raise AssertionError(msg)


def _make_rope_tables(max_seq: int, D: int, base: float = 500000.0):
    half = D // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
    freqs = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.cos(freqs).astype(np.float16), np.sin(freqs).astype(np.float16)


def test_triton_kernel1_shapes_and_edges():
    if not is_triton_cuda_available():
        if pytest:
            pytest.skip("CUDA/Triton not available")
        return
    import torch

    cases = [
        (1, 8, 8, 64, 127, "normal"),
        (4, 32, 8, 128, 509, "normal"),
        (16, 32, 4, 192, 257, "normal"),
        (64, 16, 2, 256, 65, "normal"),
        (4, 16, 4, 128, 33, "zeros"),
        (4, 16, 4, 128, 33, "extreme"),
        (4, 16, 4, 192, 33, "denormal"),
    ]
    for idx, (B, H_q, H_kv, D, max_seq, mode) in enumerate(cases):
        rng = np.random.default_rng(100 + idx)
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
        else:
            q = np.full((B, H_q, D), 6e-5, dtype=np.float16)
            k = np.full((B, H_kv, D), -6e-5, dtype=np.float16)
            v = np.full((B, H_kv, D), 1e-7, dtype=np.float16)

        w_q = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float16)
        w_k = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float16)
        cos, sin = _make_rope_tables(max_seq, D)
        pos = rng.integers(0, max_seq, size=(B,), dtype=np.int32)
        kc_init = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
        vc_init = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
        ks_init = rng.uniform(0.01, 0.5, size=(B, H_kv, max_seq)).astype(np.float32)
        vs_init = rng.uniform(0.01, 0.5, size=(B, H_kv, max_seq)).astype(np.float32)

        q_ref, kc_ref, vc_ref, ks_ref, vs_ref = ref_rmsnorm_rope_kv_quant_np(
            q, k, v, w_q, w_k, cos, sin, pos, kc_init, vc_init, ks_init, vs_init, eps=1e-6
        )

        kc_t = torch.from_numpy(kc_init.copy()).cuda()
        vc_t = torch.from_numpy(vc_init.copy()).cuda()
        ks_t = torch.from_numpy(ks_init.copy()).cuda()
        vs_t = torch.from_numpy(vs_init.copy()).cuda()

        q_out_t = triton_rmsnorm_rope_kv_quant(
            torch.from_numpy(q).cuda(),
            torch.from_numpy(k).cuda(),
            torch.from_numpy(v).cuda(),
            torch.from_numpy(w_q).cuda(),
            torch.from_numpy(w_k).cuda(),
            torch.from_numpy(cos).cuda(),
            torch.from_numpy(sin).cuda(),
            torch.from_numpy(pos).cuda(),
            kc_t, vc_t, ks_t, vs_t, eps=1e-6,
        )
        torch.cuda.synchronize()

        q_o = q_out_t.cpu().numpy()
        kc_o = kc_t.cpu().numpy()
        vc_o = vc_t.cpu().numpy()
        ks_o = ks_t.cpu().numpy()
        vs_o = vs_t.cpu().numpy()

        _check(
            bool(np.all(np.isfinite(q_o)) and np.all(np.isfinite(ks_o)) and np.all(np.isfinite(vs_o))),
            f"Non-finite Triton K1 outputs in mode={mode}",
        )
        q_err = float(np.max(np.abs(q_o.astype(np.float32) - q_ref.astype(np.float32))))
        q_mag = float(np.max(np.abs(q_ref.astype(np.float32)))) + 1.0
        _check(q_err <= 2e-3 * q_mag, f"Triton K1 Q err {q_err} in mode={mode}")
        ks_rel = float(np.max(np.abs(ks_o - ks_ref) / np.maximum(np.abs(ks_ref), 1e-12)))
        vs_rel = float(np.max(np.abs(vs_o - vs_ref) / np.maximum(np.abs(vs_ref), 1e-12)))
        _check(ks_rel <= 2e-5 and vs_rel <= 2e-5, f"Triton K1 scale err {ks_rel}, {vs_rel}")
        _check(
            int(np.max(np.abs(kc_o.astype(np.int32) - kc_ref.astype(np.int32)))) <= 1,
            f"Triton K1 K_cache int8 diff > 1 in mode={mode}",
        )
        _check(
            int(np.max(np.abs(vc_o.astype(np.int32) - vc_ref.astype(np.int32)))) <= 1,
            f"Triton K1 V_cache int8 diff > 1 in mode={mode}",
        )


def test_triton_kernel2_gqa_shapes_and_edges():
    if not is_triton_cuda_available():
        if pytest:
            pytest.skip("CUDA/Triton not available")
        return
    import torch

    cases = [
        (1, 8, 8, 64, 13, np.array([13]), 1, "normal"),
        (1, 8, 8, 64, 13, np.array([13]), 4, "normal"),
        (1, 32, 8, 128, 509, np.array([509]), 8, "normal"),
        (4, 32, 4, 192, 127, np.array([1, 7, 63, 127]), 4, "normal"),
        (16, 16, 2, 256, 257, np.array([0, 1, 13, 127] * 4), 4, "normal"),
        (64, 8, 2, 64, 65, np.full((64,), 65), 1, "normal"),
        (4, 32, 8, 128, 2053, np.array([2053, 1021, 509, 13]), 16, "normal"),
        (2, 8, 2, 128, 37, np.array([37, 19]), 4, "zeros"),
        (2, 8, 2, 128, 65, np.array([65, 31]), 4, "extreme"),
    ]
    for idx, (B, H_q, H_kv, D, max_seq, sl, splits, mode) in enumerate(cases):
        rng = np.random.default_rng(200 + idx)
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
        else:
            q = (rng.standard_normal((B, H_q, D)) * 20.0).astype(np.float16)
            kc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
            vc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
            ks = rng.uniform(0.5, 1.5, size=(B, H_kv, max_seq)).astype(np.float32)
            vs = rng.uniform(0.01, 0.2, size=(B, H_kv, max_seq)).astype(np.float32)

        ref = ref_gqa_decode_int8_kv_np(q, kc, vc, ks, vs, seq_lens=sl)
        out_t = triton_gqa_decode_int8_kv(
            torch.from_numpy(q).cuda(),
            torch.from_numpy(kc).cuda(),
            torch.from_numpy(vc).cuda(),
            torch.from_numpy(ks).cuda(),
            torch.from_numpy(vs).cuda(),
            seq_lens=torch.from_numpy(sl.astype(np.int32)).cuda(),
            num_splits=splits,
        )
        torch.cuda.synchronize()
        out = out_t.cpu().numpy()
        _check(bool(np.all(np.isfinite(out))), f"Non-finite Triton GQA output in mode={mode}")
        err = float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32))))
        mag = float(np.max(np.abs(ref.astype(np.float32)))) + 1.0
        _check(err <= 3e-3 * mag, f"Triton GQA max err {err} (mag={mag}) for case {idx}")


def test_triton_kernel3_w4a16_shapes_and_edges():
    if not is_triton_cuda_available():
        if pytest:
            pytest.skip("CUDA/Triton not available")
        return
    import torch

    cases = [
        (1, 129, 131, 64, False, "normal"),
        (1, 4103, 1027, 128, False, "normal"),
        (1, 4096, 1024, 128, True, "normal"),
        (4, 513, 257, 64, False, "normal"),
        (16, 1539, 515, 128, False, "normal"),
        (64, 256, 128, 64, False, "normal"),
        (4, 512, 128, 128, False, "zeros"),
        (4, 513, 131, 64, False, "extreme"),
    ]
    for idx, (B, K, N, G, sym, mode) in enumerate(cases):
        rng = np.random.default_rng(300 + idx)
        scale_x = 1.0 / math.sqrt(K)
        if mode == "normal":
            x = (rng.standard_normal((B, K)) * scale_x).astype(np.float16)
            wg_f = (rng.standard_normal((N, K)) * 0.1).astype(np.float32)
            wu_f = (rng.standard_normal((N, K)) * 0.1).astype(np.float32)
        elif mode == "zeros":
            x = np.zeros((B, K), dtype=np.float16)
            wg_f = np.zeros((N, K), dtype=np.float32)
            wu_f = np.zeros((N, K), dtype=np.float32)
        else:
            x = (rng.choice([-1.0, 1.0], size=(B, K)) * 2.0 * scale_x).astype(np.float16)
            wg_f = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
            wu_f = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)

        wg_q, sg, zg = pack_w4a16_groupwise(wg_f, group_size=G, symmetric=sym)
        wu_q, su, zu = pack_w4a16_groupwise(wu_f, group_size=G, symmetric=sym)

        x_t = torch.from_numpy(x).cuda()
        wg_t = torch.from_numpy(wg_q.view(np.int32)).cuda()
        sg_t = torch.from_numpy(sg).cuda()
        zg_t = torch.from_numpy(zg).cuda()
        wu_t = torch.from_numpy(wu_q.view(np.int32)).cuda()
        su_t = torch.from_numpy(su).cuda()
        zu_t = torch.from_numpy(zu).cuda()

        ref_swiglu = ref_w4a16_swiglu_gemv_np(x, wg_q, sg, zg, wu_q, su, zu, group_size=G)
        out_swiglu = triton_w4a16_swiglu_gemv(x_t, wg_t, sg_t, zg_t, wu_t, su_t, zu_t, group_size=G).cpu().numpy()
        _check(bool(np.all(np.isfinite(out_swiglu))), f"Non-finite Triton W4A16 SwiGLU output for case {idx}")
        err_sw = float(np.max(np.abs(out_swiglu.astype(np.float32) - ref_swiglu.astype(np.float32))))
        mag_sw = float(np.max(np.abs(ref_swiglu.astype(np.float32)))) + 1.0
        _check(err_sw <= 3e-3 * mag_sw, f"Triton W4A16 SwiGLU err {err_sw} for case {idx}")

        ref_gemv = ref_w4a16_gemv_np(x, wg_q, sg, zg, group_size=G)
        out_gemv = triton_w4a16_gemv(x_t, wg_t, sg_t, zg_t, group_size=G).cpu().numpy()
        _check(bool(np.all(np.isfinite(out_gemv))), f"Non-finite Triton W4A16 GEMV output for case {idx}")
        err_gv = float(np.max(np.abs(out_gemv.astype(np.float32) - ref_gemv.astype(np.float32))))
        mag_gv = float(np.max(np.abs(ref_gemv.astype(np.float32)))) + 1.0
        _check(err_gv <= 3e-3 * mag_gv, f"Triton W4A16 GEMV err {err_gv} for case {idx}")


if __name__ == "__main__":
    print("Running exhaustive NVIDIA Triton parity suite...")
    test_triton_kernel1_shapes_and_edges()
    print("  [PASS] Kernel 1 (Triton RMSNorm + RoPE + INT8 KV Quant)")
    test_triton_kernel2_gqa_shapes_and_edges()
    print("  [PASS] Kernel 2 (Triton Split-KV GQA Decode INT8 KV)")
    test_triton_kernel3_w4a16_shapes_and_edges()
    print("  [PASS] Kernel 3 (Triton W4A16 SwiGLU GEMV & Standalone GEMV)")
    print("ALL TRITON PARITY TESTS PASSED.")
