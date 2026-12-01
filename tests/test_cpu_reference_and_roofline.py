"""Cross-platform CPU reference, roofline accounting, and contract verification tests.

Runs cleanly on Linux, macOS, and CUDA hosts with only NumPy + pytest (no GPU required).
"""

from __future__ import annotations

import ast
import csv
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from inference_kernels.metal_backend import is_metal_available, metal_gqa_decode_int8_kv
from inference_kernels.reference import (
    dequant_w4a16_groupwise_np,
    pack_w4a16_groupwise,
    ref_gqa_decode_int8_kv_np,
    ref_rmsnorm_rope_kv_quant_np,
    ref_w4a16_gemv_np,
    ref_w4a16_swiglu_gemv_np,
)
from inference_kernels.roofline import (
    bytes_gqa_decode_int8_kv,
    bytes_rmsnorm_rope_kv_quant,
    bytes_w4a16_swiglu_gemv,
    resolve_hardware_spec,
    summarize_latencies_ms,
)


def test_w4a16_pack_dequant_roundtrip_odd_and_symmetric():
    rng = np.random.default_rng(42)
    for K, N, G, sym in [
        (129, 37, 64, False),
        (513, 65, 128, False),
        (256, 32, 128, True),
        (73, 19, 64, True),
    ]:
        w = rng.standard_normal((N, K)).astype(np.float32) * 0.25
        wp, sc, zp = pack_w4a16_groupwise(w, group_size=G, symmetric=sym)
        assert wp.shape == (N, math.ceil(K / 8))
        assert sc.shape == (N, math.ceil(K / G))
        assert zp.shape == (N, math.ceil(K / G))
        w_rec = dequant_w4a16_groupwise_np(wp, sc, zp, K=K, group_size=G)
        assert w_rec.shape == (N, K)
        assert np.all(np.isfinite(w_rec))
        bound = float(np.max(sc.astype(np.float64))) * 0.55 + 1e-4
        assert float(np.max(np.abs(w - w_rec))) <= bound


def test_kernel1_reference_extremes_and_cache_isolation():
    B, H_q, H_kv, D, max_seq = 2, 4, 2, 64, 8
    q = np.zeros((B, H_q, D), dtype=np.float32)
    q[0] = np.tile([1e20, -1e20, 0.0, 1e-30], D // 4)
    q[1] = 0.0
    k = np.full((B, H_kv, D), 1e-30, dtype=np.float32)
    k[1] = 0.0
    v = np.zeros((B, H_kv, D), dtype=np.float32)
    w = np.ones(D, dtype=np.float32)
    cos = np.ones((max_seq, D // 2), dtype=np.float32)
    sin = np.zeros((max_seq, D // 2), dtype=np.float32)
    pos = np.array([1, 5], dtype=np.int32)

    kc_init = np.full((B, H_kv, max_seq, D), 17, dtype=np.int8)
    vc_init = np.full((B, H_kv, max_seq, D), -23, dtype=np.int8)
    ks_init = np.full((B, H_kv, max_seq), 0.5, dtype=np.float32)
    vs_init = np.full((B, H_kv, max_seq), 0.25, dtype=np.float32)

    q_o, kc_o, vc_o, ks_o, vs_o = ref_rmsnorm_rope_kv_quant_np(
        q, k, v, w, w, cos, sin, pos, kc_init, vc_init, ks_init, vs_init, out_dtype=np.float32
    )
    assert np.all(np.isfinite(q_o)) and np.all(np.isfinite(ks_o)) and np.all(np.isfinite(vs_o))
    assert np.all(q_o[1] == 0.0)
    assert np.all(kc_o[1, :, 5, :] == 0)
    assert np.all(vc_o[0, :, 1, :] == 0)
    # Untouched cache slots must remain bit-exact
    for b in range(B):
        for s in range(max_seq):
            if s != pos[b]:
                assert np.array_equal(kc_o[b, :, s, :], kc_init[b, :, s, :])
                assert np.array_equal(vc_o[b, :, s, :], vc_init[b, :, s, :])


def test_kernel2_reference_ragged_and_zero_seq_len():
    rng = np.random.default_rng(11)
    B, H_q, H_kv, max_seq, D = 3, 8, 2, 19, 64
    q = rng.standard_normal((B, H_q, D)).astype(np.float16)
    kc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
    vc = rng.integers(-127, 128, size=(B, H_kv, max_seq, D), dtype=np.int8)
    ks = rng.uniform(0.01, 0.05, size=(B, H_kv, max_seq)).astype(np.float32)
    vs = rng.uniform(0.01, 0.05, size=(B, H_kv, max_seq)).astype(np.float32)

    out = ref_gqa_decode_int8_kv_np(q, kc, vc, ks, vs, seq_lens=np.array([0, 1, 19]))
    assert out.shape == (B, H_q, D)
    assert np.all(np.isfinite(out))
    assert np.all(out[0] == 0)
    # For seq_len == 1, softmax probability is 1.0 -> output equals dequantized V[:, :, 0, :]
    v0 = vc[1, :, 0, :].astype(np.float64) * vs[1, :, 0].astype(np.float64)[:, None]
    expected_b1 = np.repeat(v0, H_q // H_kv, axis=0).astype(np.float16)
    assert np.allclose(out[1], expected_b1, atol=1e-3)


def test_kernel3_reference_swiglu_identity():
    rng = np.random.default_rng(29)
    B, K, N, G = 4, 129, 35, 64
    x = (rng.standard_normal((B, K)) / math.sqrt(K)).astype(np.float16)
    wg, sg, zg = pack_w4a16_groupwise(rng.standard_normal((N, K)).astype(np.float32) * 0.2, group_size=G)
    wu, su, zu = pack_w4a16_groupwise(rng.standard_normal((N, K)).astype(np.float32) * 0.2, group_size=G)

    gate = ref_w4a16_gemv_np(x, wg, sg, zg, group_size=G, out_dtype=np.float64)
    up = ref_w4a16_gemv_np(x, wu, su, zu, group_size=G, out_dtype=np.float64)
    swiglu_ref = ref_w4a16_swiglu_gemv_np(x, wg, sg, zg, wu, su, zu, group_size=G, out_dtype=np.float64)
    expected = (gate / (1.0 + np.exp(-gate))) * up
    assert np.allclose(swiglu_ref, expected, atol=1e-12)


def test_roofline_accounting_and_hardware_specs():
    assert resolve_hardware_spec("Tesla T4").peak_bandwidth_gb_s == 320.0
    assert resolve_hardware_spec("Apple M4 Max").peak_bandwidth_gb_s == 546.0

    b1, f1 = bytes_rmsnorm_rope_kv_quant(1, 32, 8, 128)
    assert b1 == 23364 and f1 == 41984
    b2, f2 = bytes_gqa_decode_int8_kv(1, 32, 8, 4096, 128)
    assert b2 == 8667136 and f2 == 67108864
    b3, f3 = bytes_w4a16_swiglu_gemv(1, 4096, 14336, 128)
    assert b3 == 62427136 and f3 == 234952704

    summary = summarize_latencies_ms([0.25, 0.25, 0.30], b3, f3, peak_bw_gb_s=320.0, empirical_peak_bw_gb_s=242.13)
    assert summary["bytes"] == b3
    assert summary["median_ms"] == 0.25
    assert summary["achieved_gb_s"] == round(b3 / (0.25 * 1e6), 2)


def test_triton_sources_parse_and_zero_copy_gqa_contract():
    triton_dir = _ROOT / "triton_kernels"
    for py_file in sorted(triton_dir.glob("*.py")):
        ast.parse(py_file.read_text(), filename=str(py_file))

    # Ensure zero-copy enable_gqa=True is used instead of .expand(...).reshape(...)
    for rel in [
        "src/inference_kernels/reference.py",
        "benchmarks/bench_cuda_triton.py",
        "benchmarks/bench_metal.py",
    ]:
        src = (_ROOT / rel).read_text()
        assert "enable_gqa=" in src, f"Missing native enable_gqa=True in {rel}"
        assert ".expand(" not in src, f"Unexpected .expand() KV copy found in {rel}"


def test_verified_benchmark_json_and_csv_consistency():
    rdir = _ROOT / "benchmarks" / "results"
    cuda = json.loads((rdir / "nvidia_cuda_triton.json").read_text())
    metal = json.loads((rdir / "apple_m4_max_metal.json").read_text())

    # Headline verified roofline figures
    t4_k3_b1 = next(r for r in cuda["kernel3_w4a16_swiglu_gemv"] if r["label"] == "Llama3-8B MLP B=1")
    assert abs(t4_k3_b1["triton"]["pct_empirical_peak_bw"] - 100.27) < 0.05

    m4_k3_70b = next(r for r in metal["kernel3_w4a16_swiglu_gemv"] if r["label"] == "Llama3-70B MLP B=1")
    assert abs(m4_k3_70b["metal_gpu"]["achieved_gb_s"] - 394.82) < 0.05
    assert abs(m4_k3_70b["metal_gpu"]["pct_empirical_peak_bw"] - 102.42) < 0.05

    csv_path = rdir / "verified_benchmarks.csv"
    assert csv_path.exists()
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 28

    # Both hero SVG figures must exist and parse cleanly as strict XML
    for fig_name in ("roofline_bandwidth_ceiling.svg", "speedup_wall_vs_wall.svg"):
        fig_path = _ROOT / "docs" / "figures" / fig_name
        assert fig_path.exists(), f"Missing figure: {fig_path}"
        root_el = ET.fromstring(fig_path.read_text())
        assert root_el.tag.endswith("svg")


def test_metal_gqa_head_dim_guard():
    metal_src = (_ROOT / "src" / "inference_kernels" / "metal_backend.py").read_text()
    assert "assert D <= 256 and D % 4 == 0" in metal_src

    if not is_metal_available():
        return

    for bad_d in (66, 130, 320):
        q = np.zeros((1, 4, bad_d), dtype=np.float16)
        kc = np.zeros((1, 2, 8, bad_d), dtype=np.int8)
        vc = np.zeros((1, 2, 8, bad_d), dtype=np.int8)
        ks = np.ones((1, 2, 8), dtype=np.float32)
        vs = np.ones((1, 2, 8), dtype=np.float32)
        with pytest.raises(AssertionError):
            metal_gqa_decode_int8_kv(q, kc, vc, ks, vs)
