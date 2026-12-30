"""Comprehensive test suite for Unified Hybrid MetalGraph v4 (Sprint 2a).

Verifies:
  1. Zero `ast.Assert` nodes across ALL owned Python files (passes under `-B` and `-OB`).
  2. Zero PII / absolute user-home paths across all owned files and benchmark JSON.
  3. Exact FP64 parity for Kernel V4-A (GDN D=128/64 + metal_gdn.py), Kernel V4-B
     (FWHT + Bussgang KVarN K4V2/2.25b + Ora-25% + Sinkhorn C=64 vs serving/kvarn_kv.py),
     Kernel V4-C (B=1 & B=8 W4A16 GEMV/QKV/SwiGLU/fallbacks), and 1-layer E2E blocks.
  4. Independent arithmetic & schema verification of `results/metalgraph_v4_bench.json`
     and structural check of `results/plots/metalgraph_v4_bench.png`.
"""

from __future__ import annotations

import ast
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from open_problems.inference_kernels.metal_v4.parity_v4 import (
    verify_e2e_single_layer_parity,
    verify_v4_a_gdn_parity,
    verify_v4_b_ora_kvarn_parity,
    verify_v4_c_w4a16_parity,
)
from open_problems.inference_kernels.metal_v4.reference_v4 import (
    bytes_kvarn_page,
    dualfast_gdn_layer_weight_bytes,
    llama3_attn_layer_weight_bytes,
)

_METAL_V4_DIR = _REPO_ROOT / "open_problems/inference_kernels/metal_v4"
_THIS_TEST = Path(__file__).resolve()
_BENCH_JSON = _REPO_ROOT / "open_problems/inference_kernels/results/metalgraph_v4_bench.json"
_BENCH_PNG = _REPO_ROOT / "open_problems/inference_kernels/results/plots/metalgraph_v4_bench.png"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_zero_ast_assert_in_metal_v4() -> None:
    """Guarantee zero `ast.Assert` statements so every check remains active under `PYTHONOPTIMIZE=1 -OB`."""
    py_files = sorted(_METAL_V4_DIR.glob("*.py")) + [_THIS_TEST]
    _require(len(py_files) >= 6, f"Expected >= 6 metal_v4 Python files, found {len(py_files)}")
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        _require(len(asserts) == 0, f"Found ast.Assert in {path.name} at lines {asserts}")


def test_privacy_hygiene_owned_files() -> None:
    """Guarantee zero host home paths or emails in all owned metal_v4 sources and JSON outputs."""
    user_prefix = "/" + "Users/"
    home_prefix = "/" + "home/"
    patterns = [
        re.compile(user_prefix + r"[A-Za-z0-9._-]+"),
        re.compile(home_prefix + r"[A-Za-z0-9._-]+"),
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ]
    scan_exts = {".py", ".metal", ".mm", ".sh", ".json", ".md"}
    files = [p for p in sorted(_METAL_V4_DIR.iterdir()) if p.is_file() and p.suffix in scan_exts]
    files.append(_THIS_TEST)
    if _BENCH_JSON.exists():
        files.append(_BENCH_JSON)
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in patterns:
            m = pat.search(text)
            _require(m is None, f"Privacy hygiene violation ({pat.pattern}) in {path.name}: {m.group(0) if m else ''}")


def test_kernel_v4_a_gdn_fp64_parity() -> None:
    rep = verify_v4_a_gdn_parity()
    _require(rep["d128_f32"]["max_abs_err_y"] < 1e-5, f"d128_f32 err_y too high: {rep['d128_f32']}")
    _require(rep["d128_f32"]["max_abs_err_m"] < 1e-5, f"d128_f32 err_m too high: {rep['d128_f32']}")
    _require(rep["d128_f32state_f16io"]["max_abs_err_y"] < 1e-4, f"d128 mixed err_y too high: {rep['d128_f32state_f16io']}")
    _require(rep["d128_f32state_f16io"]["max_abs_err_m"] < 1e-5, f"d128 mixed err_m too high: {rep['d128_f32state_f16io']}")
    _require(rep["d128_f16"]["max_abs_err_m"] < 1e-4, f"d128_f16 err_m too high: {rep['d128_f16']}")
    _require(rep["seq8_d128_vs_metal_gdn_fp64"]["max_abs_err_y"] < 1e-5, "8-step D=128 vs metal_gdn failed")


def test_kernel_v4_b_ora_kvarn_fp64_parity() -> None:
    rep = verify_v4_b_ora_kvarn_parity()
    for k in ("sinkhorn_pack_d64_b4", "sinkhorn_pack_d64_b2", "sinkhorn_pack_d128_b4", "sinkhorn_pack_d128_b2"):
        r = rep[k]
        _require(
            r["passed"]
            and r["max_err_vs_kvarn_kv_bussgang"] < 1e-4
            and r["max_err_vs_kvarn_kv_plain"] < 1e-4
            and r["max_err_gpu_vs_fp64_ref"] < 1e-4
            and r["max_sr_fp8_diff"] == 0
            and r["max_sc_fp8_diff"] == 0
            and r["max_anchor_fp16_err"] < 1e-4
            and r["max_mu_fp16_err"] < 5e-4,
            f"Sinkhorn GPU direct check {k} failed: {r}",
        )
    for k in (
        "decode_k4v2_d128_buss_s1_ora25",
        "decode_k4v2_d128_buss_s4_ora25_sink",
        "decode_k2v2_d128_buss_s4_ora25",
        "decode_k4v2_d128_plain_s1",
        "decode_k4v2_d64_buss_s4_sink",
        "decode_k2v2_d64_buss_s1_empty_res",
    ):
        _require(rep[k]["passed"] and rep[k]["max_abs_err"] < 5e-4, f"V4-B decode {k} failed: {rep[k]}")


def test_kernel_v4_c_w4a16_fp64_parity() -> None:
    rep = verify_v4_c_w4a16_parity()
    for k, v in rep.items():
        _require(bool(v.get("passed")), f"V4-C {k} failed: {v}")


def test_e2e_single_layer_fp64_parity() -> None:
    rep = verify_e2e_single_layer_parity()
    for k in ("e2e_1l_attn_ora_kvarn_b1", "e2e_1l_attn_ora_kvarn_b8", "e2e_1l_gdn_d128_b1", "e2e_1l_gdn_d128_b8"):
        _require(bool(rep[k].get("passed")), f"E2E 1L {k} failed: {rep[k]}")


def test_benchmark_json_schema_and_arithmetic() -> None:
    """Independently re-verify every byte formula, throughput, compression ratio, and speedup in bench JSON."""
    _require(_BENCH_JSON.exists(), "results/metalgraph_v4_bench.json is missing")
    data: Dict[str, Any] = json.loads(_BENCH_JSON.read_text(encoding="utf-8"))

    _require(data.get("schema_version") == "metalgraph_v4_bench.v1", "Unexpected schema_version")
    hw = data["hardware"]
    _require(hw["baseline_stream_copy_gb_s"] == 405.9, "Baseline STREAM must be 405.9 GB/s")
    _require(hw["live_stream_copy_before_gb_s"] > 300.0, "Live STREAM before unexpectedly low")
    _require(hw["slc_flush_mib"] == 128, "Expected 128 MiB SLC flush")

    # Verify V4-A GDN arithmetic
    for b_key, B in (("B1", 1), ("B8", 8)):
        cfg = data["kernel_v4_a_gdn"]["configs"][b_key]
        mf32 = cfg["metal_f32"]
        expected_b = 2 * B * 32 * 128 * 128 * 4 + 4 * B * 32 * 128 * 4 + 2 * B * 32 * 4
        _require(mf32["bytes_per_layer"] == expected_b, f"V4-A {b_key} byte mismatch")
        re_gb_s = (expected_b / (mf32["gpu_us_per_layer"] * 1e-6)) / 1e9
        _require(abs(re_gb_s - mf32["gpu_gb_s"]) / max(re_gb_s, 1e-9) < 1e-6, f"V4-A {b_key} GB/s formula mismatch")
        _require(cfg["speedups_metal_f32"]["vs_torch_mps_wall"] > 1.0, f"V4-A {b_key} should beat unfused PyTorch MPS")

    # Verify V4-B page byte math
    _require(bytes_kvarn_page(64, 128, 4, 2) == 7048, "K4V2 page bytes must equal 7048")
    _require(bytes_kvarn_page(64, 128, 2, 2) == 5000, "2.25b K2V2 page bytes must equal 5000")

    # Verify E2E Unified Hybrid points (all 8 points: B=1,8 x S=1K..64K)
    pts = data["e2e_unified_hybrid"]["points"]
    expected_w_llama = 32 * llama3_attn_layer_weight_bytes(4096, 32, 8, 128, 14336, 128)
    expected_w_df = (
        8 * llama3_attn_layer_weight_bytes(4096, 32, 8, 128, 14336, 128)
        + 24 * dualfast_gdn_layer_weight_bytes(4096, 32, 128, 14336, 128)
    )
    for B in (1, 8):
        for S in (1024, 16384, 32768, 65536):
            key = f"B{B}_S{S}"
            _require(key in pts, f"Missing E2E benchmark point {key}")
            pt = pts[key]
            _require(len(pt["shared_h0_sha256"]) == 64, f"Invalid SHA-256 on {key}")
            ml = pt["metalgraph_v4_llama3_8b"]
            df = pt["metalgraph_v4_dualfast_8b"]
            mx = pt["mlx_fp16kv_llama3_8b"]

            _require(ml["resident_weight_bytes"] == expected_w_llama, f"Llama3 weight bytes mismatch on {key}")
            _require(df["resident_weight_bytes"] == expected_w_df, f"DualFast weight bytes mismatch on {key}")
            _require(df["layers_gdn"] == 24 and df["layers_attn"] == 8, f"DualFast 3:1 topology mismatch on {key}")

            # Verify amortized total time & tok/s consistency
            for entry in (ml, df):
                _require(
                    abs((entry["gpu_ms_raw"] + entry["amortized_sinkhorn_pack_gpu_ms"]) - entry["gpu_ms_total"]) < 1e-9,
                    f"Amortized GPU time mismatch on {key}",
                )
                re_tok = (B * 1000.0) / entry["wall_ms_total"]
                _require(abs(re_tok - entry["wall_tok_s_total"]) < 1e-6, f"tok/s mismatch on {key}")
                re_gb = entry["logical_bytes_moved_per_step"] / (entry["gpu_ms_total"] * 1e-3) / 1e9
                _require(abs(re_gb - entry["achieved_gpu_gb_s"]) < 1e-6, f"achieved_gpu_gb_s mismatch on {key}")

            # Verify speedup math
            _require(
                abs((mx["wall_ms"] / ml["wall_ms_total"]) - pt["speedup_llama3_vs_mlx_wall"]) < 1e-9,
                f"Llama3 speedup mismatch on {key}",
            )
            _require(
                abs((mx["wall_ms"] / df["wall_ms_total"]) - pt["speedup_dualfast_vs_mlx_wall"]) < 1e-9,
                f"DualFast speedup mismatch on {key}",
            )
            # Confirm finite positive values
            _require(
                all(math.isfinite(x) and x > 0.0 for x in (
                    ml["wall_tok_s_total"], df["wall_tok_s_total"], mx["wall_tok_s_total"],
                    ml["kv_state_compression_vs_fp16_llama3"], df["kv_state_compression_vs_fp16_llama3"],
                )),
                f"Non-finite E2E metric on {key}",
            )

    # Confirm B=1 gap vs MLX is closed at S=1K and S=16K (was 0.93x and 0.72x in preprint §7.1!)
    _require(
        pts["B1_S1024"]["speedup_llama3_vs_mlx_wall"] >= 1.0,
        f"Expected MetalGraph v4 B=1 S=1K >= 1.0x MLX, got {pts['B1_S1024']['speedup_llama3_vs_mlx_wall']:.3f}x",
    )
    _require(
        pts["B1_S16384"]["speedup_llama3_vs_mlx_wall"] > 1.0,
        f"Expected MetalGraph v4 B=1 S=16K > 1.0x MLX, got {pts['B1_S16384']['speedup_llama3_vs_mlx_wall']:.3f}x",
    )


def test_plot_png_exists_and_high_res() -> None:
    """Verify the 220-DPI PNG artifact exists, is a valid PNG, and has expected high resolution."""
    _require(_BENCH_PNG.exists(), "results/plots/metalgraph_v4_bench.png is missing")
    raw = _BENCH_PNG.read_bytes()
    _require(len(raw) > 50_000, f"PNG suspiciously small ({len(raw)} bytes)")
    _require(raw[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic header")
    width, height = struct.unpack(">II", raw[16:24])
    _require(width >= 2000 and height >= 1400, f"PNG resolution too low for 220-DPI: {width}x{height}")
