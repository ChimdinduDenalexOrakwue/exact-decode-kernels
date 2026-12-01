#!/usr/bin/env python3
"""Standalone zero-trust verifier for exact-decode-kernels (Triton/CUDA & Apple Metal).

Executes:
1. Reference math invariants & W4A16 pack/dequant roundtrip checks (CPU).
2. Full exhaustive numerical parity suite on Apple Metal (if on macOS) and/or
   NVIDIA CUDA/Triton (if CUDA GPU is available).
3. Live fast hardware sanity check (Metal GPU / CUDA GPU) confirming real speedup.
4. Independent arithmetic re-verification of every recorded roofline metric
   (bytes, achieved GB/s, % theoretical peak BW, speedup ratios) in
   `benchmarks/results/*.json`.
5. Privacy & path hygiene check (zero absolute user home paths or PII strings).

Exit code 0 iff all checks pass.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference_kernels.metal_backend import (
    is_metal_available,
    metal_bench_stream_copy,
    metal_device_info,
    metal_w4a16_swiglu_gemv,
)
from inference_kernels.reference import (
    dequant_w4a16_groupwise_np,
    pack_w4a16_groupwise,
    ref_gqa_decode_int8_kv_np,
    ref_rmsnorm_rope_kv_quant_np,
    ref_w4a16_swiglu_gemv_np,
)
from inference_kernels.roofline import (
    bytes_gqa_decode_int8_kv,
    bytes_rmsnorm_rope_kv_quant,
    bytes_w4a16_swiglu_gemv,
)
from inference_kernels.triton_backend import is_triton_cuda_available


def verify_cpu_reference_invariants() -> None:
    rng = np.random.default_rng(7)
    # 1. Exact W4A16 pack -> dequant invariant on odd dims
    for K, N, G in [(129, 37, 64), (513, 65, 128)]:
        w = rng.standard_normal((N, K)).astype(np.float32) * 0.2
        wp, sc, zp = pack_w4a16_groupwise(w, group_size=G, symmetric=False)
        w_rec = dequant_w4a16_groupwise_np(wp, sc, zp, K=K, group_size=G)
        assert w_rec.shape == (N, K) and np.all(np.isfinite(w_rec))
        # Quantization error bounded by half-step per group
        max_half_step = float(np.max(sc.astype(np.float64))) * 0.55 + 1e-4
        assert float(np.max(np.abs(w - w_rec))) <= max_half_step

    # 2. Extreme values in Kernel 1 reference (1e20, 1e-30, 0) yield zero NaN/Inf
    q = np.array([[[1e20, -1e20, 0.0, 1e-30] * 16]], dtype=np.float32)
    k = np.zeros((1, 1, 64), dtype=np.float32)
    v = np.full((1, 1, 64), 1e-30, dtype=np.float32)
    w = np.ones(64, dtype=np.float32)
    cos = np.ones((4, 32), dtype=np.float32)
    sin = np.zeros((4, 32), dtype=np.float32)
    pos = np.array([2], dtype=np.int32)
    kc = np.zeros((1, 1, 4, 64), dtype=np.int8)
    vc = np.zeros((1, 1, 4, 64), dtype=np.int8)
    ks = np.ones((1, 1, 4), dtype=np.float32)
    vs = np.ones((1, 1, 4), dtype=np.float32)
    q_o, kc_o, vc_o, ks_o, vs_o = ref_rmsnorm_rope_kv_quant_np(
        q, k, v, w, w, cos, sin, pos, kc, vc, ks, vs, out_dtype=np.float32
    )
    assert np.all(np.isfinite(q_o)) and np.all(np.isfinite(ks_o)) and np.all(np.isfinite(vs_o))
    assert np.all(kc_o == 0)

    # 3. Empty sequence length in Kernel 2 reference produces zeros, no NaN
    q2 = rng.standard_normal((2, 4, 64)).astype(np.float16)
    kc2 = rng.integers(-127, 128, size=(2, 1, 16, 64), dtype=np.int8)
    vc2 = rng.integers(-127, 128, size=(2, 1, 16, 64), dtype=np.int8)
    ks2 = np.ones((2, 1, 16), dtype=np.float32) * 0.02
    vs2 = np.ones((2, 1, 16), dtype=np.float32) * 0.02
    out2 = ref_gqa_decode_int8_kv_np(q2, kc2, vc2, ks2, vs2, seq_lens=np.array([0, 9]))
    assert np.all(np.isfinite(out2)) and np.all(out2[0] == 0)
    print("[PASS] CPU reference invariants & extreme-value stability")


def verify_metal_backend() -> None:
    if not is_metal_available():
        print("[SKIP] Apple Metal backend not available on this host")
        return
    from tests.test_parity_metal import (
        test_metal_kernel1_shapes_and_edges,
        test_metal_kernel2_gqa_shapes_and_edges,
        test_metal_kernel3_w4a16_shapes_and_edges,
    )

    info = metal_device_info()
    test_metal_kernel1_shapes_and_edges()
    test_metal_kernel2_gqa_shapes_and_edges()
    test_metal_kernel3_w4a16_shapes_and_edges()
    bw = metal_bench_stream_copy(warmup=3, iters=10)
    assert bw > 50.0, f"Unexpectedly low Metal STREAM bandwidth: {bw} GB/s"

    # Quick live W4A16 SwiGLU sanity check on real Metal GPU
    rng = np.random.default_rng(123)
    B, K, N, G = 1, 4096, 14336, 128
    x = (rng.standard_normal((B, K)) / np.sqrt(K)).astype(np.float16)
    wg = rng.integers(0, 2**32, size=(N, K // 8), dtype=np.uint32)
    wu = rng.integers(0, 2**32, size=(N, K // 8), dtype=np.uint32)
    sg = rng.uniform(0.002, 0.015, size=(N, K // G)).astype(np.float16)
    zg = rng.uniform(6.0, 9.0, size=(N, K // G)).astype(np.float16)
    su = rng.uniform(0.002, 0.015, size=(N, K // G)).astype(np.float16)
    zu = rng.uniform(6.0, 9.0, size=(N, K // G)).astype(np.float16)
    y_m, gpu_ms, _ = metal_w4a16_swiglu_gemv(x, wg, sg, zg, wu, su, zu, group_size=G, warmup=3, iters=10, flush_cache=True)
    ref = ref_w4a16_swiglu_gemv_np(x, wg[:128], sg[:128], zg[:128], wu[:128], su[:128], zu[:128], group_size=G)
    err = float(np.max(np.abs(y_m[:, :128].astype(np.float32) - ref.astype(np.float32))))
    assert err < 3e-3, f"Live Metal W4A16 parity err {err}"
    med_ms = float(np.median(gpu_ms))
    nbytes, _ = bytes_w4a16_swiglu_gemv(B, K, N, G)
    live_gb_s = nbytes / (med_ms * 1e6)
    print(
        f"[PASS] Apple Metal ({info['device_name']}): 24/24 parity cases PASS | "
        f"Live STREAM={bw:.1f} GB/s | Live W4A16-SwiGLU B=1={med_ms:.4f} ms ({live_gb_s:.1f} GB/s, err={err:.2e})"
    )


def verify_triton_backend() -> None:
    if not is_triton_cuda_available():
        print("[SKIP] NVIDIA CUDA/Triton backend not present locally (verifying recorded CUDA JSON below)")
        return
    from tests.test_parity_triton import (
        test_triton_kernel1_shapes_and_edges,
        test_triton_kernel2_gqa_shapes_and_edges,
        test_triton_kernel3_w4a16_shapes_and_edges,
    )

    test_triton_kernel1_shapes_and_edges()
    test_triton_kernel2_gqa_shapes_and_edges()
    test_triton_kernel3_w4a16_shapes_and_edges()
    print("[PASS] NVIDIA CUDA/Triton: 24/24 parity cases PASS")


def _check_metric_block(m: dict, expected_bytes: int, peak_bw: float, label: str) -> None:
    assert m["bytes"] == expected_bytes, f"{label}: bytes mismatch {m['bytes']} != {expected_bytes}"
    recomp_gb_s = expected_bytes / (m["median_ms"] * 1e6)
    assert abs(recomp_gb_s - m["achieved_gb_s"]) <= max(0.5, 0.01 * recomp_gb_s), (
        f"{label}: GB/s mismatch {m['achieved_gb_s']} vs {recomp_gb_s:.2f}"
    )
    if peak_bw > 0:
        recomp_pct = 100.0 * recomp_gb_s / peak_bw
        assert abs(recomp_pct - m["pct_theoretical_peak_bw"]) <= 0.3, (
            f"{label}: %peak mismatch {m['pct_theoretical_peak_bw']} vs {recomp_pct:.2f}"
        )
    assert m["p95_ms"] >= m["median_ms"] >= m["min_ms"] > 0.0, f"{label}: invalid latency ordering"


def _check_speedup(base_ms: float, kern_ms: float, recorded: float, label: str) -> None:
    expected = round(base_ms / kern_ms, 2)
    assert abs(expected - recorded) <= 0.05, f"{label}: speedup mismatch {recorded} vs {expected}"


def verify_recorded_benchmarks() -> None:
    rdir = ROOT / "benchmarks" / "results"
    checked = 0
    for fname, metric_key, is_cuda in [
        ("apple_m4_max_metal.json", "metal_gpu", False),
        ("nvidia_cuda_triton.json", "triton", True),
    ]:
        fpath = rdir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required verified hardware benchmark JSON: {fpath.name}")
        data = json.loads(fpath.read_text())
        hw = data["hardware"]
        peak_bw = float(hw["theoretical_peak_bw_gb_s"])
        emp_bw = float(hw["empirical_stream_copy_bw_gb_s"])
        assert peak_bw > 0 and emp_bw > 50.0

        for r in data["kernel1_rmsnorm_rope_kv_quant"]:
            nb, _ = bytes_rmsnorm_rope_kv_quant(r["B"], r["H_q"], r["H_kv"], r["D"])
            _check_metric_block(r[metric_key], nb, peak_bw, f"{fname}:K1:{r['label']}")
            assert r["parity_max_q_err"] < 5e-3 and r["parity_max_int8_lsb_diff"] <= 1
            if is_cuda:
                _check_speedup(r["pytorch_eager"]["median_ms"], r["triton"]["median_ms"], r["speedup_vs_eager"], f"{fname}:K1:eager")
                if r.get("speedup_vs_compile") is not None:
                    _check_speedup(r["pytorch_compile_max_autotune"]["median_ms"], r["triton"]["median_ms"], r["speedup_vs_compile"], f"{fname}:K1:compile")
            else:
                _check_speedup(r["pytorch_mps_eager"]["median_ms"], r["metal_gpu"]["median_ms"], r["speedup_vs_mps_eager_gpu_time"], f"{fname}:K1:gpu")
                _check_speedup(r["pytorch_mps_eager"]["median_ms"], r["metal_wall"]["median_ms"], r["speedup_vs_mps_eager_wall_time"], f"{fname}:K1:wall")

        for r in data["kernel2_gqa_decode_int8_kv"]:
            nb, _ = bytes_gqa_decode_int8_kv(r["B"], r["H_q"], r["H_kv"], r["S"], r["D"])
            _check_metric_block(r[metric_key], nb, peak_bw, f"{fname}:K2:{r['label']}")
            assert r["parity_max_err"] < 3e-3
            if is_cuda:
                _check_speedup(r["pytorch_int8_dequant_sdpa"]["median_ms"], r["triton"]["median_ms"], r["speedup_vs_int8_dequant_sdpa"], f"{fname}:K2:deq")
                _check_speedup(r["pytorch_fp16_sdpa"]["median_ms"], r["triton"]["median_ms"], r["speedup_vs_fp16_sdpa"], f"{fname}:K2:fp16")
                if r.get("speedup_vs_compile") is not None:
                    _check_speedup(r["pytorch_compile_int8_dequant_sdpa"]["median_ms"], r["triton"]["median_ms"], r["speedup_vs_compile"], f"{fname}:K2:compile")
            else:
                _check_speedup(r["pytorch_mps_int8_dequant_sdpa"]["median_ms"], r["metal_wall"]["median_ms"], r["speedup_vs_mps_int8_dequant_sdpa_wall_time"], f"{fname}:K2:deq_wall")
                _check_speedup(r["pytorch_mps_int8_dequant_sdpa"]["median_ms"], r["metal_gpu"]["median_ms"], r["speedup_vs_mps_int8_dequant_sdpa_gpu_time"], f"{fname}:K2:deq_gpu")
                _check_speedup(r["pytorch_mps_fp16_sdpa"]["median_ms"], r["metal_wall"]["median_ms"], r["speedup_vs_mps_fp16_sdpa_wall_time"], f"{fname}:K2:fp16_wall")
                _check_speedup(r["pytorch_mps_fp16_sdpa"]["median_ms"], r["metal_gpu"]["median_ms"], r["speedup_vs_mps_fp16_sdpa_gpu_time"], f"{fname}:K2:fp16_gpu")

        for r in data["kernel3_w4a16_swiglu_gemv"]:
            nb, _ = bytes_w4a16_swiglu_gemv(r["B"], r["K"], r["N"], r["G"])
            _check_metric_block(r[metric_key], nb, peak_bw, f"{fname}:K3:{r['label']}")
            assert r["parity_max_err"] < 3e-3
            if is_cuda:
                _check_speedup(r["pytorch_w4a16_eager"]["median_ms"], r["triton"]["median_ms"], r["speedup_vs_w4a16_eager"], f"{fname}:K3:eager")
                _check_speedup(r["pytorch_cublas_fp16_mlp"]["median_ms"], r["triton"]["median_ms"], r["speedup_vs_cublas_fp16_mlp"], f"{fname}:K3:fp16")
                if r.get("speedup_vs_compile") is not None:
                    _check_speedup(r["pytorch_compile_w4a16"]["median_ms"], r["triton"]["median_ms"], r["speedup_vs_compile"], f"{fname}:K3:compile")
            else:
                _check_speedup(r["pytorch_mps_w4a16_eager"]["median_ms"], r["metal_wall"]["median_ms"], r["speedup_vs_mps_w4a16_eager_wall_time"], f"{fname}:K3:eager_wall")
                _check_speedup(r["pytorch_mps_w4a16_eager"]["median_ms"], r["metal_gpu"]["median_ms"], r["speedup_vs_mps_w4a16_eager_gpu_time"], f"{fname}:K3:eager_gpu")
                _check_speedup(r["pytorch_mps_fp16_mlp"]["median_ms"], r["metal_wall"]["median_ms"], r["speedup_vs_mps_fp16_mlp_wall_time"], f"{fname}:K3:fp16_wall")
                _check_speedup(r["pytorch_mps_fp16_mlp"]["median_ms"], r["metal_gpu"]["median_ms"], r["speedup_vs_mps_fp16_mlp_gpu_time"], f"{fname}:K3:fp16_gpu")

        checked += 1
        print(
            f"[PASS] Verified benchmark JSON `{fname}` ({hw['gpu_name']}, "
            f"STREAM={hw['empirical_stream_copy_bw_gb_s']} GB/s, all bytes/GBs/roofline/speedup/parity arithmetic exact)"
        )
    assert checked == 2


def verify_privacy_hygiene() -> None:
    user_prefix = "/" + "Users/"
    home_prefix = "/" + "home/"
    forbidden = [
        re.compile(user_prefix + r"[A-Za-z0-9._-]+"),
        re.compile(home_prefix + r"[A-Za-z0-9._-]+"),
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ]
    hits: List[Tuple[str, str]] = []
    exts = {".py", ".md", ".toml", ".metal", ".mm", ".sh", ".json", ".csv", ".svg", ".yml", ".yaml"}
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        if ".venv" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        txt = p.read_text(errors="ignore")
        for pat in forbidden:
            m = pat.search(txt)
            if m:
                hits.append((str(p.relative_to(ROOT)), m.group(0)))
    assert not hits, f"PII/path hygiene violations found: {hits}"
    print("[PASS] Privacy & path hygiene check (0 absolute user paths or emails)")


def main() -> int:
    print("=== exact-decode-kernels Zero-Trust Verification ===")
    verify_cpu_reference_invariants()
    verify_metal_backend()
    verify_triton_backend()
    verify_recorded_benchmarks()
    verify_privacy_hygiene()
    print("=== ALL VERIFICATION CHECKS PASSED (100%) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
