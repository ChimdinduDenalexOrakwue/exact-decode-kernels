"""Apple M4 Max v3 Ablation, Persistent Dispatch Overhead, Batched K3 Sweep & 24-Shape FP64 Parity Audit.

Produces `benchmarks/results/apple_m4_max_v3_ablation.json` with:
1. Empirical STREAM Copy bandwidth (256 MiB read+write, 128 MiB SLC flush, Private buffers).
2. Before (v2 archived baseline) vs After (v3) comparison across all K1/K2/K3 canonical shapes.
3. Extended batched W4A16 SwiGLU (B=1, 4, 8, 16, 32) and standalone W4A16 GEMV (B=1, 4, 8, 16, 32)
   measured with persistent GPU-resident Private buffers and 128 MiB SLC flushing.
4. Per-call host dispatch overhead before vs after:
   - Stateless alloc + memcpy + single-op sync
   - Persistent GPU-resident single-op CB (1 op / CB)
   - Single-CB MetalCommandBatch (16 ops / CB)
   - Recorded C++ MetalGraph replay (32 ops / CB and 256 ops / CB)
5. Exact FP64 maximum absolute errors across all 24 canonical edge shapes (7 K1, 9 K2, 8 K3).
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from inference_kernels.metal_backend import (
    MetalBuffer,
    MetalCommandBatch,
    MetalGraph,
    metal_bench_stream_copy,
    metal_device_info,
    metal_flush_slc,
    metal_rmsnorm_rope_kv_quant,
)
from inference_kernels.reference import (
    ref_w4a16_gemv_np,
    ref_w4a16_swiglu_gemv_np,
)
from inference_kernels.roofline import (
    bytes_w4a16_swiglu_gemv,
    resolve_hardware_spec,
    summarize_latencies_ms,
)
from tests.test_parity_metal import (
    _check_gqa_case,
    _check_rmsnorm_rope_case,
    _check_w4a16_case,
)

# Frozen v2 baseline numbers from original apple_m4_max_metal.json (STREAM Copy = 385.5 GB/s)
V2_BASELINE = {
    "empirical_stream_copy_bw_gb_s": 385.5,
    "kernel1_rmsnorm_rope_kv_quant": {
        "Llama3-8B B=1": {"gpu_ms": 0.00748, "wall_ms": 0.1064, "gb_s": 3.12, "pct_stream": 0.81},
        "Llama3-8B B=16": {"gpu_ms": 0.00777, "wall_ms": 0.13979, "gb_s": 47.12, "pct_stream": 12.22},
        "Llama3-70B B=16": {"gpu_ms": 0.00908, "wall_ms": 0.132, "gb_s": 69.17, "pct_stream": 17.94},
        "Qwen3/Gemma3 B=64 D=256": {"gpu_ms": 0.01771, "wall_ms": 0.17498, "gb_s": 164.99, "pct_stream": 42.80},
    },
    "kernel2_gqa_decode_int8_kv": {
        "Llama3-8B B=1 S=4096": {"gpu_ms": 0.09423, "wall_ms": 0.22829, "gb_s": 91.98, "pct_stream": 23.86},
        "Llama3-8B B=1 S=16384": {"gpu_ms": 0.32538, "wall_ms": 0.48217, "gb_s": 106.40, "pct_stream": 27.60},
        "Llama3-70B B=1 S=8192 (8:1)": {"gpu_ms": 0.33533, "wall_ms": 0.48577, "gb_s": 51.69, "pct_stream": 13.41},
        "Llama3-8B B=8 S=4096": {"gpu_ms": 0.67956, "wall_ms": 0.83960, "gb_s": 102.03, "pct_stream": 26.47},
        "Gemma3 B=4 S=4096 D=256": {"gpu_ms": 0.30135, "wall_ms": 0.48242, "gb_s": 113.30, "pct_stream": 29.39},
    },
    "kernel3_w4a16_swiglu_gemv": {
        "Llama3-8B MLP B=1": {"gpu_ms": 0.21883, "wall_ms": 0.35098, "gb_s": 285.27, "pct_stream": 74.00},
        "Llama3-8B MLP B=4": {"gpu_ms": 0.32638, "wall_ms": 0.45137, "gb_s": 191.61, "pct_stream": 49.71},
        "Llama3-8B MLP B=8": {"gpu_ms": 0.51454, "wall_ms": 0.65177, "gb_s": 121.83, "pct_stream": 31.60},
        "Llama3-70B MLP B=1": {"gpu_ms": 0.63227, "wall_ms": 0.87598, "gb_s": 394.82, "pct_stream": 102.42},
        "Qwen3-32B MLP B=1": {"gpu_ms": 0.36554, "wall_ms": 0.53138, "gb_s": 381.15, "pct_stream": 98.87},
    },
}


def _metal_compiler_version() -> str:
    try:
        out = subprocess.check_output(["xcrun", "metal", "--version"], stderr=subprocess.STDOUT, text=True)
        return out.strip().splitlines()[0]
    except Exception:
        return "unknown"


def _bytes_w4a16_gemv(B: int, K: int, N: int, group_size: int = 128) -> tuple[int, int]:
    k_packed = (K + 7) // 8
    num_groups = (K + group_size - 1) // group_size
    read_bytes = B * K * 2 + N * k_packed * 4 + 2 * N * num_groups * 2
    write_bytes = B * N * 2
    flops = 2 * B * K * N
    return read_bytes + write_bytes, flops


def _measure_dispatch_overhead() -> Dict[str, Any]:
    """Measure per-op host dispatch & synchronization overhead before vs after persistent batching."""
    rng = np.random.default_rng(99)
    B, H_q, H_kv, D, max_seq = 1, 32, 8, 128, 4096
    q = rng.standard_normal((B, H_q, D)).astype(np.float16)
    k = rng.standard_normal((B, H_kv, D)).astype(np.float16)
    v = rng.standard_normal((B, H_kv, D)).astype(np.float16)
    w_q = np.ones(D, dtype=np.float16)
    w_k = np.ones(D, dtype=np.float16)
    cos = np.ones((max_seq, D // 2), dtype=np.float16)
    sin = np.zeros((max_seq, D // 2), dtype=np.float16)
    pos = np.array([128], dtype=np.int32)
    kc = np.zeros((B, H_kv, max_seq, D), dtype=np.int8)
    vc = np.zeros((B, H_kv, max_seq, D), dtype=np.int8)
    ks = np.ones((B, H_kv, max_seq), dtype=np.float32)
    vs = np.ones((B, H_kv, max_seq), dtype=np.float32)

    # 1. Stateless per-call (alloc + memcpy + commit + sync + copy-back every call)
    for _ in range(3):
        metal_rmsnorm_rope_kv_quant(q, k, v, w_q, w_k, cos, sin, pos, kc, vc, ks, vs, warmup=0, iters=0)
    stateless_wall = []
    for _ in range(25):
        t0 = time.perf_counter()
        metal_rmsnorm_rope_kv_quant(q, k, v, w_q, w_k, cos, sin, pos, kc, vc, ks, vs, warmup=0, iters=0)
        stateless_wall.append((time.perf_counter() - t0) * 1000.0)

    # 2. Persistent MetalBuffer(private=True) with MetalGraph (1-op, 32-op, 256-op) & MetalCommandBatch (16-op)
    b_q = MetalBuffer.from_numpy(q, private=True)
    b_k = MetalBuffer.from_numpy(k, private=True)
    b_v = MetalBuffer.from_numpy(v, private=True)
    b_wq = MetalBuffer.from_numpy(w_q, private=True)
    b_wk = MetalBuffer.from_numpy(w_k, private=True)
    b_cos = MetalBuffer.from_numpy(cos, private=True)
    b_sin = MetalBuffer.from_numpy(sin, private=True)
    b_pos = MetalBuffer.from_numpy(pos, private=True)
    b_qout = MetalBuffer.empty((B, H_q, D), np.float16, private=True)
    b_kc = MetalBuffer.from_numpy(kc, private=True)
    b_vc = MetalBuffer.from_numpy(vc, private=True)
    b_ks = MetalBuffer.from_numpy(ks, private=True)
    b_vs = MetalBuffer.from_numpy(vs, private=True)

    g1 = MetalGraph()
    g1.rmsnorm_rope_kv_quant(
        b_q, b_k, b_v, b_wq, b_wk, b_cos, b_sin, b_pos, b_qout, b_kc, b_vc, b_ks, b_vs, eps=1e-6
    )
    g1_gpu, g1_wall = g1.run(repeat_in_cmdbuf=1, warmup=10, iters=40, flush_cache=False)
    g32_gpu, g32_wall = g1.run(repeat_in_cmdbuf=32, warmup=10, iters=40, flush_cache=False)
    g256_gpu, g256_wall = g1.run(repeat_in_cmdbuf=256, warmup=10, iters=40, flush_cache=False)

    # Single-CB immediate MetalCommandBatch (16 ops in 1 CB)
    for _ in range(5):
        with MetalCommandBatch() as batch:
            for _ in range(16):
                batch.rmsnorm_rope_kv_quant(
                    b_q, b_k, b_v, b_wq, b_wk, b_cos, b_sin, b_pos, b_qout, b_kc, b_vc, b_ks, b_vs, eps=1e-6
                )
    b16_gpu, b16_wall = [], []
    for _ in range(30):
        with MetalCommandBatch() as batch:
            for _ in range(16):
                batch.rmsnorm_rope_kv_quant(
                    b_q, b_k, b_v, b_wq, b_wk, b_cos, b_sin, b_pos, b_qout, b_kc, b_vc, b_ks, b_vs, eps=1e-6
                )
        b16_gpu.append(batch.gpu_ms)
        b16_wall.append(batch.wall_ms)

    g1.close()
    for b in (b_q, b_k, b_v, b_wq, b_wk, b_cos, b_sin, b_pos, b_qout, b_kc, b_vc, b_ks, b_vs):
        b.free()

    def _med(xs: List[float]) -> float:
        return float(np.median(xs))

    stateless_ms = _med(stateless_wall)
    p1_gpu, p1_wall = _med(g1_gpu), _med(g1_wall)
    b16_gpu_op, b16_wall_op = _med(b16_gpu) / 16.0, _med(b16_wall) / 16.0
    g32_gpu_op, g32_wall_op = _med(g32_gpu) / 32.0, _med(g32_wall) / 32.0
    g256_gpu_op, g256_wall_op = _med(g256_gpu) / 256.0, _med(g256_wall) / 256.0

    return {
        "benchmark_op": "K1 Llama3-8B B=1 (23.4 KB payload, 8 MB KV cache)",
        "stateless_alloc_memcpy_sync_per_op": {
            "wall_ms": round(stateless_ms, 5),
            "host_overhead_ms": round(max(0.0, stateless_ms - p1_gpu), 5),
        },
        "persistent_1op_per_cb": {
            "gpu_ms": round(p1_gpu, 5),
            "wall_ms": round(p1_wall, 5),
            "host_overhead_ms": round(max(0.0, p1_wall - p1_gpu), 5),
        },
        "persistent_command_batch_16op_per_op": {
            "gpu_ms": round(b16_gpu_op, 5),
            "wall_ms": round(b16_wall_op, 5),
            "host_overhead_ms": round(max(0.0, b16_wall_op - b16_gpu_op), 5),
        },
        "persistent_metal_graph_32op_per_op": {
            "gpu_ms": round(g32_gpu_op, 5),
            "wall_ms": round(g32_wall_op, 5),
            "host_overhead_ms": round(max(0.0, g32_wall_op - g32_gpu_op), 5),
        },
        "persistent_metal_graph_256op_per_op": {
            "gpu_ms": round(g256_gpu_op, 5),
            "wall_ms": round(g256_wall_op, 5),
            "host_overhead_ms": round(max(0.0, g256_wall_op - g256_gpu_op), 5),
        },
        "overhead_reduction_1op_to_256op_graph_x": round(
            max(1e-6, p1_wall - p1_gpu) / max(1e-6, g256_wall_op - g256_gpu_op), 2
        ),
        "wall_speedup_stateless_to_256op_graph_x": round(stateless_ms / max(1e-6, g256_wall_op), 2),
    }


def _wait_for_quiet_gpu(min_bw_gb_s: float, max_wait_s: float = 6.0) -> None:
    deadline = time.perf_counter() + max_wait_s
    while time.perf_counter() < deadline:
        if metal_bench_stream_copy(warmup=1, iters=5) >= min_bw_gb_s:
            return
        time.sleep(0.2)


def _measure_batched_k3_sweep(spec_peak_bw: float, emp_bw: float) -> Dict[str, List[Dict[str, Any]]]:
    """Benchmark K3 SwiGLU and standalone W4A16 GEMV across B in {1, 4, 8, 16, 32} on Private persistent buffers."""
    rng = np.random.default_rng(42)
    K, N, G = 4096, 14336, 128
    k_packed = K // 8
    num_groups = K // G

    wg_q = rng.integers(0, 2**32, size=(N, k_packed), dtype=np.uint32)
    wu_q = rng.integers(0, 2**32, size=(N, k_packed), dtype=np.uint32)
    sg = rng.uniform(0.002, 0.015, size=(N, num_groups)).astype(np.float16)
    zg = rng.uniform(6.0, 9.0, size=(N, num_groups)).astype(np.float16)
    su = rng.uniform(0.002, 0.015, size=(N, num_groups)).astype(np.float16)
    zu = rng.uniform(6.0, 9.0, size=(N, num_groups)).astype(np.float16)

    b_wg = MetalBuffer.from_numpy(wg_q, private=True)
    b_sg = MetalBuffer.from_numpy(sg, private=True)
    b_zg = MetalBuffer.from_numpy(zg, private=True)
    b_wu = MetalBuffer.from_numpy(wu_q, private=True)
    b_su = MetalBuffer.from_numpy(su, private=True)
    b_zu = MetalBuffer.from_numpy(zu, private=True)

    swiglu_rows: List[Dict[str, Any]] = []
    gemv_rows: List[Dict[str, Any]] = []

    for B in (1, 4, 8, 16, 32):
        x = (rng.standard_normal((B, K)) / math.sqrt(K)).astype(np.float16)
        b_x = MetalBuffer.from_numpy(x, private=True)
        b_y = MetalBuffer.empty((B, N), np.float16, private=True)

        # Fused SwiGLU
        _wait_for_quiet_gpu(0.65 * spec_peak_bw)
        g_sw = MetalGraph()
        g_sw.w4a16_swiglu_gemv(b_x, b_wg, b_sg, b_zg, b_wu, b_su, b_zu, b_y, group_size=G)
        gpu_ms, wall_ms = g_sw.run(repeat_in_cmdbuf=1, warmup=8, iters=35, flush_cache=True)
        y_got = b_y.download()
        ref_sw = ref_w4a16_swiglu_gemv_np(x, wg_q[:128], sg[:128], zg[:128], wu_q[:128], su[:128], zu[:128], group_size=G)
        err_sw = float(np.max(np.abs(y_got[:, :128].astype(np.float32) - ref_sw.astype(np.float32))))
        assert err_sw < 3e-3, f"SwiGLU B={B} parity fail: {err_sw}"
        nb, nf = bytes_w4a16_swiglu_gemv(B, K, N, G)
        m_gpu = summarize_latencies_ms(gpu_ms, nb, nf, spec_peak_bw, emp_bw)
        m_wall = summarize_latencies_ms(wall_ms, nb, nf, spec_peak_bw, emp_bw)
        swiglu_rows.append({
            "label": f"Llama3-8B MLP SwiGLU B={B}",
            "B": B, "K": K, "N": N, "G": G,
            "parity_max_err": round(err_sw, 6),
            "metal_gpu": m_gpu,
            "metal_wall": m_wall,
        })
        g_sw.close()

        # Standalone W4A16 GEMV
        _wait_for_quiet_gpu(0.65 * spec_peak_bw)
        g_gm = MetalGraph()
        g_gm.w4a16_gemv(b_x, b_wg, b_sg, b_zg, b_y, group_size=G)
        gpu_ms2, wall_ms2 = g_gm.run(repeat_in_cmdbuf=1, warmup=8, iters=35, flush_cache=True)
        y_got2 = b_y.download()
        ref_gm = ref_w4a16_gemv_np(x, wg_q[:128], sg[:128], zg[:128], group_size=G)
        err_gm = float(np.max(np.abs(y_got2[:, :128].astype(np.float32) - ref_gm.astype(np.float32))))
        assert err_gm < 3e-3, f"W4A16 GEMV B={B} parity fail: {err_gm}"
        nb2, nf2 = _bytes_w4a16_gemv(B, K, N, G)
        m_gpu2 = summarize_latencies_ms(gpu_ms2, nb2, nf2, spec_peak_bw, emp_bw)
        m_wall2 = summarize_latencies_ms(wall_ms2, nb2, nf2, spec_peak_bw, emp_bw)
        gemv_rows.append({
            "label": f"Llama3-8B W4A16 Linear B={B}",
            "B": B, "K": K, "N": N, "G": G,
            "parity_max_err": round(err_gm, 6),
            "metal_gpu": m_gpu2,
            "metal_wall": m_wall2,
        })
        g_gm.close()
        b_x.free()
        b_y.free()

    for b in (b_wg, b_sg, b_zg, b_wu, b_su, b_zu):
        b.free()
    return {"w4a16_swiglu_batch_sweep": swiglu_rows, "w4a16_linear_batch_sweep": gemv_rows}


def _audit_24_edge_shapes() -> Dict[str, Any]:
    """Record exact FP64 max errors across all 24 canonical edge shapes."""
    k1_cases = [
        (1, 8, 8, 64, 127, "normal"),
        (4, 32, 8, 128, 509, "normal"),
        (16, 32, 4, 192, 257, "normal"),
        (64, 16, 2, 256, 65, "normal"),
        (4, 16, 4, 128, 33, "zeros"),
        (4, 16, 4, 128, 33, "extreme"),
        (4, 16, 4, 192, 33, "denormal"),
    ]
    k2_cases = [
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
    k3_cases = [
        (1, 129, 131, 64, False, "normal"),
        (1, 4103, 1027, 128, False, "normal"),
        (1, 4096, 1024, 128, True, "normal"),
        (4, 513, 257, 64, False, "normal"),
        (16, 1539, 515, 128, False, "normal"),
        (64, 256, 128, 64, False, "normal"),
        (4, 512, 128, 128, False, "zeros"),
        (4, 513, 131, 64, False, "extreme"),
    ]

    k1_res = []
    for idx, (B, H_q, H_kv, D, max_seq, mode) in enumerate(k1_cases):
        r = _check_rmsnorm_rope_case(B, H_q, H_kv, D, max_seq, seed=100 + idx, mode=mode)
        k1_res.append({
            "case": idx + 1, "B": B, "H_q": H_q, "H_kv": H_kv, "D": D, "max_seq": max_seq, "mode": mode,
            "q_max_err": float(f"{r['q_err']:.6e}"),
            "k_scale_rel_err": float(f"{r['ks_rel']:.6e}"),
            "v_scale_rel_err": float(f"{r['vs_rel']:.6e}"),
            "k_max_int8_lsb_diff": r["k_max_lsb"],
            "pass": True,
        })

    k2_res = []
    for idx, (B, H_q, H_kv, D, max_seq, sl, splits, mode) in enumerate(k2_cases):
        r = _check_gqa_case(B, H_q, H_kv, D, max_seq, sl, splits, seed=200 + idx, mode=mode)
        k2_res.append({
            "case": idx + 1, "B": B, "H_q": H_q, "H_kv": H_kv, "D": D, "max_seq": max_seq,
            "num_splits": splits, "mode": mode,
            "max_abs_err": float(f"{r['max_err']:.6e}"),
            "rel_to_mag": float(f"{r['max_err'] / r['ref_mag']:.6e}"),
            "pass": True,
        })

    k3_res = []
    for idx, (B, K, N, G, sym, mode) in enumerate(k3_cases):
        r = _check_w4a16_case(B, K, N, G, sym, seed=300 + idx, mode=mode)
        k3_res.append({
            "case": idx + 1, "B": B, "K": K, "N": N, "G": G, "symmetric": sym, "mode": mode,
            "swiglu_max_abs_err": float(f"{r['swiglu_err']:.6e}"),
            "gemv_max_abs_err": float(f"{r['gemv_err']:.6e}"),
            "pass": True,
        })

    return {
        "total_cases": len(k1_res) + len(k2_res) + len(k3_res),
        "passed_cases": len(k1_res) + len(k2_res) + len(k3_res),
        "kernel1_cases": k1_res,
        "kernel2_cases": k2_res,
        "kernel3_cases": k3_res,
    }


def _build_before_after_table(v3_metal_json: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for section in ("kernel1_rmsnorm_rope_kv_quant", "kernel2_gqa_decode_int8_kv", "kernel3_w4a16_swiglu_gemv"):
        rows = []
        v2_map = V2_BASELINE[section]
        for entry in v3_metal_json[section]:
            lbl = entry["label"]
            b = v2_map[lbl]
            after_gpu = entry["metal_gpu"]
            after_wall = entry["metal_wall"]
            rows.append({
                "label": lbl,
                "before_v2_gpu_ms": b["gpu_ms"],
                "after_v3_gpu_ms": after_gpu["median_ms"],
                "gpu_speedup_v3_vs_v2": round(b["gpu_ms"] / after_gpu["median_ms"], 2),
                "before_v2_gb_s": b["gb_s"],
                "after_v3_gb_s": after_gpu["achieved_gb_s"],
                "before_v2_pct_stream": b["pct_stream"],
                "after_v3_pct_stream": after_gpu["pct_empirical_peak_bw"],
                "before_v2_wall_ms": b["wall_ms"],
                "after_v3_wall_ms": after_wall["median_ms"],
                "parity_max_err": entry.get("parity_max_err", entry.get("parity_max_q_err")),
            })
        out[section] = rows
    return out


def main() -> None:
    lock_fd = os.open("/tmp/gpu_bench.lock", os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        dev_info = metal_device_info()
        spec = resolve_hardware_spec(str(dev_info["device_name"]))
        _wait_for_quiet_gpu(0.65 * spec.peak_bandwidth_gb_s)
        emp_bw = metal_bench_stream_copy(warmup=5, iters=25)
        metal_flush_slc(1.0)

        print(f"=== Apple Metal v3 Ablation & Parity Audit ({spec.name}) ===")
        print(f"Empirical STREAM Copy BW: {emp_bw:.2f} GB/s")

        dispatch = _measure_dispatch_overhead()
        print(
            f"Dispatch Overhead: stateless={dispatch['stateless_alloc_memcpy_sync_per_op']['wall_ms']:.4f} ms/op | "
            f"1-op persistent={dispatch['persistent_1op_per_cb']['host_overhead_ms']:.4f} ms/op | "
            f"256-op MetalGraph={dispatch['persistent_metal_graph_256op_per_op']['host_overhead_ms']*1000:.2f} us/op "
            f"({dispatch['overhead_reduction_1op_to_256op_graph_x']}x reduction)"
        )

        sweep = _measure_batched_k3_sweep(spec.peak_bandwidth_gb_s, emp_bw)
        for row in sweep["w4a16_swiglu_batch_sweep"]:
            g = row["metal_gpu"]
            print(
                f"  {row['label']:28s}: {g['median_ms']:.4f} ms ({g['achieved_gb_s']:5.1f} GB/s, "
                f"{g['pct_empirical_peak_bw']:4.1f}% STREAM, {g['achieved_tflops']:.2f} TF, err={row['parity_max_err']:.2e})"
            )
        for row in sweep["w4a16_linear_batch_sweep"]:
            g = row["metal_gpu"]
            print(
                f"  {row['label']:28s}: {g['median_ms']:.4f} ms ({g['achieved_gb_s']:5.1f} GB/s, "
                f"{g['pct_empirical_peak_bw']:4.1f}% STREAM, {g['achieved_tflops']:.2f} TF, err={row['parity_max_err']:.2e})"
            )

        parity_24 = _audit_24_edge_shapes()
        print(f"24-Shape FP64 Parity Audit: {parity_24['passed_cases']}/{parity_24['total_cases']} PASS")

        metal_json_path = _ROOT / "benchmarks" / "results" / "apple_m4_max_metal.json"
        before_after = {}
        if metal_json_path.exists():
            v3_data = json.loads(metal_json_path.read_text())
            before_after = _build_before_after_table(v3_data)

        report = {
            "hardware": {
                "gpu_name": dev_info["device_name"],
                "spec_name": spec.name,
                "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
                "metal_compiler": _metal_compiler_version(),
                "numpy_version": np.__version__,
                "theoretical_peak_bw_gb_s": spec.peak_bandwidth_gb_s,
                "empirical_stream_copy_bw_gb_s": round(emp_bw, 2),
                "v2_baseline_stream_copy_bw_gb_s": V2_BASELINE["empirical_stream_copy_bw_gb_s"],
                "slc_flush_mib": 128,
            },
            "dispatch_overhead_before_vs_after": dispatch,
            "before_vs_after_core_kernels": before_after,
            "w4a16_swiglu_batch_sweep": sweep["w4a16_swiglu_batch_sweep"],
            "w4a16_linear_batch_sweep": sweep["w4a16_linear_batch_sweep"],
            "fp64_parity_24_edge_shapes": parity_24,
        }

        out_path = _ROOT / "benchmarks" / "results" / "apple_m4_max_v3_ablation.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved v3 ablation JSON to: {out_path.name}")
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


if __name__ == "__main__":
    main()
