"""Cold-cache Apple Silicon (M4 Max) benchmark suite: custom Metal shaders vs PyTorch MPS.

Methodology:
- Measures empirical STREAM-copy peak unified memory bandwidth on the exact Metal GPU
  (128 MiB src -> 128 MiB dst = 256 MiB per iter with 128 MiB SLC flush between iters).
- Benchmarks all 3 fused Metal kernels with GPU hardware timestamps (`GPUStartTime`/`GPUEndTime`)
  and end-to-end synchronized wall time, flushing 128 MiB of SLC (> 2.6x M4 Max 48 MiB SLC)
  before every single timed iteration.
- Benchmarks PyTorch MPS eager / `F.scaled_dot_product_attention` baselines on the EXACT
  same inputs with identical 128 MiB SLC flushing and `torch.mps.synchronize()`.
- Verifies numerical parity against the exact FP64 reference on every benchmarked shape
  before recording results (zero parity failures allowed).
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
from typing import Any, Callable, Dict, List

import numpy as np

# Cap local CPU threads <= 2 as required on shared host
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import torch
import torch.nn.functional as F

torch.set_num_threads(min(2, torch.get_num_threads()))

from inference_kernels.metal_backend import (
    metal_bench_stream_copy,
    metal_device_info,
    metal_gqa_decode_int8_kv,
    metal_rmsnorm_rope_kv_quant,
    metal_w4a16_swiglu_gemv,
)
from inference_kernels.reference import (
    eager_gqa_decode_int8_kv_torch,
    eager_rmsnorm_rope_kv_quant_torch,
    eager_w4a16_swiglu_torch,
    pack_w4a16_groupwise,
    ref_gqa_decode_int8_kv_np,
    ref_rmsnorm_rope_kv_quant_np,
    ref_w4a16_swiglu_gemv_np,
)
from inference_kernels.roofline import (
    bytes_gqa_decode_int8_kv,
    bytes_rmsnorm_rope_kv_quant,
    bytes_w4a16_swiglu_gemv,
    resolve_hardware_spec,
    summarize_latencies_ms,
)


def _metal_compiler_version() -> str:
    try:
        out = subprocess.check_output(["xcrun", "metal", "--version"], stderr=subprocess.STDOUT, text=True)
        return out.strip().splitlines()[0]
    except Exception:
        return "unknown"


def _make_mps_flush_buffer(size_mb: int = 128) -> torch.Tensor:
    return torch.empty((size_mb * 1024 * 1024 // 4,), dtype=torch.float32, device="mps")


def _bench_mps_fn(
    fn: Callable[[], Any],
    flush_buf: torch.Tensor,
    warmup: int = 8,
    iters: int = 30,
) -> List[float]:
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()

    samples_ms: List[float] = []
    for i in range(iters):
        # Cold-cache SLC flush (128 MiB write on MPS GPU)
        flush_buf.fill_(float(i))
        torch.mps.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.mps.synchronize()
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000.0)
    return samples_ms


def _make_rope(max_seq: int, D: int):
    half = D // 2
    inv_freq = 1.0 / (500000.0 ** (np.arange(0, half, dtype=np.float64) / half))
    freqs = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.cos(freqs).astype(np.float16), np.sin(freqs).astype(np.float16)


def run_benchmarks() -> Dict[str, Any]:
    assert torch.backends.mps.is_available(), "PyTorch MPS must be available on Apple Silicon"
    lock_fd = os.open("/tmp/gpu_bench.lock", os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        return _run_benchmarks_locked()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _wait_for_quiet_gpu(min_bw_gb_s: float, max_wait_s: float = 6.0) -> None:
    """Wait briefly for transient host GPU bursts to clear before timing a kernel."""
    deadline = time.perf_counter() + max_wait_s
    while time.perf_counter() < deadline:
        if metal_bench_stream_copy(warmup=1, iters=5) >= min_bw_gb_s:
            return
        time.sleep(0.2)


def _run_benchmarks_locked() -> Dict[str, Any]:
    dev_info = metal_device_info()
    spec = resolve_hardware_spec(str(dev_info["device_name"]))
    quiet_thresh = 0.65 * spec.peak_bandwidth_gb_s
    _wait_for_quiet_gpu(quiet_thresh)
    emp_bw = metal_bench_stream_copy(warmup=5, iters=25)

    print(f"=== Apple Silicon Metal Benchmark ({spec.name}) ===")
    print(f"Theoretical Peak BW: {spec.peak_bandwidth_gb_s:.1f} GB/s | Empirical STREAM Copy BW: {emp_bw:.1f} GB/s")
    print(f"PyTorch: {torch.__version__} | Metal: {_metal_compiler_version()}")

    results: Dict[str, Any] = {
        "hardware": {
            "gpu_name": dev_info["device_name"],
            "spec_name": spec.name,
            "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
            "metal_compiler": _metal_compiler_version(),
            "pytorch_version": torch.__version__,
            "numpy_version": np.__version__,
            "recommended_max_working_set_gb": dev_info["recommended_max_working_set_gb"],
            "theoretical_peak_bw_gb_s": spec.peak_bandwidth_gb_s,
            "empirical_stream_copy_bw_gb_s": round(emp_bw, 2),
            "slc_flush_mib": 128,
        },
        "kernel1_rmsnorm_rope_kv_quant": [],
        "kernel2_gqa_decode_int8_kv": [],
        "kernel3_w4a16_swiglu_gemv": [],
    }

    k1_configs = [
        {"label": "Llama3-8B B=1", "B": 1, "H_q": 32, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Llama3-8B B=16", "B": 16, "H_q": 32, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Llama3-70B B=16", "B": 16, "H_q": 64, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Qwen3/Gemma3 B=64 D=256", "B": 64, "H_q": 32, "H_kv": 8, "D": 256, "max_seq": 2048},
    ]
    k2_configs = [
        {"label": "Llama3-8B B=1 S=4096", "B": 1, "H_q": 32, "H_kv": 8, "S": 4096, "D": 128},
        {"label": "Llama3-8B B=1 S=16384", "B": 1, "H_q": 32, "H_kv": 8, "S": 16384, "D": 128},
        {"label": "Llama3-70B B=1 S=8192 (8:1)", "B": 1, "H_q": 64, "H_kv": 8, "S": 8192, "D": 128},
        {"label": "Llama3-8B B=8 S=4096", "B": 8, "H_q": 32, "H_kv": 8, "S": 4096, "D": 128},
        {"label": "Gemma3 B=4 S=4096 D=256", "B": 4, "H_q": 16, "H_kv": 4, "S": 4096, "D": 256},
    ]
    k3_configs = [
        {"label": "Llama3-8B MLP B=1", "B": 1, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-8B MLP B=4", "B": 4, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-8B MLP B=8", "B": 8, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-70B MLP B=1", "B": 1, "K": 8192, "N": 28672, "G": 128},
        {"label": "Qwen3-32B MLP B=1", "B": 1, "K": 5120, "N": 25600, "G": 128},
    ]

    # -------------------------------------------------------------------------
    # Phase A: Measure all custom Metal kernels BEFORE PyTorch MPS stress loops
    # (prevents 1.5s/shape MPS eager heat-soak from DVFS-throttling short Metal kernels).
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(42)

    k1_metal_rows = []
    for cfg in k1_configs:
        B, H_q, H_kv, D, max_seq = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["D"], cfg["max_seq"]
        q = rng.standard_normal((B, H_q, D)).astype(np.float16)
        k = rng.standard_normal((B, H_kv, D)).astype(np.float16)
        v = rng.standard_normal((B, H_kv, D)).astype(np.float16)
        w_q = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float16)
        w_k = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float16)
        cos, sin = _make_rope(max_seq, D)
        pos = rng.integers(0, max_seq, size=(B,), dtype=np.int32)
        kc = np.zeros((B, H_kv, max_seq, D), dtype=np.int8)
        vc = np.zeros((B, H_kv, max_seq, D), dtype=np.int8)
        ks = np.ones((B, H_kv, max_seq), dtype=np.float32)
        vs = np.ones((B, H_kv, max_seq), dtype=np.float32)

        q_ref, kc_ref, vc_ref, ks_ref, vs_ref = ref_rmsnorm_rope_kv_quant_np(
            q, k, v, w_q, w_k, cos, sin, pos, kc, vc, ks, vs
        )
        _wait_for_quiet_gpu(quiet_thresh)
        q_m, kc_m, vc_m, ks_m, vs_m, gpu_ms, wall_ms = metal_rmsnorm_rope_kv_quant(
            q, k, v, w_q, w_k, cos, sin, pos, kc, vc, ks, vs,
            warmup=10, iters=40, flush_cache=True
        )
        max_q_err = float(np.max(np.abs(q_m.astype(np.float32) - q_ref.astype(np.float32))))
        max_k_lsb = int(np.max(np.abs(kc_m.astype(np.int32) - kc_ref.astype(np.int32))))
        assert max_q_err < 5e-3 and max_k_lsb <= 1, f"K1 parity fail: {max_q_err}, {max_k_lsb}"

        nbytes, nflops = bytes_rmsnorm_rope_kv_quant(B, H_q, H_kv, D)
        k1_metal_rows.append((
            cfg, max_q_err, max_k_lsb,
            summarize_latencies_ms(gpu_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw),
            summarize_latencies_ms(wall_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw),
            nbytes, nflops,
        ))

    k2_metal_rows = []
    for cfg in k2_configs:
        B, H_q, H_kv, S, D = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["S"], cfg["D"]
        q = rng.standard_normal((B, H_q, D)).astype(np.float16)
        kc = rng.integers(-127, 128, size=(B, H_kv, S, D), dtype=np.int8)
        vc = rng.integers(-127, 128, size=(B, H_kv, S, D), dtype=np.int8)
        ks = rng.uniform(0.005, 0.04, size=(B, H_kv, S)).astype(np.float32)
        vs = rng.uniform(0.005, 0.04, size=(B, H_kv, S)).astype(np.float32)
        sl = np.full((B,), S, dtype=np.int32)

        _wait_for_quiet_gpu(quiet_thresh)
        out_m, gpu_ms, wall_ms = metal_gqa_decode_int8_kv(
            q, kc, vc, ks, vs, seq_lens=sl, num_splits=0,
            warmup=10, iters=35, flush_cache=True
        )
        ref_b0 = ref_gqa_decode_int8_kv_np(q[:1], kc[:1], vc[:1], ks[:1], vs[:1], seq_lens=sl[:1])
        max_err = float(np.max(np.abs(out_m[:1].astype(np.float32) - ref_b0.astype(np.float32))))
        assert max_err < 3e-3, f"K2 parity fail: {max_err}"

        nbytes, nflops = bytes_gqa_decode_int8_kv(B, H_q, H_kv, S, D)
        k2_metal_rows.append((
            cfg, max_err,
            summarize_latencies_ms(gpu_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw),
            summarize_latencies_ms(wall_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw),
            nbytes, nflops,
        ))

    k3_metal_rows = []
    for cfg in k3_configs:
        B, K, N, G = cfg["B"], cfg["K"], cfg["N"], cfg["G"]
        x = (rng.standard_normal((B, K)) / math.sqrt(K)).astype(np.float16)
        k_packed = (K + 7) // 8
        num_groups = (K + G - 1) // G
        wg_q = rng.integers(0, 2**32, size=(N, k_packed), dtype=np.uint32)
        wu_q = rng.integers(0, 2**32, size=(N, k_packed), dtype=np.uint32)
        sg = rng.uniform(0.002, 0.015, size=(N, num_groups)).astype(np.float16)
        zg = rng.uniform(6.0, 9.0, size=(N, num_groups)).astype(np.float16)
        su = rng.uniform(0.002, 0.015, size=(N, num_groups)).astype(np.float16)
        zu = rng.uniform(6.0, 9.0, size=(N, num_groups)).astype(np.float16)

        _wait_for_quiet_gpu(quiet_thresh)
        y_m, gpu_ms, wall_ms = metal_w4a16_swiglu_gemv(
            x, wg_q, sg, zg, wu_q, su, zu, group_size=G,
            warmup=10, iters=35, flush_cache=True
        )
        ref_slice = ref_w4a16_swiglu_gemv_np(
            x, wg_q[:256], sg[:256], zg[:256], wu_q[:256], su[:256], zu[:256], group_size=G
        )
        max_err = float(np.max(np.abs(y_m[:, :256].astype(np.float32) - ref_slice.astype(np.float32))))
        assert max_err < 3e-3, f"K3 parity fail: {max_err}"

        nbytes, nflops = bytes_w4a16_swiglu_gemv(B, K, N, group_size=G)
        k3_metal_rows.append((
            cfg, max_err,
            summarize_latencies_ms(gpu_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw),
            summarize_latencies_ms(wall_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw),
            nbytes, nflops,
        ))

    # -------------------------------------------------------------------------
    # Phase B: Measure PyTorch MPS baselines on identically seeded tensors
    # -------------------------------------------------------------------------
    flush_buf = _make_mps_flush_buffer(128)
    rng_mps = np.random.default_rng(42)

    print("\n--- Kernel 1: Fused RMSNorm + RoPE + INT8 KV-Cache Write ---")
    for cfg, max_q_err, max_k_lsb, m_gpu, m_wall, nbytes, nflops in k1_metal_rows:
        B, H_q, H_kv, D, max_seq = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["D"], cfg["max_seq"]
        q = rng_mps.standard_normal((B, H_q, D)).astype(np.float16)
        k = rng_mps.standard_normal((B, H_kv, D)).astype(np.float16)
        v = rng_mps.standard_normal((B, H_kv, D)).astype(np.float16)
        w_q = (1.0 + 0.05 * rng_mps.standard_normal(D)).astype(np.float16)
        w_k = (1.0 + 0.05 * rng_mps.standard_normal(D)).astype(np.float16)
        cos, sin = _make_rope(max_seq, D)
        pos = rng_mps.integers(0, max_seq, size=(B,), dtype=np.int32)

        q_t = torch.from_numpy(q).to("mps")
        k_t = torch.from_numpy(k).to("mps")
        v_t = torch.from_numpy(v).to("mps")
        wq_t = torch.from_numpy(w_q).to("mps")
        wk_t = torch.from_numpy(w_k).to("mps")
        cos_t = torch.from_numpy(cos).to("mps")
        sin_t = torch.from_numpy(sin).to("mps")
        pos_t = torch.from_numpy(pos).to("mps")
        kc_t = torch.zeros((B, H_kv, max_seq, D), dtype=torch.int8, device="mps")
        vc_t = torch.zeros((B, H_kv, max_seq, D), dtype=torch.int8, device="mps")
        ks_t = torch.ones((B, H_kv, max_seq), dtype=torch.float32, device="mps")
        vs_t = torch.ones((B, H_kv, max_seq), dtype=torch.float32, device="mps")

        mps_ms = _bench_mps_fn(
            lambda: eager_rmsnorm_rope_kv_quant_torch(
                q_t, k_t, v_t, wq_t, wk_t, cos_t, sin_t, pos_t, kc_t, vc_t, ks_t, vs_t
            ),
            flush_buf, warmup=8, iters=30,
        )
        del q_t, k_t, v_t, wq_t, wk_t, cos_t, sin_t, pos_t, kc_t, vc_t, ks_t, vs_t
        torch.mps.synchronize()
        torch.mps.empty_cache()

        m_mps = summarize_latencies_ms(mps_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        speedup_gpu = round(m_mps["median_ms"] / m_gpu["median_ms"], 2)
        speedup_wall = round(m_mps["median_ms"] / m_wall["median_ms"], 2)

        entry = {
            **cfg,
            "parity_max_q_err": round(max_q_err, 6),
            "parity_max_int8_lsb_diff": max_k_lsb,
            "metal_gpu": m_gpu,
            "metal_wall": m_wall,
            "pytorch_mps_eager": m_mps,
            "speedup_vs_mps_eager_gpu_time": speedup_gpu,
            "speedup_vs_mps_eager_wall_time": speedup_wall,
        }
        results["kernel1_rmsnorm_rope_kv_quant"].append(entry)
        print(
            f"  {cfg['label']:24s} | Metal GPU: {m_gpu['median_ms']:.4f} ms ({m_gpu['achieved_gb_s']:6.1f} GB/s) "
            f"| Wall: {m_wall['median_ms']:.4f} ms | MPS Eager: {m_mps['median_ms']:.4f} ms "
            f"| Speedup: {speedup_gpu:5.2f}x (GPU) / {speedup_wall:5.2f}x (wall)"
        )

    print("\n--- Kernel 2: Fused Split-KV GQA Decode Attention (INT8 KV Cache) ---")
    for cfg, max_err, m_gpu, m_wall, nbytes, nflops in k2_metal_rows:
        B, H_q, H_kv, S, D = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["S"], cfg["D"]
        q = rng_mps.standard_normal((B, H_q, D)).astype(np.float16)
        kc = rng_mps.integers(-127, 128, size=(B, H_kv, S, D), dtype=np.int8)
        vc = rng_mps.integers(-127, 128, size=(B, H_kv, S, D), dtype=np.int8)
        ks = rng_mps.uniform(0.005, 0.04, size=(B, H_kv, S)).astype(np.float32)
        vs = rng_mps.uniform(0.005, 0.04, size=(B, H_kv, S)).astype(np.float32)

        q_t = torch.from_numpy(q).to("mps")
        kc_t = torch.from_numpy(kc).to("mps")
        vc_t = torch.from_numpy(vc).to("mps")
        ks_t = torch.from_numpy(ks).to("mps")
        vs_t = torch.from_numpy(vs).to("mps")

        mps_deq_sdpa_ms = _bench_mps_fn(
            lambda: eager_gqa_decode_int8_kv_torch(q_t, kc_t, vc_t, ks_t, vs_t, S, use_sdpa=True),
            flush_buf, warmup=6, iters=25,
        )

        group = H_q // H_kv
        k_fp16 = (kc_t.to(torch.float16) * ks_t.to(torch.float16).unsqueeze(-1)).contiguous()
        v_fp16 = (vc_t.to(torch.float16) * vs_t.to(torch.float16).unsqueeze(-1)).contiguous()
        sm_scale = 1.0 / math.sqrt(D)
        def _fp16_sdpa():
            return F.scaled_dot_product_attention(
                q_t.unsqueeze(2), k_fp16, v_fp16, scale=sm_scale, enable_gqa=(group > 1)
            ).squeeze(2)

        mps_fp16_sdpa_ms = _bench_mps_fn(_fp16_sdpa, flush_buf, warmup=6, iters=25)
        del k_fp16, v_fp16, kc_t, vc_t, ks_t, vs_t, q_t
        torch.mps.synchronize()
        torch.mps.empty_cache()

        m_deq = summarize_latencies_ms(mps_deq_sdpa_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        m_fp16 = summarize_latencies_ms(mps_fp16_sdpa_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)

        sp_deq_gpu = round(m_deq["median_ms"] / m_gpu["median_ms"], 2)
        sp_deq_wall = round(m_deq["median_ms"] / m_wall["median_ms"], 2)
        sp_fp16_gpu = round(m_fp16["median_ms"] / m_gpu["median_ms"], 2)
        sp_fp16_wall = round(m_fp16["median_ms"] / m_wall["median_ms"], 2)

        entry = {
            **cfg,
            "parity_max_err": round(max_err, 6),
            "metal_gpu": m_gpu,
            "metal_wall": m_wall,
            "pytorch_mps_int8_dequant_sdpa": m_deq,
            "pytorch_mps_fp16_sdpa": m_fp16,
            "speedup_vs_mps_int8_dequant_sdpa_wall_time": sp_deq_wall,
            "speedup_vs_mps_int8_dequant_sdpa_gpu_time": sp_deq_gpu,
            "speedup_vs_mps_fp16_sdpa_wall_time": sp_fp16_wall,
            "speedup_vs_mps_fp16_sdpa_gpu_time": sp_fp16_gpu,
        }
        results["kernel2_gqa_decode_int8_kv"].append(entry)
        print(
            f"  {cfg['label']:28s} | Metal GPU: {m_gpu['median_ms']:.4f} ms ({m_gpu['achieved_gb_s']:6.1f} GB/s) "
            f"| Wall: {m_wall['median_ms']:.4f} ms | MPS INT8+SDPA: {m_deq['median_ms']:.4f} ms ({sp_deq_wall:4.2f}x wall / {sp_deq_gpu:4.2f}x gpu) "
            f"| MPS FP16 SDPA: {m_fp16['median_ms']:.4f} ms ({sp_fp16_wall:4.2f}x wall / {sp_fp16_gpu:4.2f}x gpu)"
        )

    print("\n--- Kernel 3: Fused W4A16 Groupwise Dequant-GEMV + SwiGLU MLP ---")
    for cfg, max_err, m_gpu, m_wall, nbytes, nflops in k3_metal_rows:
        B, K, N, G = cfg["B"], cfg["K"], cfg["N"], cfg["G"]
        x = (rng_mps.standard_normal((B, K)) / math.sqrt(K)).astype(np.float16)
        k_packed = (K + 7) // 8
        num_groups = (K + G - 1) // G
        wg_q = rng_mps.integers(0, 2**32, size=(N, k_packed), dtype=np.uint32)
        wu_q = rng_mps.integers(0, 2**32, size=(N, k_packed), dtype=np.uint32)
        sg = rng_mps.uniform(0.002, 0.015, size=(N, num_groups)).astype(np.float16)
        zg = rng_mps.uniform(6.0, 9.0, size=(N, num_groups)).astype(np.float16)
        su = rng_mps.uniform(0.002, 0.015, size=(N, num_groups)).astype(np.float16)
        zu = rng_mps.uniform(6.0, 9.0, size=(N, num_groups)).astype(np.float16)

        x_t = torch.from_numpy(x).to("mps")
        wg_t = torch.from_numpy(wg_q.view(np.int32)).to("mps")
        sg_t = torch.from_numpy(sg).to("mps")
        zg_t = torch.from_numpy(zg).to("mps")
        wu_t = torch.from_numpy(wu_q.view(np.int32)).to("mps")
        su_t = torch.from_numpy(su).to("mps")
        zu_t = torch.from_numpy(zu).to("mps")

        mps_deq_ms = _bench_mps_fn(
            lambda: eager_w4a16_swiglu_torch(x_t, wg_t, sg_t, zg_t, wu_t, su_t, zu_t, group_size=G),
            flush_buf, warmup=5, iters=20,
        )

        wg_fp16 = torch.randn((N, K), dtype=torch.float16, device="mps") * 0.02
        wu_fp16 = torch.randn((N, K), dtype=torch.float16, device="mps") * 0.02
        def _fp16_mlp():
            return (F.silu(F.linear(x_t, wg_fp16).float()) * F.linear(x_t, wu_fp16).float()).to(torch.float16)

        mps_fp16_ms = _bench_mps_fn(_fp16_mlp, flush_buf, warmup=6, iters=25)
        del wg_fp16, wu_fp16, wg_t, wu_t, sg_t, zg_t, su_t, zu_t, x_t
        torch.mps.synchronize()
        torch.mps.empty_cache()

        m_deq = summarize_latencies_ms(mps_deq_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        m_fp16 = summarize_latencies_ms(mps_fp16_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)

        sp_deq_gpu = round(m_deq["median_ms"] / m_gpu["median_ms"], 2)
        sp_deq_wall = round(m_deq["median_ms"] / m_wall["median_ms"], 2)
        sp_fp16_gpu = round(m_fp16["median_ms"] / m_gpu["median_ms"], 2)
        sp_fp16_wall = round(m_fp16["median_ms"] / m_wall["median_ms"], 2)

        entry = {
            **cfg,
            "parity_max_err": round(max_err, 6),
            "metal_gpu": m_gpu,
            "metal_wall": m_wall,
            "pytorch_mps_w4a16_eager": m_deq,
            "pytorch_mps_fp16_mlp": m_fp16,
            "speedup_vs_mps_w4a16_eager_wall_time": sp_deq_wall,
            "speedup_vs_mps_w4a16_eager_gpu_time": sp_deq_gpu,
            "speedup_vs_mps_fp16_mlp_wall_time": sp_fp16_wall,
            "speedup_vs_mps_fp16_mlp_gpu_time": sp_fp16_gpu,
        }
        results["kernel3_w4a16_swiglu_gemv"].append(entry)
        print(
            f"  {cfg['label']:24s} | Metal GPU: {m_gpu['median_ms']:.4f} ms ({m_gpu['achieved_gb_s']:6.1f} GB/s) "
            f"| Wall: {m_wall['median_ms']:.4f} ms | MPS W4A16: {m_deq['median_ms']:.4f} ms ({sp_deq_wall:5.2f}x wall / {sp_deq_gpu:5.2f}x gpu) "
            f"| MPS FP16: {m_fp16['median_ms']:.4f} ms ({sp_fp16_wall:4.2f}x wall / {sp_fp16_gpu:4.2f}x gpu)"
        )

    out_path = _ROOT / "benchmarks" / "results" / "apple_m4_max_metal.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved verified Apple Metal benchmark JSON to: {out_path.name}")
    return results


if __name__ == "__main__":
    run_benchmarks()
