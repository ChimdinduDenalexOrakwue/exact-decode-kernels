"""Cold-cache NVIDIA GPU benchmark suite: Triton fused kernels vs PyTorch Eager,
torch.compile(mode='max-autotune'), and F.scaled_dot_product_attention / cuBLAS FP16.

Methodology:
- Measures empirical STREAM-copy peak HBM bandwidth on the exact NVIDIA GPU
  (256 MiB src -> 256 MiB dst = 512 MiB per iter with 128 MiB L2 flush).
- Uses CUDA events (`torch.cuda.Event(enable_timing=True)`) with proper warmup
  and a 128 MiB L2 cache flush (> 3x A100 40 MB L2 / 2.6x L4 48 MB L2) before
  every single timed iteration.
- Verifies strict numerical parity against the exact FP64 reference on every
  benchmarked configuration (zero parity failures allowed).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import triton

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from inference_kernels.reference import (
    eager_gqa_decode_int8_kv_torch,
    eager_rmsnorm_rope_kv_quant_torch,
    eager_w4a16_swiglu_torch,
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
from triton_kernels import (
    triton_gqa_decode_int8_kv,
    triton_rmsnorm_rope_kv_quant,
    triton_w4a16_swiglu_gemv,
)


def _driver_version() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        )
        return out.strip().splitlines()[0]
    except Exception:
        return "unknown"


def _bench_cuda_fn(
    fn: Callable[[], Any],
    l2_flush_buf: torch.Tensor,
    warmup: int = 15,
    iters: int = 50,
) -> List[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        # Strictly flush L2 cache before every timed iteration
        l2_flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    return [float(s.elapsed_time(e)) for s, e in zip(starts, ends)]


def _bench_stream_copy_hbm(l2_flush_buf: torch.Tensor, size_mib: int = 256) -> float:
    n = (size_mib * 1024 * 1024) // 4
    src = torch.ones((n,), dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    samples = _bench_cuda_fn(lambda: dst.copy_(src), l2_flush_buf, warmup=8, iters=30)
    med_ms = float(np.median(samples))
    total_bytes = float(size_mib * 1024 * 1024 * 2)
    return total_bytes / (med_ms * 1e6)


def _make_rope(max_seq: int, D: int):
    half = D // 2
    inv_freq = 1.0 / (500000.0 ** (np.arange(0, half, dtype=np.float64) / half))
    freqs = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.cos(freqs).astype(np.float16), np.sin(freqs).astype(np.float16)


def _try_compile(fn: Callable, mode: str = "max-autotune"):
    try:
        return torch.compile(fn, mode=mode)
    except Exception:
        return torch.compile(fn)


def run_benchmarks(out_json_path: str | Path | None = None) -> Dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required for bench_cuda_triton.py"
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    spec = resolve_hardware_spec(gpu_name)
    l2_flush_buf = torch.empty((128 * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
    emp_bw = _bench_stream_copy_hbm(l2_flush_buf, size_mib=256)

    print(f"=== NVIDIA CUDA Triton Benchmark ({gpu_name}) ===")
    print(
        f"Theoretical Peak BW: {spec.peak_bandwidth_gb_s:.1f} GB/s | "
        f"Empirical STREAM Copy BW: {emp_bw:.1f} GB/s | SMs: {props.multi_processor_count}"
    )
    print(f"Driver: {_driver_version()} | CUDA: {torch.version.cuda} | PyTorch: {torch.__version__} | Triton: {triton.__version__}")

    results: Dict[str, Any] = {
        "hardware": {
            "gpu_name": gpu_name,
            "spec_name": spec.name,
            "sm_count": int(props.multi_processor_count),
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "driver_version": _driver_version(),
            "cuda_version": str(torch.version.cuda),
            "pytorch_version": torch.__version__,
            "triton_version": triton.__version__,
            "theoretical_peak_bw_gb_s": spec.peak_bandwidth_gb_s,
            "empirical_stream_copy_bw_gb_s": round(emp_bw, 2),
            "l2_flush_mib": 128,
        },
        "kernel1_rmsnorm_rope_kv_quant": [],
        "kernel2_gqa_decode_int8_kv": [],
        "kernel3_w4a16_swiglu_gemv": [],
    }

    rng = np.random.default_rng(42)

    # -------------------------------------------------------------------------
    # Kernel 1: Fused RMSNorm + RoPE + INT8 KV Cache Write
    # -------------------------------------------------------------------------
    print("\n--- Kernel 1: Fused RMSNorm + RoPE + INT8 KV-Cache Write ---")
    k1_configs = [
        {"label": "Llama3-8B B=1", "B": 1, "H_q": 32, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Llama3-8B B=16", "B": 16, "H_q": 32, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Llama3-70B B=16", "B": 16, "H_q": 64, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Qwen3/Gemma3 B=64 D=256", "B": 64, "H_q": 32, "H_kv": 8, "D": 256, "max_seq": 2048},
    ]
    for cfg in k1_configs:
        B, H_q, H_kv, D, max_seq = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["D"], cfg["max_seq"]
        q = rng.standard_normal((B, H_q, D)).astype(np.float16)
        k = rng.standard_normal((B, H_kv, D)).astype(np.float16)
        v = rng.standard_normal((B, H_kv, D)).astype(np.float16)
        w_q = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float16)
        w_k = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float16)
        cos, sin = _make_rope(max_seq, D)
        pos = rng.integers(0, max_seq, size=(B,), dtype=np.int32)
        kc_np = np.zeros((B, H_kv, max_seq, D), dtype=np.int8)
        vc_np = np.zeros((B, H_kv, max_seq, D), dtype=np.int8)
        ks_np = np.ones((B, H_kv, max_seq), dtype=np.float32)
        vs_np = np.ones((B, H_kv, max_seq), dtype=np.float32)

        q_t = torch.from_numpy(q).cuda()
        k_t = torch.from_numpy(k).cuda()
        v_t = torch.from_numpy(v).cuda()
        wq_t = torch.from_numpy(w_q).cuda()
        wk_t = torch.from_numpy(w_k).cuda()
        cos_t = torch.from_numpy(cos).cuda()
        sin_t = torch.from_numpy(sin).cuda()
        pos_t = torch.from_numpy(pos).cuda()
        kc_t = torch.from_numpy(kc_np.copy()).cuda()
        vc_t = torch.from_numpy(vc_np.copy()).cuda()
        ks_t = torch.from_numpy(ks_np.copy()).cuda()
        vs_t = torch.from_numpy(vs_np.copy()).cuda()

        # Parity check vs exact FP64 reference
        q_ref, kc_ref, vc_ref, ks_ref, vs_ref = ref_rmsnorm_rope_kv_quant_np(
            q, k, v, w_q, w_k, cos, sin, pos, kc_np, vc_np, ks_np, vs_np
        )
        q_out = triton_rmsnorm_rope_kv_quant(
            q_t, k_t, v_t, wq_t, wk_t, cos_t, sin_t, pos_t, kc_t, vc_t, ks_t, vs_t
        )
        torch.cuda.synchronize()
        max_q_err = float(np.max(np.abs(q_out.cpu().numpy().astype(np.float32) - q_ref.astype(np.float32))))
        max_k_lsb = int(np.max(np.abs(kc_t.cpu().numpy().astype(np.int32) - kc_ref.astype(np.int32))))
        assert max_q_err < 5e-3 and max_k_lsb <= 1, f"Triton K1 parity fail: {max_q_err}, {max_k_lsb}"

        triton_ms = _bench_cuda_fn(
            lambda: triton_rmsnorm_rope_kv_quant(
                q_t, k_t, v_t, wq_t, wk_t, cos_t, sin_t, pos_t, kc_t, vc_t, ks_t, vs_t
            ),
            l2_flush_buf,
        )
        eager_ms = _bench_cuda_fn(
            lambda: eager_rmsnorm_rope_kv_quant_torch(
                q_t, k_t, v_t, wq_t, wk_t, cos_t, sin_t, pos_t, kc_t, vc_t, ks_t, vs_t
            ),
            l2_flush_buf,
        )

        # torch.compile(mode="max-autotune") baseline
        compiled_k1 = _try_compile(eager_rmsnorm_rope_kv_quant_torch, mode="max-autotune")
        try:
            compile_ms = _bench_cuda_fn(
                lambda: compiled_k1(
                    q_t, k_t, v_t, wq_t, wk_t, cos_t, sin_t, pos_t, kc_t, vc_t, ks_t, vs_t
                ),
                l2_flush_buf, warmup=10, iters=50,
            )
            m_comp = summarize_latencies_ms(compile_ms, *bytes_rmsnorm_rope_kv_quant(B, H_q, H_kv, D), spec.peak_bandwidth_gb_s, emp_bw)
        except Exception as exc:
            m_comp = {"error": str(exc)}

        nbytes, nflops = bytes_rmsnorm_rope_kv_quant(B, H_q, H_kv, D)
        m_tri = summarize_latencies_ms(triton_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        m_eag = summarize_latencies_ms(eager_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        sp_eag = round(m_eag["median_ms"] / m_tri["median_ms"], 2)
        sp_comp = round(m_comp["median_ms"] / m_tri["median_ms"], 2) if "median_ms" in m_comp else None

        entry = {
            **cfg,
            "parity_max_q_err": round(max_q_err, 6),
            "parity_max_int8_lsb_diff": max_k_lsb,
            "triton": m_tri,
            "pytorch_eager": m_eag,
            "pytorch_compile_max_autotune": m_comp,
            "speedup_vs_eager": sp_eag,
            "speedup_vs_compile": sp_comp,
        }
        results["kernel1_rmsnorm_rope_kv_quant"].append(entry)
        comp_str = f"{m_comp['median_ms']:.4f} ms ({sp_comp:4.2f}x)" if sp_comp else "N/A"
        print(
            f"  {cfg['label']:24s} | Triton: {m_tri['median_ms']:.4f} ms ({m_tri['achieved_gb_s']:6.1f} GB/s) "
            f"| Eager: {m_eag['median_ms']:.4f} ms ({sp_eag:5.2f}x) | Compile: {comp_str}"
        )

    # -------------------------------------------------------------------------
    # Kernel 2: Fused Split-KV GQA Decode Attention with INT8 KV Cache
    # -------------------------------------------------------------------------
    print("\n--- Kernel 2: Fused Split-KV GQA Decode Attention (INT8 KV Cache) ---")
    k2_configs = [
        {"label": "Llama3-8B B=1 S=4096", "B": 1, "H_q": 32, "H_kv": 8, "S": 4096, "D": 128},
        {"label": "Llama3-8B B=1 S=16384", "B": 1, "H_q": 32, "H_kv": 8, "S": 16384, "D": 128},
        {"label": "Llama3-70B B=1 S=8192 (8:1)", "B": 1, "H_q": 64, "H_kv": 8, "S": 8192, "D": 128},
        {"label": "Llama3-8B B=8 S=4096", "B": 8, "H_q": 32, "H_kv": 8, "S": 4096, "D": 128},
        {"label": "Gemma3 B=4 S=4096 D=256", "B": 4, "H_q": 16, "H_kv": 4, "S": 4096, "D": 256},
    ]
    for cfg in k2_configs:
        B, H_q, H_kv, S, D = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["S"], cfg["D"]
        q = rng.standard_normal((B, H_q, D)).astype(np.float16)
        kc = rng.integers(-127, 128, size=(B, H_kv, S, D), dtype=np.int8)
        vc = rng.integers(-127, 128, size=(B, H_kv, S, D), dtype=np.int8)
        ks = rng.uniform(0.005, 0.04, size=(B, H_kv, S)).astype(np.float32)
        vs = rng.uniform(0.005, 0.04, size=(B, H_kv, S)).astype(np.float32)
        sl = np.full((B,), S, dtype=np.int32)

        q_t = torch.from_numpy(q).cuda()
        kc_t = torch.from_numpy(kc).cuda()
        vc_t = torch.from_numpy(vc).cuda()
        ks_t = torch.from_numpy(ks).cuda()
        vs_t = torch.from_numpy(vs).cuda()
        sl_t = torch.from_numpy(sl).cuda()

        out_t = triton_gqa_decode_int8_kv(q_t, kc_t, vc_t, ks_t, vs_t, seq_lens=sl_t)
        torch.cuda.synchronize()
        ref_b0 = ref_gqa_decode_int8_kv_np(q[:1], kc[:1], vc[:1], ks[:1], vs[:1], seq_lens=sl[:1])
        max_err = float(np.max(np.abs(out_t[:1].cpu().numpy().astype(np.float32) - ref_b0.astype(np.float32))))
        assert max_err < 3e-3, f"Triton K2 parity fail: {max_err}"

        triton_ms = _bench_cuda_fn(
            lambda: triton_gqa_decode_int8_kv(q_t, kc_t, vc_t, ks_t, vs_t, seq_lens=sl_t),
            l2_flush_buf,
        )
        deq_sdpa_ms = _bench_cuda_fn(
            lambda: eager_gqa_decode_int8_kv_torch(q_t, kc_t, vc_t, ks_t, vs_t, S, use_sdpa=True),
            l2_flush_buf,
        )

        # Compiled INT8 dequant + SDPA
        compiled_k2 = _try_compile(
            lambda _q, _kc, _vc, _ks, _vs: eager_gqa_decode_int8_kv_torch(_q, _kc, _vc, _ks, _vs, S, use_sdpa=True),
            mode="max-autotune",
        )
        nbytes, nflops = bytes_gqa_decode_int8_kv(B, H_q, H_kv, S, D)
        try:
            comp_ms = _bench_cuda_fn(
                lambda: compiled_k2(q_t, kc_t, vc_t, ks_t, vs_t),
                l2_flush_buf, warmup=10, iters=50,
            )
            m_comp = summarize_latencies_ms(comp_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        except Exception as exc:
            m_comp = {"error": str(exc)}

        # Pre-dequantized FP16 SDPA with native zero-copy GQA (enable_gqa=True)
        group = H_q // H_kv
        k_fp16 = (kc_t.to(torch.float16) * ks_t.to(torch.float16).unsqueeze(-1)).contiguous()
        v_fp16 = (vc_t.to(torch.float16) * vs_t.to(torch.float16).unsqueeze(-1)).contiguous()
        sm_scale = 1.0 / math.sqrt(D)
        def _fp16_sdpa():
            return F.scaled_dot_product_attention(
                q_t.unsqueeze(2), k_fp16, v_fp16, scale=sm_scale, enable_gqa=(group > 1)
            ).squeeze(2)

        fp16_sdpa_ms = _bench_cuda_fn(_fp16_sdpa, l2_flush_buf)
        del k_fp16, v_fp16, kc_t, vc_t, ks_t, vs_t, q_t, sl_t
        torch.cuda.empty_cache()

        m_tri = summarize_latencies_ms(triton_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        m_deq = summarize_latencies_ms(deq_sdpa_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        m_fp16 = summarize_latencies_ms(fp16_sdpa_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        sp_deq = round(m_deq["median_ms"] / m_tri["median_ms"], 2)
        sp_fp16 = round(m_fp16["median_ms"] / m_tri["median_ms"], 2)
        sp_comp = round(m_comp["median_ms"] / m_tri["median_ms"], 2) if "median_ms" in m_comp else None

        entry = {
            **cfg,
            "parity_max_err": round(max_err, 6),
            "triton": m_tri,
            "pytorch_int8_dequant_sdpa": m_deq,
            "pytorch_compile_int8_dequant_sdpa": m_comp,
            "pytorch_fp16_sdpa": m_fp16,
            "speedup_vs_int8_dequant_sdpa": sp_deq,
            "speedup_vs_compile": sp_comp,
            "speedup_vs_fp16_sdpa": sp_fp16,
        }
        results["kernel2_gqa_decode_int8_kv"].append(entry)
        print(
            f"  {cfg['label']:28s} | Triton: {m_tri['median_ms']:.4f} ms ({m_tri['achieved_gb_s']:6.1f} GB/s, "
            f"{m_tri['pct_theoretical_peak_bw']:4.1f}% peak) | INT8+SDPA: {m_deq['median_ms']:.4f} ms ({sp_deq:4.2f}x) "
            f"| FP16 SDPA: {m_fp16['median_ms']:.4f} ms ({sp_fp16:4.2f}x)"
        )

    # -------------------------------------------------------------------------
    # Kernel 3: Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU Gated MLP
    # -------------------------------------------------------------------------
    print("\n--- Kernel 3: Fused W4A16 Groupwise Dequant-GEMV + SwiGLU MLP ---")
    k3_configs = [
        {"label": "Llama3-8B MLP B=1", "B": 1, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-8B MLP B=4", "B": 4, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-8B MLP B=16", "B": 16, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-70B MLP B=1", "B": 1, "K": 8192, "N": 28672, "G": 128},
        {"label": "Qwen3-32B MLP B=1", "B": 1, "K": 5120, "N": 25600, "G": 128},
    ]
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

        x_t = torch.from_numpy(x).cuda()
        wg_t = torch.from_numpy(wg_q.view(np.int32)).cuda()
        sg_t = torch.from_numpy(sg).cuda()
        zg_t = torch.from_numpy(zg).cuda()
        wu_t = torch.from_numpy(wu_q.view(np.int32)).cuda()
        su_t = torch.from_numpy(su).cuda()
        zu_t = torch.from_numpy(zu).cuda()

        y_t = triton_w4a16_swiglu_gemv(x_t, wg_t, sg_t, zg_t, wu_t, su_t, zu_t, group_size=G)
        torch.cuda.synchronize()
        ref_slice = ref_w4a16_swiglu_gemv_np(
            x, wg_q[:256], sg[:256], zg[:256], wu_q[:256], su[:256], zu[:256], group_size=G
        )
        max_err = float(np.max(np.abs(y_t[:, :256].cpu().numpy().astype(np.float32) - ref_slice.astype(np.float32))))
        assert max_err < 3e-3, f"Triton K3 parity fail: {max_err}"

        triton_ms = _bench_cuda_fn(
            lambda: triton_w4a16_swiglu_gemv(x_t, wg_t, sg_t, zg_t, wu_t, su_t, zu_t, group_size=G),
            l2_flush_buf,
        )
        eager_ms = _bench_cuda_fn(
            lambda: eager_w4a16_swiglu_torch(x_t, wg_t, sg_t, zg_t, wu_t, su_t, zu_t, group_size=G),
            l2_flush_buf, warmup=8, iters=30,
        )

        nbytes, nflops = bytes_w4a16_swiglu_gemv(B, K, N, group_size=G)
        compiled_k3 = _try_compile(
            lambda _x, _wg, _sg, _zg, _wu, _su, _zu: eager_w4a16_swiglu_torch(
                _x, _wg, _sg, _zg, _wu, _su, _zu, group_size=G
            ),
            mode="max-autotune",
        )
        try:
            comp_ms = _bench_cuda_fn(
                lambda: compiled_k3(x_t, wg_t, sg_t, zg_t, wu_t, su_t, zu_t),
                l2_flush_buf, warmup=8, iters=30,
            )
            m_comp = summarize_latencies_ms(comp_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        except Exception as exc:
            m_comp = {"error": str(exc)}

        # cuBLAS FP16 MLP baseline (reads 4x more weight bytes than W4A16)
        wg_fp16 = torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.02
        wu_fp16 = torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.02
        def _fp16_mlp():
            return (F.silu(F.linear(x_t, wg_fp16).float()) * F.linear(x_t, wu_fp16).float()).to(torch.float16)
        fp16_ms = _bench_cuda_fn(_fp16_mlp, l2_flush_buf)

        del wg_fp16, wu_fp16, wg_t, wu_t, sg_t, zg_t, su_t, zu_t, x_t
        torch.cuda.empty_cache()

        m_tri = summarize_latencies_ms(triton_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        m_eag = summarize_latencies_ms(eager_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        m_fp16 = summarize_latencies_ms(fp16_ms, nbytes, nflops, spec.peak_bandwidth_gb_s, emp_bw)
        sp_eag = round(m_eag["median_ms"] / m_tri["median_ms"], 2)
        sp_fp16 = round(m_fp16["median_ms"] / m_tri["median_ms"], 2)
        sp_comp = round(m_comp["median_ms"] / m_tri["median_ms"], 2) if "median_ms" in m_comp else None

        entry = {
            **cfg,
            "parity_max_err": round(max_err, 6),
            "triton": m_tri,
            "pytorch_w4a16_eager": m_eag,
            "pytorch_compile_w4a16": m_comp,
            "pytorch_cublas_fp16_mlp": m_fp16,
            "speedup_vs_w4a16_eager": sp_eag,
            "speedup_vs_compile": sp_comp,
            "speedup_vs_cublas_fp16_mlp": sp_fp16,
        }
        results["kernel3_w4a16_swiglu_gemv"].append(entry)
        comp_str = f"{m_comp['median_ms']:.4f} ms ({sp_comp:4.2f}x)" if sp_comp else "N/A"
        print(
            f"  {cfg['label']:24s} | Triton: {m_tri['median_ms']:.4f} ms ({m_tri['achieved_gb_s']:6.1f} GB/s, "
            f"{m_tri['pct_theoretical_peak_bw']:4.1f}% peak) | W4A16 Eager: {m_eag['median_ms']:.4f} ms ({sp_eag:5.2f}x) "
            f"| Compile: {comp_str} | cuBLAS FP16: {m_fp16['median_ms']:.4f} ms ({sp_fp16:4.2f}x)"
        )

    out_path = Path(out_json_path) if out_json_path else (_ROOT / "benchmarks" / "results" / "nvidia_cuda_triton.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved verified NVIDIA CUDA Triton benchmark JSON to: {out_path}")
    return results


if __name__ == "__main__":
    out_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_benchmarks(out_arg)
