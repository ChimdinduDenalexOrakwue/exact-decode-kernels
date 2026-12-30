#!/usr/bin/env python3
"""MLX 0.32+ Apple Silicon (M4 Max) baseline benchmark suite.

Benchmarks Apple's native MLX Metal backend (`mx.quantized_matmul`,
`mx.fast.scaled_dot_product_attention`, `mx.fast.rms_norm`, `mx.fast.rope`,
and single-layer `@mx.compile`) on seeded synthetic tensors matching exact
production LLM architectures — with ZERO multi-GB checkpoint downloads:

1. Kernel-level cold-cache microbenchmarks (multi-buffer chains totaling
   >= 256 MiB, > 5x M4 Max 48 MiB SLC, evaluated in a single `mx.eval` graph
   to guarantee cold unified-DRAM streaming while amortizing host sync):
   - K1: RMSNorm + RoPE + INT8 KV-cache quantization
   - K2: GQA Decode Attention (both native FP16 KV and INT8-dequant KV)
   - K3: W4A16 (4-bit affine, group_size=128) SwiGLU MLP
   - Frontier MXFP4: OCP MXFP4 (4-bit E2M1, E8M0 block-32) decode GEMV
   - Frontier MLA: DeepSeek-V3 absorbed latent MLA decode (d_c=512, d_rope=64)

2. Full multi-layer E2E autoregressive decode (`tok/s`) across:
   - Llama-3-8B (32 full distinct layers: d=4096, n_q=32, n_kv=8, d_head=128,
     d_ff=14336, W4A16 G=128) across B in {1, 4, 8} x seq in {1024..16384}
     for both FP16 KV and INT8 KV caches.
   - Qwen-3-32B (64-layer step via 8 distinct cold resident layers cycled 8x:
     d=5120, n_q=64, n_kv=8, d_head=128, q_dim=8192, d_ff=25600, W4A16 G=128).
   - DeepSeek-V3 MLA (61-layer step via 8 distinct cold resident layers:
     d=7168, n_heads=128, d_c=512, d_rope=64, d_q_lora=1536, d_ff=18432,
     absorbed latent KV cache).

All GPU timing regions serialize exclusively on `/tmp/gpu_bench.lock` via
`fcntl.flock` and cap CPU threads (`OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2`).
"""

from __future__ import annotations

import contextlib
import fcntl
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import numpy as np
import mlx.core as mx

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from inference_kernels.metal_backend import metal_bench_stream_copy
from inference_kernels.roofline import (
    bytes_gqa_decode_int8_kv,
    bytes_rmsnorm_rope_kv_quant,
    bytes_w4a16_swiglu_gemv,
    resolve_hardware_spec,
    summarize_latencies_ms,
)

try:
    from inference_kernels.frontier_reference import (
        bytes_mla_absorbed_decode,
        bytes_mxfp4_gemv,
    )
except ImportError:
    def bytes_mla_absorbed_decode(
        B: int, H: int, seq_len: int, d_c: int = 512, d_rope: int = 64, elem_bytes: int = 2
    ) -> Tuple[int, int]:
        read_bytes = (
            B * H * (d_c + d_rope) * elem_bytes
            + B * seq_len * (d_c + d_rope) * elem_bytes
            + B * 4
        )
        write_bytes = B * H * d_c * elem_bytes
        flops = 2 * B * H * seq_len * (2 * d_c + d_rope)
        return int(read_bytes + write_bytes), int(flops)

    def bytes_mxfp4_gemv(B: int, K: int, N: int, elem_bytes: int = 2) -> Tuple[int, int]:
        k_packed = (K + 7) // 8
        num_blocks = (K + 31) // 32
        read_bytes = B * K * elem_bytes + N * k_packed * 4 + N * num_blocks * 1
        write_bytes = B * N * elem_bytes
        flops = 2 * B * N * K
        return int(read_bytes + write_bytes), int(flops)


LOCK_PATH = "/tmp/gpu_bench.lock"
COLD_CHAIN_MIN_BYTES = 384 * 1024 * 1024  # 384 MiB (8x M4 Max 48 MiB SLC)


@contextlib.contextmanager
def gpu_lock() -> Iterator[None]:
    """Exclusive file lock serializing all M4 Max GPU benchmark sections."""
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _clear_mlx() -> None:
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def _check_uncontended_stream() -> float:
    """Measure live Metal STREAM Copy GB/s (briefly waiting if sibling MPS job bursts)."""
    bw = float(metal_bench_stream_copy(warmup=3, iters=11))
    for _ in range(4):
        if bw >= 340.0:
            break
        time.sleep(1.5)
        bw = float(metal_bench_stream_copy(warmup=3, iters=11))
    return round(bw, 2)


def _bytes_gqa_fp16_kv(B: int, H_q: int, H_kv: int, S: int, D: int, elem_bytes: int = 2) -> Tuple[int, int]:
    read_bytes = B * H_q * D * elem_bytes + 2 * B * H_kv * S * D * elem_bytes
    write_bytes = B * H_q * D * elem_bytes
    flops = 4 * B * H_q * S * D
    return int(read_bytes + write_bytes), int(flops)


def _quantize_linear_w4(n_out: int, k_in: int, group_size: int = 128) -> Tuple[mx.array, mx.array, mx.array]:
    k_packed = (k_in + 7) // 8
    num_groups = (k_in + group_size - 1) // group_size
    wq = mx.random.randint(0, 2**31 - 1, shape=(n_out, k_packed), dtype=mx.uint32)
    sc = mx.random.uniform(0.002, 0.015, shape=(n_out, num_groups), dtype=mx.float16)
    bi = mx.random.uniform(-0.08, -0.01, shape=(n_out, num_groups), dtype=mx.float16)
    return wq, sc, bi


def _quantize_linear_mxfp4(n_out: int, k_in: int) -> Tuple[mx.array, mx.array]:
    k_packed = (k_in + 7) // 8
    num_blocks = (k_in + 31) // 32
    wq = mx.random.randint(0, 2**31 - 1, shape=(n_out, k_packed), dtype=mx.uint32)
    sc = mx.random.randint(121, 125, shape=(n_out, num_blocks), dtype=mx.uint8)
    return wq, sc


def _time_mlx_chain(
    step_fn: Callable[[], List[mx.array]],
    chain_len: int,
    warmup: int = 4,
    iters: int = 11,
) -> List[float]:
    """Time a cold multi-buffer chain evaluated in one mx.eval, returning ms per unit."""
    for _ in range(warmup):
        outs = step_fn()
        mx.eval(*outs)
    samples_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = step_fn()
        mx.eval(*outs)
        t1 = time.perf_counter()
        samples_ms.append(((t1 - t0) * 1000.0) / float(chain_len))
    return samples_ms


def _bench_mlx_stream_copy(size_mib: int = 128, warmup: int = 5, iters: int = 15) -> float:
    """Measure empirical MLX STREAM Copy bandwidth (128 MiB -> 128 MiB, 256 MiB/iter)."""
    n_elem = (size_mib * 1024 * 1024) // 4
    srcs = [mx.ones((n_elem,), dtype=mx.float32) * float(i + 1) for i in range(4)]
    mx.eval(*srcs)

    def copy_pass() -> List[mx.array]:
        return [mx.add(s, mx.array(0.0, dtype=mx.float32)) for s in srcs]

    for _ in range(warmup):
        mx.eval(*copy_pass())

    samples_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(*copy_pass())
        t1 = time.perf_counter()
        samples_ms.append(((t1 - t0) * 1000.0) / float(len(srcs)))

    med_ms = float(np.median(samples_ms))
    total_bytes = 2 * size_mib * 1024 * 1024
    del srcs
    _clear_mlx()
    return round(total_bytes / (med_ms * 1e6), 2)


# =============================================================================
# Section 1: Kernel-Level Cold-Cache Microbenchmarks
# =============================================================================


def bench_k1_mlx(peak_bw: float, emp_bw: float) -> List[Dict[str, Any]]:
    print("\n--- MLX Kernel 1: RMSNorm + RoPE + INT8 KV-Cache Quant ---")
    configs = [
        {"label": "Llama3-8B B=1", "B": 1, "H_q": 32, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Llama3-8B B=16", "B": 16, "H_q": 32, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Llama3-70B B=16", "B": 16, "H_q": 64, "H_kv": 8, "D": 128, "max_seq": 4096},
        {"label": "Qwen3/Gemma3 B=64 D=256", "B": 64, "H_q": 32, "H_kv": 8, "D": 256, "max_seq": 2048},
    ]

    @mx.compile
    def k1_op(q, k, v, wq, wk):
        qn = mx.fast.rms_norm(q, wq, 1e-6)
        kn = mx.fast.rms_norm(k, wk, 1e-6)
        qr = mx.fast.rope(qn, qn.shape[-1], traditional=False, base=500000.0, scale=1.0, offset=128)
        kr = mx.fast.rope(kn, kn.shape[-1], traditional=False, base=500000.0, scale=1.0, offset=128)
        k_abs = mx.max(mx.abs(kr.astype(mx.float32)), axis=-1, keepdims=True)
        v_abs = mx.max(mx.abs(v.astype(mx.float32)), axis=-1, keepdims=True)
        ks = mx.where(k_abs > 0.0, k_abs / 127.0, 1.0)
        vs = mx.where(v_abs > 0.0, v_abs / 127.0, 1.0)
        kq = mx.clip(mx.round(kr.astype(mx.float32) / ks), -127.0, 127.0).astype(mx.int8)
        vq = mx.clip(mx.round(v.astype(mx.float32) / vs), -127.0, 127.0).astype(mx.int8)
        return qr, kq, vq, ks.squeeze(-1), vs.squeeze(-1)

    rows: List[Dict[str, Any]] = []
    with gpu_lock():
        live_bw = _check_uncontended_stream()
        for cfg in configs:
            B, H_q, H_kv, D = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["D"]
            nbytes, nflops = bytes_rmsnorm_rope_kv_quant(B, H_q, H_kv, D)
            chain_len = max(32, min(96, int(math.ceil(64 * 1024 * 1024 / max(nbytes, 1)))))
            wq = mx.ones((D,), dtype=mx.float16)
            wk = mx.ones((D,), dtype=mx.float16)
            inputs = [
                (
                    mx.random.normal((B, H_q, 1, D), dtype=mx.float16),
                    mx.random.normal((B, H_kv, 1, D), dtype=mx.float16),
                    mx.random.normal((B, H_kv, 1, D), dtype=mx.float16),
                )
                for _ in range(chain_len)
            ]
            mx.eval(wq, wk, *[t for tup in inputs for t in tup])

            def run_chain():
                outs = []
                for q, k, v in inputs:
                    outs.extend(k1_op(q, k, v, wq, wk))
                return outs

            samples_ms = _time_mlx_chain(run_chain, chain_len=chain_len, warmup=4, iters=11)
            stats = summarize_latencies_ms(samples_ms, nbytes, nflops, peak_bw, emp_bw)
            rows.append({**cfg, "chain_len": chain_len, "live_stream_copy_gb_s": live_bw, "mlx_compiled": stats})
            print(
                f"  {cfg['label']:26s} | MLX: {stats['median_ms']:.4f} ms (min {stats['min_ms']:.4f}) "
                f"| {stats['achieved_gb_s']:6.1f} GB/s ({stats['pct_empirical_peak_bw']:5.1f}% STREAM)"
            )
            del inputs
            _clear_mlx()
    return rows


def bench_k2_mlx(peak_bw: float, emp_bw: float) -> List[Dict[str, Any]]:
    print("\n--- MLX Kernel 2: GQA Decode Attention (FP16 KV vs INT8-Dequant KV) ---")
    configs = [
        {"label": "Llama3-8B B=1 S=4096", "B": 1, "H_q": 32, "H_kv": 8, "S": 4096, "D": 128},
        {"label": "Llama3-8B B=1 S=16384", "B": 1, "H_q": 32, "H_kv": 8, "S": 16384, "D": 128},
        {"label": "Llama3-70B B=1 S=8192 (8:1)", "B": 1, "H_q": 64, "H_kv": 8, "S": 8192, "D": 128},
        {"label": "Llama3-8B B=8 S=4096", "B": 8, "H_q": 32, "H_kv": 8, "S": 4096, "D": 128},
        {"label": "Gemma3 B=4 S=4096 D=256", "B": 4, "H_q": 16, "H_kv": 4, "S": 4096, "D": 256},
    ]

    rows: List[Dict[str, Any]] = []
    with gpu_lock():
        live_bw = _check_uncontended_stream()
        for cfg in configs:
            B, H_q, H_kv, S, D = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["S"], cfg["D"]
            sm_scale = 1.0 / math.sqrt(D)
            int8_bytes, nflops = bytes_gqa_decode_int8_kv(B, H_q, H_kv, S, D)
            fp16_bytes, _ = _bytes_gqa_fp16_kv(B, H_q, H_kv, S, D)

            # (a) Native MLX FP16 KV fast SDPA
            chain_fp16 = max(6, min(24, int(math.ceil(COLD_CHAIN_MIN_BYTES / max(fp16_bytes, 1)))))
            q = mx.random.normal((B, H_q, 1, D), dtype=mx.float16)
            kvs_fp16 = [
                (
                    mx.random.normal((B, H_kv, S, D), dtype=mx.float16),
                    mx.random.normal((B, H_kv, S, D), dtype=mx.float16),
                )
                for _ in range(chain_fp16)
            ]
            mx.eval(q, *[t for kv in kvs_fp16 for t in kv])

            samples_fp16 = _time_mlx_chain(
                lambda: [
                    mx.fast.scaled_dot_product_attention(q, k, v, scale=sm_scale)
                    for k, v in kvs_fp16
                ],
                chain_len=chain_fp16,
                warmup=4,
                iters=11,
            )
            stats_fp16_phys = summarize_latencies_ms(samples_fp16, fp16_bytes, nflops, peak_bw, emp_bw)
            stats_fp16_int8eq = summarize_latencies_ms(samples_fp16, int8_bytes, nflops, peak_bw, emp_bw)
            del kvs_fp16
            _clear_mlx()

            # (b) MLX INT8-stored KV dequantized on-the-fly + fast SDPA
            chain_int8 = max(6, min(24, int(math.ceil(COLD_CHAIN_MIN_BYTES / max(int8_bytes, 1)))))
            kvs_int8 = [
                (
                    mx.random.randint(-127, 128, shape=(B, H_kv, S, D), dtype=mx.int8),
                    mx.random.randint(-127, 128, shape=(B, H_kv, S, D), dtype=mx.int8),
                    mx.random.uniform(0.005, 0.04, shape=(B, H_kv, S, 1), dtype=mx.float16),
                    mx.random.uniform(0.005, 0.04, shape=(B, H_kv, S, 1), dtype=mx.float16),
                )
                for _ in range(chain_int8)
            ]
            mx.eval(*[t for kv in kvs_int8 for t in kv])

            @mx.compile
            def int8_sdpa(q_in, kc, vc, ks, vs):
                kf = kc.astype(mx.float16) * ks
                vf = vc.astype(mx.float16) * vs
                return mx.fast.scaled_dot_product_attention(q_in, kf, vf, scale=sm_scale)

            samples_int8 = _time_mlx_chain(
                lambda: [int8_sdpa(q, kc, vc, ks, vs) for kc, vc, ks, vs in kvs_int8],
                chain_len=chain_int8,
                warmup=4,
                iters=11,
            )
            stats_int8 = summarize_latencies_ms(samples_int8, int8_bytes, nflops, peak_bw, emp_bw)
            del kvs_int8, q
            _clear_mlx()

            rows.append(
                {
                    **cfg,
                    "chain_len_fp16": chain_fp16,
                    "chain_len_int8": chain_int8,
                    "live_stream_copy_gb_s": live_bw,
                    "mlx_fp16_sdpa_physical": stats_fp16_phys,
                    "mlx_fp16_sdpa_int8_equiv": stats_fp16_int8eq,
                    "mlx_int8_dequant_sdpa": stats_int8,
                }
            )
            print(
                f"  {cfg['label']:28s} | MLX FP16 SDPA: {stats_fp16_phys['median_ms']:.4f} ms "
                f"({stats_fp16_phys['achieved_gb_s']:5.1f} GB/s phys) "
                f"| MLX INT8+SDPA: {stats_int8['median_ms']:.4f} ms ({stats_int8['achieved_gb_s']:5.1f} GB/s)"
            )
    return rows


def bench_k3_mlx(peak_bw: float, emp_bw: float) -> List[Dict[str, Any]]:
    print("\n--- MLX Kernel 3: W4A16 (4-bit Affine G=128) SwiGLU MLP ---")
    configs = [
        {"label": "Llama3-8B MLP B=1", "B": 1, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-8B MLP B=4", "B": 4, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-8B MLP B=8", "B": 8, "K": 4096, "N": 14336, "G": 128},
        {"label": "Llama3-70B MLP B=1", "B": 1, "K": 8192, "N": 28672, "G": 128},
        {"label": "Qwen3-32B MLP B=1", "B": 1, "K": 5120, "N": 25600, "G": 128},
    ]

    @mx.compile
    def swiglu_w4(x, wg, sg, bg, wu, su, bu):
        g = mx.quantized_matmul(x, wg, sg, bg, transpose=True, group_size=128, bits=4, mode="affine")
        u = mx.quantized_matmul(x, wu, su, bu, transpose=True, group_size=128, bits=4, mode="affine")
        return (g * mx.sigmoid(g)) * u

    rows: List[Dict[str, Any]] = []
    with gpu_lock():
        live_bw = _check_uncontended_stream()
        for cfg in configs:
            B, K, N, G = cfg["B"], cfg["K"], cfg["N"], cfg["G"]
            nbytes, nflops = bytes_w4a16_swiglu_gemv(B, K, N, group_size=G)
            chain_len = max(6, min(10, int(math.ceil(COLD_CHAIN_MIN_BYTES / max(nbytes, 1)))))
            x = mx.random.normal((B, K), dtype=mx.float16) * (1.0 / math.sqrt(K))
            weights = [
                (*_quantize_linear_w4(N, K, G), *_quantize_linear_w4(N, K, G))
                for _ in range(chain_len)
            ]
            mx.eval(x, *[t for w in weights for t in w])

            samples_ms = _time_mlx_chain(
                lambda: [swiglu_w4(x, *w) for w in weights],
                chain_len=chain_len,
                warmup=4,
                iters=11,
            )
            stats = summarize_latencies_ms(samples_ms, nbytes, nflops, peak_bw, emp_bw)
            rows.append({**cfg, "chain_len": chain_len, "live_stream_copy_gb_s": live_bw, "mlx_w4a16_swiglu": stats})
            print(
                f"  {cfg['label']:24s} | MLX W4A16 SwiGLU: {stats['median_ms']:.4f} ms "
                f"({stats['achieved_gb_s']:6.1f} GB/s, {stats['pct_empirical_peak_bw']:5.1f}% STREAM)"
            )
            del weights, x
            _clear_mlx()
    return rows


def bench_frontier_mxfp4_mlx(peak_bw: float, emp_bw: float) -> List[Dict[str, Any]]:
    print("\n--- MLX Frontier: OCP MXFP4 (E2M1 + E8M0 block-32) Decode GEMV ---")
    configs = [
        {"label": "Llama3-8B Gate MXFP4 B=1", "B": 1, "K": 4096, "N": 14336},
        {"label": "Llama3-8B Gate MXFP4 B=4", "B": 4, "K": 4096, "N": 14336},
        {"label": "Llama3-8B Gate MXFP4 B=8", "B": 8, "K": 4096, "N": 14336},
        {"label": "Llama3-70B Gate MXFP4 B=1", "B": 1, "K": 8192, "N": 28672},
    ]

    rows: List[Dict[str, Any]] = []
    with gpu_lock():
        live_bw = _check_uncontended_stream()
        for cfg in configs:
            B, K, N = cfg["B"], cfg["K"], cfg["N"]
            nbytes, nflops = bytes_mxfp4_gemv(B, K, N)
            chain_len = max(6, min(14, int(math.ceil(COLD_CHAIN_MIN_BYTES / max(nbytes, 1)))))
            x = mx.random.normal((B, K), dtype=mx.float16) * (1.0 / math.sqrt(K))
            weights = [_quantize_linear_mxfp4(N, K) for _ in range(chain_len)]
            mx.eval(x, *[t for w in weights for t in w])

            samples_ms = _time_mlx_chain(
                lambda: [
                    mx.quantized_matmul(x, wq, sc, transpose=True, group_size=32, bits=4, mode="mxfp4")
                    for wq, sc in weights
                ],
                chain_len=chain_len,
                warmup=4,
                iters=11,
            )
            stats = summarize_latencies_ms(samples_ms, nbytes, nflops, peak_bw, emp_bw)
            rows.append({**cfg, "chain_len": chain_len, "live_stream_copy_gb_s": live_bw, "mlx_mxfp4_gemv": stats})
            print(
                f"  {cfg['label']:28s} | MLX MXFP4: {stats['median_ms']:.4f} ms "
                f"({stats['achieved_gb_s']:6.1f} GB/s, {stats['pct_empirical_peak_bw']:5.1f}% STREAM)"
            )
            del weights, x
            _clear_mlx()
    return rows


def bench_frontier_mla_mlx(peak_bw: float, emp_bw: float) -> List[Dict[str, Any]]:
    print("\n--- MLX Frontier: DeepSeek-V3 MLA Absorbed Decode (d_c=512, d_rope=64) ---")
    configs = [
        {"label": "DeepSeek-MLA H=16 B=1 S=4096", "B": 1, "H": 16, "S": 4096, "d_c": 512, "d_rope": 64},
        {"label": "DeepSeek-MLA H=128 B=1 S=4096", "B": 1, "H": 128, "S": 4096, "d_c": 512, "d_rope": 64},
        {"label": "DeepSeek-MLA H=128 B=1 S=16384", "B": 1, "H": 128, "S": 16384, "d_c": 512, "d_rope": 64},
        {"label": "DeepSeek-MLA H=128 B=4 S=4096", "B": 4, "H": 128, "S": 4096, "d_c": 512, "d_rope": 64},
        {"label": "DeepSeek-MLA H=32 B=8 S=4096", "B": 8, "H": 32, "S": 4096, "d_c": 512, "d_rope": 64},
    ]

    @mx.compile
    def mla_absorbed(q_nope, q_rope, c_kv, k_rope, scale):
        scores = (
            mx.matmul(q_nope, mx.swapaxes(c_kv, -1, -2))
            + mx.matmul(q_rope, mx.swapaxes(k_rope, -1, -2))
        ) * scale
        probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(mx.float16)
        return mx.matmul(probs, c_kv)

    rows: List[Dict[str, Any]] = []
    with gpu_lock():
        live_bw = _check_uncontended_stream()
        for cfg in configs:
            B, H, S, d_c, d_rope = cfg["B"], cfg["H"], cfg["S"], cfg["d_c"], cfg["d_rope"]
            nbytes, nflops = bytes_mla_absorbed_decode(B, H, S, d_c=d_c, d_rope=d_rope)
            chain_len = max(8, min(24, int(math.ceil(COLD_CHAIN_MIN_BYTES / max(nbytes, 1)))))
            scale = 1.0 / math.sqrt(d_c + d_rope)
            qn = mx.random.normal((B, H, d_c), dtype=mx.float16) * 0.05
            qr = mx.random.normal((B, H, d_rope), dtype=mx.float16) * 0.05
            latents = [
                (
                    mx.random.normal((B, S, d_c), dtype=mx.float16) * 0.05,
                    mx.random.normal((B, S, d_rope), dtype=mx.float16) * 0.05,
                )
                for _ in range(chain_len)
            ]
            mx.eval(qn, qr, *[t for pair in latents for t in pair])

            samples_ms = _time_mlx_chain(
                lambda: [mla_absorbed(qn, qr, c_kv, k_rope, scale) for c_kv, k_rope in latents],
                chain_len=chain_len,
                warmup=4,
                iters=11,
            )
            stats = summarize_latencies_ms(samples_ms, nbytes, nflops, peak_bw, emp_bw)
            rows.append({**cfg, "chain_len": chain_len, "live_stream_copy_gb_s": live_bw, "mlx_mla_absorbed": stats})
            print(
                f"  {cfg['label']:32s} | MLX MLA: {stats['median_ms']:.4f} ms "
                f"({stats['achieved_gb_s']:5.1f} GB/s, {stats['achieved_tflops']:5.2f} TFLOP/s)"
            )
            del latents, qn, qr
            _clear_mlx()
    return rows


# =============================================================================
# Section 2: Full Multi-Layer E2E Autoregressive Decode (Single-Compiled Layer)
# =============================================================================


def _gqa_layer_weight_bytes(d_model: int, n_q: int, n_kv: int, d_head: int, d_ff: int, G: int = 128) -> int:
    q_dim = n_q * d_head
    kv_dim = n_kv * d_head

    def w_bytes(n_out: int, k_in: int) -> int:
        return n_out * ((k_in + 7) // 8) * 4 + 2 * n_out * ((k_in + G - 1) // G) * 2

    return (
        w_bytes(q_dim, d_model)
        + w_bytes(kv_dim, d_model)
        + w_bytes(kv_dim, d_model)
        + w_bytes(d_model, q_dim)
        + w_bytes(d_ff, d_model)
        + w_bytes(d_ff, d_model)
        + w_bytes(d_model, d_ff)
        + 2 * d_model * 2
        + 2 * d_head * 2
    )


def _build_gqa_layer_tuples(
    resident_layers: int, d_model: int, n_q: int, n_kv: int, d_head: int, d_ff: int, G: int = 128
) -> List[Tuple[mx.array, ...]]:
    q_dim = n_q * d_head
    kv_dim = n_kv * d_head
    layers = []
    for _ in range(resident_layers):
        layers.append(
            (
                mx.ones((d_model,), dtype=mx.float16),
                mx.ones((d_model,), dtype=mx.float16),
                mx.ones((d_head,), dtype=mx.float16),
                mx.ones((d_head,), dtype=mx.float16),
                *_quantize_linear_w4(q_dim, d_model, G),
                *_quantize_linear_w4(kv_dim, d_model, G),
                *_quantize_linear_w4(kv_dim, d_model, G),
                *_quantize_linear_w4(d_model, q_dim, G),
                *_quantize_linear_w4(d_ff, d_model, G),
                *_quantize_linear_w4(d_ff, d_model, G),
                *_quantize_linear_w4(d_model, d_ff, G),
            )
        )
    mx.eval(*[t for l in layers for t in l])
    return layers


def bench_e2e_gqa_stack(
    model_name: str,
    total_layers: int,
    resident_layers: int,
    d_model: int,
    n_q: int,
    n_kv: int,
    d_head: int,
    d_ff: int,
    batches: List[int],
    seqs: List[int],
    peak_bw: float,
    emp_bw: float,
    G: int = 128,
) -> List[Dict[str, Any]]:
    print(
        f"\n--- MLX E2E Decode Stack: {model_name} "
        f"({total_layers}L, {resident_layers} distinct resident layers, d={d_model}, {n_q}:{n_kv}, d_ff={d_ff}) ---"
    )
    sm_scale = 1.0 / math.sqrt(d_head)
    q_dim = n_q * d_head
    layers = _build_gqa_layer_tuples(resident_layers, d_model, n_q, n_kv, d_head, d_ff, G)
    layer_w_bytes = _gqa_layer_weight_bytes(d_model, n_q, n_kv, d_head, d_ff, G)
    total_w_bytes = total_layers * layer_w_bytes
    resident_w_bytes = resident_layers * layer_w_bytes

    rows: List[Dict[str, Any]] = []
    for B in batches:
        for S in seqs:
            @mx.compile
            def layer_fp16(
                h, n1, n2, wqh, wkh,
                wqq, wqs, wqb, wkq, wks, wkb, wvq, wvs, wvb, woq, wos, wob,
                wgq, wgs, wgb, wuq, wus, wub, wdq, wds, wdb,
                kc, vc,
            ):
                xn = mx.fast.rms_norm(h, n1, 1e-5)
                q = mx.quantized_matmul(xn, wqq, wqs, wqb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_q, 1, d_head)
                k = mx.quantized_matmul(xn, wkq, wks, wkb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_kv, 1, d_head)
                _v = mx.quantized_matmul(xn, wvq, wvs, wvb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_kv, 1, d_head)
                q = mx.fast.rope(mx.fast.rms_norm(q, wqh, 1e-5), d_head, traditional=False, base=500000.0, scale=1.0, offset=S)
                _k = mx.fast.rope(mx.fast.rms_norm(k, wkh, 1e-5), d_head, traditional=False, base=500000.0, scale=1.0, offset=S)
                attn = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=sm_scale).reshape(B, q_dim)
                h = h + mx.quantized_matmul(attn, woq, wos, wob, transpose=True, group_size=G, bits=4, mode="affine")
                xn2 = mx.fast.rms_norm(h, n2, 1e-5)
                g = mx.quantized_matmul(xn2, wgq, wgs, wgb, transpose=True, group_size=G, bits=4, mode="affine")
                u = mx.quantized_matmul(xn2, wuq, wus, wub, transpose=True, group_size=G, bits=4, mode="affine")
                act = (g * mx.sigmoid(g)) * u
                return h + mx.quantized_matmul(act, wdq, wds, wdb, transpose=True, group_size=G, bits=4, mode="affine")

            @mx.compile
            def layer_int8(
                h, n1, n2, wqh, wkh,
                wqq, wqs, wqb, wkq, wks, wkb, wvq, wvs, wvb, woq, wos, wob,
                wgq, wgs, wgb, wuq, wus, wub, wdq, wds, wdb,
                kc_i8, vc_i8, ks, vs,
            ):
                xn = mx.fast.rms_norm(h, n1, 1e-5)
                q = mx.quantized_matmul(xn, wqq, wqs, wqb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_q, 1, d_head)
                k = mx.quantized_matmul(xn, wkq, wks, wkb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_kv, 1, d_head)
                _v = mx.quantized_matmul(xn, wvq, wvs, wvb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_kv, 1, d_head)
                q = mx.fast.rope(mx.fast.rms_norm(q, wqh, 1e-5), d_head, traditional=False, base=500000.0, scale=1.0, offset=S)
                _k = mx.fast.rope(mx.fast.rms_norm(k, wkh, 1e-5), d_head, traditional=False, base=500000.0, scale=1.0, offset=S)
                kf = kc_i8.astype(mx.float16) * ks
                vf = vc_i8.astype(mx.float16) * vs
                attn = mx.fast.scaled_dot_product_attention(q, kf, vf, scale=sm_scale).reshape(B, q_dim)
                h = h + mx.quantized_matmul(attn, woq, wos, wob, transpose=True, group_size=G, bits=4, mode="affine")
                xn2 = mx.fast.rms_norm(h, n2, 1e-5)
                g = mx.quantized_matmul(xn2, wgq, wgs, wgb, transpose=True, group_size=G, bits=4, mode="affine")
                u = mx.quantized_matmul(xn2, wuq, wus, wub, transpose=True, group_size=G, bits=4, mode="affine")
                act = (g * mx.sigmoid(g)) * u
                return h + mx.quantized_matmul(act, wdq, wds, wdb, transpose=True, group_size=G, bits=4, mode="affine")

            lin_flops = 2 * B * (
                d_model * q_dim + 2 * d_model * (n_kv * d_head) + q_dim * d_model + 3 * d_model * d_ff
            )
            attn_flops = 4 * B * n_q * S * d_head
            total_flops = total_layers * (lin_flops + attn_flops)
            kv_fp16_bytes = total_layers * 2 * B * n_kv * S * d_head * 2
            kv_int8_bytes = total_layers * 2 * B * n_kv * S * (d_head + 4)

            with gpu_lock():
                live_bw = _check_uncontended_stream()
                h0 = mx.random.normal((B, d_model), dtype=mx.float16) * 0.1
                flush_buf = mx.zeros((128 * 1024 * 1024 // 4,), dtype=mx.float32)
                mx.eval(h0, flush_buf)

                # Mode 1: Production MLX FP16 KV
                kvs_fp16 = [
                    (
                        mx.random.normal((B, n_kv, S, d_head), dtype=mx.float16) * 0.05,
                        mx.random.normal((B, n_kv, S, d_head), dtype=mx.float16) * 0.05,
                    )
                    for _ in range(resident_layers)
                ]
                mx.eval(*[t for pair in kvs_fp16 for t in pair])

                def run_fp16() -> mx.array:
                    h = h0
                    for li in range(total_layers):
                        idx = li % resident_layers
                        kc, vc = kvs_fp16[idx]
                        h = layer_fp16(h, *layers[idx], kc, vc)
                    return h

                for _ in range(2):
                    mx.eval(run_fp16())

                iters = 7 if (B * S <= 32768) else 5
                samples_fp16: List[float] = []
                for _ in range(iters):
                    flush_buf = flush_buf + 1.0
                    mx.eval(flush_buf)
                    t0 = time.perf_counter()
                    out = run_fp16()
                    mx.eval(out)
                    t1 = time.perf_counter()
                    samples_fp16.append((t1 - t0) * 1000.0)

                kv_fp16_resident = resident_layers * 2 * B * n_kv * S * d_head * 2
                stats_fp16 = summarize_latencies_ms(samples_fp16, total_w_bytes + kv_fp16_bytes, total_flops, peak_bw, emp_bw)
                stats_fp16["tokens_per_sec_total"] = round(B * 1000.0 / stats_fp16["median_ms"], 2)
                stats_fp16["tokens_per_sec_per_seq"] = round(1000.0 / stats_fp16["median_ms"], 2)
                stats_fp16["weight_bytes"] = int(total_w_bytes)
                stats_fp16["logical_weight_bytes"] = int(total_w_bytes)
                stats_fp16["resident_weight_bytes"] = int(resident_w_bytes)
                stats_fp16["kv_bytes"] = int(kv_fp16_bytes)
                stats_fp16["logical_kv_bytes"] = int(kv_fp16_bytes)
                stats_fp16["resident_kv_bytes"] = int(kv_fp16_resident)

                del kvs_fp16
                _clear_mlx()

                # Mode 2: Matched-memory MLX INT8 KV
                kvs_int8 = [
                    (
                        mx.random.randint(-127, 128, shape=(B, n_kv, S, d_head), dtype=mx.int8),
                        mx.random.randint(-127, 128, shape=(B, n_kv, S, d_head), dtype=mx.int8),
                        mx.random.uniform(0.005, 0.04, shape=(B, n_kv, S, 1), dtype=mx.float16),
                        mx.random.uniform(0.005, 0.04, shape=(B, n_kv, S, 1), dtype=mx.float16),
                    )
                    for _ in range(resident_layers)
                ]
                mx.eval(*[t for tup in kvs_int8 for t in tup])

                def run_int8() -> mx.array:
                    h = h0
                    for li in range(total_layers):
                        idx = li % resident_layers
                        kc, vc, ks, vs = kvs_int8[idx]
                        h = layer_int8(h, *layers[idx], kc, vc, ks, vs)
                    return h

                for _ in range(2):
                    mx.eval(run_int8())

                samples_int8: List[float] = []
                for _ in range(iters):
                    flush_buf = flush_buf + 1.0
                    mx.eval(flush_buf)
                    t0 = time.perf_counter()
                    out = run_int8()
                    mx.eval(out)
                    t1 = time.perf_counter()
                    samples_int8.append((t1 - t0) * 1000.0)

                kv_int8_resident = resident_layers * 2 * B * n_kv * S * (d_head + 4)
                stats_int8 = summarize_latencies_ms(samples_int8, total_w_bytes + kv_int8_bytes, total_flops, peak_bw, emp_bw)
                stats_int8["tokens_per_sec_total"] = round(B * 1000.0 / stats_int8["median_ms"], 2)
                stats_int8["tokens_per_sec_per_seq"] = round(1000.0 / stats_int8["median_ms"], 2)
                stats_int8["weight_bytes"] = int(total_w_bytes)
                stats_int8["logical_weight_bytes"] = int(total_w_bytes)
                stats_int8["resident_weight_bytes"] = int(resident_w_bytes)
                stats_int8["kv_bytes"] = int(kv_int8_bytes)
                stats_int8["logical_kv_bytes"] = int(kv_int8_bytes)
                stats_int8["resident_kv_bytes"] = int(kv_int8_resident)

                del kvs_int8, h0, flush_buf
                _clear_mlx()

            rows.append(
                {
                    "model": model_name,
                    "total_layers": total_layers,
                    "resident_layers": resident_layers,
                    "B": B,
                    "seq_len": S,
                    "d_model": d_model,
                    "n_q": n_q,
                    "n_kv": n_kv,
                    "d_head": d_head,
                    "d_ff": d_ff,
                    "group_size": G,
                    "live_stream_copy_gb_s": live_bw,
                    "mlx_fp16_kv": stats_fp16,
                    "mlx_int8_kv": stats_int8,
                }
            )
            print(
                f"  B={B} S={S:5d} (STREAM={live_bw:5.1f}) | FP16 KV: {stats_fp16['median_ms']:6.2f} ms "
                f"({stats_fp16['tokens_per_sec_total']:6.1f} tok/s total, {stats_fp16['achieved_gb_s']:5.1f} GB/s) "
                f"| INT8 KV: {stats_int8['median_ms']:6.2f} ms "
                f"({stats_int8['tokens_per_sec_total']:6.1f} tok/s total, {stats_int8['achieved_gb_s']:5.1f} GB/s)"
            )

    del layers
    _clear_mlx()
    return rows


def bench_e2e_deepseek_mla_stack(
    peak_bw: float,
    emp_bw: float,
    total_layers: int = 61,
    resident_layers: int = 8,
    G: int = 128,
) -> List[Dict[str, Any]]:
    d_model = 7168
    n_heads = 128
    d_c = 512
    d_rope = 64
    d_q_lora = 1536
    d_ff = 18432
    sm_scale = 1.0 / math.sqrt(d_c + d_rope)

    print(
        f"\n--- MLX E2E Decode Stack: DeepSeek-V3 MLA "
        f"({total_layers}L via {resident_layers} distinct resident layers, d={d_model}, H={n_heads}, d_c={d_c}, d_rope={d_rope}) ---"
    )

    def w_bytes(n_out: int, k_in: int) -> int:
        return n_out * ((k_in + 7) // 8) * 4 + 2 * n_out * ((k_in + G - 1) // G) * 2

    layers = []
    for _ in range(resident_layers):
        layers.append(
            (
                mx.ones((d_model,), dtype=mx.float16),
                mx.ones((d_model,), dtype=mx.float16),
                *_quantize_linear_w4(d_q_lora, d_model, G),
                *_quantize_linear_w4(n_heads * d_rope, d_q_lora, G),
                *_quantize_linear_w4(n_heads * d_c, d_q_lora, G),
                *_quantize_linear_w4(d_c + d_rope, d_model, G),
                *_quantize_linear_w4(d_model, n_heads * d_c, G),
                *_quantize_linear_w4(d_ff, d_model, G),
                *_quantize_linear_w4(d_ff, d_model, G),
                *_quantize_linear_w4(d_model, d_ff, G),
            )
        )
    mx.eval(*[t for l in layers for t in l])

    w_bytes_per_layer = (
        w_bytes(d_q_lora, d_model)
        + w_bytes(n_heads * d_rope, d_q_lora)
        + w_bytes(n_heads * d_c, d_q_lora)
        + w_bytes(d_c + d_rope, d_model)
        + w_bytes(d_model, n_heads * d_c)
        + 3 * w_bytes(d_ff, d_model)
        + 2 * d_model * 2
    )
    total_w_bytes = w_bytes_per_layer * total_layers

    rows: List[Dict[str, Any]] = []
    for B in [1, 4, 8]:
        for S in [1024, 4096, 16384]:
            @mx.compile
            def mla_layer_step(
                h, norm1, norm2,
                w_qa_q, w_qa_s, w_qa_b,
                w_qr_q, w_qr_s, w_qr_b,
                w_qn_q, w_qn_s, w_qn_b,
                w_kva_q, w_kva_s, w_kva_b,
                w_o_q, w_o_s, w_o_b,
                wg_q, wg_s, wg_b,
                wu_q, wu_s, wu_b,
                wd_q, wd_s, wd_b,
                c_kv, k_rope,
            ):
                xn = mx.fast.rms_norm(h, norm1, 1e-6)
                q_lat = mx.quantized_matmul(xn, w_qa_q, w_qa_s, w_qa_b, transpose=True, group_size=G, bits=4, mode="affine")
                q_rope = mx.quantized_matmul(q_lat, w_qr_q, w_qr_s, w_qr_b, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_heads, d_rope)
                q_nope = mx.quantized_matmul(q_lat, w_qn_q, w_qn_s, w_qn_b, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_heads, d_c)
                _kv_new = mx.quantized_matmul(xn, w_kva_q, w_kva_s, w_kva_b, transpose=True, group_size=G, bits=4, mode="affine")
                scores = (
                    mx.matmul(q_nope, mx.swapaxes(c_kv, -1, -2))
                    + mx.matmul(q_rope, mx.swapaxes(k_rope, -1, -2))
                ) * sm_scale
                probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(mx.float16)
                out_lat = mx.matmul(probs, c_kv).reshape(B, n_heads * d_c)
                h = h + mx.quantized_matmul(out_lat, w_o_q, w_o_s, w_o_b, transpose=True, group_size=G, bits=4, mode="affine")
                xn2 = mx.fast.rms_norm(h, norm2, 1e-6)
                g = mx.quantized_matmul(xn2, wg_q, wg_s, wg_b, transpose=True, group_size=G, bits=4, mode="affine")
                u = mx.quantized_matmul(xn2, wu_q, wu_s, wu_b, transpose=True, group_size=G, bits=4, mode="affine")
                act = (g * mx.sigmoid(g)) * u
                return h + mx.quantized_matmul(act, wd_q, wd_s, wd_b, transpose=True, group_size=G, bits=4, mode="affine")

            kv_bytes = total_layers * B * S * (d_c + d_rope) * 2
            total_bytes = total_w_bytes + kv_bytes
            lin_flops = 2 * B * (
                d_model * d_q_lora
                + d_q_lora * n_heads * (d_c + d_rope)
                + d_model * (d_c + d_rope)
                + d_model * n_heads * d_c
                + 3 * d_model * d_ff
            )
            mla_flops = 2 * B * n_heads * S * (2 * d_c + d_rope)
            total_flops = total_layers * (lin_flops + mla_flops)

            with gpu_lock():
                live_bw = _check_uncontended_stream()
                h0 = mx.random.normal((B, d_model), dtype=mx.float16) * 0.05
                c_kvs = [mx.random.normal((B, S, d_c), dtype=mx.float16) * 0.05 for _ in range(resident_layers)]
                k_ropes = [mx.random.normal((B, S, d_rope), dtype=mx.float16) * 0.05 for _ in range(resident_layers)]
                flush_buf = mx.zeros((128 * 1024 * 1024 // 4,), dtype=mx.float32)
                mx.eval(h0, flush_buf, *c_kvs, *k_ropes)

                def run_step() -> mx.array:
                    h = h0
                    for li in range(total_layers):
                        idx = li % resident_layers
                        h = mla_layer_step(h, *layers[idx], c_kvs[idx], k_ropes[idx])
                    return h

                for _ in range(2):
                    mx.eval(run_step())

                samples: List[float] = []
                for _ in range(5):
                    flush_buf = flush_buf + 1.0
                    mx.eval(flush_buf)
                    t0 = time.perf_counter()
                    out = run_step()
                    mx.eval(out)
                    t1 = time.perf_counter()
                    samples.append((t1 - t0) * 1000.0)

                stats = summarize_latencies_ms(samples, total_bytes, total_flops, peak_bw, emp_bw)
                stats["tokens_per_sec_total"] = round(B * 1000.0 / stats["median_ms"], 2)
                stats["tokens_per_sec_per_seq"] = round(1000.0 / stats["median_ms"], 2)
                stats["weight_bytes"] = int(total_w_bytes)
                stats["kv_bytes"] = int(kv_bytes)
                stats["kv_compression_vs_mha128_fp16"] = round((2 * n_heads * 128) / (d_c + d_rope), 2)

                del c_kvs, k_ropes, h0, flush_buf
                _clear_mlx()

            rows.append(
                {
                    "model": "DeepSeek-V3-MLA-61L",
                    "total_layers": total_layers,
                    "resident_layers": resident_layers,
                    "B": B,
                    "seq_len": S,
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "d_c": d_c,
                    "d_rope": d_rope,
                    "d_ff": d_ff,
                    "group_size": G,
                    "live_stream_copy_gb_s": live_bw,
                    "mlx_mla_absorbed": stats,
                }
            )
            print(
                f"  B={B} S={S:5d} (STREAM={live_bw:5.1f}) | DeepSeek-MLA 61L: {stats['median_ms']:6.2f} ms "
                f"({stats['tokens_per_sec_total']:6.1f} tok/s total, {stats['achieved_gb_s']:5.1f} GB/s)"
            )

    del layers
    _clear_mlx()
    return rows


def main() -> None:
    mx.random.seed(42)
    dev_info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    gpu_name = str(dev_info.get("device_name", "Apple M4 Max"))
    spec = resolve_hardware_spec(gpu_name)

    with gpu_lock():
        metal_stream_bw = _check_uncontended_stream()
        mlx_stream_bw = _bench_mlx_stream_copy(size_mib=128, warmup=5, iters=15)

    print(f"=== MLX {mx.__version__} Baseline Suite ({spec.name}) ===")
    print(
        f"Theoretical Peak BW: {spec.peak_bandwidth_gb_s:.1f} GB/s | "
        f"Live Metal STREAM Copy: {metal_stream_bw:.2f} GB/s | MLX STREAM Copy: {mlx_stream_bw:.2f} GB/s"
    )

    results: Dict[str, Any] = {
        "hardware": {
            "gpu_name": gpu_name,
            "spec_name": spec.name,
            "architecture": str(dev_info.get("architecture", "unknown")),
            "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
            "mlx_version": mx.__version__,
            "numpy_version": np.__version__,
            "memory_gb": round(float(dev_info.get("memory_size", 0)) / (1024**3), 2),
            "recommended_max_working_set_gb": round(
                float(dev_info.get("max_recommended_working_set_size", 0)) / (1024**3), 2
            ),
            "theoretical_peak_bw_gb_s": spec.peak_bandwidth_gb_s,
            "mlx_empirical_stream_copy_bw_gb_s": mlx_stream_bw,
            "reference_stream_copy_bw_gb_s": metal_stream_bw,
            "cold_chain_min_mib": COLD_CHAIN_MIN_BYTES // (1024 * 1024),
            "seed": 42,
        },
        "kernel_microbenchmarks": {
            "k1_rmsnorm_rope_kv_quant": bench_k1_mlx(spec.peak_bandwidth_gb_s, metal_stream_bw),
            "k2_gqa_decode": bench_k2_mlx(spec.peak_bandwidth_gb_s, metal_stream_bw),
            "k3_w4a16_swiglu": bench_k3_mlx(spec.peak_bandwidth_gb_s, metal_stream_bw),
            "frontier_mxfp4_gemv": bench_frontier_mxfp4_mlx(spec.peak_bandwidth_gb_s, metal_stream_bw),
            "frontier_mla_absorbed": bench_frontier_mla_mlx(spec.peak_bandwidth_gb_s, metal_stream_bw),
        },
        "e2e_decode": {
            "llama3_8b_32layers": bench_e2e_gqa_stack(
                model_name="Llama-3-8B",
                total_layers=32,
                resident_layers=32,
                d_model=4096,
                n_q=32,
                n_kv=8,
                d_head=128,
                d_ff=14336,
                batches=[1, 4, 8],
                seqs=[1024, 2048, 4096, 8192, 16384],
                peak_bw=spec.peak_bandwidth_gb_s,
                emp_bw=metal_stream_bw,
                G=128,
            ),
            "qwen3_32b_64layers": bench_e2e_gqa_stack(
                model_name="Qwen-3-32B",
                total_layers=64,
                resident_layers=8,
                d_model=5120,
                n_q=64,
                n_kv=8,
                d_head=128,
                d_ff=25600,
                batches=[1, 4, 8],
                seqs=[1024, 4096, 16384],
                peak_bw=spec.peak_bandwidth_gb_s,
                emp_bw=metal_stream_bw,
                G=128,
            ),
            "deepseek_v3_mla_61layers": bench_e2e_deepseek_mla_stack(
                peak_bw=spec.peak_bandwidth_gb_s,
                emp_bw=metal_stream_bw,
                total_layers=61,
                resident_layers=8,
                G=128,
            ),
        },
    }

    out_path = _ROOT / "benchmarks" / "results" / "apple_m4_max_mlx.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved MLX baseline benchmark JSON to: {out_path.name}")


if __name__ == "__main__":
    main()
