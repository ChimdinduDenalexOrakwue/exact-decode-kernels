"""Exact roofline byte-traffic models, hardware specs, and statistical benchmarking utilities.

All HBM / Unified Memory bandwidth numbers are computed strictly from the minimum
algorithmic global memory bytes moved (exact reads + writes of inputs and outputs)
divided by measured median kernel latency. Never includes redundant unfused
intermediate traffic in the fused kernel's byte numerator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_bandwidth_gb_s: float  # Architectural theoretical peak memory bandwidth (GB/s, decimal 1e9)
    peak_fp16_tflops: float     # Theoretical FP16 dense TFLOP/s
    l2_or_slc_mb: float         # L2 cache (NVIDIA) or System-Level Cache (Apple Silicon) size in MB


KNOWN_HARDWARE_SPECS: Dict[str, HardwareSpec] = {
    "Apple M4 Max": HardwareSpec(
        name="Apple M4 Max (40-core GPU, 128 GB Unified Memory)",
        peak_bandwidth_gb_s=546.0,
        peak_fp16_tflops=18.4,
        l2_or_slc_mb=48.0,
    ),
    "A100-SXM4-40GB": HardwareSpec(
        name="NVIDIA A100-SXM4-40GB",
        peak_bandwidth_gb_s=1555.0,
        peak_fp16_tflops=312.0,
        l2_or_slc_mb=40.0,
    ),
    "A100-SXM4-80GB": HardwareSpec(
        name="NVIDIA A100-SXM4-80GB",
        peak_bandwidth_gb_s=2039.0,
        peak_fp16_tflops=312.0,
        l2_or_slc_mb=40.0,
    ),
    "A100-PCIE-40GB": HardwareSpec(
        name="NVIDIA A100-PCIE-40GB",
        peak_bandwidth_gb_s=1555.0,
        peak_fp16_tflops=312.0,
        l2_or_slc_mb=40.0,
    ),
    "NVIDIA L4": HardwareSpec(
        name="NVIDIA L4",
        peak_bandwidth_gb_s=300.0,
        peak_fp16_tflops=121.0,
        l2_or_slc_mb=48.0,
    ),
    "Tesla T4": HardwareSpec(
        name="NVIDIA Tesla T4",
        peak_bandwidth_gb_s=320.0,
        peak_fp16_tflops=65.0,
        l2_or_slc_mb=4.0,
    ),
    "NVIDIA H100": HardwareSpec(
        name="NVIDIA H100-80GB",
        peak_bandwidth_gb_s=3350.0,
        peak_fp16_tflops=989.0,
        l2_or_slc_mb=50.0,
    ),
}


def resolve_hardware_spec(gpu_name: str) -> HardwareSpec:
    """Match a detected GPU string to its architectural roofline spec."""
    g = gpu_name.upper()
    if "M4 MAX" in g:
        return KNOWN_HARDWARE_SPECS["Apple M4 Max"]
    if "A100" in g and "80GB" in g:
        return KNOWN_HARDWARE_SPECS["A100-SXM4-80GB"]
    if "A100" in g and "PCIE" in g:
        return KNOWN_HARDWARE_SPECS["A100-PCIE-40GB"]
    if "A100" in g:
        return KNOWN_HARDWARE_SPECS["A100-SXM4-40GB"]
    if "H100" in g:
        return KNOWN_HARDWARE_SPECS["NVIDIA H100"]
    if "L4" in g:
        return KNOWN_HARDWARE_SPECS["NVIDIA L4"]
    if "T4" in g:
        return KNOWN_HARDWARE_SPECS["Tesla T4"]
    return HardwareSpec(name=gpu_name, peak_bandwidth_gb_s=0.0, peak_fp16_tflops=0.0, l2_or_slc_mb=40.0)


# =============================================================================
# Minimum Algorithmic Global Memory Traffic (Bytes) & FLOPs
# =============================================================================


def bytes_rmsnorm_rope_kv_quant(
    B: int, H_q: int, H_kv: int, D: int, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM traffic (bytes) & FLOPs for Kernel 1.

    Reads:
      - Q [B, H_q, D] * elem_bytes
      - K [B, H_kv, D] * elem_bytes
      - V [B, H_kv, D] * elem_bytes
      - w_q [D], w_k [D] * elem_bytes
      - cos/sin active positions [B, D/2] * 2 * elem_bytes
      - positions [B] * 4
    Writes:
      - Q_out [B, H_q, D] * elem_bytes
      - K_cache_i8 [B, H_kv, D] * 1
      - V_cache_i8 [B, H_kv, D] * 1
      - K_scale [B, H_kv] * 4
      - V_scale [B, H_kv] * 4
    """
    read_bytes = (
        B * (H_q + 2 * H_kv) * D * elem_bytes
        + 2 * D * elem_bytes
        + B * D * elem_bytes
        + B * 4
    )
    write_bytes = (
        B * H_q * D * elem_bytes
        + B * 2 * H_kv * D * 1
        + B * 2 * H_kv * 4
    )
    # Approximate arithmetic FLOPs: RMSNorm (~4D) + RoPE (~3D) + quant (~3D)
    flops = B * H_q * (7 * D) + B * H_kv * (10 * D) + B * H_kv * (3 * D)
    return int(read_bytes + write_bytes), int(flops)


def bytes_gqa_decode_int8_kv(
    B: int, H_q: int, H_kv: int, seq_len: int, D: int, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM traffic (bytes) & FLOPs for Kernel 2 (INT8 KV cache).

    Reads:
      - Q [B, H_q, D] * elem_bytes
      - K_cache_i8 [B, H_kv, seq_len, D] * 1
      - V_cache_i8 [B, H_kv, seq_len, D] * 1
      - K_scale [B, H_kv, seq_len] * 4
      - V_scale [B, H_kv, seq_len] * 4
    Writes:
      - O [B, H_q, D] * elem_bytes
    """
    read_bytes = (
        B * H_q * D * elem_bytes
        + 2 * B * H_kv * seq_len * D * 1
        + 2 * B * H_kv * seq_len * 4
    )
    write_bytes = B * H_q * D * elem_bytes
    # 2 * D FMAs for QK^T and 2 * D FMAs for PV per (B, H_q, seq_len)
    flops = 4 * B * H_q * seq_len * D
    return int(read_bytes + write_bytes), int(flops)


def bytes_w4a16_swiglu_gemv(
    B: int, K: int, N: int, group_size: int = 128, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM traffic (bytes) & FLOPs for Kernel 3 (W4A16 SwiGLU GEMV).

    Reads:
      - X [B, K] * elem_bytes
      - W_gate_q [N, ceil(K/8)] * 4 + W_up_q [N, ceil(K/8)] * 4
      - S_gate, Z_gate, S_up, Z_up: 4 * [N, ceil(K/group_size)] * 2 (FP16)
    Writes:
      - Y [B, N] * elem_bytes
    """
    k_packed = (K + 7) // 8
    num_groups = (K + group_size - 1) // group_size
    read_bytes = (
        B * K * elem_bytes
        + 2 * N * k_packed * 4
        + 4 * N * num_groups * 2
    )
    write_bytes = B * N * elem_bytes
    # Two GEMMs (gate + up): 2 * (2 * B * N * K) + SwiGLU (~5 * B * N)
    flops = 4 * B * N * K + 5 * B * N
    return int(read_bytes + write_bytes), int(flops)


def summarize_latencies_ms(
    samples_ms: Iterable[float],
    total_bytes: int,
    total_flops: int,
    peak_bw_gb_s: float,
    empirical_peak_bw_gb_s: Optional[float] = None,
) -> Dict[str, float]:
    """Compute robust latency & roofline metrics from millisecond timing samples."""
    arr = np.asarray(list(samples_ms), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples_ms must be non-empty")
    median_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    min_ms = float(np.min(arr))
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))

    # Decimal GB/s = bytes / (seconds * 1e9) = bytes / (ms * 1e6)
    achieved_gb_s = float(total_bytes / (median_ms * 1e6)) if median_ms > 0 else 0.0
    achieved_tflops = float(total_flops / (median_ms * 1e9)) if median_ms > 0 else 0.0
    pct_theoretical = (100.0 * achieved_gb_s / peak_bw_gb_s) if peak_bw_gb_s > 0 else 0.0
    res: Dict[str, float] = {
        "median_ms": round(median_ms, 5),
        "p95_ms": round(p95_ms, 5),
        "min_ms": round(min_ms, 5),
        "mean_ms": round(mean_ms, 5),
        "std_ms": round(std_ms, 5),
        "bytes": int(total_bytes),
        "flops": int(total_flops),
        "arithmetic_intensity": round(total_flops / max(total_bytes, 1), 3),
        "achieved_gb_s": round(achieved_gb_s, 2),
        "achieved_tflops": round(achieved_tflops, 4),
        "pct_theoretical_peak_bw": round(pct_theoretical, 2),
    }
    if empirical_peak_bw_gb_s and empirical_peak_bw_gb_s > 0:
        res["pct_empirical_peak_bw"] = round(100.0 * achieved_gb_s / empirical_peak_bw_gb_s, 2)
    return res
