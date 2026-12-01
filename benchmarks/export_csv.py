"""Export verified cold-cache JSON benchmarks to a flat, tidy CSV table."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


FIELDNAMES = [
    "platform",
    "gpu",
    "kernel",
    "config",
    "kernel_median_ms",
    "kernel_wall_ms",
    "kernel_p95_ms",
    "achieved_gb_s",
    "theoretical_peak_gb_s",
    "empirical_stream_gb_s",
    "pct_peak_bw",
    "pct_stream_bw",
    "primary_baseline_name",
    "primary_baseline_ms",
    "speedup_vs_primary",
    "secondary_baseline_name",
    "secondary_baseline_ms",
    "speedup_vs_secondary",
    "parity_max_err",
    "bytes",
    "flops",
]


def build_rows(results_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    cuda = json.loads((results_dir / "nvidia_cuda_triton.json").read_text())
    hw_c = cuda["hardware"]
    for r in cuda["kernel1_rmsnorm_rope_kv_quant"]:
        m = r["triton"]
        rows.append(
            {
                "platform": "nvidia_triton",
                "gpu": hw_c["gpu_name"],
                "kernel": "kernel1_rmsnorm_rope_kv_quant",
                "config": r["label"],
                "kernel_median_ms": m["median_ms"],
                "kernel_wall_ms": m["median_ms"],
                "kernel_p95_ms": m["p95_ms"],
                "achieved_gb_s": m["achieved_gb_s"],
                "theoretical_peak_gb_s": hw_c["theoretical_peak_bw_gb_s"],
                "empirical_stream_gb_s": hw_c["empirical_stream_copy_bw_gb_s"],
                "pct_peak_bw": m["pct_theoretical_peak_bw"],
                "pct_stream_bw": m["pct_empirical_peak_bw"],
                "primary_baseline_name": "pytorch_compile_max_autotune",
                "primary_baseline_ms": r["pytorch_compile_max_autotune"]["median_ms"],
                "speedup_vs_primary": r["speedup_vs_compile"],
                "secondary_baseline_name": "pytorch_eager",
                "secondary_baseline_ms": r["pytorch_eager"]["median_ms"],
                "speedup_vs_secondary": r["speedup_vs_eager"],
                "parity_max_err": r["parity_max_q_err"],
                "bytes": m["bytes"],
                "flops": m["flops"],
            }
        )
    for r in cuda["kernel2_gqa_decode_int8_kv"]:
        m = r["triton"]
        rows.append(
            {
                "platform": "nvidia_triton",
                "gpu": hw_c["gpu_name"],
                "kernel": "kernel2_gqa_decode_int8_kv",
                "config": r["label"],
                "kernel_median_ms": m["median_ms"],
                "kernel_wall_ms": m["median_ms"],
                "kernel_p95_ms": m["p95_ms"],
                "achieved_gb_s": m["achieved_gb_s"],
                "theoretical_peak_gb_s": hw_c["theoretical_peak_bw_gb_s"],
                "empirical_stream_gb_s": hw_c["empirical_stream_copy_bw_gb_s"],
                "pct_peak_bw": m["pct_theoretical_peak_bw"],
                "pct_stream_bw": m["pct_empirical_peak_bw"],
                "primary_baseline_name": "pytorch_fp16_sdpa_enable_gqa",
                "primary_baseline_ms": r["pytorch_fp16_sdpa"]["median_ms"],
                "speedup_vs_primary": r["speedup_vs_fp16_sdpa"],
                "secondary_baseline_name": "pytorch_int8_dequant_sdpa_enable_gqa",
                "secondary_baseline_ms": r["pytorch_int8_dequant_sdpa"]["median_ms"],
                "speedup_vs_secondary": r["speedup_vs_int8_dequant_sdpa"],
                "parity_max_err": r["parity_max_err"],
                "bytes": m["bytes"],
                "flops": m["flops"],
            }
        )
    for r in cuda["kernel3_w4a16_swiglu_gemv"]:
        m = r["triton"]
        rows.append(
            {
                "platform": "nvidia_triton",
                "gpu": hw_c["gpu_name"],
                "kernel": "kernel3_w4a16_swiglu_gemv",
                "config": r["label"],
                "kernel_median_ms": m["median_ms"],
                "kernel_wall_ms": m["median_ms"],
                "kernel_p95_ms": m["p95_ms"],
                "achieved_gb_s": m["achieved_gb_s"],
                "theoretical_peak_gb_s": hw_c["theoretical_peak_bw_gb_s"],
                "empirical_stream_gb_s": hw_c["empirical_stream_copy_bw_gb_s"],
                "pct_peak_bw": m["pct_theoretical_peak_bw"],
                "pct_stream_bw": m["pct_empirical_peak_bw"],
                "primary_baseline_name": "pytorch_cublas_fp16_mlp",
                "primary_baseline_ms": r["pytorch_cublas_fp16_mlp"]["median_ms"],
                "speedup_vs_primary": r["speedup_vs_cublas_fp16_mlp"],
                "secondary_baseline_name": "pytorch_compile_w4a16",
                "secondary_baseline_ms": r["pytorch_compile_w4a16"]["median_ms"],
                "speedup_vs_secondary": r["speedup_vs_compile"],
                "parity_max_err": r["parity_max_err"],
                "bytes": m["bytes"],
                "flops": m["flops"],
            }
        )

    metal = json.loads((results_dir / "apple_m4_max_metal.json").read_text())
    hw_m = metal["hardware"]
    for r in metal["kernel1_rmsnorm_rope_kv_quant"]:
        g = r["metal_gpu"]
        w = r["metal_wall"]
        rows.append(
            {
                "platform": "apple_metal",
                "gpu": hw_m["gpu_name"],
                "kernel": "kernel1_rmsnorm_rope_kv_quant",
                "config": r["label"],
                "kernel_median_ms": g["median_ms"],
                "kernel_wall_ms": w["median_ms"],
                "kernel_p95_ms": w["p95_ms"],
                "achieved_gb_s": g["achieved_gb_s"],
                "theoretical_peak_gb_s": hw_m["theoretical_peak_bw_gb_s"],
                "empirical_stream_gb_s": hw_m["empirical_stream_copy_bw_gb_s"],
                "pct_peak_bw": g["pct_theoretical_peak_bw"],
                "pct_stream_bw": g["pct_empirical_peak_bw"],
                "primary_baseline_name": "pytorch_mps_eager_wall",
                "primary_baseline_ms": r["pytorch_mps_eager"]["median_ms"],
                "speedup_vs_primary": r["speedup_vs_mps_eager_wall_time"],
                "secondary_baseline_name": "pytorch_mps_eager_gpu_ratio",
                "secondary_baseline_ms": r["pytorch_mps_eager"]["median_ms"],
                "speedup_vs_secondary": r["speedup_vs_mps_eager_gpu_time"],
                "parity_max_err": r["parity_max_q_err"],
                "bytes": g["bytes"],
                "flops": g["flops"],
            }
        )
    for r in metal["kernel2_gqa_decode_int8_kv"]:
        g = r["metal_gpu"]
        w = r["metal_wall"]
        rows.append(
            {
                "platform": "apple_metal",
                "gpu": hw_m["gpu_name"],
                "kernel": "kernel2_gqa_decode_int8_kv",
                "config": r["label"],
                "kernel_median_ms": g["median_ms"],
                "kernel_wall_ms": w["median_ms"],
                "kernel_p95_ms": w["p95_ms"],
                "achieved_gb_s": g["achieved_gb_s"],
                "theoretical_peak_gb_s": hw_m["theoretical_peak_bw_gb_s"],
                "empirical_stream_gb_s": hw_m["empirical_stream_copy_bw_gb_s"],
                "pct_peak_bw": g["pct_theoretical_peak_bw"],
                "pct_stream_bw": g["pct_empirical_peak_bw"],
                "primary_baseline_name": "pytorch_mps_fp16_sdpa_wall",
                "primary_baseline_ms": r["pytorch_mps_fp16_sdpa"]["median_ms"],
                "speedup_vs_primary": r["speedup_vs_mps_fp16_sdpa_wall_time"],
                "secondary_baseline_name": "pytorch_mps_int8_dequant_sdpa_wall",
                "secondary_baseline_ms": r["pytorch_mps_int8_dequant_sdpa"]["median_ms"],
                "speedup_vs_secondary": r["speedup_vs_mps_int8_dequant_sdpa_wall_time"],
                "parity_max_err": r["parity_max_err"],
                "bytes": g["bytes"],
                "flops": g["flops"],
            }
        )
    for r in metal["kernel3_w4a16_swiglu_gemv"]:
        g = r["metal_gpu"]
        w = r["metal_wall"]
        rows.append(
            {
                "platform": "apple_metal",
                "gpu": hw_m["gpu_name"],
                "kernel": "kernel3_w4a16_swiglu_gemv",
                "config": r["label"],
                "kernel_median_ms": g["median_ms"],
                "kernel_wall_ms": w["median_ms"],
                "kernel_p95_ms": w["p95_ms"],
                "achieved_gb_s": g["achieved_gb_s"],
                "theoretical_peak_gb_s": hw_m["theoretical_peak_bw_gb_s"],
                "empirical_stream_gb_s": hw_m["empirical_stream_copy_bw_gb_s"],
                "pct_peak_bw": g["pct_theoretical_peak_bw"],
                "pct_stream_bw": g["pct_empirical_peak_bw"],
                "primary_baseline_name": "pytorch_mps_fp16_mlp_wall",
                "primary_baseline_ms": r["pytorch_mps_fp16_mlp"]["median_ms"],
                "speedup_vs_primary": r["speedup_vs_mps_fp16_mlp_wall_time"],
                "secondary_baseline_name": "pytorch_mps_w4a16_eager_wall",
                "secondary_baseline_ms": r["pytorch_mps_w4a16_eager"]["median_ms"],
                "speedup_vs_secondary": r["speedup_vs_mps_w4a16_eager_wall_time"],
                "parity_max_err": r["parity_max_err"],
                "bytes": g["bytes"],
                "flops": g["flops"],
            }
        )

    return rows


def main() -> None:
    rdir = Path(__file__).resolve().parent / "results"
    rows = build_rows(rdir)
    out_csv = rdir / "verified_benchmarks.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
