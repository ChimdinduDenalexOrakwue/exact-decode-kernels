"""Generate unified hardware roofline Markdown report from verified JSON benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _fmt_ms(v: float) -> str:
    return f"{v:.4f}"


def generate_report(results_dir: Path) -> str:
    metal_path = results_dir / "apple_m4_max_metal.json"
    cuda_path = results_dir / "nvidia_cuda_triton.json"

    lines: List[str] = [
        "# Verified Hardware Roofline & Speedup Report",
        "",
        "All latency measurements use cold-cache flushing (128 MiB L2 flush on NVIDIA CUDA; 128 MiB SLC flush on Apple Metal) between every timed iteration, proper warmup, hardware GPU event timestamps, and verified numerical parity against exact FP64 references.",
        "",
    ]

    if cuda_path.exists():
        data: Dict[str, Any] = json.loads(cuda_path.read_text())
        hw = data["hardware"]
        lines += [
            f"## 1. NVIDIA CUDA / Triton ({hw['gpu_name']})",
            "",
            f"- **GPU:** `{hw['gpu_name']}` ({hw['sm_count']} SMs, {hw['vram_gb']} GB VRAM)",
            f"- **Stack:** Driver `{hw['driver_version']}`, CUDA `{hw['cuda_version']}`, PyTorch `{hw['pytorch_version']}`, Triton `{hw['triton_version']}`",
            f"- **Roofline Peak:** `{hw['theoretical_peak_bw_gb_s']:.1f} GB/s` theoretical | `{hw['empirical_stream_copy_bw_gb_s']:.1f} GB/s` empirical STREAM copy (with {hw['l2_flush_mib']} MiB L2 flush)",
            "",
            "### Kernel 1: Fused RMSNorm + RoPE + INT8 KV-Cache Write (Triton)",
            "",
            "| Config | Triton Median (ms) | Triton p95 (ms) | Achieved BW (GB/s) | PyTorch Eager (ms) | `torch.compile` (ms) | Speedup vs Eager | Speedup vs Compile | Max Q Err |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in data["kernel1_rmsnorm_rope_kv_quant"]:
            t = r["triton"]
            e = r["pytorch_eager"]
            c = r["pytorch_compile_max_autotune"]
            c_ms = _fmt_ms(c["median_ms"]) if "median_ms" in c else "N/A"
            sp_c = f"{r['speedup_vs_compile']:.2f}x" if r.get("speedup_vs_compile") else "N/A"
            lines.append(
                f"| {r['label']} | {_fmt_ms(t['median_ms'])} | {_fmt_ms(t['p95_ms'])} | {t['achieved_gb_s']:.1f} | "
                f"{_fmt_ms(e['median_ms'])} | {c_ms} | **{r['speedup_vs_eager']:.2f}x** | **{sp_c}** | {r['parity_max_q_err']:.2e} |"
            )

        lines += [
            "",
            "### Kernel 2: Fused Split-KV GQA Decode Attention with INT8 KV Cache (Triton)",
            "",
            "| Config | Triton Median (ms) | Triton p95 (ms) | Achieved BW (GB/s) | % Peak / % STREAM | INT8+SDPA (ms) | `torch.compile` (ms) | FP16 SDPA (ms) | vs INT8+SDPA | vs Compile | vs FP16 SDPA | Max Err |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in data["kernel2_gqa_decode_int8_kv"]:
            t = r["triton"]
            d = r["pytorch_int8_dequant_sdpa"]
            c = r["pytorch_compile_int8_dequant_sdpa"]
            f16 = r["pytorch_fp16_sdpa"]
            c_ms = _fmt_ms(c["median_ms"]) if "median_ms" in c else "N/A"
            sp_c = f"{r['speedup_vs_compile']:.2f}x" if r.get("speedup_vs_compile") else "N/A"
            lines.append(
                f"| {r['label']} | {_fmt_ms(t['median_ms'])} | {_fmt_ms(t['p95_ms'])} | {t['achieved_gb_s']:.1f} | "
                f"{t['pct_theoretical_peak_bw']:.1f}% / {t.get('pct_empirical_peak_bw', 0.0):.1f}% | "
                f"{_fmt_ms(d['median_ms'])} | {c_ms} | {_fmt_ms(f16['median_ms'])} | "
                f"**{r['speedup_vs_int8_dequant_sdpa']:.2f}x** | **{sp_c}** | **{r['speedup_vs_fp16_sdpa']:.2f}x** | {r['parity_max_err']:.2e} |"
            )

        lines += [
            "",
            "### Kernel 3: Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU MLP (Triton)",
            "",
            "| Config | Triton Median (ms) | Triton p95 (ms) | Achieved BW (GB/s) | % Peak / % STREAM | W4A16 Eager (ms) | `torch.compile` (ms) | cuBLAS FP16 (ms) | vs Eager | vs Compile | vs FP16 | Max Err |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in data["kernel3_w4a16_swiglu_gemv"]:
            t = r["triton"]
            e = r["pytorch_w4a16_eager"]
            c = r["pytorch_compile_w4a16"]
            f16 = r["pytorch_cublas_fp16_mlp"]
            c_ms = _fmt_ms(c["median_ms"]) if "median_ms" in c else "N/A"
            sp_c = f"{r['speedup_vs_compile']:.2f}x" if r.get("speedup_vs_compile") else "N/A"
            lines.append(
                f"| {r['label']} | {_fmt_ms(t['median_ms'])} | {_fmt_ms(t['p95_ms'])} | {t['achieved_gb_s']:.1f} | "
                f"{t['pct_theoretical_peak_bw']:.1f}% / {t.get('pct_empirical_peak_bw', 0.0):.1f}% | "
                f"{_fmt_ms(e['median_ms'])} | {c_ms} | {_fmt_ms(f16['median_ms'])} | "
                f"**{r['speedup_vs_w4a16_eager']:.2f}x** | **{sp_c}** | **{r['speedup_vs_cublas_fp16_mlp']:.2f}x** | {r['parity_max_err']:.2e} |"
            )
        lines.append("")

    if metal_path.exists():
        data = json.loads(metal_path.read_text())
        hw = data["hardware"]
        lines += [
            f"## 2. Apple Silicon Custom Metal Shaders ({hw['gpu_name']})",
            "",
            f"- **GPU:** `{hw['spec_name']}` ({hw['os']})",
            f"- **Stack:** `{hw['metal_compiler']}`, PyTorch MPS `{hw['pytorch_version']}`",
            f"- **Roofline Peak:** `{hw['theoretical_peak_bw_gb_s']:.1f} GB/s` theoretical | `{hw['empirical_stream_copy_bw_gb_s']:.1f} GB/s` empirical STREAM copy (with {hw['slc_flush_mib']} MiB SLC flush)",
            "- **Timing note:** Metal reports both hardware GPU execution time (`GPUStartTime`/`GPUEndTime`, used for achieved GB/s) and end-to-end host-synchronized wall time (`Metal Wall`, directly apples-to-apples with PyTorch MPS `torch.mps.synchronize()` wall time).",
            "",
            "### Kernel 1: Fused RMSNorm + RoPE + INT8 KV-Cache Write (Metal)",
            "",
            "| Config | Metal GPU (ms) | Metal Wall (ms) | Achieved BW (GB/s) | PyTorch MPS Eager (ms) | Speedup (GPU) | Speedup (Wall) | Max Q Err |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in data["kernel1_rmsnorm_rope_kv_quant"]:
            g = r["metal_gpu"]
            w = r["metal_wall"]
            m = r["pytorch_mps_eager"]
            lines.append(
                f"| {r['label']} | {_fmt_ms(g['median_ms'])} | {_fmt_ms(w['median_ms'])} | "
                f"{g['achieved_gb_s']:.1f} | {_fmt_ms(m['median_ms'])} | **{r['speedup_vs_mps_eager_gpu_time']:.2f}x** | "
                f"**{r['speedup_vs_mps_eager_wall_time']:.2f}x** | {r['parity_max_q_err']:.2e} |"
            )

        lines += [
            "",
            "### Kernel 2: Fused Split-KV GQA Decode Attention with INT8 KV Cache (Metal)",
            "",
            "| Config | Metal Wall (ms) | Metal GPU (ms) | Achieved BW (GB/s) | % Peak / % STREAM | MPS INT8+SDPA (ms) | MPS FP16 SDPA (ms) | vs INT8+SDPA (Wall / GPU) | vs FP16 SDPA (Wall / GPU) | Max Err |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in data["kernel2_gqa_decode_int8_kv"]:
            g = r["metal_gpu"]
            w = r["metal_wall"]
            d = r["pytorch_mps_int8_dequant_sdpa"]
            f16 = r["pytorch_mps_fp16_sdpa"]
            sp_d_wall = r["speedup_vs_mps_int8_dequant_sdpa_wall_time"]
            sp_d_gpu = r["speedup_vs_mps_int8_dequant_sdpa_gpu_time"]
            sp_f_wall = r["speedup_vs_mps_fp16_sdpa_wall_time"]
            sp_f_gpu = r["speedup_vs_mps_fp16_sdpa_gpu_time"]
            lines.append(
                f"| {r['label']} | {_fmt_ms(w['median_ms'])} | {_fmt_ms(g['median_ms'])} | {g['achieved_gb_s']:.1f} | "
                f"{g['pct_theoretical_peak_bw']:.1f}% / {g.get('pct_empirical_peak_bw', 0.0):.1f}% | {_fmt_ms(d['median_ms'])} | "
                f"{_fmt_ms(f16['median_ms'])} | **{sp_d_wall:.2f}x** / {sp_d_gpu:.2f}x | "
                f"**{sp_f_wall:.2f}x** / {sp_f_gpu:.2f}x | {r['parity_max_err']:.2e} |"
            )

        lines += [
            "",
            "### Kernel 3: Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU MLP (Metal)",
            "",
            "| Config | Metal Wall (ms) | Metal GPU (ms) | Achieved BW (GB/s) | % Peak / % STREAM | MPS W4A16 Eager (ms) | MPS FP16 MLP (ms) | vs W4A16 Eager (Wall / GPU) | vs FP16 MLP (Wall / GPU) | Max Err |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in data["kernel3_w4a16_swiglu_gemv"]:
            g = r["metal_gpu"]
            w = r["metal_wall"]
            e = r["pytorch_mps_w4a16_eager"]
            f16 = r["pytorch_mps_fp16_mlp"]
            sp_e_wall = r["speedup_vs_mps_w4a16_eager_wall_time"]
            sp_e_gpu = r["speedup_vs_mps_w4a16_eager_gpu_time"]
            sp_f_wall = r["speedup_vs_mps_fp16_mlp_wall_time"]
            sp_f_gpu = r["speedup_vs_mps_fp16_mlp_gpu_time"]
            lines.append(
                f"| {r['label']} | {_fmt_ms(w['median_ms'])} | {_fmt_ms(g['median_ms'])} | {g['achieved_gb_s']:.1f} | "
                f"{g['pct_theoretical_peak_bw']:.1f}% / {g.get('pct_empirical_peak_bw', 0.0):.1f}% | {_fmt_ms(e['median_ms'])} | "
                f"{_fmt_ms(f16['median_ms'])} | **{sp_e_wall:.2f}x** / {sp_e_gpu:.2f}x | "
                f"**{sp_f_wall:.2f}x** / {sp_f_gpu:.2f}x | {r['parity_max_err']:.2e} |"
            )
        lines.append("")

    report = "\n".join(lines)
    (results_dir / "roofline_summary.md").write_text(report)
    return report


if __name__ == "__main__":
    rdir = Path(__file__).resolve().parent / "results"
    txt = generate_report(rdir)
    print(f"Wrote {rdir / 'roofline_summary.md'} ({len(txt)} chars)")
