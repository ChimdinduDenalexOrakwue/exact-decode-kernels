# Exact GPU Decode Kernels (`exact-decode-kernels`)

[![Live Explorer](https://img.shields.io/badge/Live_Explorer-exact--decode--kernels.pages.dev-16735B)](https://exact-decode-kernels.pages.dev)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25245315.svg)](https://doi.org/10.5281/zenodo.25245315)
[![CI](https://github.com/ChimdinduDenalexOrakwue/exact-decode-kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/exact-decode-kernels/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Try the roofline explorer in your browser:** **[exact-decode-kernels.pages.dev](https://exact-decode-kernels.pages.dev)** · **Preprint (Zenodo Concept DOI):** **[`10.5281/zenodo.25245315`](https://doi.org/10.5281/zenodo.25245315)**.

## Why GPU Decoding Spends Most of Its Time Waiting

When a language model writes one word at a time, modern GPUs do very little math per byte moved. Instead, they spend almost all their time hauling billions of weights and past attention caches (`KV caches`) from memory to compute cores.

Standard eager PyTorch runs dozens of tiny steps back to back. Each step writes data out to main memory and reads it back again, wasting bandwidth and launch time.

**`exact-decode-kernels`** fuses those steps into custom GPU kernels for **NVIDIA CUDA (Triton)** and **Apple Silicon (Metal 3.1)**. Every hardware-benchmarked shape is checked against exact `FP64` math and timed after flushing `128 MiB` of GPU cache.

---

## What Is Inside

### 1. Three Core Fused Decode Kernels (`K1–K3`)

1. **K1 — Fused Norm + RoPE + INT8 KV Write (`rmsnorm_rope_kv_quant`):** Packs ~10 eager ops into one GPU launch, cutting memory traffic **`4.83×`**. Safe across zeros, tiny denormals (`1e-30`), and large floats with zero `NaN`s.
2. **K2 — Split-KV INT8 GQA Attention (`gqa_decode_int8_kv`):** Unpacks `INT8` keys and values on the fly inside fast GPU registers, cutting KV memory **`48.4%`** vs. `FP16`. Reaches **`302.8 GB/s`** (`74.6%` of STREAM Copy) on Apple M4 Max and up to **`13.87×`** over `torch.compile` on NVIDIA Tesla T4.
3. **K3 — Fused 4-Bit Weight + SwiGLU MLP (`w4a16_swiglu_gemv`):** Unpacks `INT4` weights inside registers with zero spills. Hits **`242.8 GB/s` (`100.3%` STREAM)** on Tesla T4 and **`395.0 GB/s` (`97.3%` STREAM)** on Apple M4 Max at batch size `1`.

### 2. Persistent `MetalGraph` Runtime (Apple Silicon)

Recording a 32-layer Llama-3-8B step (`321` ops) into one `MTLCommandBuffer` cuts warm dispatch cost sharply. Cost drops from **`121.4 µs/op`** (1 op/buffer) to **`4.78–1.33 µs/op`** (**`25×–91×`** lower warm launch cost). This warm replay path stays separate from the `3.423 ms` 8 MiB host-copy path.

### 3. Extended 2025/2026 Decode Kernels (Metal 3.1 Hardware + Triton Source)

All timings below come from **Apple M4 Max (Metal 3.1)**. The matching extended Triton files in `triton_kernels/` run **source-level (`ast.parse`) and CPU NumPy unit tests only**. They have **zero CUDA hardware runs**.

- **DeepSeek-V3 Latent Attention (`MLA`, single-layer Metal):** Cuts KV cache size **`56.9×–71.1×`** vs. `FP16` attention. Hits **`4.88 TFLOP/s`** at `H=128, S=8192`.
- **INT4 & Bit-Exact OCP FP8-E4M3 KV Attention:** `INT4` cuts KV memory **`3.56×`** (`94.1 GB/s`). Bit-exact `FP8-E4M3` (`256/256` exact codes) reaches **`184.0 GB/s`**.
- **PagedAttention Block Tables:** Handles ragged physical pages up to **`281.6 GB/s`** (`69.9%` STREAM) in `FP16`. `INT8` reaches **`164.8 GB/s`** (`-45.6%` to `-47.4%` vs. contiguous).
- **OCP Microscaling FP4 (`MXFP4`):** Decodes `4,060/4,060` normal `E2M1 + E8M0` values bit-exactly. Hits **`361.7 GB/s`** (`89.8%` STREAM) on Llama-3-70B `B=1`.

---

## Verified Real-Hardware Benchmarks

All runs flush **`128 MiB`** of GPU cache before every timed step, anchor roofline percent to measured **STREAM Copy**, and match `FP64` reference outputs. Full raw JSON files live in [`benchmarks/results/`](benchmarks/results/).

### 1. NVIDIA Tesla T4 (CUDA 13.0, Triton 3.8.0, STREAM Copy `242.1 GB/s`)

| Kernel & Shape | Triton Median (ms) | Achieved BW (GB/s) | % STREAM | vs. Eager | vs. `torch.compile` | vs. FP16 Baseline | Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| K1 Llama3-8B `B=1` | 0.0111 | 2.1 | — | **76.28×** | **1.71×** | — | 1.22e-04 |
| K1 Qwen3/Gemma3 `B=64 D=256` | 0.0553 | 52.8 | 21.8% | **10.00×** | **2.47×** | — | 1.95e-03 |
| K2 Llama3-8B `B=1 S=16384` | 0.2708 | 127.8 | 52.8% | **10.48×** | **7.12×** | **4.24×** | 2.44e-04 |
| K2 Gemma3 `B=4 S=4096 D=256` | 0.2726 | 125.2 | 51.7% | **10.53×** | **13.87×** | **4.56×** | 1.50e-05 |
| K3 Llama3-8B MLP `B=1` | 0.2571 | **242.8** | **100.3%** | **92.72×** | **6.99×** | **3.73×** | 0.00e+00 |
| K3 Qwen3-32B MLP `B=1` | 0.6535 | 213.2 | 88.0% | **79.44×** | **6.91×** | **10.90×** | 0.00e+00 |
| K3 Llama3-70B MLP `B=1` | 2.0949 | 119.2 | 49.2% | **46.02×** | **4.13×** | **5.92×** | 0.00e+00 |

*Note on T4 `K3` (`B=1` and `B=4/16`):* At `B=1`, high ratios over FP16 cuBLAS (`10.90×` / `5.92×` vs. `3.76×` roofline) partly reflect 70 W T4 throttling on cuBLAS. At `B=4/16` on `SM75`, Triton's FMA path trails cuBLAS (`0.69×`/`0.19×`). On `SM80+`, `K3` switches to Tensor-Core `tl.dot`.

### 2. Apple M4 Max (Metal 3.1, 40-Core GPU, STREAM Copy `405.9 GB/s`)

M4 Max **FP32** peak is `18.4 TFLOP/s` (`33.7 FLOP/byte` ridge). **FP16** peak is `~34.1–36.8 TFLOP/s` (`~62.4–67.4 FLOP/byte` ridge). Metal vs. PyTorch MPS speedups compare wall time vs. wall time. GPU kernel time appears alongside.

| Kernel & Shape | Metal GPU (ms) | Metal Wall (ms) | Achieved BW (GB/s) | % STREAM | vs. MPS Eager (Wall / GPU) | vs. FP16 Baseline (Wall / GPU) | Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| K1 Qwen3/Gemma3 `B=64 D=256` | 0.0171 | 0.2348 | 170.8 | 42.1% | **23.70×** / 325.4× | — | 9.77e-04 |
| K2 Llama3-8B `B=1 S=16384` | 0.1403 | 0.4780 | 246.8 | 60.8% | **18.05×** / 61.5× | **20.49×** / 69.8× | 2.44e-04 |
| K2 Llama3-70B `B=1 S=8192` | 0.0871 | 0.3285 | 199.0 | 49.0% | **40.16×** / 151.4× | **44.39×** / 167.4× | 4.88e-04 |
| K2 Llama3-8B `B=8 S=4096` | 0.2290 | 0.4803 | **302.8** | **74.6%** | **56.88×** / 119.3× | **54.17×** / 113.6× | 4.88e-04 |
| K3 Llama3-8B MLP `B=1` | 0.1903 | 0.4465 | 328.1 | 80.8% | **138.93×** / 326.1× | **3.37×** / 7.91× | 0.00e+00 |
| K3 Llama3-8B MLP `B=8` | 0.2537 | 0.5154 | 247.0 | 60.9% | **120.83×** / 245.4× | **3.50×** / 7.12× | 4.00e-06 |
| K3 Llama3-70B MLP `B=1` | 0.6319 | 0.9407 | **395.0** | **97.3%** | **260.47×** / 387.8× | **4.05×** / 6.02× | 0.00e+00 |
| Extended Paged-FP16 `B=8 S=4096` | 0.4772 | — | **281.6** | **69.9%** | **45.84×** / 63.3× | — | 1.50e-05 |
| Extended MXFP4 70B `B=1` | 0.3452 | — | **361.7** | **89.8%** | **3.11×** / 5.03× | — | 0.00e+00 |

### 3. End-to-End Multi-Layer Decode: `MetalGraph` vs. Apple MLX `0.32.5`

We benchmark full decode steps (`S+1` scatter and attend) with bit-identical inputs (`max|Δh_in| == 0.0`). Tests run on **Llama-3-8B** (`32` layers, `3.71 GB` weights) and **Qwen-3-32B** (`64` logical layers via an `8`-layer ring buffer, `2.07 GB` resident). `MetalGraph` cuts KV memory **`48.4%`** vs. `FP16` (`8.86 GB` vs. `17.18 GB` on Llama-3-8B `B=8, S=16384`). It pulls ahead sharply at long contexts and larger batches.

| Model & Shape | Metal Wall (ms) | Metal `tok/s` (Wall) | MLX FP16-KV `tok/s` | MLX INT8-KV `tok/s` | Wall vs. MLX FP16 | Wall vs. MLX INT8 |
|---|---:|---:|---:|---:|---:|---:|
| Llama3-8B `B=1, S=1024` | 11.05 | 90.5 | 97.8 | 87.8 | 0.93× | **1.03×** |
| Llama3-8B `B=1, S=16384` | 23.49 | 42.6 | 58.9 | 35.6 | 0.72× | **1.20×** |
| Llama3-8B `B=4, S=16384` | 28.31 | 141.3 | 95.2 | 44.3 | **1.48×** | **3.19×** |
| Llama3-8B `B=8, S=8192` | 33.17 | 241.2 | 205.8 | 89.9 | **1.17×** | **2.68×** |
| Llama3-8B `B=8, S=16384` | 46.69 | **171.3** | 139.7 | 48.2 | **1.23×** | **3.55×** |
| Qwen3-32B `B=4, S=16384` | 110.41 | 36.2 | 22.4 | 16.2 | **1.62×** | **2.23×** |
| Qwen3-32B `B=8, S=16384` | 127.45 | **62.8** | 36.0 | 19.4 | **1.75×** | **3.24×** |

*Honest limits:* At `B=1` short context on Apple Silicon, MLX `FP16-KV` stays `1.07×–1.39×` faster in wall time. `MetalGraph` still wins on `INT8-KV` (`1.03×–3.55×`) and beats both `FP16-KV` and `INT8-KV` at `B=4..8, S=8K..16K` (`1.17×–1.75×` vs. `FP16`, `2.23×–3.55×` vs. `INT8`). Multi-layer MLA/MoE decode remains future work (single-layer Metal MLA microbenchmarks only). Extended Triton kernels have zero CUDA runs (AST + CPU NumPy tests only).

---

## Install, Test & Reproduce

```bash
pip install .               # Core NumPy + bundled Apple Metal 3.1 shaders/runtime
pip install -e ".[mlx]"     # Add Apple MLX for E2E comparisons
pip install -e ".[cuda]"    # Add PyTorch + Triton on NVIDIA GPUs

# 1. Run standalone verifier (24/24 core parity + roofline math + hygiene)
python3 verify_kernels.py

# 2. Run core (24/24) + extended Metal/CPU (54/54) parity suites
pytest -v tests/test_parity_metal.py tests/test_frontier_parity.py

# 3. Re-run hardware benchmarks
python3 benchmarks/bench_metal.py
python3 benchmarks/bench_frontier.py
python3 benchmarks/bench_e2e_decode.py
python3 benchmarks/bench_cuda_triton.py
```

---

## Citation

> Chimdindu Denalex Orakwue (2026). *Feeding the GPU: Fused Memory-Bound Decode Kernels for Unified-Memory Apple Silicon*. Zenodo. https://doi.org/10.5281/zenodo.25245315

---

## Repository Layout & License

- `src/inference_kernels/`: Exact `FP64` references, roofline byte counters, Metal `ctypes` / `MetalGraph` wrappers, and Triton launchers.
- `triton_kernels/`: Core `K1–K3` (CUDA-benchmarked on Tesla T4) and extended (`MLA`, `INT4/FP8`, `Paged`, `MXFP4`) Triton sources (AST + CPU NumPy tests only; zero CUDA runs).
- `metal_kernels/`: Native Metal 3.1 shaders (`.metal`), Objective-C++ persistent runtimes (`.mm`), and build scripts.
- `benchmarks/` & `tests/`: Reproducible hardware suites, raw JSON results, and `78` parity tests.
- `web/`: Interactive roofline explorer at **[exact-decode-kernels.pages.dev](https://exact-decode-kernels.pages.dev)**.

**Author:** Chimdindu Denalex Orakwue ([ORCID: 0009-0003-9851-042X](https://orcid.org/0009-0003-9851-042X)) · **License:** [MIT](LICENSE).
