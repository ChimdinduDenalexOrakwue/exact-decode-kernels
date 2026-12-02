# `exact-decode-kernels`: Memory-Roofline Fused GPU Kernels for FP64-Verified LLM Decoding

[![CI](https://github.com/ChimdinduDenalexOrakwue/exact-decode-kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/exact-decode-kernels/actions/workflows/ci.yml)
[![Backends](https://img.shields.io/badge/backends-Triton%20CUDA%20%7C%20Metal%203.1-C84B31)](#how-it-works-the-core-idea)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-2457C5)](#verify--run-locally)
[![License: MIT](https://img.shields.io/badge/license-MIT-16735B)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--9851--042X-A6CE39.svg)](https://orcid.org/0009-0003-9851-042X)

## The Problem in Plain English

When a large language model writes an answer one token at a time, your GPU is almost never bottlenecked by arithmetic speed — it is **sitting idle waiting for bytes to arrive from memory**. Generating a single token (`B = 1`) forces the chip to stream gigabytes of model weights and the entire conversation's key-value (**KV**) cache out of main memory just to run a tiny handful of multiply-adds on each byte.

That mismatch is the **memory wall**. Standard PyTorch execution makes it dramatically worse: every transformer layer fires off a chain of separate operations — normalizing activations, applying rotary position embeddings, quantizing and scattering the KV cache, expanding Grouped-Query Attention heads, unpacking 4-bit weights into full FP16 scratch matrices, multiplying, and gating. Each unfused step forces the GPU to write intermediate buffers out to slow global memory (HBM or Apple Silicon Unified Memory) only to haul them straight back in milliseconds later.

**`exact-decode-kernels`** eliminates those wasted round-trips by fusing all three autoregressive decode-step bottlenecks — **RMSNorm+RoPE+INT8 KV scatter**, **Split-KV INT8 GQA attention**, and **W4A16 (4-bit weights, 16-bit activations) groupwise SwiGLU GEMV** — in **Triton (NVIDIA CUDA)** and native **Metal 3.1 (Apple Silicon)**. Under strict cold-cache benchmarking, these kernels saturate **`100.3%` of empirical STREAM memory-copy bandwidth on NVIDIA Tesla T4 (`242.8 GB/s`)** and **`102.4%` on Apple M4 Max (`394.8 GB/s`)** (slightly exceeding 50/50 read/write STREAM copy because `B = 1` GEMV is `>99%` reads), while passing verification against an independent FP64 reference oracle across **24/24** adversarial edge-shape tests (`0.00e+00` error on `B = 1` W4A16 benchmark shapes, bit-exact untouched KV slots, `0` `NaN`/`Inf`).

<p align="center">
  <img src="docs/figures/roofline_bandwidth_ceiling.svg" alt="Cold-cache memory bandwidth roofline on NVIDIA Tesla T4 (Triton) and Apple M4 Max (Metal 3.1)" width="100%" />
</p>

---

## Why Standard Approaches Fall Short

- **Unfused pre-attention overhead & numerical fragility (Kernel 1):** Running Q/K RMSNorm, NeoX RoPE, per-head absmax reductions, symmetric INT8 quantization, and KV-cache scatter as ~10 eager PyTorch ops burns launch latency and global memory bandwidth — and naive inverse-RMS arithmetic overflows on extreme FP16 activations (`±1e4`) or collapses to `NaN` on denormals (`1e-30`).
- **KV-cache bandwidth bloat in long-context GQA (Kernel 2):** Reading FP16 KV caches consumes twice the memory traffic of INT8, yet naive quantized attention dequantizes the entire KV cache back into FP16 global memory before invoking SDPA, erasing the savings.
- **Dequantize-then-GEMM waste on 4-bit weights (Kernel 3):** Materializing dequantized FP16 weight matrices in HBM before calling cuBLAS or MPS adds a full global write and read pass, while naive 3D tensor unpacking in Triton spills registers and stalls well below hardware bandwidth.
- **Warm-cache benchmark illusions:** Looping a microbenchmark over the same small tensor without flushing GPU caches reports inflated "L2 bandwidth" numbers that vanish during real multi-layer LLM decoding. Every single latency reported here flushes **128 MiB of L2 (CUDA)** or **128 MiB of Apple System-Level Cache (SLC)** before every timed iteration, compares against zero-copy `F.scaled_dot_product_attention(..., enable_gqa=True)`, and computes effective GB/s strictly from **minimum algorithmic global memory bytes** (`src/inference_kernels/roofline.py`).

---

## How It Works (The Core Idea)

### The Intuition: Touch Slow Memory Once, Compute Everything in Registers & SRAM

A decode kernel can never run faster than the time it takes to stream the minimum necessary model weights and KV bytes across the memory bus. Our design moves every intermediate step — normalization, rotary rotation, scale factors, 4-bit nibble unpacking, SiLU gating, and online softmax — into ultra-fast on-chip registers and shared SRAM so that every weight nibble and INT8 KV entry crosses slow global memory **exactly once**, while every edge case (odd dimensions, zero-length contexts, ragged batches, all-zeros, denormals, and `±1e4` extremes) is verified against an independent FP64 reference oracle.

### Architecture of the Three Fused Kernels

1. **Kernel 1 — Fused RMSNorm + NeoX RoPE + Symmetric INT8 KV Scatter (`rmsnorm_rope_kv_quant`)**
   - Collapses ~10 unfused eager ops (Q/K RMSNorm, half-split RoPE, per-head absmax reductions, symmetric `[-127, 127]` INT8 quantization, and KV-cache scatter writes) into a single launch.
   - Uses a 3-regime overflow/underflow-safe FP32 inverse-RMS path that keeps denormals (`1e-30`), extreme activations (`±1e4` FP16 / `±1e20` FP32), and all-zero vectors completely free of `NaN`/`Inf`.
2. **Kernel 2 — Fused Split-KV GQA Decode Attention with On-the-Fly INT8 Dequant (`gqa_decode_int8_kv`)**
   - Single-pass FP32 online softmax (`exp2`) dequantizing INT8 `K`/`V` tiles in registers/SRAM with zero FP16 KV materialization in HBM.
   - **Triton:** Architecture-adaptive dispatch — SM80+ (Ampere/Ada/Hopper) runs factored Tensor-Core INT8-as-FP16 `tl.dot`; SM75 (Turing/T4, where Triton 3.x does not lower FP16 `tl.dot` to WMMA) runs a zero-dot vectorized Split-KV path sharing KV loads through L2. Both paths combine splits via exact FP32 log-sum-exp reduction.
   - **Metal 3.1:** Cooperative 4-SIMD-group GQA SRAM tile loading `K_i8`/`V_i8` once via coalesced `char4` reads while each SIMD-group accumulates one query head strictly in scalar `float4` registers (zero spills), plus core-aware Split-KV combine.
3. **Kernel 3 — Fused W4A16 (4-Bit Weights, 16-Bit Activations) Groupwise INT4 Dequant-GEMV + SwiGLU MLP (`w4a16_swiglu_gemv`, `w4a16_gemv`)**
   - Evaluates `Y = SiLU(X @ dequant(W_gate)^T) * (X @ dequant(W_up)^T)` directly from packed `uint32` 4-bit weights (8 nibbles/word, affine `(q - z) * s`, `group_size in {64, 128}`) in one launch.
   - **`B = 1` Decode:** Static `tl.static_range(8)` nibble unroll (eliminating 3D tensor register spills) + factored register FMA `s * (sum(x * q) - z * sum(x))` with 128–256B coalesced loads.
   - **Batched Decode (`B = 2..64`):** FP16 Tensor-Core `tl.dot(..., out_dtype=tl.float32)` on SM80+ NVIDIA GPUs, zero-dot `B_TILE = 4` path on SM75 Turing, and zero-spill explicit scalar accumulators (`B_TILE = 4`) on Metal; supports arbitrary odd matrix dimensions `K` and `N` (`129, 513, 1539, 4103`, `131, 1027`).

---

## Real-World Impact & Key Verified Cold-Cache Results

Across modern Llama-3 (`8B`/`70B`), Qwen-3 (`32B`), and Gemma-3 (`D = 256`) decode shapes, fusing memory traffic delivers **`3.73×–10.90×` faster `B=1` SwiGLU MLP** vs. cuBLAS FP16 and **`3.09×–4.56×` faster long-context GQA decode** vs. zero-copy FP16 SDPA (`9.21×–10.53×` vs. unfused INT8+SDPA) on NVIDIA Tesla T4 — and **`2.71×–3.44×` Wall-vs-Wall SwiGLU** plus **`8.48×–18.43×` Wall-vs-Wall GQA decode** on Apple M4 Max:

<p align="center">
  <img src="docs/figures/speedup_wall_vs_wall.svg" alt="FP64-verified cold-cache decode speedups on NVIDIA Tesla T4 and Apple M4 Max" width="100%" />
</p>

*Table legend: `B` = batch size, `S` = cached context length (tokens), `D` = attention head dimension, `STREAM` = empirical cold-cache memory-copy bandwidth benchmark.*

### NVIDIA Tesla T4 (Triton 3.8 · CUDA 13.0 · PyTorch `2.14.1+cu130` · `242.1 GB/s` STREAM copy / `320.0 GB/s` spec peak)

| Kernel & Config | Median (ms) | p95 (ms) | Achieved BW | % STREAM | Strongest Baseline (ms) | Speedup | Max Err (FP64) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| **K3 W4A16 SwiGLU** · Llama3-8B `B=1` | `0.2571` | `0.2933` | **242.8 GB/s** | **100.3%** | cuBLAS FP16 (`0.9584`) | **3.73×** *(6.99× vs compile)* | `0.00e+00` |
| **K3 W4A16 SwiGLU** · Qwen3-32B `B=1` | `0.6535` | `0.9308` | **213.2 GB/s** | **88.0%** | cuBLAS FP16 (`7.1231`) | **10.90×** *(6.91× vs compile)* | `0.00e+00` |
| **K3 W4A16 SwiGLU** · Llama3-70B `B=1` | `2.0949` | `2.3601` | `119.2 GB/s` | `49.2%` | cuBLAS FP16 (`12.4116`) | **5.92×** *(4.13× vs compile)* | `0.00e+00` |
| **K2 Split-KV INT8 GQA** · Llama3-8B `B=1, S=16384` | `0.2708` | `0.4034` | `127.8 GB/s` | `52.8%` | FP16 SDPA `enable_gqa` (`1.1486`) | **4.24×** *(10.48× vs INT8+SDPA)* | `2.44e-04` |
| **K2 Split-KV INT8 GQA** · Gemma3 `B=4, S=4096, D=256` | `0.2726` | `0.3139` | `125.2 GB/s` | `51.7%` | FP16 SDPA `enable_gqa` (`1.2439`) | **4.56×** *(10.53× vs INT8+SDPA)* | `1.50e-05` |
| **K2 Split-KV INT8 GQA** · Llama3-8B `B=8, S=4096` | `0.5734` | `0.7126` | `120.9 GB/s` | `49.9%` | FP16 SDPA `enable_gqa` (`1.7739`) | **3.09×** *(9.21× vs INT8+SDPA)* | `2.44e-04` |
| **K1 RMSNorm+RoPE+KV** · Qwen3/Gemma3 `B=64, D=256` | `0.0553` | `0.0562` | `52.8 GB/s` | `21.8%` | `torch.compile` (`0.1367`) | **2.47×** *(10.00× vs eager)* | `1.95e-03` |
| **K1 RMSNorm+RoPE+KV** · Llama3-8B `B=1` | `0.0111` | `0.0119` | `2.1 GB/s` | `0.9%` | `torch.compile` (`0.0189`) | **1.71×** *(76.28× vs eager)* | `1.22e-04` |

### Apple M4 Max (Metal 3.1 · 40-Core GPU · PyTorch `2.7.1` MPS · `385.5 GB/s` STREAM copy / `546.0 GB/s` spec peak)

Primary M4 Max speedups compare **end-to-end host-synchronized Wall time vs. Wall time** (`Metal Wall` vs. `torch.mps.synchronize()`). Achieved GB/s uses hardware GPU timestamps (`GPUStartTime`/`GPUEndTime`).

| Kernel & Config | Metal Wall (ms) | Metal GPU (ms) | Achieved BW | % STREAM | PyTorch MPS Wall (ms) | Speedup (Wall / GPU) | Max Err (FP64) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| **K3 W4A16 SwiGLU** · Llama3-70B `B=1` | `0.8760` | `0.6323` | **394.8 GB/s** | **102.4%** | MPS FP16 MLP (`2.9345`) | **3.35×** / `4.64×` | `0.00e+00` |
| **K3 W4A16 SwiGLU** · Qwen3-32B `B=1` | `0.5314` | `0.3655` | **381.1 GB/s** | **98.9%** | MPS FP16 MLP (`1.8281`) | **3.44×** / `5.00×` | `0.00e+00` |
| **K3 W4A16 SwiGLU** · Llama3-8B `B=1` | `0.3510` | `0.2188` | `285.3 GB/s` | `74.0%` | MPS FP16 MLP (`0.9512`) | **2.71×** / `4.35×` | `0.00e+00` |
| **K3 W4A16 SwiGLU** · Llama3-8B `B=4 / B=8` | `0.4514 / 0.6518` | `0.3264 / 0.5145` | `191.6 / 121.8` | `49.7% / 31.6%` | MPS FP16 MLP (`1.0875 / 0.9782`) | **2.41× / 1.50×** Wall | `<= 2.00e-06` |
| **K2 Split-KV INT8 GQA** · Llama3-8B `B=8, S=4096` | `0.8396` | `0.6796` | `102.0 GB/s` | `26.5%` | MPS FP16 SDPA `enable_gqa` (`15.4718`) | **18.43×** / `22.77×` | `2.44e-04` |
| **K2 Split-KV INT8 GQA** · Gemma3 `B=4, S=4096, D=256` | `0.4824` | `0.3014` | `113.3 GB/s` | `29.4%` | MPS FP16 SDPA `enable_gqa` (`8.1020`) | **16.79×** / `26.89×` | `1.22e-04` |
| **K2 Split-KV INT8 GQA** · Llama3-8B `B=1, S=4096` | `0.2283` | `0.0942` | `92.0 GB/s` | `23.9%` | MPS FP16 SDPA `enable_gqa` (`1.9348`) | **8.48×** / `20.53×` | `1.22e-04` |
| **K1 RMSNorm+RoPE+KV** · Llama3-8B `B=1` | `0.1064` | `0.0075` | `3.1 GB/s` | `0.8%` | MPS Eager (`2.2462`) | **21.11×** / `300.30×` | `1.22e-04` |
| **K1 RMSNorm+RoPE+KV** · Qwen3/Gemma3 `B=64, D=256` | `0.1750` | `0.0177` | `165.0 GB/s` | `42.8%` | MPS Eager (`2.4351`) | **13.92×** / `137.50×` | `9.77e-04` |

Full 28-row hardware tables and raw machine-readable artifacts:
- [`benchmarks/results/roofline_summary.md`](benchmarks/results/roofline_summary.md)
- [`benchmarks/results/verified_benchmarks.csv`](benchmarks/results/verified_benchmarks.csv)
- [`benchmarks/results/nvidia_cuda_triton.json`](benchmarks/results/nvidia_cuda_triton.json) & [`benchmarks/results/apple_m4_max_metal.json`](benchmarks/results/apple_m4_max_metal.json)

---

## Limitations & Scope

- **Cold-cache methodology & why read-dominant GEMV slightly exceeds copy STREAM:** Every timed iteration flushes caches first (`128 MiB` L2 buffer on T4; `128 MiB` System-Level Cache buffer on M4 Max) so warm-cache artifacts cannot inflate bandwidth. Empirical STREAM copy (`242.1 GB/s` T4, `385.5 GB/s` M4 Max) is measured with the exact same `128 MiB` flush; read-dominant `B=1` W4A16 GEMV slightly exceeds copy STREAM (`100.3%` / `102.4%`) because STREAM copy splits bandwidth 50/50 across reads and writes whereas `B=1` GEMV is >99% read traffic.
- **SM75 Turing batched `B=4/16` W4A16 tradeoff:** On Tesla T4 (SM75), Triton 3.8 does not lower FP16 `tl.dot` to SM75 WMMA Tensor Cores, so Kernel 3 uses a zero-dot FMA path on SM75. That saturates HBM at `B=1` (`242.8 GB/s = 100.3%` STREAM, `3.73×–10.90×` vs cuBLAS FP16) but becomes compute-limited vs. cuBLAS FP16 Tensor Cores (HMMA) at `B=4` (`0.69×`) and `B=16` (`0.19×`). On SM80+ GPUs (A100/L4/H100), `_w4a16_swiglu_gemm_batched_kernel` automatically dispatches to FP16 Tensor Cores.
- **PyTorch `2.7.1` MPS GQA SDPA behavior:** All M4 Max Kernel 2 baselines use zero-copy `F.scaled_dot_product_attention(..., enable_gqa=True)`, and all reported speedups are strictly Wall-vs-Wall (`Metal Wall` vs. `torch.mps.synchronize()`). Note that PyTorch `2.7.1` MPS does not fuse `enable_gqa=True` as aggressively as newer PyTorch `2.11+` MPS builds, so the `8.48×–18.43×` M4 Max K2 ratios reflect PyTorch `2.7.1` specifically.
- **Metal Kernel 2 `D % 4 == 0` guard:** `metal_gqa_decode_int8_kv` enforces `assert D <= 256 and D % 4 == 0` because the cooperative `char4` INT8 KV loader requires 4-byte aligned head dimensions (`D in {64, 128, 192, 256}` are all verified).
- **FP64 reference verification tolerances:** Every kernel is verified across 24 exhaustive cases (including `D=192`, `seq_len=0`, ragged `seq_lens`, odd `K`/`N`, denormals, all-zeros, and `±1e4` extremes) against `src/inference_kernels/reference.py` (FP64): zero `NaN`/`Inf`, FP16 max abs error `<= 1.95e-3` (K1) / `<= 4.88e-4` (K2) / `<= 2.00e-6` (K3 benchmark shapes; `<= 3e-3 * (max|ref|+1)` across extreme stress shapes), `<= 1` LSB on INT8 quantization half-ties, and bit-exact preservation of untouched KV-cache slots.

---

## Verify & Run Locally

Run the full test suite and standalone independent verifier in one command via [`uv`](https://docs.astral.sh/uv/) (auto-compiles `shaders.metallib` + `libmetal_kernels.dylib` on macOS and runs live 24/24 GPU parity when Apple Metal or NVIDIA CUDA is present):

```bash
uv run --with-editable . --with pytest pytest -v tests/ && uv run --with-editable . python verify_kernels.py
```

Standard editable installs:

```bash
pip install -e .            # Core NumPy FP64 references, roofline math & Apple Metal ctypes runtime
pip install -e ".[torch]"   # + PyTorch baselines
pip install -e ".[cuda]"    # + PyTorch & Triton on NVIDIA CUDA hosts
```

Re-run benchmarks or regenerate the CSV, Markdown report, and SVG figures deterministically from the verified JSONs:

```bash
python3 benchmarks/bench_metal.py             # Apple Silicon Metal vs PyTorch MPS (128 MiB SLC flush)
python3 benchmarks/bench_cuda_triton.py       # NVIDIA CUDA Triton vs Eager/compile/SDPA/cuBLAS (128 MiB L2 flush)
python3 benchmarks/export_csv.py
python3 benchmarks/generate_roofline_report.py
python3 benchmarks/generate_figures.py
```

### Repository Map

```text
exact-decode-kernels/
├── src/inference_kernels/       # FP64 reference oracle, roofline accounting, Metal & Triton wrappers
├── triton_kernels/              # Triton K1, K2 (SM80+ TC & SM75 zero-dot), K3 (W4A16 SwiGLU + GEMV)
├── metal_kernels/               # Metal 3.1 shaders, Objective-C++ C-ABI bridge, build_metal.sh
├── tests/                       # Cross-platform CPU/roofline tests + 24-case Metal & Triton parity suites
├── benchmarks/                  # Cold-cache runners, verified JSON/CSV results, report & SVG generators
├── docs/figures/                # Editorial roofline & speedup SVGs (reproduced deterministically in CI)
└── verify_kernels.py            # Standalone independent verifier (parity + roofline math + hygiene)
```

---

## License

Released under the [MIT License](LICENSE).
