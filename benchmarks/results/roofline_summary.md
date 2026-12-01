# Verified Hardware Roofline & Speedup Report

All latency measurements use cold-cache flushing (128 MiB L2 flush on NVIDIA CUDA; 128 MiB SLC flush on Apple Metal) between every timed iteration, proper warmup, hardware GPU event timestamps, and verified numerical parity against exact FP64 references.

## 1. NVIDIA CUDA / Triton (Tesla T4)

- **GPU:** `Tesla T4` (40 SMs, 14.56 GB VRAM)
- **Stack:** Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Triton `3.8.0`
- **Roofline Peak:** `320.0 GB/s` theoretical | `242.1 GB/s` empirical STREAM copy (with 128 MiB L2 flush)

### Kernel 1: Fused RMSNorm + RoPE + INT8 KV-Cache Write (Triton)

| Config | Triton Median (ms) | Triton p95 (ms) | Achieved BW (GB/s) | PyTorch Eager (ms) | `torch.compile` (ms) | Speedup vs Eager | Speedup vs Compile | Max Q Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B B=1 | 0.0111 | 0.0119 | 2.1 | 0.8459 | 0.0189 | **76.28x** | **1.71x** | 1.22e-04 |
| Llama3-8B B=16 | 0.0155 | 0.0164 | 23.6 | 0.4660 | 0.0230 | **30.06x** | **1.48x** | 1.95e-03 |
| Llama3-70B B=16 | 0.0200 | 0.0205 | 31.4 | 0.4587 | 0.0260 | **22.90x** | **1.30x** | 9.77e-04 |
| Qwen3/Gemma3 B=64 D=256 | 0.0553 | 0.0562 | 52.8 | 0.5528 | 0.1367 | **10.00x** | **2.47x** | 1.95e-03 |

### Kernel 2: Fused Split-KV GQA Decode Attention with INT8 KV Cache (Triton)

| Config | Triton Median (ms) | Triton p95 (ms) | Achieved BW (GB/s) | % Peak / % STREAM | INT8+SDPA (ms) | `torch.compile` (ms) | FP16 SDPA (ms) | vs INT8+SDPA | vs Compile | vs FP16 SDPA | Max Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B B=1 S=4096 | 0.1003 | 0.1015 | 86.4 | 27.0% / 35.7% | 0.7071 | 0.6653 | 0.3331 | **7.05x** | **6.63x** | **3.32x** | 1.22e-04 |
| Llama3-8B B=1 S=16384 | 0.2708 | 0.4034 | 127.8 | 40.0% / 52.8% | 2.8396 | 1.9289 | 1.1486 | **10.48x** | **7.12x** | **4.24x** | 2.44e-04 |
| Llama3-70B B=1 S=8192 (8:1) | 0.2529 | 0.3565 | 68.5 | 21.4% / 28.3% | 1.6651 | 1.2067 | 0.7863 | **6.58x** | **4.77x** | **3.11x** | 2.44e-04 |
| Llama3-8B B=8 S=4096 | 0.5734 | 0.7126 | 120.9 | 37.8% / 49.9% | 5.2794 | 3.5088 | 1.7739 | **9.21x** | **6.12x** | **3.09x** | 2.44e-04 |
| Gemma3 B=4 S=4096 D=256 | 0.2726 | 0.3139 | 125.2 | 39.1% / 51.7% | 2.8714 | 3.7826 | 1.2439 | **10.53x** | **13.87x** | **4.56x** | 1.50e-05 |

### Kernel 3: Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU MLP (Triton)

| Config | Triton Median (ms) | Triton p95 (ms) | Achieved BW (GB/s) | % Peak / % STREAM | W4A16 Eager (ms) | `torch.compile` (ms) | cuBLAS FP16 (ms) | vs Eager | vs Compile | vs FP16 | Max Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B MLP B=1 | 0.2571 | 0.2933 | 242.8 | 75.9% / 100.3% | 23.8414 | 1.7968 | 0.9584 | **92.72x** | **6.99x** | **3.73x** | 0.00e+00 |
| Llama3-8B MLP B=4 | 1.6444 | 1.6500 | 38.0 | 11.9% / 15.7% | 23.5776 | 3.6270 | 1.1337 | **14.34x** | **2.21x** | **0.69x** | 0.00e+00 |
| Llama3-8B MLP B=16 | 6.8756 | 7.1605 | 9.2 | 2.9% / 3.8% | 23.6108 | 3.7192 | 1.3328 | **3.43x** | **0.54x** | **0.19x** | 0.00e+00 |
| Llama3-70B MLP B=1 | 2.0949 | 2.3601 | 119.2 | 37.2% / 49.2% | 96.4082 | 8.6450 | 12.4116 | **46.02x** | **4.13x** | **5.92x** | 0.00e+00 |
| Qwen3-32B MLP B=1 | 0.6535 | 0.9308 | 213.2 | 66.6% / 88.0% | 51.9142 | 4.5145 | 7.1231 | **79.44x** | **6.91x** | **10.90x** | 0.00e+00 |

## 2. Apple Silicon Custom Metal Shaders (Apple M4 Max)

- **GPU:** `Apple M4 Max (40-core GPU, 128 GB Unified Memory)` (macOS 27.2.1 (arm64))
- **Stack:** `Apple metal version 32023.921 (metalfe-32023.921.6)`, PyTorch MPS `2.7.1`
- **Roofline Peak:** `546.0 GB/s` theoretical | `385.5 GB/s` empirical STREAM copy (with 128 MiB SLC flush)
- **Timing note:** Metal reports both hardware GPU execution time (`GPUStartTime`/`GPUEndTime`, used for achieved GB/s) and end-to-end host-synchronized wall time (`Metal Wall`, directly apples-to-apples with PyTorch MPS `torch.mps.synchronize()` wall time).

### Kernel 1: Fused RMSNorm + RoPE + INT8 KV-Cache Write (Metal)

| Config | Metal GPU (ms) | Metal Wall (ms) | Achieved BW (GB/s) | PyTorch MPS Eager (ms) | Speedup (GPU) | Speedup (Wall) | Max Q Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B B=1 | 0.0075 | 0.1064 | 3.1 | 2.2462 | **300.30x** | **21.11x** | 1.22e-04 |
| Llama3-8B B=16 | 0.0078 | 0.1398 | 47.1 | 2.0628 | **265.49x** | **14.76x** | 1.95e-03 |
| Llama3-70B B=16 | 0.0091 | 0.1320 | 69.2 | 2.1330 | **234.92x** | **16.16x** | 9.77e-04 |
| Qwen3/Gemma3 B=64 D=256 | 0.0177 | 0.1750 | 165.0 | 2.4351 | **137.50x** | **13.92x** | 9.77e-04 |

### Kernel 2: Fused Split-KV GQA Decode Attention with INT8 KV Cache (Metal)

| Config | Metal Wall (ms) | Metal GPU (ms) | Achieved BW (GB/s) | % Peak / % STREAM | MPS INT8+SDPA (ms) | MPS FP16 SDPA (ms) | vs INT8+SDPA (Wall / GPU) | vs FP16 SDPA (Wall / GPU) | Max Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B B=1 S=4096 | 0.2283 | 0.0942 | 92.0 | 16.9% / 23.9% | 2.2603 | 1.9348 | **9.90x** / 23.99x | **8.48x** / 20.53x | 1.22e-04 |
| Llama3-8B B=1 S=16384 | 0.4822 | 0.3254 | 106.4 | 19.5% / 27.6% | 7.5985 | 6.8133 | **15.76x** / 23.35x | **14.13x** / 20.94x | 2.44e-04 |
| Llama3-70B B=1 S=8192 (8:1) | 0.4858 | 0.3353 | 51.7 | 9.5% / 13.4% | 7.9643 | 7.3368 | **16.40x** / 23.75x | **15.10x** / 21.88x | 4.88e-04 |
| Llama3-8B B=8 S=4096 | 0.8396 | 0.6796 | 102.0 | 18.7% / 26.5% | 15.8765 | 15.4718 | **18.91x** / 23.36x | **18.43x** / 22.77x | 2.44e-04 |
| Gemma3 B=4 S=4096 D=256 | 0.4824 | 0.3014 | 113.3 | 20.8% / 29.4% | 8.5532 | 8.1020 | **17.73x** / 28.38x | **16.79x** / 26.89x | 1.22e-04 |

### Kernel 3: Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU MLP (Metal)

| Config | Metal Wall (ms) | Metal GPU (ms) | Achieved BW (GB/s) | % Peak / % STREAM | MPS W4A16 Eager (ms) | MPS FP16 MLP (ms) | vs W4A16 Eager (Wall / GPU) | vs FP16 MLP (Wall / GPU) | Max Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B MLP B=1 | 0.3510 | 0.2188 | 285.3 | 52.2% / 74.0% | 56.7820 | 0.9512 | **161.78x** / 259.48x | **2.71x** / 4.35x | 0.00e+00 |
| Llama3-8B MLP B=4 | 0.4514 | 0.3264 | 191.6 | 35.1% / 49.7% | 58.5043 | 1.0875 | **129.61x** / 179.25x | **2.41x** / 3.33x | 0.00e+00 |
| Llama3-8B MLP B=8 | 0.6518 | 0.5145 | 121.8 | 22.3% / 31.6% | 57.8723 | 0.9782 | **88.79x** / 112.47x | **1.50x** / 1.90x | 2.00e-06 |
| Llama3-70B MLP B=1 | 0.8760 | 0.6323 | 394.8 | 72.3% / 102.4% | 228.3069 | 2.9345 | **260.63x** / 361.09x | **3.35x** / 4.64x | 0.00e+00 |
| Qwen3-32B MLP B=1 | 0.5314 | 0.3655 | 381.1 | 69.8% / 98.9% | 126.4898 | 1.8281 | **238.04x** / 346.04x | **3.44x** / 5.00x | 0.00e+00 |
