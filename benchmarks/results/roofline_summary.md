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
- **Stack:** `Apple metal version 32023.922 (metalfe-32023.922.4)`, PyTorch MPS `2.7.1`
- **Roofline Peak:** `546.0 GB/s` theoretical | `405.9 GB/s` empirical STREAM copy (with 128 MiB SLC flush)
- **Timing note:** Metal reports both hardware GPU execution time (`GPUStartTime`/`GPUEndTime`, used for achieved GB/s) and end-to-end host-synchronized wall time (`Metal Wall`, directly apples-to-apples with PyTorch MPS `torch.mps.synchronize()` wall time).

### Kernel 1: Fused RMSNorm + RoPE + INT8 KV-Cache Write (Metal)

| Config | Metal GPU (ms) | Metal Wall (ms) | Achieved BW (GB/s) | PyTorch MPS Eager (ms) | Speedup (GPU) | Speedup (Wall) | Max Q Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B B=1 | 0.0070 | 0.3282 | 3.3 | 4.3177 | **616.81x** | **13.16x** | 1.22e-04 |
| Llama3-8B B=16 | 0.0079 | 0.1963 | 46.5 | 4.3825 | **556.16x** | **22.33x** | 1.95e-03 |
| Llama3-70B B=16 | 0.0093 | 0.3528 | 67.3 | 3.8448 | **412.09x** | **10.90x** | 9.77e-04 |
| Qwen3/Gemma3 B=64 D=256 | 0.0171 | 0.2348 | 170.8 | 5.5645 | **325.41x** | **23.70x** | 9.77e-04 |

### Kernel 2: Fused Split-KV GQA Decode Attention with INT8 KV Cache (Metal)

| Config | Metal Wall (ms) | Metal GPU (ms) | Achieved BW (GB/s) | % Peak / % STREAM | MPS INT8+SDPA (ms) | MPS FP16 SDPA (ms) | vs INT8+SDPA (Wall / GPU) | vs FP16 SDPA (Wall / GPU) | Max Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B B=1 S=4096 | 0.3134 | 0.0526 | 164.7 | 30.2% / 40.6% | 2.9315 | 2.5662 | **9.35x** / 55.70x | **8.19x** / 48.76x | 9.77e-04 |
| Llama3-8B B=1 S=16384 | 0.4780 | 0.1403 | 246.8 | 45.2% / 60.8% | 8.6277 | 9.7964 | **18.05x** / 61.50x | **20.49x** / 69.83x | 2.44e-04 |
| Llama3-70B B=1 S=8192 (8:1) | 0.3285 | 0.0871 | 199.0 | 36.4% / 49.0% | 13.1928 | 14.5830 | **40.16x** / 151.43x | **44.39x** / 167.39x | 4.88e-04 |
| Llama3-8B B=8 S=4096 | 0.4803 | 0.2290 | 302.8 | 55.5% / 74.6% | 27.3197 | 26.0202 | **56.88x** / 119.30x | **54.17x** / 113.63x | 4.88e-04 |
| Gemma3 B=4 S=4096 D=256 | 0.3267 | 0.1379 | 247.6 | 45.3% / 61.0% | 13.8844 | 11.9172 | **42.50x** / 100.67x | **36.48x** / 86.41x | 4.88e-04 |

### Kernel 3: Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU MLP (Metal)

| Config | Metal Wall (ms) | Metal GPU (ms) | Achieved BW (GB/s) | % Peak / % STREAM | MPS W4A16 Eager (ms) | MPS FP16 MLP (ms) | vs W4A16 Eager (Wall / GPU) | vs FP16 MLP (Wall / GPU) | Max Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama3-8B MLP B=1 | 0.4465 | 0.1903 | 328.1 | 60.1% / 80.8% | 62.0387 | 1.5044 | **138.93x** / 326.09x | **3.37x** / 7.91x | 0.00e+00 |
| Llama3-8B MLP B=4 | 0.4592 | 0.2193 | 285.2 | 52.2% / 70.3% | 61.5314 | 1.4978 | **133.99x** / 280.65x | **3.26x** / 6.83x | 4.00e-06 |
| Llama3-8B MLP B=8 | 0.5154 | 0.2537 | 247.0 | 45.2% / 60.9% | 62.2804 | 1.8055 | **120.83x** / 245.44x | **3.50x** / 7.12x | 4.00e-06 |
| Llama3-70B MLP B=1 | 0.9407 | 0.6319 | 395.0 | 72.3% / 97.3% | 245.0298 | 3.8059 | **260.47x** / 387.75x | **4.05x** / 6.02x | 0.00e+00 |
| Qwen3-32B MLP B=1 | 0.9945 | 0.3743 | 372.3 | 68.2% / 91.7% | 130.7562 | 3.7930 | **131.48x** / 349.38x | **3.81x** / 10.14x | 0.00e+00 |
