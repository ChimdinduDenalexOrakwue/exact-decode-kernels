#!/usr/bin/env python3
"""Head-to-head persistent-buffer E2E autoregressive decode benchmark on Apple M4 Max:
Custom Metal 3.1 `MetalGraph` (StorageModePrivate + single MTLCommandBuffer)
vs. Apple MLX 0.32+ (`mx.quantized_matmul` + `mx.fast.scaled_dot_product_attention`).

Key properties:
- Zero multi-GB checkpoint downloads: uses seeded synthetic tensors matching exact
  Llama-3-8B (32 distinct layers: d=4096, n_q=32, n_kv=8, d_head=128, d_ff=14336)
  and official Qwen/Qwen3-32B (config.json: 64 layers via 8 distinct cold resident
  layers cycled 8x: d=5120, n_q=64 [8:1 GQA, q_dim=8192 != d_model], n_kv=8,
  d_head=128, d_ff=25600).
- All 32 Llama-3-8B layers (3.71 GB of W4A16 weights + INT8/FP16 KV caches,
  > 77x M4 Max 48 MiB SLC) are resident simultaneously so every decode step
  streams 100% cold from unified DRAM; Qwen3-32B uses an 8-layer cold ring buffer
  (2.07 GB resident weights > 41x SLC, 16.58 GB logical weights across 64 layers),
  reporting BOTH `logical_*_bytes` and `resident_*_bytes` distinctly with explicit
  ring-buffer reuse disclosure.
- Shared bit-identical non-aliasing read-only hidden-state input `h_in` (`h0_np`,
  deterministic `float16` NumPy array passed identically to BOTH `MetalGraph` `b_h_in`
  and MLX `mx.array(h0_np)`) with separate output `h_out` across EVERY timed replay,
  runtime-asserting `max|metal_h_in - mlx_h_in| == 0.0`, `max|h_in - h0_np| == 0.0`
  before & after all timed replays, and matching `h0_sha256` across both backends.
  Timed stack W4A16 weights are drawn from the exact same uniform 4-bit nibble
  distribution (all 16 `uint4` codes `0..15` across all 8 lanes per `uint32` word,
  ~50% bit-31 rate, identical `float16` scale range `U(0.002, 0.012)`, and
  affine-equivalent zero-point `zp ~ U(6.5, 8.5)` in Metal vs `bias = -zp * sc` in MLX)
  in each backend's native packed layout; timed INT8 KV caches use `int8` payloads in
  `[-127, 127]` with each backend's native per-token-head scale dtype (`float32` in
  MetalGraph vs `float16` in MLX INT8-KV, explicitly reflected in exact buffer `nbytes`
  accounting). All 1-layer and 7-replay parity cross-checks use exact common source
  weight, scale, and KV tensors across FP64, MetalGraph, MLX FP16-KV, and MLX INT8-KV.
- Verifies exact 1-layer full-transformer FP64 parity AND MetalGraph-vs-MLX
  (FP16-KV & INT8-KV) numerical parity + `wk`/`wv` perturbation sensitivity on
  BOTH canonical small geometry AND official Qwen3-32B `n_q=64, q_dim=8192 !=
  d_model=5120` geometry before benchmarking.
- Exact `S+1` workload alignment across MetalGraph, MLX FP16-KV, and MLX INT8-KV:
  every layer projects `Q, K, V`, applies Q/K RMSNorm + RoPE at offset `S`, scatters
  the new token into index `S` of a `(B, n_kv, S+1, d_head)` cache (with symmetric
  per-token-head INT8 quantization for INT8 KV), and attends over all `S+1` positions
  `[0..S]`.
- Exact runtime-asserted logical AND resident buffer byte accounting (`logical_kv_bytes`,
  `resident_kv_bytes`, `logical_weight_bytes`, `resident_weight_bytes` verified
  against allocated Metal/MLX buffer `nbytes`, matching exact scale dtypes:
  `float32` scales in Metal INT8 KV, `float16` scales in MLX INT8 KV).
- Serializes all GPU work on `/tmp/gpu_bench.lock` (`fcntl.flock`) and caps CPU
  threads (`OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2`).
- Reports apples-to-apples wall-clock AND Metal hardware GPU timestamps, exact
  minimum algorithmic bytes, achieved GB/s, % empirical STREAM Copy, and E2E tok/s.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from inference_kernels.metal_backend import (
    MetalBuffer,
    MetalGraph,
    metal_bench_stream_copy,
    metal_device_info,
)
from inference_kernels.reference import (
    pack_w4a16_groupwise,
    ref_gqa_decode_int8_kv_np,
    ref_rmsnorm_rope_kv_quant_np,
    ref_w4a16_gemv_np,
    ref_w4a16_swiglu_gemv_np,
)
from inference_kernels.roofline import (
    resolve_hardware_spec,
    summarize_latencies_ms,
)

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    mx = None  # type: ignore
    HAS_MLX = False


LOCK_PATH = "/tmp/gpu_bench.lock"


def _check(cond: bool, msg: str = "E2E decode verification invariant failed") -> None:
    """Unconditional (-OB-safe) invariant check raising AssertionError on failure."""
    if not cond:
        raise AssertionError(msg)


@contextlib.contextmanager
def gpu_lock() -> Iterator[None]:
    """Exclusive lock serializing M4 Max GPU benchmarks across concurrent processes."""
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _clear_mlx() -> None:
    gc.collect()
    if HAS_MLX:
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()


def _metal_compiler_version() -> str:
    try:
        out = subprocess.check_output(["xcrun", "metal", "--version"], stderr=subprocess.STDOUT, text=True)
        return out.strip().splitlines()[0]
    except Exception:
        return "unknown"


def _make_rope_np(max_seq: int, D: int, base: float = 500000.0) -> Tuple[np.ndarray, np.ndarray]:
    half = D // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
    freqs = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.cos(freqs).astype(np.float16), np.sin(freqs).astype(np.float16)


def _make_shared_h0_np(B: int, d_model: int, S: int) -> Tuple[np.ndarray, str]:
    """Build ONE deterministic float16 hidden-state input tensor `h0_np` shared bit-for-bit
    by both MetalGraph (`b_h_in`) and MLX (`mx.array(h0_np)`), plus its exact SHA-256 digest."""
    seed = int.from_bytes(
        hashlib.sha256(f"e2e_shared_h0:B={B}:d={d_model}:S={S}".encode("utf-8")).digest()[:4],
        "little",
    )
    rng = np.random.default_rng(seed)
    h0_np = np.ascontiguousarray((rng.standard_normal((B, d_model)) * 0.1).astype(np.float16))
    h0_sha256 = hashlib.sha256(h0_np.tobytes()).hexdigest()
    return h0_np, h0_sha256


def _layer_weight_bytes(d_model: int, n_q: int, n_kv: int, d_head: int, d_ff: int, G: int = 128) -> int:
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


def _layer_flops(B: int, S: int, d_model: int, n_q: int, n_kv: int, d_head: int, d_ff: int) -> int:
    q_dim = n_q * d_head
    kv_dim = n_kv * d_head
    lin = 2 * B * (
        d_model * q_dim
        + 2 * d_model * kv_dim
        + q_dim * d_model
        + 3 * d_model * d_ff
    )
    attn = 4 * B * n_q * S * d_head
    return int(lin + attn)


def _make_mlx_layer_fns(
    B: int,
    S: int,
    n_q: int,
    n_kv: int,
    d_head: int,
    G: int = 128,
    eps: float = 1e-5,
):
    """Build compiled single-layer MLX FP16-KV and INT8-KV decode functions.

    Both paths execute the exact same S+1 decode workload as MetalGraph:
      1. Pre-attention RMSNorm + W4A16 Q, K, V projections
      2. Q/K head RMSNorm + NeoX RoPE at offset S
      3. Scatter/write new K, V into slot S of the (B, n_kv, S+1, d_head) cache
         (for INT8-KV: symmetric per-token-head INT8 quantization + FP16 scale)
      4. Attend over all S+1 positions [0..S] via mx.fast.scaled_dot_product_attention
         using the updated cache so K/V projection and scatter cannot be DCE'd
      5. Output projection + residual + post-attention RMSNorm + W4A16 SwiGLU MLP + residual

    Returning the updated cache tensors lets callers donate the sole Python
    reference so MLX performs in-place slice_update without copying the S prefix.
    """
    _check(HAS_MLX, "Apple MLX is required for _make_mlx_layer_fns")
    sm_scale = 1.0 / math.sqrt(d_head)
    q_dim = n_q * d_head

    @mx.compile
    def layer_fp16_kv(
        h, n1, n2, wq_h, wk_h,
        wqq, wqs, wqb, wkq, wks, wkb, wvq, wvs, wvb, woq, wos, wob,
        wgq, wgs, wgb, wuq, wus, wub, wdq, wds, wdb,
        kc, vc,
    ):
        xn = mx.fast.rms_norm(h, n1, eps)
        q = mx.quantized_matmul(xn, wqq, wqs, wqb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_q, 1, d_head)
        k = mx.quantized_matmul(xn, wkq, wks, wkb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_kv, 1, d_head)
        v = mx.quantized_matmul(xn, wvq, wvs, wvb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_kv, 1, d_head)
        q = mx.fast.rope(mx.fast.rms_norm(q, wq_h, eps), d_head, traditional=False, base=500000.0, scale=1.0, offset=S)
        k = mx.fast.rope(mx.fast.rms_norm(k, wk_h, eps), d_head, traditional=False, base=500000.0, scale=1.0, offset=S)
        kc[:, :, S : S + 1, :] = k
        vc[:, :, S : S + 1, :] = v
        attn = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=sm_scale).reshape(B, q_dim)
        h = h + mx.quantized_matmul(attn, woq, wos, wob, transpose=True, group_size=G, bits=4, mode="affine")
        xn2 = mx.fast.rms_norm(h, n2, eps)
        g = mx.quantized_matmul(xn2, wgq, wgs, wgb, transpose=True, group_size=G, bits=4, mode="affine")
        u = mx.quantized_matmul(xn2, wuq, wus, wub, transpose=True, group_size=G, bits=4, mode="affine")
        act = (g * mx.sigmoid(g)) * u
        h_out = h + mx.quantized_matmul(act, wdq, wds, wdb, transpose=True, group_size=G, bits=4, mode="affine")
        return h_out, kc, vc

    @mx.compile
    def layer_int8_kv(
        h, n1, n2, wq_h, wk_h,
        wqq, wqs, wqb, wkq, wks, wkb, wvq, wvs, wvb, woq, wos, wob,
        wgq, wgs, wgb, wuq, wus, wub, wdq, wds, wdb,
        kc_i8, vc_i8, ks, vs,
    ):
        xn = mx.fast.rms_norm(h, n1, eps)
        q = mx.quantized_matmul(xn, wqq, wqs, wqb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_q, 1, d_head)
        k = mx.quantized_matmul(xn, wkq, wks, wkb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_kv, 1, d_head)
        v = mx.quantized_matmul(xn, wvq, wvs, wvb, transpose=True, group_size=G, bits=4, mode="affine").reshape(B, n_kv, 1, d_head)
        q = mx.fast.rope(mx.fast.rms_norm(q, wq_h, eps), d_head, traditional=False, base=500000.0, scale=1.0, offset=S)
        k = mx.fast.rope(mx.fast.rms_norm(k, wk_h, eps), d_head, traditional=False, base=500000.0, scale=1.0, offset=S)

        # Symmetric per-token-head INT8 quantization matching Metal K1 (zero-safe)
        k_f32 = k.astype(mx.float32)
        k_amax = mx.max(mx.abs(k_f32), axis=-1, keepdims=True)
        k_s = mx.where(k_amax > 0.0, (k_amax / 127.0).astype(mx.float16), mx.array(1.0, dtype=mx.float16))
        k_s_safe = mx.where(k_s > 0.0, k_s.astype(mx.float32), 1.0)
        k_q = mx.clip(mx.round(k_f32 / k_s_safe), -127.0, 127.0).astype(mx.int8)

        v_f32 = v.astype(mx.float32)
        v_amax = mx.max(mx.abs(v_f32), axis=-1, keepdims=True)
        v_s = mx.where(v_amax > 0.0, (v_amax / 127.0).astype(mx.float16), mx.array(1.0, dtype=mx.float16))
        v_s_safe = mx.where(v_s > 0.0, v_s.astype(mx.float32), 1.0)
        v_q = mx.clip(mx.round(v_f32 / v_s_safe), -127.0, 127.0).astype(mx.int8)

        kc_i8[:, :, S : S + 1, :] = k_q
        vc_i8[:, :, S : S + 1, :] = v_q
        ks[:, :, S : S + 1, :] = k_s
        vs[:, :, S : S + 1, :] = v_s

        kf = kc_i8.astype(mx.float16) * ks
        vf = vc_i8.astype(mx.float16) * vs
        attn = mx.fast.scaled_dot_product_attention(q, kf, vf, scale=sm_scale).reshape(B, q_dim)
        h = h + mx.quantized_matmul(attn, woq, wos, wob, transpose=True, group_size=G, bits=4, mode="affine")
        xn2 = mx.fast.rms_norm(h, n2, eps)
        g = mx.quantized_matmul(xn2, wgq, wgs, wgb, transpose=True, group_size=G, bits=4, mode="affine")
        u = mx.quantized_matmul(xn2, wuq, wus, wub, transpose=True, group_size=G, bits=4, mode="affine")
        act = (g * mx.sigmoid(g)) * u
        h_out = h + mx.quantized_matmul(act, wdq, wds, wdb, transpose=True, group_size=G, bits=4, mode="affine")
        return h_out, kc_i8, vc_i8, ks, vs

    return layer_fp16_kv, layer_int8_kv


# =============================================================================
# 1. Exact 1-Layer Full Transformer Decode Parity Check (FP64, MetalGraph, MLX)
# =============================================================================


def _ref_rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 * inv * w64).astype(np.float16)


def _ref_gqa_decode_fp16_kv_np(
    q: np.ndarray,
    k_cache_fp16: np.ndarray,
    v_cache_fp16: np.ndarray,
    seq_lens: np.ndarray,
) -> np.ndarray:
    """Exact FP64 reference for FP16-KV GQA decode attention over [0..seq_len-1]."""
    B, n_q, d_head = q.shape
    n_kv = k_cache_fp16.shape[1]
    group = n_q // n_kv
    sm_scale = 1.0 / math.sqrt(d_head)
    out = np.zeros((B, n_q, d_head), dtype=np.float64)
    q64 = q.astype(np.float64)
    for b in range(B):
        sl = int(seq_lens[b])
        for h_kv in range(n_kv):
            kf = k_cache_fp16[b, h_kv, :sl, :].astype(np.float64)
            vf = v_cache_fp16[b, h_kv, :sl, :].astype(np.float64)
            for g in range(group):
                hq = h_kv * group + g
                scores = np.einsum("sd,d->s", kf, q64[b, hq]) * sm_scale
                m = np.max(scores)
                exps = np.exp(scores - m)
                probs = exps / np.sum(exps)
                out[b, hq] = np.einsum("s,sd->d", probs, vf)
    return out.astype(np.float16)


def _ref_w4a16_gemv_chunked_np(
    x: np.ndarray,
    w_packed: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    group_size: int = 128,
    chunk_rows: int = 2048,
) -> np.ndarray:
    """Bit-identical chunked FP64 reference for large W4A16 GEMVs (keeps peak RAM < 100 MB)."""
    N = w_packed.shape[0]
    B = x.shape[0]
    if N * x.shape[1] <= 16_000_000:
        return ref_w4a16_gemv_np(x, w_packed, scales, zeros, group_size=group_size)
    out = np.empty((B, N), dtype=np.float16)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        out[:, r0:r1] = ref_w4a16_gemv_np(
            x, w_packed[r0:r1], scales[r0:r1], zeros[r0:r1], group_size=group_size
        )
    return out


def _ref_w4a16_swiglu_chunked_np(
    x: np.ndarray,
    wg_p: np.ndarray,
    sg: np.ndarray,
    zg: np.ndarray,
    wu_p: np.ndarray,
    su: np.ndarray,
    zu: np.ndarray,
    group_size: int = 128,
    chunk_rows: int = 2048,
) -> np.ndarray:
    """Bit-identical chunked FP64 reference for large W4A16 SwiGLU GEMVs."""
    N = wg_p.shape[0]
    B = x.shape[0]
    if N * x.shape[1] <= 16_000_000:
        return ref_w4a16_swiglu_gemv_np(x, wg_p, sg, zg, wu_p, su, zu, group_size=group_size)
    out = np.empty((B, N), dtype=np.float16)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        out[:, r0:r1] = ref_w4a16_swiglu_gemv_np(
            x,
            wg_p[r0:r1], sg[r0:r1], zg[r0:r1],
            wu_p[r0:r1], su[r0:r1], zu[r0:r1],
            group_size=group_size,
        )
    return out


def _make_seeded_w4a16(
    rng: np.random.Generator, n_out: int, k_in: int, G: int, scale: float = 0.25, fast_pack: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not fast_pack:
        w = rng.standard_normal((n_out, k_in)).astype(np.float32) * (scale / math.sqrt(k_in))
        return pack_w4a16_groupwise(w, group_size=G, symmetric=False)
    # Direct packed generation with exact well-scaled range for huge layers (e.g. Qwen3-32B 25600x5120)
    k_packed = (k_in + 7) // 8
    num_groups = (k_in + G - 1) // G
    wp = rng.integers(0, 2**32, size=(n_out, k_packed), dtype=np.uint32)
    step = scale / (7.5 * math.sqrt(k_in))
    sc = rng.uniform(0.5 * step, 1.5 * step, size=(n_out, num_groups)).astype(np.float16)
    zp = rng.uniform(7.0, 8.0, size=(n_out, num_groups)).astype(np.float16)
    return wp, sc, zp


def verify_e2e_one_layer_parity(
    *,
    label: str = "Canonical",
    B: int = 2,
    d_model: int = 256,
    n_q: int = 4,
    n_kv: int = 2,
    d_head: int = 64,
    d_ff: int = 512,
    G: int = 64,
    S: int = 64,
    eps: float = 1e-6,
    seed: int = 2026,
    tol: float = 1e-2,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Verify full 1-layer decode parity across FP64 ref, MetalGraph, MLX FP16-KV, and MLX INT8-KV.

    Supports asymmetric `q_dim = n_q * d_head != d_model` (e.g., Qwen3-32B `n_q=64, d_head=128,
    q_dim=8192, d_model=5120`). Also performs:
      - Sentinel poisoning at KV slot S (must be overwritten by K/V scatter before attending [0..S])
      - `wk`/`wv` weight perturbation sensitivity across MetalGraph, MLX FP16-KV, and MLX INT8-KV
        proving K/V projection, QK-Norm, RoPE, and slot-S scatter are live and never DCE'd.
    """
    rng = np.random.default_rng(seed)
    q_dim = n_q * d_head
    kv_dim = n_kv * d_head
    max_seq = S + 1
    fast_pack = (d_ff * d_model) > 16_000_000

    h_np = (rng.standard_normal((B, d_model)) * 0.25).astype(np.float16)
    norm1_np = (1.0 + 0.05 * rng.standard_normal(d_model)).astype(np.float16)
    norm2_np = (1.0 + 0.05 * rng.standard_normal(d_model)).astype(np.float16)
    w_qk_q_np = (1.0 + 0.05 * rng.standard_normal(d_head)).astype(np.float16)
    w_qk_k_np = (1.0 + 0.05 * rng.standard_normal(d_head)).astype(np.float16)
    cos_np, sin_np = _make_rope_np(max_seq + 4, d_head)
    pos_np = np.full((B,), S, dtype=np.int32)
    sl_np = np.full((B,), S + 1, dtype=np.int32)

    wq = _make_seeded_w4a16(rng, q_dim, d_model, G, scale=0.25, fast_pack=fast_pack)
    wk = _make_seeded_w4a16(rng, kv_dim, d_model, G, scale=0.25, fast_pack=fast_pack)
    wv = _make_seeded_w4a16(rng, kv_dim, d_model, G, scale=0.25, fast_pack=fast_pack)
    wo = _make_seeded_w4a16(rng, d_model, q_dim, G, scale=0.25, fast_pack=fast_pack)
    wgate = _make_seeded_w4a16(rng, d_ff, d_model, G, scale=0.25, fast_pack=fast_pack)
    wup = _make_seeded_w4a16(rng, d_ff, d_model, G, scale=0.25, fast_pack=fast_pack)
    wdown = _make_seeded_w4a16(rng, d_model, d_ff, G, scale=0.25, fast_pack=fast_pack)

    # Perturbed wk/wv weights to prove K/V scatter at position S is live (not DCE'd)
    wk_pert = _make_seeded_w4a16(rng, kv_dim, d_model, G, scale=1.2, fast_pack=fast_pack)
    wv_pert = _make_seeded_w4a16(rng, kv_dim, d_model, G, scale=1.2, fast_pack=fast_pack)

    kc_np = rng.integers(-120, 121, size=(B, n_kv, max_seq, d_head), dtype=np.int8)
    vc_np = rng.integers(-120, 121, size=(B, n_kv, max_seq, d_head), dtype=np.int8)
    ks_np = rng.uniform(0.005, 0.03, size=(B, n_kv, max_seq)).astype(np.float32)
    vs_np = rng.uniform(0.005, 0.03, size=(B, n_kv, max_seq)).astype(np.float32)
    # Poison slot S with large sentinel values so skipping scatter would blow up attention
    kc_np[:, :, S, :] = 127
    vc_np[:, :, S, :] = -127
    ks_np[:, :, S] = 10.0
    vs_np[:, :, S] = 10.0

    def run_fp64_ref(wk_cur, wv_cur):
        xn1_ref = _ref_rmsnorm_np(h_np, norm1_np, eps=eps)
        q_raw_ref = _ref_w4a16_gemv_chunked_np(xn1_ref, *wq, group_size=G).reshape(B, n_q, d_head)
        k_raw_ref = _ref_w4a16_gemv_chunked_np(xn1_ref, *wk_cur, group_size=G).reshape(B, n_kv, d_head)
        v_raw_ref = _ref_w4a16_gemv_chunked_np(xn1_ref, *wv_cur, group_size=G).reshape(B, n_kv, d_head)
        q_rot_ref, kc_ref, vc_ref, ks_ref, vs_ref = ref_rmsnorm_rope_kv_quant_np(
            q_raw_ref, k_raw_ref, v_raw_ref, w_qk_q_np, w_qk_k_np,
            cos_np, sin_np, pos_np, kc_np, vc_np, ks_np, vs_np, eps=eps,
        )
        attn_i8 = ref_gqa_decode_int8_kv_np(q_rot_ref, kc_ref, vc_ref, ks_ref, vs_ref, seq_lens=sl_np).reshape(B, q_dim)
        o_i8 = _ref_w4a16_gemv_chunked_np(attn_i8, *wo, group_size=G)
        h_res_i8 = (h_np.astype(np.float64) + o_i8.astype(np.float64)).astype(np.float16)
        xn2_i8 = _ref_rmsnorm_np(h_res_i8, norm2_np, eps=eps)
        mlp_mid_i8 = _ref_w4a16_swiglu_chunked_np(xn2_i8, *wgate, *wup, group_size=G)
        mlp_out_i8 = _ref_w4a16_gemv_chunked_np(mlp_mid_i8, *wdown, group_size=G)
        h_out_i8 = (h_res_i8.astype(np.float64) + mlp_out_i8.astype(np.float64)).astype(np.float16)

        # Also build exact FP64 reference for FP16-KV (dequantized prefix [0..S-1], exact unquantized FP16 slot S)
        kc_fp16 = (kc_np.astype(np.float32) * ks_np[..., None]).astype(np.float16)
        vc_fp16 = (vc_np.astype(np.float32) * vs_np[..., None]).astype(np.float16)
        k_norm_ref = _ref_rmsnorm_np(k_raw_ref, w_qk_k_np, eps=eps)
        half = d_head // 2
        c_s = cos_np[pos_np].astype(np.float64)[:, None, :]
        s_s = sin_np[pos_np].astype(np.float64)[:, None, :]
        kn64 = k_norm_ref.astype(np.float64)
        k_rot_fp16 = np.concatenate(
            [kn64[..., :half] * c_s - kn64[..., half:] * s_s, kn64[..., half:] * c_s + kn64[..., :half] * s_s],
            axis=-1,
        ).astype(np.float16)
        kc_fp16[:, :, S, :] = k_rot_fp16
        vc_fp16[:, :, S, :] = v_raw_ref
        attn_f16 = _ref_gqa_decode_fp16_kv_np(q_rot_ref, kc_fp16, vc_fp16, sl_np).reshape(B, q_dim)
        o_f16 = _ref_w4a16_gemv_chunked_np(attn_f16, *wo, group_size=G)
        h_res_f16 = (h_np.astype(np.float64) + o_f16.astype(np.float64)).astype(np.float16)
        xn2_f16 = _ref_rmsnorm_np(h_res_f16, norm2_np, eps=eps)
        mlp_mid_f16 = _ref_w4a16_swiglu_chunked_np(xn2_f16, *wgate, *wup, group_size=G)
        mlp_out_f16 = _ref_w4a16_gemv_chunked_np(mlp_mid_f16, *wdown, group_size=G)
        h_out_f16 = (h_res_f16.astype(np.float64) + mlp_out_f16.astype(np.float64)).astype(np.float16)
        return h_out_i8, h_out_f16, kc_ref, vc_ref, ks_ref, vs_ref, kc_fp16, vc_fp16

    h_out_ref, h_out_fp16_ref, kc_ref, vc_ref, ks_ref, vs_ref, kc_fp16_ref, vc_fp16_ref = run_fp64_ref(wk, wv)
    h_out_ref_pert, h_out_fp16_ref_pert, *_ = run_fp64_ref(wk_pert, wv_pert)

    def run_metal_one_layer(wk_cur, wv_cur):
        bufs: List[MetalBuffer] = []

        def mb_from(arr: np.ndarray, private: bool = True) -> MetalBuffer:
            b = MetalBuffer.from_numpy(arr, private=private)
            bufs.append(b)
            return b

        def mb_empty(shape: Tuple[int, ...], dtype: Any, private: bool = True) -> MetalBuffer:
            b = MetalBuffer.empty(shape, dtype, private=private)
            bufs.append(b)
            return b

        b_h = mb_from(h_np)
        b_h_res = mb_empty((B, d_model), np.float16)
        b_h_out = mb_empty((B, d_model), np.float16)
        b_xn = mb_empty((B, d_model), np.float16)
        b_q_raw = mb_empty((B, n_q, d_head), np.float16)
        b_k_raw = mb_empty((B, n_kv, d_head), np.float16)
        b_v_raw = mb_empty((B, n_kv, d_head), np.float16)
        b_q_rot = mb_empty((B, n_q, d_head), np.float16)
        b_attn = mb_empty((B, q_dim), np.float16)
        b_oproj = mb_empty((B, d_model), np.float16)
        b_mlp_mid = mb_empty((B, d_ff), np.float16)
        b_mlp_out = mb_empty((B, d_model), np.float16)

        b_n1, b_n2 = mb_from(norm1_np), mb_from(norm2_np)
        b_wqk_q, b_wqk_k = mb_from(w_qk_q_np), mb_from(w_qk_k_np)
        b_cos, b_sin = mb_from(cos_np), mb_from(sin_np)
        b_pos, b_sl = mb_from(pos_np), mb_from(sl_np)
        b_kc, b_vc = mb_from(kc_np), mb_from(vc_np)
        b_ks, b_vs = mb_from(ks_np), mb_from(vs_np)

        b_wq = tuple(mb_from(a) for a in wq)
        b_wk = tuple(mb_from(a) for a in wk_cur)
        b_wv = tuple(mb_from(a) for a in wv_cur)
        b_wo = tuple(mb_from(a) for a in wo)
        b_wg = tuple(mb_from(a) for a in wgate)
        b_wu = tuple(mb_from(a) for a in wup)
        b_wd = tuple(mb_from(a) for a in wdown)

        with MetalGraph() as g:
            g.rmsnorm(b_h, b_n1, b_xn, eps=eps)
            g.w4a16_gemv(b_xn, *b_wq, b_q_raw, group_size=G)
            g.w4a16_gemv(b_xn, *b_wk, b_k_raw, group_size=G)
            g.w4a16_gemv(b_xn, *b_wv, b_v_raw, group_size=G)
            g.rmsnorm_rope_kv_quant(
                b_q_raw, b_k_raw, b_v_raw, b_wqk_q, b_wqk_k,
                b_cos, b_sin, b_pos, b_q_rot, b_kc, b_vc, b_ks, b_vs, eps=eps,
            )
            g.gqa_decode_int8_kv(b_q_rot, b_kc, b_vc, b_ks, b_vs, b_sl, b_attn)
            g.w4a16_gemv(b_attn, *b_wo, b_oproj, group_size=G)
            g.residual_rmsnorm(b_oproj, b_h, b_n2, b_h_res, b_xn, eps=eps)
            g.w4a16_swiglu_gemv(b_xn, *b_wg, *b_wu, b_mlp_mid, group_size=G)
            g.w4a16_gemv(b_mlp_mid, *b_wd, b_mlp_out, group_size=G)
            g.residual_add(b_mlp_out, b_h_res, b_h_out)
            gpu_ms_run, wall_ms_run = g.run(warmup=0, iters=1, flush_cache=False)

        h_out = b_h_out.download()
        h_in_chk = b_h.download()
        _check(bool(np.array_equal(h_in_chk, h_np)), "1-layer MetalGraph unexpectedly mutated read-only b_h")
        kc_out = b_kc.download()
        vc_out = b_vc.download()
        ks_out = b_ks.download()
        vs_out = b_vs.download()
        for b in bufs:
            b.free()
        return h_out, kc_out, vc_out, ks_out, vs_out, gpu_ms_run, wall_ms_run

    with gpu_lock():
        h_out_m, kc_m, vc_m, ks_m, vs_m, gpu_ms, wall_ms = run_metal_one_layer(wk, wv)
        h_out_m_pert, *_ = run_metal_one_layer(wk_pert, wv_pert)

    _check(bool(np.all(np.isfinite(h_out_m))), f"[{label}] MetalGraph 1-layer output contains NaN/Inf")
    max_err = float(np.max(np.abs(h_out_m.astype(np.float32) - h_out_ref.astype(np.float32))))
    mean_err = float(np.mean(np.abs(h_out_m.astype(np.float32) - h_out_ref.astype(np.float32))))
    _check(max_err < tol, f"[{label}] MetalGraph 1-layer E2E parity failed: max_err={max_err}")

    # Verify slot-S KV scatter overwrote the poisoned sentinels accurately
    metal_k_lsb = int(np.max(np.abs(kc_m[:, :, S, :].astype(np.int32) - kc_ref[:, :, S, :].astype(np.int32))))
    metal_v_lsb = int(np.max(np.abs(vc_m[:, :, S, :].astype(np.int32) - vc_ref[:, :, S, :].astype(np.int32))))
    _check(metal_k_lsb <= 1 and metal_v_lsb <= 1, f"[{label}] Metal slot-S INT8 scatter mismatch: k_lsb={metal_k_lsb}, v_lsb={metal_v_lsb}")

    perturb_delta_fp64 = float(np.max(np.abs(h_out_ref_pert.astype(np.float32) - h_out_ref.astype(np.float32))))
    perturb_delta_metal = float(np.max(np.abs(h_out_m_pert.astype(np.float32) - h_out_m.astype(np.float32))))
    metal_pert_err = float(np.max(np.abs(h_out_m_pert.astype(np.float32) - h_out_ref_pert.astype(np.float32))))
    _check(
        perturb_delta_fp64 > 5e-4 and perturb_delta_metal > 5e-4,
        f"[{label}] Expected non-zero wk/wv perturbation sensitivity: fp64={perturb_delta_fp64}, metal={perturb_delta_metal}",
    )
    _check(metal_pert_err < tol, f"[{label}] MetalGraph perturbed 1-layer parity failed: err={metal_pert_err}")

    print(
        f"[PASS] 1-layer Full Transformer MetalGraph vs FP64 ref [{label}] (d={d_model}, q_dim={q_dim}, {n_q}:{n_kv} GQA, S+1={S + 1}): "
        f"max_err={max_err:.6f}, mean_err={mean_err:.6f}, wk/wv perturb_delta={perturb_delta_metal:.6f}"
    )
    metal_parity = {
        "label": label,
        "shape": {
            "B": B, "d_model": d_model, "n_q": n_q, "n_kv": n_kv, "d_head": d_head,
            "q_dim": q_dim, "d_ff": d_ff, "G": G, "S": S, "attended_seq_len": S + 1,
        },
        "max_abs_err": round(max_err, 6),
        "mean_abs_err": round(mean_err, 6),
        "finite": True,
        "kv_slot_s_max_int8_lsb_diff": max(metal_k_lsb, metal_v_lsb),
        "wk_wv_perturb_delta": round(perturb_delta_metal, 6),
        "gpu_ms": round(float(gpu_ms[0]), 5),
        "wall_ms": round(float(wall_ms[0]), 5),
    }

    metal_vs_mlx_parity: Optional[Dict[str, Any]] = None
    if HAS_MLX:
        def to_mlx_w(wtup):
            wp, sc, zp = wtup
            biases = (-zp.astype(np.float32) * sc.astype(np.float32)).astype(np.float16)
            return mx.array(wp), mx.array(sc), mx.array(biases)

        def make_mlx_weights(wk_cur, wv_cur):
            return (
                mx.array(norm1_np), mx.array(norm2_np), mx.array(w_qk_q_np), mx.array(w_qk_k_np),
                *to_mlx_w(wq), *to_mlx_w(wk_cur), *to_mlx_w(wv_cur), *to_mlx_w(wo),
                *to_mlx_w(wgate), *to_mlx_w(wup), *to_mlx_w(wdown),
            )

        layer_fp16_fn, layer_int8_fn = _make_mlx_layer_fns(B=B, S=S, n_q=n_q, n_kv=n_kv, d_head=d_head, G=G, eps=eps)
        mlx_w = make_mlx_weights(wk, wv)
        mlx_w_pert = make_mlx_weights(wk_pert, wv_pert)

        # Prefix [0..S-1] dequantized to FP16; slot S stays poisoned with sentinel!
        kc_fp16_init = (kc_np.astype(np.float32) * ks_np[..., None]).astype(np.float16)
        vc_fp16_init = (vc_np.astype(np.float32) * vs_np[..., None]).astype(np.float16)

        with gpu_lock():
            h_f16_mx, kc_f16_mx, vc_f16_mx = layer_fp16_fn(
                mx.array(h_np), *mlx_w, mx.array(kc_fp16_init), mx.array(vc_fp16_init)
            )
            h_i8_mx, kc_i8_mx, vc_i8_mx, ks_i8_mx, vs_i8_mx = layer_int8_fn(
                mx.array(h_np), *mlx_w,
                mx.array(kc_np), mx.array(vc_np),
                mx.array(ks_np[..., None].astype(np.float16)),
                mx.array(vs_np[..., None].astype(np.float16)),
            )
            h_f16_pert_mx, *_ = layer_fp16_fn(
                mx.array(h_np), *mlx_w_pert, mx.array(kc_fp16_init), mx.array(vc_fp16_init)
            )
            h_i8_pert_mx, *_ = layer_int8_fn(
                mx.array(h_np), *mlx_w_pert,
                mx.array(kc_np), mx.array(vc_np),
                mx.array(ks_np[..., None].astype(np.float16)),
                mx.array(vs_np[..., None].astype(np.float16)),
            )
            mx.eval(h_f16_mx, kc_f16_mx, vc_f16_mx, h_i8_mx, kc_i8_mx, vc_i8_mx, ks_i8_mx, vs_i8_mx, h_f16_pert_mx, h_i8_pert_mx)

        h_f16_np = np.array(h_f16_mx, dtype=np.float32)
        h_i8_np = np.array(h_i8_mx, dtype=np.float32)
        h_f16_pert_np = np.array(h_f16_pert_mx, dtype=np.float32)
        h_i8_pert_np = np.array(h_i8_pert_mx, dtype=np.float32)
        kc_f16_out_np = np.array(kc_f16_mx, dtype=np.float32)
        vc_f16_out_np = np.array(vc_f16_mx, dtype=np.float32)
        kc_i8_out_np = np.array(kc_i8_mx, dtype=np.int32)
        vc_i8_out_np = np.array(vc_i8_mx, dtype=np.int32)

        _check(
            bool(np.all(np.isfinite(h_f16_np)) and np.all(np.isfinite(h_i8_np))),
            f"[{label}] MLX 1-layer output contains NaN/Inf",
        )

        mlx_fp16_vs_fp64_fp16ref = float(np.max(np.abs(h_f16_np - h_out_fp16_ref.astype(np.float32))))
        mlx_fp16_vs_fp64_int8ref = float(np.max(np.abs(h_f16_np - h_out_ref.astype(np.float32))))
        mlx_int8_vs_fp64 = float(np.max(np.abs(h_i8_np - h_out_ref.astype(np.float32))))
        metal_vs_mlx_int8 = float(np.max(np.abs(h_out_m.astype(np.float32) - h_i8_np)))
        metal_vs_mlx_fp16 = float(np.max(np.abs(h_out_m.astype(np.float32) - h_f16_np)))
        mlx_fp16_vs_mlx_int8 = float(np.max(np.abs(h_f16_np - h_i8_np)))

        # Verify slot-S scatter overwrote sentinels cleanly in BOTH MLX paths
        mlx_f16_slot_s_err = max(
            float(np.max(np.abs(kc_f16_out_np[:, :, S, :] - kc_fp16_ref[:, :, S, :].astype(np.float32)))),
            float(np.max(np.abs(vc_f16_out_np[:, :, S, :] - vc_fp16_ref[:, :, S, :].astype(np.float32)))),
        )
        mlx_i8_slot_s_lsb = max(
            int(np.max(np.abs(kc_i8_out_np[:, :, S, :] - kc_ref[:, :, S, :].astype(np.int32)))),
            int(np.max(np.abs(vc_i8_out_np[:, :, S, :] - vc_ref[:, :, S, :].astype(np.int32)))),
        )

        perturb_delta_mlx_fp16 = float(np.max(np.abs(h_f16_pert_np - h_f16_np)))
        perturb_delta_mlx_int8 = float(np.max(np.abs(h_i8_pert_np - h_i8_np)))
        mlx_fp16_pert_err = float(np.max(np.abs(h_f16_pert_np - h_out_fp16_ref_pert.astype(np.float32))))
        mlx_int8_pert_err = float(np.max(np.abs(h_i8_pert_np - h_out_ref_pert.astype(np.float32))))

        _check(mlx_fp16_vs_fp64_fp16ref < tol, f"[{label}] MLX FP16-KV vs FP64 ref failed: {mlx_fp16_vs_fp64_fp16ref}")
        _check(mlx_fp16_vs_fp64_int8ref < tol, f"[{label}] MLX FP16-KV vs FP64 INT8 ref failed: {mlx_fp16_vs_fp64_int8ref}")
        _check(mlx_int8_vs_fp64 < tol, f"[{label}] MLX INT8-KV vs FP64 ref failed: {mlx_int8_vs_fp64}")
        _check(metal_vs_mlx_int8 < tol, f"[{label}] MetalGraph vs MLX INT8-KV parity failed: {metal_vs_mlx_int8}")
        _check(metal_vs_mlx_fp16 < tol, f"[{label}] MetalGraph vs MLX FP16-KV parity failed: {metal_vs_mlx_fp16}")
        _check(mlx_f16_slot_s_err < 1e-2, f"[{label}] MLX FP16-KV slot-S scatter err too large: {mlx_f16_slot_s_err}")
        _check(mlx_i8_slot_s_lsb <= 1, f"[{label}] MLX INT8-KV slot-S scatter LSB diff > 1: {mlx_i8_slot_s_lsb}")
        _check(
            perturb_delta_mlx_fp16 > 5e-4 and mlx_fp16_pert_err < tol,
            f"[{label}] MLX FP16-KV wk/wv sensitivity check failed: delta={perturb_delta_mlx_fp16}, err={mlx_fp16_pert_err}",
        )
        _check(
            perturb_delta_mlx_int8 > 5e-4 and mlx_int8_pert_err < tol,
            f"[{label}] MLX INT8-KV wk/wv sensitivity check failed: delta={perturb_delta_mlx_int8}, err={mlx_int8_pert_err}",
        )

        print(
            f"[PASS] 1-layer MetalGraph vs MLX Cross-Check [{label}] (S+1={S + 1}): "
            f"Metal-vs-MLX-INT8={metal_vs_mlx_int8:.6f}, Metal-vs-MLX-FP16={metal_vs_mlx_fp16:.6f}, "
            f"MLX-INT8-vs-FP64={mlx_int8_vs_fp64:.6f}, MLX-FP16-vs-FP64={mlx_fp16_vs_fp64_fp16ref:.6f} | "
            f"wk/wv perturb deltas: FP64={perturb_delta_fp64:.5f}, Metal={perturb_delta_metal:.5f}, "
            f"MLX-FP16={perturb_delta_mlx_fp16:.5f}, MLX-INT8={perturb_delta_mlx_int8:.5f}"
        )
        metal_vs_mlx_parity = {
            "label": label,
            "shape": metal_parity["shape"],
            "tolerance": tol,
            "finite": True,
            "kv_slot_s_sentinel_overwritten": True,
            "metal_vs_fp64_max_abs_err": round(max_err, 6),
            "mlx_int8_vs_fp64_max_abs_err": round(mlx_int8_vs_fp64, 6),
            "mlx_fp16_vs_fp64_fp16ref_max_abs_err": round(mlx_fp16_vs_fp64_fp16ref, 6),
            "mlx_fp16_vs_fp64_int8ref_max_abs_err": round(mlx_fp16_vs_fp64_int8ref, 6),
            "metal_vs_mlx_int8_max_abs_err": round(metal_vs_mlx_int8, 6),
            "metal_vs_mlx_fp16_max_abs_err": round(metal_vs_mlx_fp16, 6),
            "mlx_fp16_vs_mlx_int8_max_abs_err": round(mlx_fp16_vs_mlx_int8, 6),
            "mlx_fp16_slot_s_max_abs_err": round(mlx_f16_slot_s_err, 6),
            "mlx_int8_slot_s_max_lsb_diff": mlx_i8_slot_s_lsb,
            "wk_wv_perturb_sensitivity": {
                "fp64_delta": round(perturb_delta_fp64, 6),
                "metal_delta": round(perturb_delta_metal, 6),
                "mlx_fp16_delta": round(perturb_delta_mlx_fp16, 6),
                "mlx_int8_delta": round(perturb_delta_mlx_int8, 6),
                "metal_perturbed_vs_fp64_err": round(metal_pert_err, 6),
                "mlx_fp16_perturbed_vs_fp64_err": round(mlx_fp16_pert_err, 6),
                "mlx_int8_perturbed_vs_fp64_err": round(mlx_int8_pert_err, 6),
                "live_kv_scatter_verified": True,
            },
        }
        del mlx_w, mlx_w_pert, h_f16_mx, kc_f16_mx, vc_f16_mx, h_i8_mx, kc_i8_mx, vc_i8_mx, ks_i8_mx, vs_i8_mx
        _clear_mlx()

    return metal_parity, metal_vs_mlx_parity


def verify_multi_replay_non_aliasing(
    *,
    total_layers: int = 4,
    resident_layers: int = 2,
    B: int = 2,
    d_model: int = 256,
    n_q: int = 8,
    n_kv: int = 2,
    d_head: int = 64,
    d_ff: int = 512,
    G: int = 64,
    S: int = 32,
    replays: int = 5,
    eps: float = 1e-5,
) -> Dict[str, Any]:
    """Verify multi-layer MetalGraph preserves read-only `h_in == h0` with zero drift across
    `replays` (>= 4) timed iterations AND matches compiled MLX `h_out` identically,
    including asymmetric `q_dim = n_q * d_head != d_model` and `resident_layers < total_layers`.
    """
    rng = np.random.default_rng(314159)
    q_dim = n_q * d_head
    kv_dim = n_kv * d_head
    max_seq = S + 1

    h0_np = (rng.standard_normal((B, d_model)) * 0.15).astype(np.float16)
    cos_np, sin_np = _make_rope_np(max_seq + 4, d_head)
    pos_np = np.full((B,), S, dtype=np.int32)
    sl_np = np.full((B,), S + 1, dtype=np.int32)

    raw_layers = []
    for _ in range(resident_layers):
        raw_layers.append(
            {
                "norm1": (1.0 + 0.05 * rng.standard_normal(d_model)).astype(np.float16),
                "norm2": (1.0 + 0.05 * rng.standard_normal(d_model)).astype(np.float16),
                "w_qk_q": (1.0 + 0.05 * rng.standard_normal(d_head)).astype(np.float16),
                "w_qk_k": (1.0 + 0.05 * rng.standard_normal(d_head)).astype(np.float16),
                "wq": _make_seeded_w4a16(rng, q_dim, d_model, G, scale=0.20),
                "wk": _make_seeded_w4a16(rng, kv_dim, d_model, G, scale=0.20),
                "wv": _make_seeded_w4a16(rng, kv_dim, d_model, G, scale=0.20),
                "wo": _make_seeded_w4a16(rng, d_model, q_dim, G, scale=0.20),
                "wg": _make_seeded_w4a16(rng, d_ff, d_model, G, scale=0.20),
                "wu": _make_seeded_w4a16(rng, d_ff, d_model, G, scale=0.20),
                "wd": _make_seeded_w4a16(rng, d_model, d_ff, G, scale=0.20),
            }
        )

    kv_inits = []
    for _ in range(resident_layers):
        kc = rng.integers(-120, 121, size=(B, n_kv, max_seq, d_head), dtype=np.int8)
        vc = rng.integers(-120, 121, size=(B, n_kv, max_seq, d_head), dtype=np.int8)
        ks = rng.uniform(0.005, 0.03, size=(B, n_kv, max_seq)).astype(np.float32)
        vs = rng.uniform(0.005, 0.03, size=(B, n_kv, max_seq)).astype(np.float32)
        # Poison slot S to prove live scatter on every replay
        kc[:, :, S, :] = 127
        vc[:, :, S, :] = -127
        ks[:, :, S] = 10.0
        vs[:, :, S] = 10.0
        kv_inits.append((kc, vc, ks, vs))

    bufs: List[MetalBuffer] = []

    def mb_from(arr: np.ndarray) -> MetalBuffer:
        b = MetalBuffer.from_numpy(arr, private=True)
        bufs.append(b)
        return b

    def mb_empty(shape: Tuple[int, ...], dtype: Any) -> MetalBuffer:
        b = MetalBuffer.empty(shape, dtype, private=True)
        bufs.append(b)
        return b

    m_layers = []
    for rl in raw_layers:
        m_layers.append(
            {
                "norm1": mb_from(rl["norm1"]),
                "norm2": mb_from(rl["norm2"]),
                "w_qk_q": mb_from(rl["w_qk_q"]),
                "w_qk_k": mb_from(rl["w_qk_k"]),
                "wq": tuple(mb_from(a) for a in rl["wq"]),
                "wk": tuple(mb_from(a) for a in rl["wk"]),
                "wv": tuple(mb_from(a) for a in rl["wv"]),
                "wo": tuple(mb_from(a) for a in rl["wo"]),
                "wg": tuple(mb_from(a) for a in rl["wg"]),
                "wu": tuple(mb_from(a) for a in rl["wu"]),
                "wd": tuple(mb_from(a) for a in rl["wd"]),
            }
        )
    kvs_m = [(mb_from(kc), mb_from(vc), mb_from(ks), mb_from(vs)) for kc, vc, ks, vs in kv_inits]

    b_h_in = mb_from(h0_np)
    b_h_out = mb_empty((B, d_model), np.float16)
    b_h_res = mb_empty((B, d_model), np.float16)
    b_xn = mb_empty((B, d_model), np.float16)
    b_q_raw = mb_empty((B, n_q, d_head), np.float16)
    b_k_raw = mb_empty((B, n_kv, d_head), np.float16)
    b_v_raw = mb_empty((B, n_kv, d_head), np.float16)
    b_q_rot = mb_empty((B, n_q, d_head), np.float16)
    b_attn = mb_empty((B, q_dim), np.float16)
    b_oproj = mb_empty((B, d_model), np.float16)
    b_mlp_mid = mb_empty((B, d_ff), np.float16)
    b_mlp_out = mb_empty((B, d_model), np.float16)
    b_cos, b_sin = mb_from(cos_np), mb_from(sin_np)
    b_pos, b_sl = mb_from(pos_np), mb_from(sl_np)

    with gpu_lock():
        with MetalGraph() as g:
            for li in range(total_layers):
                idx = li % resident_layers
                lw = m_layers[idx]
                kc, vc, ks, vs = kvs_m[idx]
                if li == 0:
                    g.rmsnorm(b_h_in, lw["norm1"], b_xn, eps=eps)
                    h_cur = b_h_in
                else:
                    g.residual_rmsnorm(b_mlp_out, b_h_res, lw["norm1"], b_h_out, b_xn, eps=eps)
                    h_cur = b_h_out
                g.w4a16_gemv(b_xn, *lw["wq"], b_q_raw, group_size=G)
                g.w4a16_gemv(b_xn, *lw["wk"], b_k_raw, group_size=G)
                g.w4a16_gemv(b_xn, *lw["wv"], b_v_raw, group_size=G)
                g.rmsnorm_rope_kv_quant(
                    b_q_raw, b_k_raw, b_v_raw, lw["w_qk_q"], lw["w_qk_k"],
                    b_cos, b_sin, b_pos, b_q_rot, kc, vc, ks, vs, eps=eps,
                )
                g.gqa_decode_int8_kv(b_q_rot, kc, vc, ks, vs, b_sl, b_attn)
                g.w4a16_gemv(b_attn, *lw["wo"], b_oproj, group_size=G)
                g.residual_rmsnorm(b_oproj, h_cur, lw["norm2"], b_h_res, b_xn, eps=eps)
                g.w4a16_swiglu_gemv(b_xn, *lw["wg"], *lw["wu"], b_mlp_mid, group_size=G)
                g.w4a16_gemv(b_mlp_mid, *lw["wd"], b_mlp_out, group_size=G)
            g.residual_add(b_mlp_out, b_h_res, b_h_out)

            # Replay 1
            g.run(warmup=0, iters=1, flush_cache=False)
            h_out_first = b_h_out.download()
            # Replays 2..(replays+1) — identical to timed loop
            g.run(warmup=1, iters=replays, flush_cache=True)
            h_in_after = b_h_in.download()
            h_out_after = b_h_out.download()
            slot_s_ks_after = [float(np.max(np.abs(ks.download()[:, :, S]))) for _, _, ks, _ in kvs_m]

    for b in bufs:
        b.free()

    h_in_drift = float(np.max(np.abs(h_in_after.astype(np.float32) - h0_np.astype(np.float32))))
    h_out_replay_drift = float(np.max(np.abs(h_out_after.astype(np.float32) - h_out_first.astype(np.float32))))
    _check(h_in_drift == 0.0, f"Multi-replay MetalGraph mutated h_in: drift={h_in_drift}")
    _check(h_out_replay_drift == 0.0, f"Multi-replay MetalGraph h_out drifted across replays: drift={h_out_replay_drift}")
    _check(bool(np.all(np.isfinite(h_out_after))), "Multi-replay MetalGraph h_out non-finite")
    _check(all(v < 1.0 for v in slot_s_ks_after), f"Slot-S sentinel scale (10.0) was not overwritten: {slot_s_ks_after}")

    metal_vs_mlx_i8_err: Optional[float] = None
    metal_vs_mlx_f16_err: Optional[float] = None
    mlx_h_out_replay_drift: Optional[float] = None
    if HAS_MLX:
        def to_mlx_w(wtup):
            wp, sc, zp = wtup
            biases = (-zp.astype(np.float32) * sc.astype(np.float32)).astype(np.float16)
            return mx.array(wp), mx.array(sc), mx.array(biases)

        mlx_layers = [
            (
                mx.array(rl["norm1"]), mx.array(rl["norm2"]), mx.array(rl["w_qk_q"]), mx.array(rl["w_qk_k"]),
                *to_mlx_w(rl["wq"]), *to_mlx_w(rl["wk"]), *to_mlx_w(rl["wv"]), *to_mlx_w(rl["wo"]),
                *to_mlx_w(rl["wg"]), *to_mlx_w(rl["wu"]), *to_mlx_w(rl["wd"]),
            )
            for rl in raw_layers
        ]
        layer_fp16_fn, layer_int8_fn = _make_mlx_layer_fns(B=B, S=S, n_q=n_q, n_kv=n_kv, d_head=d_head, G=G, eps=eps)
        h0_mx = mx.array(h0_np)

        kvs_i8_mx = [
            [
                mx.array(kc), mx.array(vc),
                mx.array(ks[..., None].astype(np.float16)),
                mx.array(vs[..., None].astype(np.float16)),
            ]
            for kc, vc, ks, vs in kv_inits
        ]
        kvs_f16_mx = [
            [
                mx.array((kc.astype(np.float32) * ks[..., None]).astype(np.float16)),
                mx.array((vc.astype(np.float32) * vs[..., None]).astype(np.float16)),
            ]
            for kc, vc, ks, vs in kv_inits
        ]

        def run_mlx_i8():
            h = h0_mx
            for li in range(total_layers):
                idx = li % resident_layers
                slot = kvs_i8_mx[idx]
                kc, vc, ks, vs = slot[0], slot[1], slot[2], slot[3]
                slot[0] = slot[1] = slot[2] = slot[3] = None
                h, kc, vc, ks, vs = layer_int8_fn(h, *mlx_layers[idx], kc, vc, ks, vs)
                slot[0], slot[1], slot[2], slot[3] = kc, vc, ks, vs
            return h

        def run_mlx_f16():
            h = h0_mx
            for li in range(total_layers):
                idx = li % resident_layers
                slot = kvs_f16_mx[idx]
                kc, vc = slot[0], slot[1]
                slot[0] = slot[1] = None
                h, kc, vc = layer_fp16_fn(h, *mlx_layers[idx], kc, vc)
                slot[0], slot[1] = kc, vc
            return h

        with gpu_lock():
            out_i8_1 = run_mlx_i8()
            mx.eval(out_i8_1)
            out_i8_1_np = np.array(out_i8_1, dtype=np.float32)
            for _ in range(replays):
                out_i8_last = run_mlx_i8()
                mx.eval(out_i8_last)
            out_i8_last_np = np.array(out_i8_last, dtype=np.float32)

            for _ in range(replays + 1):
                out_f16_last = run_mlx_f16()
                mx.eval(out_f16_last)
            out_f16_last_np = np.array(out_f16_last, dtype=np.float32)

        mlx_h_out_replay_drift = float(np.max(np.abs(out_i8_last_np - out_i8_1_np)))
        metal_vs_mlx_i8_err = float(np.max(np.abs(h_out_after.astype(np.float32) - out_i8_last_np)))
        metal_vs_mlx_f16_err = float(np.max(np.abs(h_out_after.astype(np.float32) - out_f16_last_np)))
        _check(mlx_h_out_replay_drift == 0.0, f"MLX multi-replay drift={mlx_h_out_replay_drift}")
        _check(metal_vs_mlx_i8_err < 2e-2, f"Multi-replay MetalGraph vs MLX INT8-KV mismatch: {metal_vs_mlx_i8_err}")
        _check(metal_vs_mlx_f16_err < 2e-2, f"Multi-replay MetalGraph vs MLX FP16-KV mismatch: {metal_vs_mlx_f16_err}")

        del mlx_layers, kvs_i8_mx, kvs_f16_mx, h0_mx
        _clear_mlx()

    print(
        f"[PASS] Multi-Replay Non-Aliasing Check ({total_layers}L / {resident_layers} resident, "
        f"q_dim={q_dim}!=d={d_model}, {replays + 2} replays): "
        f"max|h_in-h0|={h_in_drift:.1f}, max|h_out_replay_drift|={h_out_replay_drift:.1f}, "
        f"Metal-vs-MLX-INT8={metal_vs_mlx_i8_err}, Metal-vs-MLX-FP16={metal_vs_mlx_f16_err}"
    )
    return {
        "total_layers": total_layers,
        "resident_layers": resident_layers,
        "replays_executed": replays + 2,
        "shape": {"B": B, "d_model": d_model, "n_q": n_q, "n_kv": n_kv, "d_head": d_head, "q_dim": q_dim, "d_ff": d_ff, "G": G, "S": S},
        "max_h_in_drift_vs_h0": h_in_drift,
        "max_h_out_replay_drift": h_out_replay_drift,
        "slot_s_sentinel_overwritten": True,
        "mlx_h_out_replay_drift": mlx_h_out_replay_drift,
        "metal_vs_mlx_int8_max_abs_err": None if metal_vs_mlx_i8_err is None else round(metal_vs_mlx_i8_err, 6),
        "metal_vs_mlx_fp16_max_abs_err": None if metal_vs_mlx_f16_err is None else round(metal_vs_mlx_f16_err, 6),
        "passed": True,
    }


# =============================================================================
# 2. Persistent MetalGraph Multi-Layer Stack Builder & Runner
# =============================================================================


def _make_w4a16_weight_templates(
    rng: np.random.Generator, n_out: int, k_in: int, G: int = 128
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate matched W4A16 packed 4-bit weight templates uniformly covering all 16
    `uint4` codes (`0..15`) across every nibble lane `0..7` (including MSB lane 7 / bit 31,
    yielding ~50% top-bit rate), with identical `float16` scales `U(0.002, 0.012)` and
    affine-equivalent zero-point / bias (`zp ~ U(6.5, 8.5)` for Metal `(q - zp) * sc`,
    `bias = (-zp * sc).astype(fp16)` for MLX `q * sc + bias`).
    """
    k_packed = (k_in + 7) // 8
    num_groups = (k_in + G - 1) // G
    wq = rng.integers(0, 2**32, size=(n_out, k_packed), dtype=np.uint32)
    sc = rng.uniform(0.002, 0.012, size=(n_out, num_groups)).astype(np.float16)
    zp = rng.uniform(6.5, 8.5, size=(n_out, num_groups)).astype(np.float16)
    bias = (-zp.astype(np.float32) * sc.astype(np.float32)).astype(np.float16)
    return wq, sc, zp, bias


def _inspect_w4a16_8lane_nibble_distribution(
    wq_words: np.ndarray,
    backend_name: str,
    label: str,
    sample_words: int,
) -> Dict[str, Any]:
    """Validate ALL 8 nibble lanes (shifts 0, 4, ..., 28), full-32-bit word diversity,
    and true statistical cross-lane independence of a packed uint32 W4A16 tensor.

    Enforces (using explicit ValueError checks, -OB-safe, calibrated for finite N >= 256):
      1. At least `256` packed uint32 words available (`n_words >= 256`).
      2. All 16/16 uint4 codes (`0..15`) present in every lane 0..7.
      3. Every bit `0..3` of every nibble lane (all 32 bits per word, including bit 31)
         has 1-bit frequency within `0.5 +/- max(0.08, 2.75 / sqrt(n_words))`
         (exact `[0.42, 0.58]` at N=4096; 5.5-sigma finite-sample bound at N=256).
      4. Uniformity across the 16 codes in every lane (`chi2 <= 80.0`, df=15).
      5. High full-32-bit word diversity (`n_unique_words >= int(0.90 * n_words)` for
         `n_words >= 256`, immediately rejecting repeated low-entropy patterns).
      6. True statistical cross-lane independence across all 28 unordered lane pairs
         `(l1, l2)` (`0 <= l1 < l2 < 8`) via the exact 16x16 joint nibble contingency table
         with Miller-Madow finite-sample MI bias correction (`mi_bias = 225 / (2 * N * ln 2)`):
         - Bias-corrected Mutual Information `I_adj(L_l1; L_l2) = max(0, I - mi_bias) <= 0.40` bits
           (~0.00-0.28 bits for independent uniform lanes at N=256..4096 vs >= 3.2 bits for any
           deterministic bijection such as `lane0`, `lane0 XOR 1`, `(lane0 + 1) % 16`, `bitrev`,
           or affine permutations).
         - Bias-corrected Normalized Mutual Information `NMI_adj = I_adj / sqrt(H_l1 * H_l2) <= 0.15`
           (~0.00-0.08 vs >= 0.80 for deterministic bijections).
         - Finite-sample Poisson/Chernoff joint-cell concentration bound:
           `max_count <= E + 7.5 * sqrt(E) + 4.0` where `E = n_words / 256.0`
           (<= 12.5 at N=256 vs >= 16 for any bijection; <= 50.0 [0.0122] at N=4096 vs >= 256).
         - Pairwise equality rate `P(lane_l1 == lane_l2) <= 0.25`.
    """
    if wq_words is None:
        raise ValueError(f"[{label}] {backend_name} W4A16 weight tensor is None")
    flat = np.asarray(wq_words, dtype=np.uint32).reshape(-1)[:sample_words]
    n_words = int(flat.size)
    min_required = 256
    if n_words < min_required:
        raise ValueError(
            f"[{label}] {backend_name} too few packed W4A16 words: {n_words} < {min_required}"
        )

    expected_per_code = n_words / 16.0
    bit_tol = max(0.08, 2.75 / math.sqrt(float(n_words)))
    bit_lo = 0.5 - bit_tol
    bit_hi = 0.5 + bit_tol
    lane_unique_codes: List[int] = []
    lane_chi2: List[float] = []
    lane_failures: List[str] = []
    lane_nibbles: List[np.ndarray] = []
    lane_probs: List[np.ndarray] = []

    for lane_idx, shift in enumerate(range(0, 32, 4)):
        nibbles = (flat >> np.uint32(shift)) & np.uint32(0xF)
        lane_nibbles.append(nibbles)
        counts = np.bincount(nibbles, minlength=16)
        lane_probs.append(counts.astype(np.float64) / float(n_words))
        n_unique = int(np.count_nonzero(counts))
        chi2 = float(np.sum((counts - expected_per_code) ** 2 / expected_per_code))
        lane_unique_codes.append(n_unique)
        lane_chi2.append(chi2)

        if n_unique != 16:
            lane_failures.append(f"lane {lane_idx}: unique_nibbles={n_unique}/16")
            continue

        bad_bits = []
        for bit_pos in range(4):
            bit_rate = float(np.mean(((nibbles >> np.uint32(bit_pos)) & np.uint32(1)) != 0))
            if not (bit_lo <= bit_rate <= bit_hi):
                bad_bits.append(f"b{bit_pos}={bit_rate:.4f}")
        if bad_bits:
            lane_failures.append(
                f"lane {lane_idx}: bit_rate_out_of_range({', '.join(bad_bits)}; "
                f"allowed=[{bit_lo:.4f},{bit_hi:.4f}])"
            )
            continue

        if chi2 > 80.0:
            lane_failures.append(f"lane {lane_idx}: non-uniform nibble chi2={chi2:.1f} (>80.0)")

    if lane_failures:
        raise ValueError(
            f"[{label}] {backend_name} W4A16 8-lane nibble distribution check failed: "
            + "; ".join(lane_failures)
        )

    # Full-32-bit word diversity & cross-lane independence checks
    n_unique_words = int(np.unique(flat).size)
    unique_word_rate = float(n_unique_words / n_words)
    joint_failures: List[str] = []
    if n_words >= 256:
        min_unique_words = int(0.90 * n_words)
        if n_unique_words < min_unique_words:
            joint_failures.append(
                f"low full-32-bit word diversity: unique_words={n_unique_words}/{n_words} "
                f"({unique_word_rate:.4f} < 0.90, min={min_unique_words})"
            )

    lane_entropies: List[float] = []
    for probs in lane_probs:
        nz_p = probs[probs > 0.0]
        lane_entropies.append(float(-np.sum(nz_p * np.log2(nz_p))))

    # Miller-Madow plug-in MI finite-sample bias for a 16x16 table ((16-1)*(16-1) = 225 df)
    mi_bias_bits = 225.0 / (2.0 * float(n_words) * math.log(2.0))
    expected_cell = float(n_words) / 256.0
    max_joint_cell_count_limit = expected_cell + 7.5 * math.sqrt(expected_cell) + 4.0
    max_joint_cell_frac_limit = max_joint_cell_count_limit / float(n_words)

    max_lane_pair_eq_rate = 0.0
    max_lane_pair_mi_bits = 0.0
    max_lane_pair_mi_adj_bits = 0.0
    max_lane_pair_nmi = 0.0
    max_lane_pair_nmi_adj = 0.0
    max_lane_pair_joint_cell_frac = 0.0
    max_lane_pair_joint_cell_count = 0
    coupled_pairs: List[str] = []
    for l1 in range(8):
        a = lane_nibbles[l1]
        p_a = lane_probs[l1]
        h_a = lane_entropies[l1]
        for l2 in range(l1 + 1, 8):
            b = lane_nibbles[l2]
            p_b = lane_probs[l2]
            h_b = lane_entropies[l2]

            eq_rate = float(np.mean(a == b))
            if eq_rate > max_lane_pair_eq_rate:
                max_lane_pair_eq_rate = eq_rate

            # Exact 16x16 joint contingency table of 4-bit nibble pairs
            joint_idx = (a << np.uint32(4)) | b
            joint_counts = np.bincount(joint_idx, minlength=256).reshape(16, 16)
            cell_max_count = int(np.max(joint_counts))
            cell_max_frac = float(cell_max_count / n_words)
            if cell_max_count > max_lane_pair_joint_cell_count:
                max_lane_pair_joint_cell_count = cell_max_count
            if cell_max_frac > max_lane_pair_joint_cell_frac:
                max_lane_pair_joint_cell_frac = cell_max_frac

            p_ab = joint_counts.astype(np.float64) / float(n_words)
            nz = p_ab > 0.0
            outer = np.outer(p_a, p_b)
            mi_bits = float(np.sum(p_ab[nz] * np.log2(p_ab[nz] / outer[nz])))
            if mi_bits < 0.0:
                mi_bits = 0.0
            mi_adj_bits = max(0.0, mi_bits - mi_bias_bits)
            denom = math.sqrt(h_a * h_b)
            nmi = (mi_bits / denom) if denom > 0.0 else 1.0
            nmi_adj = (mi_adj_bits / denom) if denom > 0.0 else 1.0

            if mi_bits > max_lane_pair_mi_bits:
                max_lane_pair_mi_bits = mi_bits
            if mi_adj_bits > max_lane_pair_mi_adj_bits:
                max_lane_pair_mi_adj_bits = mi_adj_bits
            if nmi > max_lane_pair_nmi:
                max_lane_pair_nmi = nmi
            if nmi_adj > max_lane_pair_nmi_adj:
                max_lane_pair_nmi_adj = nmi_adj

            if (
                eq_rate > 0.25
                or nmi_adj > 0.15
                or mi_adj_bits > 0.40
                or cell_max_count > max_joint_cell_count_limit
            ):
                coupled_pairs.append(
                    f"({l1},{l2})[mi_adj={mi_adj_bits:.3f}b,mi={mi_bits:.3f}b,"
                    f"nmi_adj={nmi_adj:.3f},nmi={nmi:.3f},"
                    f"cell={cell_max_count}/{n_words}({cell_max_frac:.4f}),eq={eq_rate:.4f}]"
                )
    if coupled_pairs:
        joint_failures.append(
            f"cross-lane independence violated (N={n_words}, mi_bias={mi_bias_bits:.3f}b; "
            f"require nmi_adj<=0.15, mi_adj<=0.40b, "
            f"max_joint_cell_count<={max_joint_cell_count_limit:.1f} "
            f"[{max_joint_cell_frac_limit:.4f}], eq<=0.25): {', '.join(coupled_pairs[:8])}"
        )

    if joint_failures:
        raise ValueError(
            f"[{label}] {backend_name} W4A16 joint word/cross-lane distribution check failed: "
            + "; ".join(joint_failures)
        )

    topbit_count = int(np.sum((flat & np.uint32(0x80000000)) != 0))
    topbit_rate = float(topbit_count / n_words)
    return {
        "n_words": n_words,
        "flat_words": flat,
        "lane_probs": lane_probs,
        "unique_words": n_unique_words,
        "unique_word_rate": round(unique_word_rate, 6),
        "mi_bias_bits": round(mi_bias_bits, 4),
        "joint_cell_count_limit": round(max_joint_cell_count_limit, 2),
        "joint_cell_frac_limit": round(max_joint_cell_frac_limit, 4),
        "max_lane_pair_eq_rate": round(max_lane_pair_eq_rate, 4),
        "max_lane_pair_mi_bits": round(max_lane_pair_mi_bits, 4),
        "max_lane_pair_mi_adj_bits": round(max_lane_pair_mi_adj_bits, 4),
        "max_lane_pair_nmi": round(max_lane_pair_nmi, 4),
        "max_lane_pair_nmi_adj": round(max_lane_pair_nmi_adj, 4),
        "max_lane_pair_joint_cell_frac": round(max_lane_pair_joint_cell_frac, 4),
        "max_lane_pair_joint_cell_count": max_lane_pair_joint_cell_count,
        "topbit_count": topbit_count,
        "topbit_rate": round(topbit_rate, 4),
        "lane7_unique_nibbles": lane_unique_codes[7],
        "lane_unique_nibbles": lane_unique_codes,
        "max_lane_chi2": round(max(lane_chi2), 2),
        "all_8_lanes_verified": True,
    }


def _verify_w4a16_nibble_distribution(
    metal_wq_words: np.ndarray,
    mlx_wq_words: Optional[np.ndarray],
    label: str,
    sample_words: int = 4096,
    require_exact_words: bool = False,
) -> Dict[str, Any]:
    """Verify packed uint32 W4A16 query words cover all 16 uint4 codes uniformly across
    ALL 8 nibble lanes (shifts 0, 4, ..., 28; including bit 31 ~50% rate), with high
    full-32-bit word diversity (`>= 90%` unique words) and true finite-sample-calibrated
    statistical cross-lane independence across all 28 unordered pairs (Miller-Madow
    bias-corrected `NMI_adj <= 0.15`, `MI_adj <= 0.40 bits`, Poisson/Chernoff joint-cell
    bound `max_count <= E + 7.5*sqrt(E) + 4`, `eq <= 0.25`) on BOTH Metal and MLX — catching
    31-bit truncation, zeroed lower lanes, repeated low-entropy patterns, forced-equal
    lanes, deterministic bijections (`XOR 1`, `+1 mod 16`, `bitrev`, affine permutations),
    or missing MLX input, with zero false positives on valid independent uniform samples
    down to `N = 256`.

    Sets `matched_distribution_verified=True` ONLY when BOTH `metal_wq_words` AND
    `mlx_wq_words` are non-`None`, individually pass all 8-lane + word-diversity +
    cross-lane independence checks, and satisfy cross-backend distribution parity. When
    `mlx_wq_words is None`, returns `matched_distribution_verified=False`.
    """
    m_stats = _inspect_w4a16_8lane_nibble_distribution(
        metal_wq_words, backend_name="Metal", label=label, sample_words=sample_words
    )
    n_words = m_stats["n_words"]

    out: Dict[str, Any] = {
        "label": label,
        "sample_words": n_words,
        "mi_bias_bits": m_stats["mi_bias_bits"],
        "joint_cell_count_limit": m_stats["joint_cell_count_limit"],
        "joint_cell_frac_limit": m_stats["joint_cell_frac_limit"],
        "metal_topbit_count": m_stats["topbit_count"],
        "metal_topbit_rate": m_stats["topbit_rate"],
        "metal_lane7_unique_nibbles": m_stats["lane7_unique_nibbles"],
        "metal_lane_unique_nibbles": m_stats["lane_unique_nibbles"],
        "metal_max_lane_chi2": m_stats["max_lane_chi2"],
        "metal_unique_words": m_stats["unique_words"],
        "metal_max_lane_pair_eq_rate": m_stats["max_lane_pair_eq_rate"],
        "metal_max_lane_pair_mi_bits": m_stats["max_lane_pair_mi_bits"],
        "metal_max_lane_pair_mi_adj_bits": m_stats["max_lane_pair_mi_adj_bits"],
        "metal_max_lane_pair_nmi": m_stats["max_lane_pair_nmi"],
        "metal_max_lane_pair_nmi_adj": m_stats["max_lane_pair_nmi_adj"],
        "metal_max_lane_pair_joint_cell_frac": m_stats["max_lane_pair_joint_cell_frac"],
        "metal_max_lane_pair_joint_cell_count": m_stats["max_lane_pair_joint_cell_count"],
        "metal_all_8_lanes_verified": True,
        "mlx_topbit_count": None,
        "mlx_topbit_rate": None,
        "mlx_lane7_unique_nibbles": None,
        "mlx_lane_unique_nibbles": None,
        "mlx_max_lane_chi2": None,
        "mlx_unique_words": None,
        "mlx_max_lane_pair_eq_rate": None,
        "mlx_max_lane_pair_mi_bits": None,
        "mlx_max_lane_pair_mi_adj_bits": None,
        "mlx_max_lane_pair_nmi": None,
        "mlx_max_lane_pair_nmi_adj": None,
        "mlx_max_lane_pair_joint_cell_frac": None,
        "mlx_max_lane_pair_joint_cell_count": None,
        "mlx_all_8_lanes_verified": False,
        "cross_backend_max_lane_tv_dist": None,
        "sampled_words_exact_equal": None,
        "matched_distribution_verified": False,
    }
    if mlx_wq_words is not None:
        x_stats = _inspect_w4a16_8lane_nibble_distribution(
            mlx_wq_words, backend_name="MLX", label=label, sample_words=n_words
        )
        if x_stats["n_words"] != n_words:
            raise ValueError(
                f"[{label}] MLX sample word count ({x_stats['n_words']}) != Metal ({n_words})"
            )
        tv_dists = [
            float(0.5 * np.sum(np.abs(mp - xp)))
            for mp, xp in zip(m_stats["lane_probs"], x_stats["lane_probs"])
        ]
        max_tv = max(tv_dists)
        max_tv_limit = max(0.15, 5.2 / math.sqrt(float(n_words)))
        if max_tv > max_tv_limit:
            raise ValueError(
                f"[{label}] Metal vs MLX per-lane nibble distribution divergence too high: "
                f"max_lane_tv_dist={max_tv:.4f} (>{max_tv_limit:.4f} at N={n_words})"
            )
        if abs(m_stats["unique_word_rate"] - x_stats["unique_word_rate"]) > 0.05:
            raise ValueError(
                f"[{label}] Metal vs MLX full-word diversity mismatch: "
                f"Metal={m_stats['unique_word_rate']:.4f} vs MLX={x_stats['unique_word_rate']:.4f}"
            )
        exact_equal = bool(np.array_equal(m_stats["flat_words"], x_stats["flat_words"]))
        if require_exact_words and not exact_equal:
            raise ValueError(
                f"[{label}] Metal vs MLX sampled W4A16 packed words are not bit-identical "
                f"(require_exact_words=True)"
            )
        out["mlx_topbit_count"] = x_stats["topbit_count"]
        out["mlx_topbit_rate"] = x_stats["topbit_rate"]
        out["mlx_lane7_unique_nibbles"] = x_stats["lane7_unique_nibbles"]
        out["mlx_lane_unique_nibbles"] = x_stats["lane_unique_nibbles"]
        out["mlx_max_lane_chi2"] = x_stats["max_lane_chi2"]
        out["mlx_unique_words"] = x_stats["unique_words"]
        out["mlx_max_lane_pair_eq_rate"] = x_stats["max_lane_pair_eq_rate"]
        out["mlx_max_lane_pair_mi_bits"] = x_stats["max_lane_pair_mi_bits"]
        out["mlx_max_lane_pair_mi_adj_bits"] = x_stats["max_lane_pair_mi_adj_bits"]
        out["mlx_max_lane_pair_nmi"] = x_stats["max_lane_pair_nmi"]
        out["mlx_max_lane_pair_nmi_adj"] = x_stats["max_lane_pair_nmi_adj"]
        out["mlx_max_lane_pair_joint_cell_frac"] = x_stats["max_lane_pair_joint_cell_frac"]
        out["mlx_max_lane_pair_joint_cell_count"] = x_stats["max_lane_pair_joint_cell_count"]
        out["mlx_all_8_lanes_verified"] = True
        out["cross_backend_max_lane_tv_dist"] = round(max_tv, 4)
        out["sampled_words_exact_equal"] = exact_equal
        out["matched_distribution_verified"] = True
    return out


class MetalGqaWeightStack:
    """GPU-resident (StorageModePrivate) W4A16 weight stack for multi-layer decode."""

    def __init__(
        self,
        resident_layers: int,
        d_model: int,
        n_q: int,
        n_kv: int,
        d_head: int,
        d_ff: int,
        G: int = 128,
        seed: int = 42,
    ) -> None:
        self.resident_layers = resident_layers
        self.d_model = d_model
        self.n_q = n_q
        self.n_kv = n_kv
        self.d_head = d_head
        self.d_ff = d_ff
        self.G = G
        self._bufs: List[MetalBuffer] = []
        self.layers: List[Dict[str, Any]] = []

        rng = np.random.default_rng(seed)
        q_dim = n_q * d_head
        kv_dim = n_kv * d_head

        # Generate ONE realistic template per matrix shape using the shared W4A16 distribution
        # helper and upload distinct Private buffers per layer so host RNG takes <0.5s while
        # every layer owns distinct GPU VRAM addresses.
        def make_templates(n_out: int, k_in: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            wq, sc, zp, _ = _make_w4a16_weight_templates(rng, n_out, k_in, G)
            return wq, sc, zp

        t_wq = make_templates(q_dim, d_model)
        t_wk = make_templates(kv_dim, d_model)
        t_wv = make_templates(kv_dim, d_model)
        t_wo = make_templates(d_model, q_dim)
        t_wg = make_templates(d_ff, d_model)
        t_wu = make_templates(d_ff, d_model)
        t_wd = make_templates(d_model, d_ff)
        t_n1 = np.ones((d_model,), dtype=np.float16)
        t_n2 = np.ones((d_model,), dtype=np.float16)
        t_qk = np.ones((d_head,), dtype=np.float16)

        def up(arr: np.ndarray) -> MetalBuffer:
            b = MetalBuffer.from_numpy(arr, private=True)
            self._bufs.append(b)
            return b

        def up_w(tpl: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Tuple[MetalBuffer, MetalBuffer, MetalBuffer]:
            return (up(tpl[0]), up(tpl[1]), up(tpl[2]))

        for _ in range(resident_layers):
            self.layers.append(
                {
                    "norm1": up(t_n1),
                    "norm2": up(t_n2),
                    "w_qk_q": up(t_qk),
                    "w_qk_k": up(t_qk),
                    "wq": up_w(t_wq),
                    "wk": up_w(t_wk),
                    "wv": up_w(t_wv),
                    "wo": up_w(t_wo),
                    "wg": up_w(t_wg),
                    "wu": up_w(t_wu),
                    "wd": up_w(t_wd),
                }
            )

    def free(self) -> None:
        for b in self._bufs:
            b.free()
        self._bufs.clear()
        self.layers.clear()


def _bench_metal_stack_point(
    weights: MetalGqaWeightStack,
    total_layers: int,
    B: int,
    S: int,
    peak_bw: float,
    emp_bw: float,
    warmup: int = 3,
    iters: int = 9,
    h0_np: Optional[np.ndarray] = None,
    h_in_capture: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Build & time one complete multi-layer MetalGraph decode step at (B, S)."""
    d_model = weights.d_model
    n_q = weights.n_q
    n_kv = weights.n_kv
    d_head = weights.d_head
    d_ff = weights.d_ff
    G = weights.G
    res_L = weights.resident_layers
    max_seq = S + 1

    tmp_bufs: List[MetalBuffer] = []

    def mb_from(arr: np.ndarray) -> MetalBuffer:
        b = MetalBuffer.from_numpy(arr, private=True)
        tmp_bufs.append(b)
        return b

    def mb_empty(shape: Tuple[int, ...], dtype: Any) -> MetalBuffer:
        b = MetalBuffer.empty(shape, dtype, private=True)
        tmp_bufs.append(b)
        return b

    if h0_np is None:
        h0_np, h0_sha256 = _make_shared_h0_np(B, d_model, S)
    else:
        h0_np = np.ascontiguousarray(h0_np, dtype=np.float16)
        _check(h0_np.shape == (B, d_model), f"Expected h0_np shape {(B, d_model)}, got {h0_np.shape}")
        h0_sha256 = hashlib.sha256(h0_np.tobytes()).hexdigest()

    rng = np.random.default_rng(100 + B * 17 + S)
    cos_np, sin_np = _make_rope_np(max_seq + 4, d_head)
    pos_np = np.full((B,), S, dtype=np.int32)
    sl_np = np.full((B,), S + 1, dtype=np.int32)

    # Distinct Private KV cache buffers per resident layer (zero aliasing across layers!)
    kc_tpl = rng.integers(-127, 128, size=(B, n_kv, max_seq, d_head), dtype=np.int8)
    ks_tpl = rng.uniform(0.005, 0.03, size=(B, n_kv, max_seq)).astype(np.float32)

    # Strictly non-aliasing read-only input `b_h_in` (holds shared immutable `h0_np`) and output `b_h_out`
    # so EVERY timed replay reads the bit-identical `h0_np` shared with MLX (zero cross-replay drift).
    b_h_in = mb_from(h0_np)
    h_in_before = np.ascontiguousarray(b_h_in.download(), dtype=np.float16)
    h_in_before_drift = float(np.max(np.abs(h_in_before.astype(np.float32) - h0_np.astype(np.float32))))
    _check(
        h_in_before_drift == 0.0 and bool(np.array_equal(h_in_before, h0_np)),
        f"MetalGraph initial h_in upload mismatch! max|h_in_before - h0|={h_in_before_drift}",
    )
    b_h_out = mb_empty((B, d_model), np.float16)
    b_h_res = mb_empty((B, d_model), np.float16)
    b_xn = mb_empty((B, d_model), np.float16)
    b_q_raw = mb_empty((B, n_q, d_head), np.float16)
    b_k_raw = mb_empty((B, n_kv, d_head), np.float16)
    b_v_raw = mb_empty((B, n_kv, d_head), np.float16)
    b_q_rot = mb_empty((B, n_q, d_head), np.float16)
    b_attn = mb_empty((B, n_q * d_head), np.float16)
    b_oproj = mb_empty((B, d_model), np.float16)
    b_mlp_mid = mb_empty((B, d_ff), np.float16)
    b_mlp_out = mb_empty((B, d_model), np.float16)
    b_cos, b_sin = mb_from(cos_np), mb_from(sin_np)
    b_pos, b_sl = mb_from(pos_np), mb_from(sl_np)

    kvs = [
        (mb_from(kc_tpl), mb_from(kc_tpl), mb_from(ks_tpl), mb_from(ks_tpl))
        for _ in range(res_L)
    ]
    del kc_tpl, ks_tpl

    with MetalGraph() as g:
        for li in range(total_layers):
            idx = li % res_L
            lw = weights.layers[idx]
            kc, vc, ks, vs = kvs[idx]
            if li == 0:
                g.rmsnorm(b_h_in, lw["norm1"], b_xn, eps=1e-5)
                h_cur = b_h_in
            else:
                g.residual_rmsnorm(b_mlp_out, b_h_res, lw["norm1"], b_h_out, b_xn, eps=1e-5)
                h_cur = b_h_out
            g.w4a16_gemv(b_xn, *lw["wq"], b_q_raw, group_size=G)
            g.w4a16_gemv(b_xn, *lw["wk"], b_k_raw, group_size=G)
            g.w4a16_gemv(b_xn, *lw["wv"], b_v_raw, group_size=G)
            g.rmsnorm_rope_kv_quant(
                b_q_raw, b_k_raw, b_v_raw, lw["w_qk_q"], lw["w_qk_k"],
                b_cos, b_sin, b_pos, b_q_rot, kc, vc, ks, vs, eps=1e-5,
            )
            g.gqa_decode_int8_kv(b_q_rot, kc, vc, ks, vs, b_sl, b_attn)
            g.w4a16_gemv(b_attn, *lw["wo"], b_oproj, group_size=G)
            g.residual_rmsnorm(b_oproj, h_cur, lw["norm2"], b_h_res, b_xn, eps=1e-5)
            g.w4a16_swiglu_gemv(b_xn, *lw["wg"], *lw["wu"], b_mlp_mid, group_size=G)
            g.w4a16_gemv(b_mlp_mid, *lw["wd"], b_mlp_out, group_size=G)
        g.residual_add(b_mlp_out, b_h_res, b_h_out)
        num_ops = len(g)
        gpu_ms, wall_ms = g.run(warmup=warmup, iters=iters, flush_cache=True, repeat_in_cmdbuf=1)

    h_in_after = np.ascontiguousarray(b_h_in.download(), dtype=np.float16)
    h_in_drift = float(np.max(np.abs(h_in_after.astype(np.float32) - h0_np.astype(np.float32))))
    _check(
        h_in_drift == 0.0 and bool(np.array_equal(h_in_after, h0_np)),
        f"MetalGraph mutated read-only h_in! max|h_in - h0|={h_in_drift}",
    )
    metal_h0_sha256 = hashlib.sha256(h_in_after.tobytes()).hexdigest()
    _check(metal_h0_sha256 == h0_sha256, f"MetalGraph h0 SHA-256 mismatch: {metal_h0_sha256} != {h0_sha256}")
    if h_in_capture is not None:
        h_in_capture["metal_h_in_before"] = h_in_before.copy()
        h_in_capture["metal_h_in_after"] = h_in_after.copy()
    h_out_final = b_h_out.download()
    _check(bool(np.all(np.isfinite(h_out_final))), "MetalGraph multi-layer output contains NaN/Inf")

    _check(total_layers % res_L == 0, f"total_layers ({total_layers}) must be divisible by res_L ({res_L})")
    scale_factor = total_layers // res_L
    kv_len = S + 1

    logical_w_bytes = total_layers * _layer_weight_bytes(d_model, n_q, n_kv, d_head, d_ff, G)
    resident_w_bytes = sum(b.nbytes for b in weights._bufs)
    _check(
        logical_w_bytes == resident_w_bytes * scale_factor,
        f"Metal weight bytes mismatch: logical={logical_w_bytes} vs resident*scale={resident_w_bytes * scale_factor}",
    )

    logical_kv_bytes = total_layers * 2 * B * n_kv * kv_len * (
        d_head * np.dtype(np.int8).itemsize + np.dtype(np.float32).itemsize
    )
    resident_kv_bytes = sum(b.nbytes for tup in kvs for b in tup)
    _check(
        logical_kv_bytes == resident_kv_bytes * scale_factor,
        f"Metal KV bytes mismatch: logical={logical_kv_bytes} vs resident*scale={resident_kv_bytes * scale_factor}",
    )

    for b in tmp_bufs:
        b.free()

    total_bytes = logical_w_bytes + logical_kv_bytes
    resident_total_bytes = resident_w_bytes + resident_kv_bytes
    total_flops = total_layers * _layer_flops(B, kv_len, d_model, n_q, n_kv, d_head, d_ff)

    gpu_stats = summarize_latencies_ms(gpu_ms, total_bytes, total_flops, peak_bw, emp_bw)
    wall_stats = summarize_latencies_ms(wall_ms, total_bytes, total_flops, peak_bw, emp_bw)
    for st in (gpu_stats, wall_stats):
        st["tokens_per_sec_total"] = round(B * 1000.0 / st["median_ms"], 2)
        st["tokens_per_sec_per_seq"] = round(1000.0 / st["median_ms"], 2)
        st["tokens_per_sec_total_best"] = round(B * 1000.0 / st["min_ms"], 2)
        st["weight_bytes"] = int(logical_w_bytes)
        st["logical_weight_bytes"] = int(logical_w_bytes)
        st["resident_weight_bytes"] = int(resident_w_bytes)
        st["kv_bytes"] = int(logical_kv_bytes)
        st["logical_kv_bytes"] = int(logical_kv_bytes)
        st["resident_kv_bytes"] = int(resident_kv_bytes)
        st["logical_total_bytes"] = int(total_bytes)
        st["resident_total_bytes"] = int(resident_total_bytes)
        st["kv_dtype"] = "int8"
        st["kv_scale_dtype"] = "float32"
        st["h_in_max_drift_vs_h0"] = h_in_drift
        st["h0_sha256"] = metal_h0_sha256

    return {
        "num_metal_dispatches": num_ops,
        "metal_h0_sha256": metal_h0_sha256,
        "metal_gpu": gpu_stats,
        "metal_wall": wall_stats,
    }


def _bench_metal_stage_breakdown(
    weights: MetalGqaWeightStack,
    total_layers: int,
    B: int,
    S: int,
    warmup: int = 3,
    iters: int = 7,
) -> Dict[str, Any]:
    """Isolate per-stage GPU latency across all layers (QKV+O+Down, K1, K2, K3, Norms)."""
    d_model, n_q, n_kv, d_head, d_ff, G = (
        weights.d_model, weights.n_q, weights.n_kv, weights.d_head, weights.d_ff, weights.G
    )
    res_L = weights.resident_layers
    max_seq = S + 1
    tmp: List[MetalBuffer] = []

    def mb_from(arr: np.ndarray) -> MetalBuffer:
        b = MetalBuffer.from_numpy(arr, private=True)
        tmp.append(b)
        return b

    def mb_empty(shape: Tuple[int, ...], dtype: Any) -> MetalBuffer:
        b = MetalBuffer.empty(shape, dtype, private=True)
        tmp.append(b)
        return b

    rng = np.random.default_rng(777)
    b_h = mb_from((rng.standard_normal((B, d_model)) * 0.1).astype(np.float16))
    b_h_res = mb_empty((B, d_model), np.float16)
    b_xn = mb_from((rng.standard_normal((B, d_model)) * 0.1).astype(np.float16))
    b_q_raw = mb_from((rng.standard_normal((B, n_q, d_head)) * 0.1).astype(np.float16))
    b_k_raw = mb_from((rng.standard_normal((B, n_kv, d_head)) * 0.1).astype(np.float16))
    b_v_raw = mb_from((rng.standard_normal((B, n_kv, d_head)) * 0.1).astype(np.float16))
    b_q_rot = mb_from((rng.standard_normal((B, n_q, d_head)) * 0.1).astype(np.float16))
    b_attn = mb_from((rng.standard_normal((B, n_q * d_head)) * 0.1).astype(np.float16))
    b_oproj = mb_empty((B, d_model), np.float16)
    b_mlp_mid = mb_from((rng.standard_normal((B, d_ff)) * 0.1).astype(np.float16))
    b_mlp_out = mb_empty((B, d_model), np.float16)
    cos_np, sin_np = _make_rope_np(max_seq + 4, d_head)
    b_cos, b_sin = mb_from(cos_np), mb_from(sin_np)
    b_pos = mb_from(np.full((B,), S, dtype=np.int32))
    b_sl = mb_from(np.full((B,), S + 1, dtype=np.int32))
    kc_tpl = rng.integers(-127, 128, size=(B, n_kv, max_seq, d_head), dtype=np.int8)
    ks_tpl = rng.uniform(0.005, 0.03, size=(B, n_kv, max_seq)).astype(np.float32)
    kvs = [(mb_from(kc_tpl), mb_from(kc_tpl), mb_from(ks_tpl), mb_from(ks_tpl)) for _ in range(res_L)]
    del kc_tpl, ks_tpl

    stages: Dict[str, float] = {}

    # Stage 1: QKV + O projections (W4A16 GEMV)
    with MetalGraph() as g:
        for li in range(total_layers):
            lw = weights.layers[li % res_L]
            g.w4a16_gemv(b_xn, *lw["wq"], b_q_raw, group_size=G)
            g.w4a16_gemv(b_xn, *lw["wk"], b_k_raw, group_size=G)
            g.w4a16_gemv(b_xn, *lw["wv"], b_v_raw, group_size=G)
            g.w4a16_gemv(b_attn, *lw["wo"], b_oproj, group_size=G)
        gms, _ = g.run(warmup=warmup, iters=iters, flush_cache=True)
        stages["qkv_o_w4a16_ms"] = round(float(np.median(gms)), 4)

    # Stage 2: K1 (RMSNorm + RoPE + INT8 KV scatter)
    with MetalGraph() as g:
        for li in range(total_layers):
            idx = li % res_L
            lw = weights.layers[idx]
            kc, vc, ks, vs = kvs[idx]
            g.rmsnorm_rope_kv_quant(
                b_q_raw, b_k_raw, b_v_raw, lw["w_qk_q"], lw["w_qk_k"],
                b_cos, b_sin, b_pos, b_q_rot, kc, vc, ks, vs, eps=1e-5,
            )
        gms, _ = g.run(warmup=warmup, iters=iters, flush_cache=True)
        stages["k1_rmsnorm_rope_kv_ms"] = round(float(np.median(gms)), 4)

    # Stage 3: K2 (INT8 GQA Decode Attention)
    with MetalGraph() as g:
        for li in range(total_layers):
            kc, vc, ks, vs = kvs[li % res_L]
            g.gqa_decode_int8_kv(b_q_rot, kc, vc, ks, vs, b_sl, b_attn)
        gms, _ = g.run(warmup=warmup, iters=iters, flush_cache=True)
        stages["k2_gqa_int8_ms"] = round(float(np.median(gms)), 4)

    # Stage 4: K3 (W4A16 SwiGLU Gate+Up)
    with MetalGraph() as g:
        for li in range(total_layers):
            lw = weights.layers[li % res_L]
            g.w4a16_swiglu_gemv(b_xn, *lw["wg"], *lw["wu"], b_mlp_mid, group_size=G)
        gms, _ = g.run(warmup=warmup, iters=iters, flush_cache=True)
        stages["k3_swiglu_w4a16_ms"] = round(float(np.median(gms)), 4)

    # Stage 5: Down projection (W4A16 GEMV)
    with MetalGraph() as g:
        for li in range(total_layers):
            lw = weights.layers[li % res_L]
            g.w4a16_gemv(b_mlp_mid, *lw["wd"], b_mlp_out, group_size=G)
        gms, _ = g.run(warmup=warmup, iters=iters, flush_cache=True)
        stages["mlp_down_w4a16_ms"] = round(float(np.median(gms)), 4)

    # Stage 6: Residual + RMSNorm glue kernels (non-aliasing read-only b_h so zero replay drift)
    b_h_out_s6 = mb_empty((B, d_model), np.float16)
    with MetalGraph() as g:
        for li in range(total_layers):
            lw = weights.layers[li % res_L]
            g.residual_rmsnorm(b_oproj, b_h, lw["norm2"], b_h_res, b_xn, eps=1e-5)
            g.residual_rmsnorm(b_mlp_out, b_h_res, lw["norm1"], b_h_out_s6, b_xn, eps=1e-5)
        gms, _ = g.run(warmup=warmup, iters=iters, flush_cache=True)
        stages["norms_residuals_ms"] = round(float(np.median(gms)), 4)

    for b in tmp:
        b.free()

    total_sum = sum(stages.values())
    stages["sum_ms"] = round(total_sum, 4)
    stages["pct_k2_attention"] = round(100.0 * stages["k2_gqa_int8_ms"] / max(total_sum, 1e-6), 2)
    stages["pct_mlp_k3_down"] = round(
        100.0 * (stages["k3_swiglu_w4a16_ms"] + stages["mlp_down_w4a16_ms"]) / max(total_sum, 1e-6), 2
    )
    stages["pct_qkv_o"] = round(100.0 * stages["qkv_o_w4a16_ms"] / max(total_sum, 1e-6), 2)
    return {"B": B, "seq_len": S, "attended_seq_len": S + 1, **stages}


# =============================================================================
# 3. MLX 0.32+ Matched Multi-Layer Stack Runner (Single-Compiled-Layer Graph)
# =============================================================================


def _build_mlx_gqa_weights(
    resident_layers: int,
    d_model: int,
    n_q: int,
    n_kv: int,
    d_head: int,
    d_ff: int,
    G: int = 128,
    seed: int = 42,
) -> List[Tuple[mx.array, ...]]:
    """Build MLX W4A16 multi-layer weight stack drawn from the exact same 4-bit nibble and
    affine scale/bias distribution as `MetalGqaWeightStack` (`_make_w4a16_weight_templates`),
    allocating distinct GPU buffers for every resident layer."""
    rng = np.random.default_rng(seed)
    q_dim = n_q * d_head
    kv_dim = n_kv * d_head

    def make_templates(n_out: int, k_in: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        wq, sc, _zp, bias = _make_w4a16_weight_templates(rng, n_out, k_in, G)
        return wq, sc, bias

    t_wq = make_templates(q_dim, d_model)
    t_wk = make_templates(kv_dim, d_model)
    t_wv = make_templates(kv_dim, d_model)
    t_wo = make_templates(d_model, q_dim)
    t_wg = make_templates(d_ff, d_model)
    t_wu = make_templates(d_ff, d_model)
    t_wd = make_templates(d_model, d_ff)
    t_n1 = np.ones((d_model,), dtype=np.float16)
    t_n2 = np.ones((d_model,), dtype=np.float16)
    t_qk = np.ones((d_head,), dtype=np.float16)

    def up_w(tpl: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Tuple[mx.array, mx.array, mx.array]:
        # Each mx.array(np_arr) copies into a distinct MLX GPU allocation (zero layer aliasing).
        return (mx.array(tpl[0]), mx.array(tpl[1]), mx.array(tpl[2]))

    layers = []
    for _ in range(resident_layers):
        layers.append(
            (
                mx.array(t_n1),
                mx.array(t_n2),
                mx.array(t_qk),
                mx.array(t_qk),
                *up_w(t_wq),
                *up_w(t_wk),
                *up_w(t_wv),
                *up_w(t_wo),
                *up_w(t_wg),
                *up_w(t_wu),
                *up_w(t_wd),
            )
        )
    mx.eval(*[t for l in layers for t in l])
    return layers


def _bench_mlx_stack_point(
    mlx_layers: List[Tuple[mx.array, ...]],
    total_layers: int,
    d_model: int,
    n_q: int,
    n_kv: int,
    d_head: int,
    d_ff: int,
    B: int,
    S: int,
    peak_bw: float,
    emp_bw: float,
    G: int = 128,
    warmup: int = 2,
    iters: int = 7,
    h0_np: Optional[np.ndarray] = None,
    h_in_capture: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run matched MLX 0.32+ multi-layer decode (both FP16 KV and INT8 KV) with S+1 scatter + attend."""
    _check(HAS_MLX, "Apple MLX is required for _bench_mlx_stack_point")
    res_L = len(mlx_layers)
    _check(total_layers % res_L == 0, f"total_layers ({total_layers}) must be divisible by res_L ({res_L})")
    scale_factor = total_layers // res_L
    kv_len = S + 1

    if h0_np is None:
        h0_np, h0_sha256 = _make_shared_h0_np(B, d_model, S)
    else:
        h0_np = np.ascontiguousarray(h0_np, dtype=np.float16)
        _check(h0_np.shape == (B, d_model), f"Expected h0_np shape {(B, d_model)}, got {h0_np.shape}")
        h0_sha256 = hashlib.sha256(h0_np.tobytes()).hexdigest()

    # Single compiled layer functions (shared with 1-layer parity + wk/wv perturb check)
    layer_fp16_kv, layer_int8_kv = _make_mlx_layer_fns(
        B=B, S=S, n_q=n_q, n_kv=n_kv, d_head=d_head, G=G, eps=1e-5
    )

    logical_w_bytes = total_layers * _layer_weight_bytes(d_model, n_q, n_kv, d_head, d_ff, G)
    resident_w_bytes = sum(t.nbytes for layer in mlx_layers for t in layer)
    _check(
        logical_w_bytes == resident_w_bytes * scale_factor,
        f"MLX weight bytes mismatch: logical={logical_w_bytes} vs resident*scale={resident_w_bytes * scale_factor}",
    )
    total_flops = total_layers * _layer_flops(B, kv_len, d_model, n_q, n_kv, d_head, d_ff)

    # Bit-identical shared starting hidden-state input `h0_np` matching MetalGraph `b_h_in`
    h0 = mx.array(h0_np)
    flush_buf = mx.zeros((128 * 1024 * 1024 // 4,), dtype=mx.float32)
    mx.eval(h0, flush_buf)
    h0_mx_before = np.ascontiguousarray(np.array(h0, dtype=np.float16))
    h0_mx_before_drift = float(np.max(np.abs(h0_mx_before.astype(np.float32) - h0_np.astype(np.float32))))
    _check(
        h0_mx_before_drift == 0.0 and bool(np.array_equal(h0_mx_before, h0_np)),
        f"MLX initial h0 upload mismatch! max|mlx_h0_before - h0_np|={h0_mx_before_drift}",
    )

    # (a) Production MLX FP16 KV (shape [B, n_kv, S+1, d_head], genuine scatter at slot S + attend [0..S])
    kvs_fp16: List[List[Any]] = [
        [
            mx.random.normal((B, n_kv, kv_len, d_head), dtype=mx.float16) * 0.05,
            mx.random.normal((B, n_kv, kv_len, d_head), dtype=mx.float16) * 0.05,
        ]
        for _ in range(res_L)
    ]
    mx.eval(*[t for slot in kvs_fp16 for t in slot])

    kv_fp16_elem_bytes = kvs_fp16[0][0].dtype.size
    logical_kv_fp16_bytes = total_layers * 2 * B * n_kv * kv_len * d_head * kv_fp16_elem_bytes
    resident_kv_fp16_bytes = sum(t.nbytes for slot in kvs_fp16 for t in slot)
    _check(
        logical_kv_fp16_bytes == resident_kv_fp16_bytes * scale_factor,
        f"MLX FP16 KV bytes mismatch: logical={logical_kv_fp16_bytes} vs resident*scale={resident_kv_fp16_bytes * scale_factor}",
    )

    def run_fp16() -> mx.array:
        h = h0
        for li in range(total_layers):
            idx = li % res_L
            slot = kvs_fp16[idx]
            kc, vc = slot[0], slot[1]
            slot[0] = None
            slot[1] = None
            h, kc, vc = layer_fp16_kv(h, *mlx_layers[idx], kc, vc)
            slot[0] = kc
            slot[1] = vc
            del kc, vc
        return h

    for _ in range(warmup):
        mx.eval(run_fp16())

    samples_fp16: List[float] = []
    for _ in range(iters):
        flush_buf = flush_buf + 1.0
        mx.eval(flush_buf)
        t0 = time.perf_counter()
        out = run_fp16()
        mx.eval(out)
        t1 = time.perf_counter()
        samples_fp16.append((t1 - t0) * 1000.0)

    h0_mx_after_fp16 = np.ascontiguousarray(np.array(h0, dtype=np.float16))
    mlx_fp16_h_in_drift = float(np.max(np.abs(h0_mx_after_fp16.astype(np.float32) - h0_np.astype(np.float32))))
    _check(
        mlx_fp16_h_in_drift == 0.0 and bool(np.array_equal(h0_mx_after_fp16, h0_np)),
        f"MLX FP16-KV mutated read-only h0! max|h_in - h0|={mlx_fp16_h_in_drift}",
    )
    mlx_fp16_h0_sha256 = hashlib.sha256(h0_mx_after_fp16.tobytes()).hexdigest()
    _check(mlx_fp16_h0_sha256 == h0_sha256, f"MLX FP16 h0 SHA-256 mismatch: {mlx_fp16_h0_sha256} != {h0_sha256}")

    stats_fp16 = summarize_latencies_ms(samples_fp16, logical_w_bytes + logical_kv_fp16_bytes, total_flops, peak_bw, emp_bw)
    stats_fp16["tokens_per_sec_total"] = round(B * 1000.0 / stats_fp16["median_ms"], 2)
    stats_fp16["tokens_per_sec_per_seq"] = round(1000.0 / stats_fp16["median_ms"], 2)
    stats_fp16["tokens_per_sec_total_best"] = round(B * 1000.0 / stats_fp16["min_ms"], 2)
    stats_fp16["weight_bytes"] = int(logical_w_bytes)
    stats_fp16["logical_weight_bytes"] = int(logical_w_bytes)
    stats_fp16["resident_weight_bytes"] = int(resident_w_bytes)
    stats_fp16["kv_bytes"] = int(logical_kv_fp16_bytes)
    stats_fp16["logical_kv_bytes"] = int(logical_kv_fp16_bytes)
    stats_fp16["resident_kv_bytes"] = int(resident_kv_fp16_bytes)
    stats_fp16["logical_total_bytes"] = int(logical_w_bytes + logical_kv_fp16_bytes)
    stats_fp16["resident_total_bytes"] = int(resident_w_bytes + resident_kv_fp16_bytes)
    stats_fp16["kv_dtype"] = "float16"
    stats_fp16["h_in_max_drift_vs_h0"] = mlx_fp16_h_in_drift
    stats_fp16["h0_sha256"] = mlx_fp16_h0_sha256

    del kvs_fp16
    _clear_mlx()

    # (b) Matched-memory MLX INT8 KV (shape [B, n_kv, S+1, d_head] int8 + [B, n_kv, S+1, 1] float16 scales)
    kvs_int8: List[List[Any]] = [
        [
            mx.random.randint(-127, 128, shape=(B, n_kv, kv_len, d_head), dtype=mx.int8),
            mx.random.randint(-127, 128, shape=(B, n_kv, kv_len, d_head), dtype=mx.int8),
            mx.random.uniform(0.005, 0.03, shape=(B, n_kv, kv_len, 1), dtype=mx.float16),
            mx.random.uniform(0.005, 0.03, shape=(B, n_kv, kv_len, 1), dtype=mx.float16),
        ]
        for _ in range(res_L)
    ]
    mx.eval(*[t for slot in kvs_int8 for t in slot])

    kv_int8_elem_bytes = kvs_int8[0][0].dtype.size
    kv_int8_scale_bytes = kvs_int8[0][2].dtype.size
    logical_kv_int8_bytes = total_layers * 2 * B * n_kv * kv_len * (d_head * kv_int8_elem_bytes + kv_int8_scale_bytes)
    resident_kv_int8_bytes = sum(t.nbytes for slot in kvs_int8 for t in slot)
    _check(
        logical_kv_int8_bytes == resident_kv_int8_bytes * scale_factor,
        f"MLX INT8 KV bytes mismatch: logical={logical_kv_int8_bytes} vs resident*scale={resident_kv_int8_bytes * scale_factor}",
    )

    def run_int8() -> mx.array:
        h = h0
        for li in range(total_layers):
            idx = li % res_L
            slot = kvs_int8[idx]
            kc, vc, ks, vs = slot[0], slot[1], slot[2], slot[3]
            slot[0] = slot[1] = slot[2] = slot[3] = None
            h, kc, vc, ks, vs = layer_int8_kv(h, *mlx_layers[idx], kc, vc, ks, vs)
            slot[0], slot[1], slot[2], slot[3] = kc, vc, ks, vs
            del kc, vc, ks, vs
        return h

    for _ in range(warmup):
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

    h0_mx_after_int8 = np.ascontiguousarray(np.array(h0, dtype=np.float16))
    mlx_int8_h_in_drift = float(np.max(np.abs(h0_mx_after_int8.astype(np.float32) - h0_np.astype(np.float32))))
    _check(
        mlx_int8_h_in_drift == 0.0 and bool(np.array_equal(h0_mx_after_int8, h0_np)),
        f"MLX INT8-KV mutated read-only h0! max|h_in - h0|={mlx_int8_h_in_drift}",
    )
    mlx_int8_h0_sha256 = hashlib.sha256(h0_mx_after_int8.tobytes()).hexdigest()
    _check(mlx_int8_h0_sha256 == h0_sha256, f"MLX INT8 h0 SHA-256 mismatch: {mlx_int8_h0_sha256} != {h0_sha256}")
    if h_in_capture is not None:
        h_in_capture["mlx_h_in_before"] = h0_mx_before.copy()
        h_in_capture["mlx_h_in_after_fp16"] = h0_mx_after_fp16.copy()
        h_in_capture["mlx_h_in_after_int8"] = h0_mx_after_int8.copy()

    stats_int8 = summarize_latencies_ms(samples_int8, logical_w_bytes + logical_kv_int8_bytes, total_flops, peak_bw, emp_bw)
    stats_int8["tokens_per_sec_total"] = round(B * 1000.0 / stats_int8["median_ms"], 2)
    stats_int8["tokens_per_sec_per_seq"] = round(1000.0 / stats_int8["median_ms"], 2)
    stats_int8["tokens_per_sec_total_best"] = round(B * 1000.0 / stats_int8["min_ms"], 2)
    stats_int8["weight_bytes"] = int(logical_w_bytes)
    stats_int8["logical_weight_bytes"] = int(logical_w_bytes)
    stats_int8["resident_weight_bytes"] = int(resident_w_bytes)
    stats_int8["kv_bytes"] = int(logical_kv_int8_bytes)
    stats_int8["logical_kv_bytes"] = int(logical_kv_int8_bytes)
    stats_int8["resident_kv_bytes"] = int(resident_kv_int8_bytes)
    stats_int8["logical_total_bytes"] = int(logical_w_bytes + logical_kv_int8_bytes)
    stats_int8["resident_total_bytes"] = int(resident_w_bytes + resident_kv_int8_bytes)
    stats_int8["kv_dtype"] = "int8"
    stats_int8["kv_scale_dtype"] = "float16"
    stats_int8["h_in_max_drift_vs_h0"] = mlx_int8_h_in_drift
    stats_int8["h0_sha256"] = mlx_int8_h0_sha256

    del kvs_int8, h0, flush_buf
    _clear_mlx()

    return {
        "mlx_h0_sha256": mlx_int8_h0_sha256,
        "mlx_fp16_kv": stats_fp16,
        "mlx_int8_kv": stats_int8,
    }


def _check_uncontended_stream(min_gb_s: float = 340.0, max_wait_s: float = 45.0) -> float:
    """Measure live Metal STREAM Copy and wait briefly if a sibling process causes GPU contention."""
    t_start = time.perf_counter()
    bw = float(metal_bench_stream_copy(warmup=3, iters=11))
    while bw < min_gb_s and (time.perf_counter() - t_start) < max_wait_s:
        print(f"    [contention guard] live STREAM={bw:.1f} GB/s < {min_gb_s:.0f}; waiting 3s...")
        time.sleep(3.0)
        bw = float(metal_bench_stream_copy(warmup=3, iters=11))
    return round(bw, 2)


def run_suite(smoke: bool = False) -> Dict[str, Any]:
    dev_info = metal_device_info()
    spec = resolve_hardware_spec(str(dev_info["device_name"]))

    with gpu_lock():
        _check_uncontended_stream(min_gb_s=395.0, max_wait_s=45.0)
        emp_stream_before = round(float(metal_bench_stream_copy(warmup=5, iters=21)), 2)

    print(f"=== Persistent-Buffer E2E Decode Benchmark ({spec.name}) ===")
    print(
        f"Theoretical Peak BW: {spec.peak_bandwidth_gb_s:.1f} GB/s | "
        f"Live STREAM Copy (before): {emp_stream_before:.2f} GB/s | "
        f"MLX: {mx.__version__ if HAS_MLX else 'unavailable'}"
    )

    parity, metal_vs_mlx_parity = verify_e2e_one_layer_parity(label="Canonical")
    qwen_parity, qwen_metal_vs_mlx_parity = verify_e2e_one_layer_parity(
        label="Qwen3-32B-Exact",
        B=1, d_model=5120, n_q=64, n_kv=8, d_head=128, d_ff=25600, G=128, S=64, eps=1e-6, seed=2027, tol=1.5e-2,
    )
    multi_replay_check = verify_multi_replay_non_aliasing(
        total_layers=4, resident_layers=2, B=2, d_model=256, n_q=8, n_kv=2, d_head=64, d_ff=512, G=64, S=32, replays=5,
    )

    if HAS_MLX:
        mx.random.seed(42)

    # --- 1. Llama-3-8B (32 full distinct layers) ---
    llama_batches = [1] if smoke else [1, 4, 8]
    llama_seqs = [1024] if smoke else [1024, 2048, 4096, 8192, 16384]

    print("\n--- Llama-3-8B (32 distinct layers, d=4096, 32:8 GQA, d_head=128, d_ff=14336, W4A16 G=128) ---")
    metal_llama_w = MetalGqaWeightStack(
        resident_layers=32, d_model=4096, n_q=32, n_kv=8, d_head=128, d_ff=14336, G=128, seed=42
    )
    mlx_llama_w = (
        _build_mlx_gqa_weights(32, 4096, 32, 8, 128, 14336, G=128, seed=42) if HAS_MLX else []
    )
    llama_w_dist_check = _verify_w4a16_nibble_distribution(
        metal_llama_w.layers[0]["wq"][0].download(),
        np.array(mlx_llama_w[0][4], dtype=np.uint32) if HAS_MLX else None,
        label="Llama-3-8B",
    )
    mlx_llama_pct = (
        "n/a" if llama_w_dist_check["mlx_topbit_rate"] is None else f"{llama_w_dist_check['mlx_topbit_rate'] * 100:.2f}%"
    )
    print(
        f"[PASS] Llama-3-8B W4A16 nibble distribution check (first 4096 wq words): "
        f"Metal top-bit={llama_w_dist_check['metal_topbit_count']}/4096 ({llama_w_dist_check['metal_topbit_rate'] * 100:.2f}%), "
        f"MLX top-bit={llama_w_dist_check['mlx_topbit_count']}/4096 ({mlx_llama_pct})"
    )

    llama_rows: List[Dict[str, Any]] = []
    for B in llama_batches:
        for S in llama_seqs:
            h0_np, h0_sha256 = _make_shared_h0_np(B=B, d_model=4096, S=S)
            h_cap: Dict[str, np.ndarray] = {}
            for attempt in range(3):
                h_cap.clear()
                with gpu_lock():
                    live_bw = _check_uncontended_stream(min_gb_s=395.0, max_wait_s=45.0)
                    m_res = _bench_metal_stack_point(
                        metal_llama_w, total_layers=32, B=B, S=S,
                        peak_bw=spec.peak_bandwidth_gb_s, emp_bw=emp_stream_before,
                        warmup=2 if smoke else 3, iters=5 if smoke else 9,
                        h0_np=h0_np, h_in_capture=h_cap,
                    )
                    mlx_res = (
                        _bench_mlx_stack_point(
                            mlx_llama_w, total_layers=32, d_model=4096, n_q=32, n_kv=8, d_head=128, d_ff=14336,
                            B=B, S=S, peak_bw=spec.peak_bandwidth_gb_s, emp_bw=emp_stream_before,
                            G=128, warmup=2, iters=5 if smoke else 7,
                            h0_np=h0_np, h_in_capture=h_cap,
                        )
                        if HAS_MLX
                        else {}
                    )
                if HAS_MLX:
                    metal_vs_mlx_h0_max_diff = max(
                        float(np.max(np.abs(h_cap["metal_h_in_before"].astype(np.float32) - h_cap["mlx_h_in_before"].astype(np.float32)))),
                        float(np.max(np.abs(h_cap["metal_h_in_after"].astype(np.float32) - h_cap["mlx_h_in_after_fp16"].astype(np.float32)))),
                        float(np.max(np.abs(h_cap["metal_h_in_after"].astype(np.float32) - h_cap["mlx_h_in_after_int8"].astype(np.float32)))),
                    )
                    _check(
                        metal_vs_mlx_h0_max_diff == 0.0,
                        f"Llama B={B} S={S}: Metal vs MLX h0 diff={metal_vs_mlx_h0_max_diff} != 0.0",
                    )
                    _check(
                        m_res["metal_h0_sha256"] == mlx_res["mlx_h0_sha256"] == h0_sha256,
                        f"Llama B={B} S={S}: Metal vs MLX h0 SHA-256 mismatch",
                    )
                else:
                    metal_vs_mlx_h0_max_diff = None
                # Detect external GPU preemption bursts (median/min > 1.25) and retry cleanly
                m_ratio = m_res["metal_gpu"]["median_ms"] / max(m_res["metal_gpu"]["min_ms"], 1e-6)
                f_ratio = (
                    mlx_res["mlx_fp16_kv"]["median_ms"] / max(mlx_res["mlx_fp16_kv"]["min_ms"], 1e-6)
                    if HAS_MLX
                    else 1.0
                )
                i_ratio = (
                    mlx_res["mlx_int8_kv"]["median_ms"] / max(mlx_res["mlx_int8_kv"]["min_ms"], 1e-6)
                    if HAS_MLX
                    else 1.0
                )
                if max(m_ratio, f_ratio, i_ratio) <= 1.25 or attempt == 2:
                    break
                print(
                    f"    [jitter retry {attempt + 1}/2] B={B} S={S}: "
                    f"med/min ratios metal={m_ratio:.2f}, mlx_fp16={f_ratio:.2f}, mlx_int8={i_ratio:.2f}"
                )
                time.sleep(1.5)

            row: Dict[str, Any] = {
                "model": "Llama-3-8B",
                "total_layers": 32,
                "resident_layers": 32,
                "kv_ring_buffer_reuse": False,
                "ring_buffer_cycles": 1,
                "geometry": {
                    "d_model": 4096, "n_q": 32, "n_kv": 8, "d_head": 128,
                    "q_dim": 4096, "d_ff": 14336, "G": 128,
                },
                "B": B,
                "seq_len": S,
                "attended_seq_len": S + 1,
                "live_stream_copy_gb_s": live_bw,
                "h0_sha256": h0_sha256,
                "metal_vs_mlx_h0_max_diff": metal_vs_mlx_h0_max_diff,
                **m_res,
                **mlx_res,
            }
            if HAS_MLX:
                m_wall = m_res["metal_wall"]["median_ms"]
                m_gpu = m_res["metal_gpu"]["median_ms"]
                fp16_ms = mlx_res["mlx_fp16_kv"]["median_ms"]
                i8_ms = mlx_res["mlx_int8_kv"]["median_ms"]
                row["speedup_metal_wall_vs_mlx_fp16_kv"] = round(fp16_ms / m_wall, 2)
                row["speedup_metal_wall_vs_mlx_int8_kv"] = round(i8_ms / m_wall, 2)
                row["speedup_metal_gpu_vs_mlx_fp16_kv"] = round(fp16_ms / m_gpu, 2)
                row["speedup_metal_gpu_vs_mlx_int8_kv"] = round(i8_ms / m_gpu, 2)
                print(
                    f"  B={B} S={S:5d} (STREAM={live_bw:5.1f}) | "
                    f"MetalGraph: {m_gpu:6.2f} ms GPU / {m_wall:6.2f} ms wall "
                    f"({m_res['metal_gpu']['tokens_per_sec_total']:6.1f} tok/s GPU, {m_res['metal_wall']['tokens_per_sec_total']:6.1f} wall, {m_res['metal_gpu']['achieved_gb_s']:5.1f} GB/s) | "
                    f"MLX FP16-KV: {fp16_ms:6.2f} ms ({mlx_res['mlx_fp16_kv']['tokens_per_sec_total']:6.1f} tok/s) | "
                    f"MLX INT8-KV: {i8_ms:6.2f} ms ({mlx_res['mlx_int8_kv']['tokens_per_sec_total']:6.1f} tok/s) | "
                    f"vs MLX-FP16: {row['speedup_metal_wall_vs_mlx_fp16_kv']:.2f}x wall"
                )
            else:
                print(
                    f"  B={B} S={S:5d} | MetalGraph: {m_res['metal_gpu']['median_ms']:6.2f} ms GPU "
                    f"({m_res['metal_gpu']['tokens_per_sec_total']:6.1f} tok/s)"
                )
            llama_rows.append(row)

    # Layer stage breakdown on key operating points
    breakdown_pts = [(1, 1024)] if smoke else [(1, 1024), (1, 4096), (1, 16384), (8, 4096), (8, 16384)]
    stage_breakdowns: List[Dict[str, Any]] = []
    print("\n--- Llama-3-8B Layer-Stage GPU Latency Breakdown (32L MetalGraph) ---")
    for B, S in breakdown_pts:
        with gpu_lock():
            _check_uncontended_stream(min_gb_s=395.0, max_wait_s=45.0)
            bd = _bench_metal_stage_breakdown(metal_llama_w, total_layers=32, B=B, S=S, warmup=2, iters=5 if smoke else 7)
        stage_breakdowns.append(bd)
        print(
            f"  B={B} S={S:5d} | QKV+O: {bd['qkv_o_w4a16_ms']:5.2f} ms | K1: {bd['k1_rmsnorm_rope_kv_ms']:5.2f} ms "
            f"| K2(Attn): {bd['k2_gqa_int8_ms']:5.2f} ms ({bd['pct_k2_attention']:4.1f}%) "
            f"| K3(SwiGLU): {bd['k3_swiglu_w4a16_ms']:5.2f} ms | Down: {bd['mlp_down_w4a16_ms']:5.2f} ms "
            f"| Norms: {bd['norms_residuals_ms']:5.2f} ms | Sum: {bd['sum_ms']:5.2f} ms"
        )

    metal_llama_w.free()
    del mlx_llama_w
    _clear_mlx()

    # --- 2. Qwen-3-32B (Official config.json: 64L, d=5120, n_q=64, n_kv=8, d_head=128, q_dim=8192, d_ff=25600) ---
    # Evaluated via 8 distinct cold resident layers (2.07 GB > 41x SLC) cycled 8x = 16.58 GB logical weights.
    qwen_rows: List[Dict[str, Any]] = []
    qwen_w_dist_check: Optional[Dict[str, Any]] = None
    if not smoke:
        print("\n--- Qwen-3-32B (64L via 8 distinct resident layers = 2.07 GB > 41x SLC, 16.58 GB logical; d=5120, 64:8 GQA [q_dim=8192], d_ff=25600) ---")
        metal_qwen_w = MetalGqaWeightStack(
            resident_layers=8, d_model=5120, n_q=64, n_kv=8, d_head=128, d_ff=25600, G=128, seed=101
        )
        mlx_qwen_w = (
            _build_mlx_gqa_weights(8, 5120, 64, 8, 128, 25600, G=128, seed=101) if HAS_MLX else []
        )
        qwen_w_dist_check = _verify_w4a16_nibble_distribution(
            metal_qwen_w.layers[0]["wq"][0].download(),
            np.array(mlx_qwen_w[0][4], dtype=np.uint32) if HAS_MLX else None,
            label="Qwen-3-32B",
        )
        mlx_qwen_pct = (
            "n/a" if qwen_w_dist_check["mlx_topbit_rate"] is None else f"{qwen_w_dist_check['mlx_topbit_rate'] * 100:.2f}%"
        )
        print(
            f"[PASS] Qwen-3-32B W4A16 nibble distribution check (first 4096 wq words): "
            f"Metal top-bit={qwen_w_dist_check['metal_topbit_count']}/4096 ({qwen_w_dist_check['metal_topbit_rate'] * 100:.2f}%), "
            f"MLX top-bit={qwen_w_dist_check['mlx_topbit_count']}/4096 ({mlx_qwen_pct})"
        )
        for B in [1, 4, 8]:
            for S in [1024, 4096, 16384]:
                h0_np, h0_sha256 = _make_shared_h0_np(B=B, d_model=5120, S=S)
                h_cap_q: Dict[str, np.ndarray] = {}
                for attempt in range(3):
                    h_cap_q.clear()
                    with gpu_lock():
                        live_bw = _check_uncontended_stream(min_gb_s=395.0, max_wait_s=45.0)
                        m_res = _bench_metal_stack_point(
                            metal_qwen_w, total_layers=64, B=B, S=S,
                            peak_bw=spec.peak_bandwidth_gb_s, emp_bw=emp_stream_before,
                            warmup=2, iters=7,
                            h0_np=h0_np, h_in_capture=h_cap_q,
                        )
                        mlx_res = (
                            _bench_mlx_stack_point(
                                mlx_qwen_w, total_layers=64, d_model=5120, n_q=64, n_kv=8, d_head=128, d_ff=25600,
                                B=B, S=S, peak_bw=spec.peak_bandwidth_gb_s, emp_bw=emp_stream_before,
                                G=128, warmup=2, iters=5,
                                h0_np=h0_np, h_in_capture=h_cap_q,
                            )
                            if HAS_MLX
                            else {}
                        )
                    if HAS_MLX:
                        metal_vs_mlx_h0_max_diff = max(
                            float(np.max(np.abs(h_cap_q["metal_h_in_before"].astype(np.float32) - h_cap_q["mlx_h_in_before"].astype(np.float32)))),
                            float(np.max(np.abs(h_cap_q["metal_h_in_after"].astype(np.float32) - h_cap_q["mlx_h_in_after_fp16"].astype(np.float32)))),
                            float(np.max(np.abs(h_cap_q["metal_h_in_after"].astype(np.float32) - h_cap_q["mlx_h_in_after_int8"].astype(np.float32)))),
                        )
                        _check(
                            metal_vs_mlx_h0_max_diff == 0.0,
                            f"Qwen3-32B B={B} S={S}: Metal vs MLX h0 diff={metal_vs_mlx_h0_max_diff} != 0.0",
                        )
                        _check(
                            m_res["metal_h0_sha256"] == mlx_res["mlx_h0_sha256"] == h0_sha256,
                            f"Qwen3-32B B={B} S={S}: Metal vs MLX h0 SHA-256 mismatch",
                        )
                    else:
                        metal_vs_mlx_h0_max_diff = None
                    m_ratio = m_res["metal_gpu"]["median_ms"] / max(m_res["metal_gpu"]["min_ms"], 1e-6)
                    f_ratio = (
                        mlx_res["mlx_fp16_kv"]["median_ms"] / max(mlx_res["mlx_fp16_kv"]["min_ms"], 1e-6)
                        if HAS_MLX
                        else 1.0
                    )
                    i_ratio = (
                        mlx_res["mlx_int8_kv"]["median_ms"] / max(mlx_res["mlx_int8_kv"]["min_ms"], 1e-6)
                        if HAS_MLX
                        else 1.0
                    )
                    if max(m_ratio, f_ratio, i_ratio) <= 1.25 or attempt == 2:
                        break
                    print(
                        f"    [jitter retry {attempt + 1}/2] Qwen B={B} S={S}: "
                        f"med/min ratios metal={m_ratio:.2f}, mlx_fp16={f_ratio:.2f}, mlx_int8={i_ratio:.2f}"
                    )
                    time.sleep(1.5)
                row = {
                    "model": "Qwen-3-32B",
                    "total_layers": 64,
                    "resident_layers": 8,
                    "kv_ring_buffer_reuse": True,
                    "ring_buffer_cycles": 8,
                    "geometry": {
                        "d_model": 5120, "n_q": 64, "n_kv": 8, "d_head": 128,
                        "q_dim": 8192, "d_ff": 25600, "G": 128,
                    },
                    "B": B,
                    "seq_len": S,
                    "attended_seq_len": S + 1,
                    "live_stream_copy_gb_s": live_bw,
                    "h0_sha256": h0_sha256,
                    "metal_vs_mlx_h0_max_diff": metal_vs_mlx_h0_max_diff,
                    **m_res,
                    **mlx_res,
                }
                if HAS_MLX:
                    m_wall = m_res["metal_wall"]["median_ms"]
                    m_gpu = m_res["metal_gpu"]["median_ms"]
                    fp16_ms = mlx_res["mlx_fp16_kv"]["median_ms"]
                    i8_ms = mlx_res["mlx_int8_kv"]["median_ms"]
                    row["speedup_metal_wall_vs_mlx_fp16_kv"] = round(fp16_ms / m_wall, 2)
                    row["speedup_metal_wall_vs_mlx_int8_kv"] = round(i8_ms / m_wall, 2)
                    row["speedup_metal_gpu_vs_mlx_fp16_kv"] = round(fp16_ms / m_gpu, 2)
                    row["speedup_metal_gpu_vs_mlx_int8_kv"] = round(i8_ms / m_gpu, 2)
                    print(
                        f"  B={B} S={S:5d} (STREAM={live_bw:5.1f}) | "
                        f"MetalGraph: {m_gpu:6.2f} ms GPU / {m_wall:6.2f} ms wall "
                        f"({m_res['metal_gpu']['tokens_per_sec_total']:5.1f} tok/s GPU) | "
                        f"MLX FP16-KV: {fp16_ms:6.2f} ms ({mlx_res['mlx_fp16_kv']['tokens_per_sec_total']:5.1f} tok/s) | "
                        f"MLX INT8-KV: {i8_ms:6.2f} ms ({mlx_res['mlx_int8_kv']['tokens_per_sec_total']:5.1f} tok/s)"
                    )
                qwen_rows.append(row)
        metal_qwen_w.free()
        del mlx_qwen_w
        _clear_mlx()

    with gpu_lock():
        _check_uncontended_stream(min_gb_s=395.0, max_wait_s=45.0)
        emp_stream_after = round(float(metal_bench_stream_copy(warmup=5, iters=21)), 2)

    results: Dict[str, Any] = {
        "hardware": {
            "gpu_name": dev_info["device_name"],
            "spec_name": spec.name,
            "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
            "metal_compiler": _metal_compiler_version(),
            "mlx_version": mx.__version__ if HAS_MLX else None,
            "numpy_version": np.__version__,
            "recommended_max_working_set_gb": dev_info["recommended_max_working_set_gb"],
            "theoretical_peak_bw_gb_s": spec.peak_bandwidth_gb_s,
            "empirical_stream_copy_before_gb_s": emp_stream_before,
            "empirical_stream_copy_after_gb_s": emp_stream_after,
            "slc_flush_mib": 128,
            "seed": 42,
            "workload_alignment": "S+1_scatter_and_attend_all_backends",
            "hidden_state_replay_mode": "shared_bit_identical_non_aliasing_readonly_h_in_all_backends",
            "h0_cross_backend_alignment": "shared_deterministic_numpy_fp16_h0_asserted_zero_diff_and_matching_sha256",
            "weights_and_kv_alignment": "matched_w4a16_4bit_nibble_and_affine_scale_distribution_in_native_packed_layouts_native_int8_kv_scale_dtypes_metal_fp32_vs_mlx_fp16_exact_common_source_tensors_in_parity_checks",
            "int8_kv_scale_dtypes": {
                "metal_graph": "float32 (per-token-head, shape [B, n_kv, S+1], 4 B/token-head)",
                "mlx_int8_kv": "float16 (per-token-head, shape [B, n_kv, S+1, 1], 2 B/token-head)",
            },
            "w4a16_weight_distribution_checks": {
                "llama3_8b": llama_w_dist_check,
                "qwen3_32b": qwen_w_dist_check,
            },
            "kv_byte_accounting": "exact_logical_and_resident_buffer_nbytes_asserted",
            "qwen3_32b_official_geometry": {
                "source": "huggingface:Qwen/Qwen3-32B/raw/main/config.json",
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "q_dim": 8192,
                "intermediate_size": 25600,
                "resident_layers_ring_buffer": 8,
                "ring_buffer_disclosure": "8 distinct cold resident layers (2.07 GB weights > 41x SLC + 8 resident writable KV buffers) cycled 8x to emulate 64 logical layers (16.58 GB logical weights); both logical and resident byte counts reported explicitly.",
            },
            "smoke": smoke,
        },
        "e2e_one_layer_fp64_parity": parity,
        "e2e_one_layer_metal_vs_mlx_parity": metal_vs_mlx_parity,
        "e2e_qwen3_32b_one_layer_fp64_parity": qwen_parity,
        "e2e_qwen3_32b_one_layer_metal_vs_mlx_parity": qwen_metal_vs_mlx_parity,
        "e2e_multi_replay_non_aliasing_check": multi_replay_check,
        "llama3_8b_32layers": llama_rows,
        "llama3_8b_stage_breakdown": stage_breakdowns,
        "qwen3_32b_64layers": qwen_rows,
    }

    if not smoke:
        out_path = _ROOT / "benchmarks" / "results" / "apple_m4_max_e2e_decode.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved E2E decode benchmark JSON to: {out_path.name}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent-buffer MetalGraph vs MLX E2E decode benchmark")
    parser.add_argument("--smoke", action="store_true", help="Run 1-layer FP64 parity + single (B=1, S=1024) smoke test")
    args = parser.parse_args()
    run_suite(smoke=args.smoke)


if __name__ == "__main__":
    main()
