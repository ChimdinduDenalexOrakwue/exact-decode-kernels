"""Exact FP64 / FP32 reference implementations for all 3 fused LLM inference kernels.

All references compute intermediate reductions, normalizations, rotations,
dequantizations, softmaxes, and activations strictly in float64 (with an optional
float32 mode for FP32-vs-FP64 error floor diagnostics) so hardware kernel parity
can be checked against an exact mathematical oracle with zero hidden approximations.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


# =============================================================================
# Kernel 1 Reference: Fused RMSNorm + NeoX RoPE + Symmetric INT8 KV Cache Write
# =============================================================================


def _overflow_safe_rmsnorm_np(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Overflow/underflow-safe RMSNorm in float64 along the last axis.

    Handles extreme magnitudes (e.g., 1e20) and denormals (1e-30) without NaN/Inf.
    """
    x64 = x.astype(np.float64, copy=False)
    w64 = weight.astype(np.float64, copy=False)
    amax = np.max(np.abs(x64), axis=-1, keepdims=True)
    # When amax == 0, x is identically zero -> output is identically zero.
    safe_scale = np.where(amax > 0.0, amax, 1.0)
    x_scaled = x64 / safe_scale
    mean_sq = np.mean(x_scaled * x_scaled, axis=-1, keepdims=True)
    # mean(x^2) + eps = safe_scale^2 * (mean((x/s)^2) + eps / s^2)
    denom = safe_scale * np.sqrt(mean_sq + (eps / (safe_scale * safe_scale)))
    normed = np.where(amax > 0.0, x64 / denom, 0.0)
    return normed * w64


def _apply_neox_rope_np(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray, positions: np.ndarray
) -> np.ndarray:
    """Apply GPT-NeoX / Llama-3 half-split RoPE in float64.

    Args:
        x: [B, H, D] where D is even.
        cos, sin: [max_pos, D // 2].
        positions: [B] integer indices into cos/sin.
    """
    d = x.shape[-1]
    if d % 2 != 0:
        raise AssertionError(f"RoPE requires even head_dim, got {d}")
    half = d // 2
    x64 = x.astype(np.float64, copy=False)
    c = cos[positions].astype(np.float64)[:, None, :]  # [B, 1, D/2]
    s = sin[positions].astype(np.float64)[:, None, :]  # [B, 1, D/2]
    x0 = x64[..., :half]
    x1 = x64[..., half:]
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    return np.concatenate([y0, y1], axis=-1)


def _quantize_symmetric_int8_per_head_np(
    x: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-(batch, head) INT8 quantization in [-127, 127].

    Rule (deterministic & zero-safe):
        amax = max(|x|)
        scale = amax / 127.0 if amax > 0 else 1.0
        q = clip(round_half_to_even(x / scale), -127, 127).astype(int8)
    When x == 0 identically, scale == 1.0 and q == 0 so q * scale == 0.0 with no NaN.
    """
    x64 = x.astype(np.float64, copy=False)
    amax = np.max(np.abs(x64), axis=-1)  # [B, H]
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    # Use the FP32 scale that will actually be stored in the KV cache for exact
    # dequantization parity with the hardware kernel.
    scale64 = scale.astype(np.float64)[..., None]
    q = np.clip(np.rint(x64 / scale64), -127.0, 127.0).astype(np.int8)
    return q, scale


def ref_rmsnorm_rope_kv_quant_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    positions: np.ndarray,
    k_cache_i8: np.ndarray,
    v_cache_i8: np.ndarray,
    k_scale_cache: np.ndarray,
    v_scale_cache: np.ndarray,
    eps: float = 1e-6,
    out_dtype: np.dtype = np.float16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 reference for Kernel 1.

    Args:
        q: [B, H_q, D]
        k: [B, H_kv, D]
        v: [B, H_kv, D]
        w_q: [D]
        w_k: [D]
        cos, sin: [max_seq, D // 2]
        positions: [B] int32/int64 slot positions in [0, max_seq)
        k_cache_i8, v_cache_i8: [B, H_kv, max_seq, D] int8 (copied, not mutated in place)
        k_scale_cache, v_scale_cache: [B, H_kv, max_seq] float32 (copied)
    Returns:
        (q_out, k_cache_i8_new, v_cache_i8_new, k_scale_new, v_scale_new)
    """
    pos = np.asarray(positions, dtype=np.int64)
    q_norm = _overflow_safe_rmsnorm_np(q, w_q, eps)
    k_norm = _overflow_safe_rmsnorm_np(k, w_k, eps)
    q_rot = _apply_neox_rope_np(q_norm, cos, sin, pos)
    k_rot = _apply_neox_rope_np(k_norm, cos, sin, pos)

    k_q, k_s = _quantize_symmetric_int8_per_head_np(k_rot)
    v_q, v_s = _quantize_symmetric_int8_per_head_np(v)

    kc = k_cache_i8.copy()
    vc = v_cache_i8.copy()
    ks = k_scale_cache.copy()
    vs = v_scale_cache.copy()

    batch_idx = np.arange(q.shape[0], dtype=np.int64)
    kc[batch_idx, :, pos, :] = k_q
    vc[batch_idx, :, pos, :] = v_q
    ks[batch_idx, :, pos] = k_s
    vs[batch_idx, :, pos] = v_s

    return q_rot.astype(out_dtype), kc, vc, ks, vs


def ref_rmsnorm_rope_kv_quant_torch(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    w_q: "torch.Tensor",
    w_k: "torch.Tensor",
    cos: "torch.Tensor",
    sin: "torch.Tensor",
    positions: "torch.Tensor",
    k_cache_i8: "torch.Tensor",
    v_cache_i8: "torch.Tensor",
    k_scale_cache: "torch.Tensor",
    v_scale_cache: "torch.Tensor",
    eps: float = 1e-6,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Exact FP64 PyTorch reference for Kernel 1 (CPU FP64 oracle)."""
    if not HAS_TORCH:
        raise AssertionError("PyTorch is required for ref_rmsnorm_rope_kv_quant_torch")
    dev = q.device
    dtype = q.dtype

    def _rms64(x: "torch.Tensor", w: "torch.Tensor") -> "torch.Tensor":
        x64 = x.to(device="cpu", dtype=torch.float64)
        w64 = w.to(device="cpu", dtype=torch.float64)
        amax = x64.abs().amax(dim=-1, keepdim=True)
        safe = torch.where(amax > 0.0, amax, torch.ones_like(amax))
        xs = x64 / safe
        denom = safe * torch.sqrt(xs.pow(2).mean(dim=-1, keepdim=True) + eps / (safe * safe))
        normed = torch.where(amax > 0.0, x64 / denom, torch.zeros_like(x64))
        return normed * w64

    pos = positions.to(device="cpu", dtype=torch.long)
    c = cos.to(device="cpu", dtype=torch.float64)[pos].unsqueeze(1)
    s = sin.to(device="cpu", dtype=torch.float64)[pos].unsqueeze(1)

    def _rope64(x64: "torch.Tensor") -> "torch.Tensor":
        half = x64.shape[-1] // 2
        x0, x1 = x64[..., :half], x64[..., half:]
        return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)

    q_rot = _rope64(_rms64(q, w_q))
    k_rot = _rope64(_rms64(k, w_k))
    v64 = v.to(device="cpu", dtype=torch.float64)

    def _q_i8(x64: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
        amax = x64.abs().amax(dim=-1)
        scale_f32 = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax)).to(torch.float32)
        q_i8 = torch.round(x64 / scale_f32.to(torch.float64).unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        return q_i8, scale_f32

    k_q, k_s = _q_i8(k_rot)
    v_q, v_s = _q_i8(v64)

    kc = k_cache_i8.to("cpu").clone()
    vc = v_cache_i8.to("cpu").clone()
    ks = k_scale_cache.to("cpu").clone()
    vs = v_scale_cache.to("cpu").clone()

    b_idx = torch.arange(q.shape[0], dtype=torch.long)
    kc[b_idx, :, pos, :] = k_q
    vc[b_idx, :, pos, :] = v_q
    ks[b_idx, :, pos] = k_s
    vs[b_idx, :, pos] = v_s

    return (
        q_rot.to(device=dev, dtype=dtype),
        kc.to(dev),
        vc.to(dev),
        ks.to(dev),
        vs.to(dev),
    )


def eager_rmsnorm_rope_kv_quant_torch(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    w_q: "torch.Tensor",
    w_k: "torch.Tensor",
    cos: "torch.Tensor",
    sin: "torch.Tensor",
    positions: "torch.Tensor",
    k_cache_i8: "torch.Tensor",
    v_cache_i8: "torch.Tensor",
    k_scale_cache: "torch.Tensor",
    v_scale_cache: "torch.Tensor",
    eps: float = 1e-6,
) -> "torch.Tensor":
    """Unfused PyTorch eager baseline (runs on GPU/MPS/CUDA, mutates caches in place)."""
    if not HAS_TORCH:
        raise AssertionError("PyTorch is required for eager_rmsnorm_rope_kv_quant_torch")
    qf = q.float()
    kf = k.float()
    vf = v.float()

    q_norm = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * w_q.float()
    k_norm = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps) * w_k.float()

    pos = positions.long()
    c = cos[pos].float().unsqueeze(1)
    s = sin[pos].float().unsqueeze(1)
    half = q.shape[-1] // 2

    q_rot = torch.cat(
        [q_norm[..., :half] * c - q_norm[..., half:] * s, q_norm[..., half:] * c + q_norm[..., :half] * s],
        dim=-1,
    )
    k_rot = torch.cat(
        [k_norm[..., :half] * c - k_norm[..., half:] * s, k_norm[..., half:] * c + k_norm[..., :half] * s],
        dim=-1,
    )

    k_amax = k_rot.abs().amax(dim=-1)
    k_scale = torch.where(k_amax > 0.0, k_amax / 127.0, torch.ones_like(k_amax))
    k_q = torch.round(k_rot / k_scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)

    v_amax = vf.abs().amax(dim=-1)
    v_scale = torch.where(v_amax > 0.0, v_amax / 127.0, torch.ones_like(v_amax))
    v_q = torch.round(vf / v_scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)

    b_idx = torch.arange(q.shape[0], device=q.device, dtype=torch.long)
    k_cache_i8[b_idx, :, pos, :] = k_q
    v_cache_i8[b_idx, :, pos, :] = v_q
    k_scale_cache[b_idx, :, pos] = k_scale
    v_scale_cache[b_idx, :, pos] = v_scale

    return q_rot.to(q.dtype)


# =============================================================================
# Kernel 2 Reference: Decode-Step GQA Attention with INT8 Quantized KV Cache
# =============================================================================


def ref_gqa_decode_int8_kv_np(
    q: np.ndarray,
    k_cache_i8: np.ndarray,
    v_cache_i8: np.ndarray,
    k_scale: np.ndarray,
    v_scale: np.ndarray,
    seq_lens: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for Kernel 2 (GQA decode attention over INT8 KV cache).

    Args:
        q: [B, H_q, D]
        k_cache_i8: [B, H_kv, max_seq, D] int8
        v_cache_i8: [B, H_kv, max_seq, D] int8
        k_scale: [B, H_kv, max_seq] float32
        v_scale: [B, H_kv, max_seq] float32
        seq_lens: optional [B] int32 active KV lengths in [0, max_seq]. Defaults to max_seq.
        sm_scale: softmax scale, defaults to 1 / sqrt(D).
    Returns:
        out: [B, H_q, D] in out_dtype.
    """
    B, H_q, D = q.shape
    B2, H_kv, max_seq, D2 = k_cache_i8.shape
    if not (B == B2 and D == D2 and H_q % H_kv == 0):
        raise AssertionError(f"Incompatible GQA shapes: q={q.shape}, k_cache_i8={k_cache_i8.shape}")
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    if seq_lens is None:
        lengths = np.full((B,), max_seq, dtype=np.int64)
    else:
        lengths = np.asarray(seq_lens, dtype=np.int64)

    out = np.zeros((B, H_q, D), dtype=np.float64)
    q64 = q.astype(np.float64, copy=False)

    for b in range(B):
        S = int(lengths[b])
        if S <= 0:
            continue
        for h_kv in range(H_kv):
            k_f64 = k_cache_i8[b, h_kv, :S, :].astype(np.float64) * k_scale[b, h_kv, :S].astype(np.float64)[:, None]
            v_f64 = v_cache_i8[b, h_kv, :S, :].astype(np.float64) * v_scale[b, h_kv, :S].astype(np.float64)[:, None]
            for g in range(group):
                h_q = h_kv * group + g
                scores = np.einsum("sd,d->s", k_f64, q64[b, h_q]) * scale  # [S]
                m = np.max(scores)
                exps = np.exp(scores - m)
                probs = exps / np.sum(exps)
                out[b, h_q] = np.einsum("s,sd->d", probs, v_f64)

    return out.astype(out_dtype)


def ref_gqa_decode_int8_kv_torch(
    q: "torch.Tensor",
    k_cache_i8: "torch.Tensor",
    v_cache_i8: "torch.Tensor",
    k_scale: "torch.Tensor",
    v_scale: "torch.Tensor",
    seq_lens: Optional["torch.Tensor"] = None,
    sm_scale: Optional[float] = None,
) -> "torch.Tensor":
    """Exact FP64 CPU reference for Kernel 2."""
    if not HAS_TORCH:
        raise AssertionError("PyTorch is required for ref_gqa_decode_int8_kv_torch")
    out_np = ref_gqa_decode_int8_kv_np(
        q.detach().cpu().float().numpy(),
        k_cache_i8.detach().cpu().numpy(),
        v_cache_i8.detach().cpu().numpy(),
        k_scale.detach().cpu().float().numpy(),
        v_scale.detach().cpu().float().numpy(),
        seq_lens=None if seq_lens is None else seq_lens.detach().cpu().numpy(),
        sm_scale=sm_scale,
        out_dtype=np.float32,
    )
    return torch.from_numpy(out_np).to(device=q.device, dtype=q.dtype)


def eager_gqa_decode_int8_kv_torch(
    q: "torch.Tensor",
    k_cache_i8: "torch.Tensor",
    v_cache_i8: "torch.Tensor",
    k_scale: "torch.Tensor",
    v_scale: "torch.Tensor",
    seq_len: int,
    sm_scale: Optional[float] = None,
    use_sdpa: bool = True,
) -> "torch.Tensor":
    """PyTorch baseline: HBM INT8->FP16 dequantization + GQA SDPA (or eager matmul+softmax)."""
    if not HAS_TORCH:
        raise AssertionError("PyTorch is required for eager_gqa_decode_int8_kv_torch")
    B, H_q, D = q.shape
    H_kv = k_cache_i8.shape[1]
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    k_f = (k_cache_i8[:, :, :seq_len, :].to(q.dtype)) * k_scale[:, :, :seq_len].to(q.dtype).unsqueeze(-1)
    v_f = (v_cache_i8[:, :, :seq_len, :].to(q.dtype)) * v_scale[:, :, :seq_len].to(q.dtype).unsqueeze(-1)

    if use_sdpa:
        # Native zero-copy GQA via enable_gqa=True (avoids 4x/8x HBM KV copy inflation)
        out = F.scaled_dot_product_attention(
            q.unsqueeze(2), k_f, v_f, scale=scale, enable_gqa=(group > 1)
        )
        return out.squeeze(2)

    q_g = q.view(B, H_kv, group, D).float()
    scores = torch.einsum("bhgd,bhsd->bhgs", q_g, k_f.float()) * scale
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhgs,bhsd->bhgd", probs, v_f.float())
    return out.reshape(B, H_q, D).to(q.dtype)


# =============================================================================
# Kernel 3 Reference: Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU MLP
# =============================================================================


def pack_w4a16_groupwise(
    w_fp32: np.ndarray,
    group_size: int = 128,
    symmetric: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize and pack a 2D weight matrix [N, K] into groupwise unsigned 4-bit uint32 words.

    Layout:
        w_packed: [N, K_packed] uint32 where K_packed = ceil(K / 8).
                  Element k (0..K-1) sits in word k // 8 at bit offset 4 * (k % 8).
                  Any tail padding slots (k >= K) store q = 0 with zero contribution
                  (kernels mask k < K and pad X with 0).
        scales:   [N, num_groups] float16 where num_groups = ceil(K / group_size).
        zeros:    [N, num_groups] float16 (dequant formula: (float(q) - zero) * scale).
    """
    if w_fp32.ndim != 2:
        raise AssertionError(f"Expected 2D weight matrix, got shape {w_fp32.shape}")
    N, K = w_fp32.shape
    if not (group_size >= 8 and group_size % 8 == 0):
        raise AssertionError(f"group_size must be a multiple of 8, got {group_size}")

    num_groups = (K + group_size - 1) // group_size
    k_padded = ((K + 7) // 8) * 8
    k_packed = k_padded // 8

    scales = np.zeros((N, num_groups), dtype=np.float16)
    zeros = np.zeros((N, num_groups), dtype=np.float16)
    q_full = np.zeros((N, k_padded), dtype=np.uint8)

    w64 = w_fp32.astype(np.float64, copy=False)
    for g in range(num_groups):
        k0 = g * group_size
        k1 = min(K, k0 + group_size)
        blk = w64[:, k0:k1]
        if symmetric:
            amax = np.max(np.abs(blk), axis=1)
            s = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float16)
            z = np.full((N,), 8.0, dtype=np.float16)
            s64 = s.astype(np.float64)[:, None]
            q = np.clip(np.rint(blk / s64) + 8.0, 1.0, 15.0).astype(np.uint8)
        else:
            wmin = np.min(blk, axis=1)
            wmax = np.max(blk, axis=1)
            span = wmax - wmin
            s = np.where(span > 0.0, span / 15.0, 1.0).astype(np.float16)
            s64 = np.where(s.astype(np.float64) > 0.0, s.astype(np.float64), 1.0)
            z_raw = -wmin / s64
            # For constant / 1-element groups (span == 0), s=1 and z=-wmin so (0 - z)*s == wmin!
            z = np.where(span > 0.0, z_raw, -wmin).astype(np.float16)
            q = np.where(
                span[:, None] > 0.0,
                np.clip(np.rint(blk / s64[:, None] + z.astype(np.float64)[:, None]), 0.0, 15.0),
                0.0,
            ).astype(np.uint8)
        scales[:, g] = s
        zeros[:, g] = z
        q_full[:, k0:k1] = q

    # Pack 8 nibbles -> uint32 (little-endian nibble order: nibble i at bits [4i .. 4i+3])
    q_reshaped = q_full.reshape(N, k_packed, 8).astype(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    w_packed = np.bitwise_or.reduce(q_reshaped << shifts[None, None, :], axis=2).astype(np.uint32)
    return w_packed, scales, zeros


def dequant_w4a16_groupwise_np(
    w_packed: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    K: int,
    group_size: int = 128,
) -> np.ndarray:
    """Exact FP64 dequantization of packed W4A16 weights back to [N, K]."""
    N, k_packed = w_packed.shape
    shifts = np.arange(8, dtype=np.uint32) * 4
    nibbles = ((w_packed[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(N, k_packed * 8)
    nibbles = nibbles[:, :K].astype(np.float64)
    g_idx = np.arange(K, dtype=np.int64) // group_size
    s = scales.astype(np.float64)[:, g_idx]
    z = zeros.astype(np.float64)[:, g_idx]
    return (nibbles - z) * s


def _silu64(x: np.ndarray) -> np.ndarray:
    """Overflow-safe SiLU(x) = x * sigmoid(x) in float64."""
    x64 = x.astype(np.float64, copy=False)
    # Numerically stable sigmoid without exp overflow for large negative x
    pos = x64 >= 0.0
    sig = np.empty_like(x64)
    sig[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    ez = np.exp(x64[~pos])
    sig[~pos] = ez / (1.0 + ez)
    return x64 * sig


def ref_w4a16_gemv_np(
    x: np.ndarray,
    w_packed: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    group_size: int = 128,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for standalone W4A16 groupwise GEMV: Y = X @ dequant(W)^T."""
    B, K = x.shape
    w64 = dequant_w4a16_groupwise_np(w_packed, scales, zeros, K=K, group_size=group_size)
    y64 = np.einsum("bk,nk->bn", x.astype(np.float64), w64)
    return y64.astype(out_dtype)


def ref_w4a16_swiglu_gemv_np(
    x: np.ndarray,
    w_gate_packed: np.ndarray,
    s_gate: np.ndarray,
    z_gate: np.ndarray,
    w_up_packed: np.ndarray,
    s_up: np.ndarray,
    z_up: np.ndarray,
    group_size: int = 128,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for Kernel 3: Y = SiLU(X @ W_gate^T) * (X @ W_up^T)."""
    B, K = x.shape
    wg = dequant_w4a16_groupwise_np(w_gate_packed, s_gate, z_gate, K=K, group_size=group_size)
    wu = dequant_w4a16_groupwise_np(w_up_packed, s_up, z_up, K=K, group_size=group_size)
    x64 = x.astype(np.float64)
    gate = np.einsum("bk,nk->bn", x64, wg)
    up = np.einsum("bk,nk->bn", x64, wu)
    return (_silu64(gate) * up).astype(out_dtype)


def eager_w4a16_swiglu_torch(
    x: "torch.Tensor",
    w_gate_packed: "torch.Tensor",
    s_gate: "torch.Tensor",
    z_gate: "torch.Tensor",
    w_up_packed: "torch.Tensor",
    s_up: "torch.Tensor",
    z_up: "torch.Tensor",
    group_size: int = 128,
) -> "torch.Tensor":
    """Unfused PyTorch eager baseline: unpack INT4->FP16 in HBM + linear + SiLU * up."""
    if not HAS_TORCH:
        raise AssertionError("PyTorch is required for eager_w4a16_swiglu_torch")
    B, K = x.shape
    N, k_packed = w_gate_packed.shape
    shifts = torch.arange(0, 32, 4, device=x.device, dtype=torch.int32)
    g_idx = torch.arange(K, device=x.device, dtype=torch.long) // group_size

    def _dequant(wp: "torch.Tensor", sc: "torch.Tensor", zp: "torch.Tensor") -> "torch.Tensor":
        # Note: PyTorch MPS/CUDA support int32 bitwise ops cleanly
        w_i32 = wp.view(torch.int32)
        nib = ((w_i32.unsqueeze(-1) >> shifts) & 0xF).reshape(N, k_packed * 8)[:, :K].to(x.dtype)
        return (nib - zp[:, g_idx].to(x.dtype)) * sc[:, g_idx].to(x.dtype)

    wg = _dequant(w_gate_packed, s_gate, z_gate)
    wu = _dequant(w_up_packed, s_up, z_up)
    gate = F.linear(x, wg)
    up = F.linear(x, wu)
    return (F.silu(gate.float()) * up.float()).to(x.dtype)
