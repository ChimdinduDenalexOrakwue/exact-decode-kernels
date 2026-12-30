"""Exact FP64 reference implementations, OCP format codecs, and roofline models
for 2025/2026 frontier LLM decode kernels:

  (a) Fused DeepSeek MLA Absorbed Decode (compressed latent c_KV + decoupled RoPE)
  (b) Packed INT4 (symmetric/asymmetric) & OCP FP8-E4M3 KV-Cache GQA Decode Attention
  (c) PagedAttention Block-Table Indexed GQA Decode (FP16 & INT8 physical pools)
      + OCP MXFP4 (E2M1 + E8M0 block-32) & W4A16 Decode GEMV (B=1, 4, 8+)

All reference computations execute strictly in float64 so Metal 3.1 and Triton
hardware kernels are verified against exact mathematical oracles.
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
# (a) DeepSeek-V2 / V3 / R1 MLA Absorbed Decode Reference
# =============================================================================


def ref_mla_absorbed_decode_np(
    q_nope_absorbed: np.ndarray,
    q_rope: np.ndarray,
    c_kv: np.ndarray,
    k_rope: np.ndarray,
    seq_lens: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for absorbed DeepSeek MLA decode attention.

    Computes attention directly in the compressed latent space without ever
    materializing full K or V projections:
        score[b, h, t] = sm_scale * (<q_nope_absorbed[b, h], c_kv[b, t]>
                                     + <q_rope[b, h], k_rope[b, t]>)
        probs[b, h, :] = softmax(score[b, h, :seq_lens[b]])
        out_latent[b, h] = sum_{t < seq_lens[b]} probs[b, h, t] * c_kv[b, t]

    Args:
        q_nope_absorbed: [B, H, d_c] FP16/FP32 absorbed non-RoPE queries.
        q_rope:          [B, H, d_rope] FP16/FP32 decoupled RoPE queries.
        c_kv:            [B, max_seq, d_c] FP16/FP32 compressed latent KV cache.
        k_rope:          [B, max_seq, d_rope] FP16/FP32 shared decoupled RoPE keys.
        seq_lens:        optional [B] int32 active lengths in [0, max_seq].
        sm_scale:        softmax scale; defaults to 1 / sqrt(d_c + d_rope).
    Returns:
        out_latent:      [B, H, d_c] in out_dtype.
    """
    B, H, d_c = q_nope_absorbed.shape
    B_r, H_r, d_rope = q_rope.shape
    B_c, max_seq, d_c2 = c_kv.shape
    B_kr, max_seq2, d_rope2 = k_rope.shape
    assert B == B_r == B_c == B_kr
    assert H == H_r
    assert d_c == d_c2 and d_rope == d_rope2 and max_seq == max_seq2

    scale = (1.0 / math.sqrt(d_c + d_rope)) if sm_scale is None else float(sm_scale)
    if seq_lens is None:
        lengths = np.full((B,), max_seq, dtype=np.int64)
    else:
        lengths = np.asarray(seq_lens, dtype=np.int64)

    q_nope64 = q_nope_absorbed.astype(np.float64, copy=False)
    q_rope64 = q_rope.astype(np.float64, copy=False)
    c_kv64 = c_kv.astype(np.float64, copy=False)
    k_rope64 = k_rope.astype(np.float64, copy=False)

    out = np.zeros((B, H, d_c), dtype=np.float64)
    for b in range(B):
        S = int(lengths[b])
        if S <= 0:
            continue
        ck = c_kv64[b, :S, :]       # [S, d_c]
        kr = k_rope64[b, :S, :]     # [S, d_rope]
        # scores: [H, S]
        scores = (np.einsum("hd,sd->hs", q_nope64[b], ck) + np.einsum("hd,sd->hs", q_rope64[b], kr)) * scale
        m = np.max(scores, axis=-1, keepdims=True)
        exps = np.exp(scores - m)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        out[b] = np.einsum("hs,sd->hd", probs, ck)  # [H, d_c]

    return out.astype(out_dtype)


def eager_mla_absorbed_decode_torch(
    q_nope_absorbed: "torch.Tensor",
    q_rope: "torch.Tensor",
    c_kv: "torch.Tensor",
    k_rope: "torch.Tensor",
    seq_len: int,
    sm_scale: Optional[float] = None,
) -> "torch.Tensor":
    """Unfused PyTorch eager baseline for MLA absorbed decode (uniform seq_len)."""
    assert HAS_TORCH
    d_c = q_nope_absorbed.shape[-1]
    d_rope = q_rope.shape[-1]
    scale = (1.0 / math.sqrt(d_c + d_rope)) if sm_scale is None else float(sm_scale)
    ck = c_kv[:, :seq_len, :]
    kr = k_rope[:, :seq_len, :]
    scores = (
        torch.matmul(q_nope_absorbed.float(), ck.float().transpose(-1, -2))
        + torch.matmul(q_rope.float(), kr.float().transpose(-1, -2))
    ) * scale
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, ck.float())
    return out.to(q_nope_absorbed.dtype)


# =============================================================================
# (b1) Packed INT4 KV-Cache GQA Decode Reference (Symmetric & Asymmetric)
# =============================================================================


def pack_int4_kv_cache_np(
    x_fp32: np.ndarray,
    symmetric: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize and pack a KV cache [B, H_kv, max_seq, D] into per-token packed INT4.

    Dequantization formula (unified for both symmetric and asymmetric modes):
        x_deq = (float(q_u4) - zero) * scale,  q_u4 in [0, 15]
      - Symmetric:  scale = amax / 7.0 (or 1.0 if amax==0), zero = 8.0, q in [1..15]
      - Asymmetric: scale = (xmax - xmin) / 15.0 (or 1.0 if span==0), zero = -xmin / scale

    Packing layout:
        q_packed: [B, H_kv, max_seq, D_packed] uint32 where D_packed = ceil(D / 8).
                  Element d sits in word d // 8 at bit offset 4 * (d % 8).
        scales:   [B, H_kv, max_seq] float32
        zeros:    [B, H_kv, max_seq] float32
    """
    assert x_fp32.ndim == 4
    B, H_kv, max_seq, D = x_fp32.shape
    d_padded = ((D + 7) // 8) * 8
    d_packed = d_padded // 8

    x64 = x_fp32.astype(np.float64, copy=False)
    q_full = np.zeros((B, H_kv, max_seq, d_padded), dtype=np.uint8)

    if symmetric:
        amax = np.max(np.abs(x64), axis=-1)  # [B, H_kv, max_seq]
        scales = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
        zeros = np.full((B, H_kv, max_seq), 8.0, dtype=np.float32)
        s64 = scales.astype(np.float64)[..., None]
        q = np.clip(np.rint(x64 / s64) + 8.0, 1.0, 15.0).astype(np.uint8)
    else:
        xmin = np.min(x64, axis=-1)
        xmax = np.max(x64, axis=-1)
        span = xmax - xmin
        scales = np.where(span > 0.0, span / 15.0, 1.0).astype(np.float32)
        s64 = np.where(scales.astype(np.float64) > 0.0, scales.astype(np.float64), 1.0)
        z_raw = -xmin / s64
        zeros = np.where(span > 0.0, z_raw, -xmin).astype(np.float32)
        z64 = zeros.astype(np.float64)[..., None]
        q = np.where(
            span[..., None] > 0.0,
            np.clip(np.rint(x64 / s64[..., None] + z64), 0.0, 15.0),
            0.0,
        ).astype(np.uint8)

    q_full[..., :D] = q
    q_reshaped = q_full.reshape(B, H_kv, max_seq, d_packed, 8).astype(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    q_packed = np.bitwise_or.reduce(
        q_reshaped << shifts[None, None, None, None, :], axis=-1
    ).astype(np.uint32)
    return q_packed, scales, zeros


def dequant_int4_kv_cache_np(
    q_packed: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    D: int,
) -> np.ndarray:
    """Exact FP64 dequantization of packed INT4 KV cache [B, H_kv, S, D_packed] -> [B, H_kv, S, D]."""
    B, H_kv, S, d_packed = q_packed.shape
    shifts = np.arange(8, dtype=np.uint32) * 4
    nibbles = (
        (q_packed[..., None] >> shifts[None, None, None, None, :]) & np.uint32(0xF)
    ).reshape(B, H_kv, S, d_packed * 8)[..., :D].astype(np.float64)
    return (nibbles - zeros.astype(np.float64)[..., None]) * scales.astype(np.float64)[..., None]


def ref_gqa_decode_int4_kv_np(
    q: np.ndarray,
    k_packed: np.ndarray,
    v_packed: np.ndarray,
    k_scale: np.ndarray,
    k_zero: np.ndarray,
    v_scale: np.ndarray,
    v_zero: np.ndarray,
    seq_lens: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for GQA decode attention over packed INT4 KV cache."""
    B, H_q, D = q.shape
    B2, H_kv, max_seq, _ = k_packed.shape
    assert B == B2 and H_q % H_kv == 0
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    lengths = np.full((B,), max_seq, dtype=np.int64) if seq_lens is None else np.asarray(seq_lens, dtype=np.int64)
    q64 = q.astype(np.float64, copy=False)
    out = np.zeros((B, H_q, D), dtype=np.float64)

    for b in range(B):
        S = int(lengths[b])
        if S <= 0:
            continue
        k_f64 = dequant_int4_kv_cache_np(
            k_packed[b:b + 1, :, :S, :], k_scale[b:b + 1, :, :S], k_zero[b:b + 1, :, :S], D=D
        )[0]
        v_f64 = dequant_int4_kv_cache_np(
            v_packed[b:b + 1, :, :S, :], v_scale[b:b + 1, :, :S], v_zero[b:b + 1, :, :S], D=D
        )[0]
        for h_kv in range(H_kv):
            for g in range(group):
                h_q = h_kv * group + g
                scores = np.einsum("sd,d->s", k_f64[h_kv], q64[b, h_q]) * scale
                m = np.max(scores)
                exps = np.exp(scores - m)
                probs = exps / np.sum(exps)
                out[b, h_q] = np.einsum("s,sd->d", probs, v_f64[h_kv])

    return out.astype(out_dtype)


def eager_gqa_decode_int4_kv_torch(
    q: "torch.Tensor",
    k_packed_i32: "torch.Tensor",
    v_packed_i32: "torch.Tensor",
    k_scale: "torch.Tensor",
    k_zero: "torch.Tensor",
    v_scale: "torch.Tensor",
    v_zero: "torch.Tensor",
    seq_len: int,
    sm_scale: Optional[float] = None,
) -> "torch.Tensor":
    """Unfused PyTorch baseline: HBM INT4 unpack+dequant -> FP16 SDPA."""
    assert HAS_TORCH
    B, H_q, D = q.shape
    H_kv = k_packed_i32.shape[1]
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    shifts = torch.arange(0, 32, 4, device=q.device, dtype=torch.int32)

    def _unpack(wp: "torch.Tensor", sc: "torch.Tensor", zp: "torch.Tensor") -> "torch.Tensor":
        sl = wp[:, :, :seq_len, :]
        nib = ((sl.unsqueeze(-1) >> shifts) & 0xF).reshape(B, H_kv, seq_len, -1)[..., :D].float()
        return ((nib - zp[:, :, :seq_len].unsqueeze(-1)) * sc[:, :, :seq_len].unsqueeze(-1)).to(q.dtype)

    k_f = _unpack(k_packed_i32, k_scale, k_zero)
    v_f = _unpack(v_packed_i32, v_scale, v_zero)
    return F.scaled_dot_product_attention(
        q.unsqueeze(2), k_f, v_f, scale=scale, enable_gqa=(group > 1)
    ).squeeze(2)


# =============================================================================
# (b2) True OCP FP8-E4M3 (E4M3FN) Codec & KV-Cache GQA Decode Reference
# =============================================================================


def _build_fp8_e4m3_lut() -> np.ndarray:
    """Build exact 256-entry FP64 lookup table following OCP FP8 E4M3FN spec.

    Bit layout: [S (1 bit) | E (4 bits, bias=7) | M (3 bits)]
      - E == 0, M == 0: +/-0.0
      - E == 0, M != 0: subnormal (-1)^S * 2^-6 * (M / 8) = (-1)^S * M / 512.0
      - 1 <= E <= 14:   normal    (-1)^S * 2^(E - 7) * (1 + M / 8)
      - E == 15, M < 7: finite    (-1)^S * 2^8 * (1 + M / 8) (max = 448.0 at 0x7E)
      - E == 15, M == 7 (0x7F, 0xFF): NaN (OCP E4M3FN has no Inf)
    """
    lut = np.empty(256, dtype=np.float64)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            val = sign * (mant * (2.0 ** -9))
            lut[b] = math.copysign(0.0, sign) if mant == 0 else val
        elif exp == 15 and mant == 7:
            lut[b] = float("nan")
        else:
            lut[b] = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return lut


FP8_E4M3_LUT_F64: np.ndarray = _build_fp8_e4m3_lut()
# Sorted positive finite E4M3 values (indices 0..126, excluding NaN 127) for exact RNE encoding
_FP8_POS_VALS = FP8_E4M3_LUT_F64[:127].copy()


def decode_fp8_e4m3_np(codes: np.ndarray) -> np.ndarray:
    """Exact bit-level OCP FP8-E4M3FN decode uint8 -> float64."""
    u8 = np.asarray(codes, dtype=np.uint8)
    return FP8_E4M3_LUT_F64[u8]


def encode_fp8_e4m3_np(x: np.ndarray) -> np.ndarray:
    """Exact round-to-nearest-even (ties-to-even) OCP FP8-E4M3FN encoder -> uint8.

    Clamps finite magnitudes > 448.0 to 448.0 (0x7E / 0xFE); maps NaN to 0x7F.
    """
    x64 = np.asarray(x, dtype=np.float64)
    orig_shape = x64.shape
    flat = x64.ravel()
    sign_bit = np.where(np.signbit(flat), np.uint8(0x80), np.uint8(0x00))
    mag = np.abs(flat)
    is_nan = np.isnan(flat)
    mag_clamped = np.minimum(np.where(is_nan, 0.0, mag), 448.0)

    # Find nearest value in sorted 127-element positive E4M3 table with ties-to-even
    idx_hi = np.searchsorted(_FP8_POS_VALS, mag_clamped, side="left")
    idx_hi = np.minimum(idx_hi, 126)
    idx_lo = np.maximum(idx_hi - 1, 0)

    d_lo = np.abs(mag_clamped - _FP8_POS_VALS[idx_lo])
    d_hi = np.abs(_FP8_POS_VALS[idx_hi] - mag_clamped)
    # Ties go to even LSB code
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    code_mag = np.where(choose_hi, idx_hi, idx_lo).astype(np.uint8)
    out = np.where(is_nan, np.uint8(0x7F), (sign_bit | code_mag).astype(np.uint8))
    return out.reshape(orig_shape)


def quantize_fp8_e4m3_kv_cache_np(
    x_fp32: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-token scaled OCP FP8-E4M3FN quantization of KV cache [B, H_kv, max_seq, D]."""
    x64 = x_fp32.astype(np.float64, copy=False)
    amax = np.max(np.abs(x64), axis=-1)
    scales = np.where(amax > 0.0, amax / 448.0, 1.0).astype(np.float32)
    s64 = scales.astype(np.float64)[..., None]
    codes = encode_fp8_e4m3_np(x64 / s64)
    return codes, scales


def ref_gqa_decode_fp8_e4m3_kv_np(
    q: np.ndarray,
    k_fp8: np.ndarray,
    v_fp8: np.ndarray,
    k_scale: np.ndarray,
    v_scale: np.ndarray,
    seq_lens: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for GQA decode attention over OCP FP8-E4M3 KV cache."""
    B, H_q, D = q.shape
    B2, H_kv, max_seq, D2 = k_fp8.shape
    assert B == B2 and D == D2 and H_q % H_kv == 0
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    lengths = np.full((B,), max_seq, dtype=np.int64) if seq_lens is None else np.asarray(seq_lens, dtype=np.int64)
    q64 = q.astype(np.float64, copy=False)
    out = np.zeros((B, H_q, D), dtype=np.float64)

    for b in range(B):
        S = int(lengths[b])
        if S <= 0:
            continue
        k_f64 = decode_fp8_e4m3_np(k_fp8[b, :, :S, :]) * k_scale[b, :, :S].astype(np.float64)[..., None]
        v_f64 = decode_fp8_e4m3_np(v_fp8[b, :, :S, :]) * v_scale[b, :, :S].astype(np.float64)[..., None]
        for h_kv in range(H_kv):
            for g in range(group):
                h_q = h_kv * group + g
                scores = np.einsum("sd,d->s", k_f64[h_kv], q64[b, h_q]) * scale
                m = np.max(scores)
                exps = np.exp(scores - m)
                probs = exps / np.sum(exps)
                out[b, h_q] = np.einsum("s,sd->d", probs, v_f64[h_kv])

    return out.astype(out_dtype)


def eager_gqa_decode_fp8_e4m3_kv_torch(
    q: "torch.Tensor",
    k_fp8_u8: "torch.Tensor",
    v_fp8_u8: "torch.Tensor",
    k_scale: "torch.Tensor",
    v_scale: "torch.Tensor",
    lut_f16: "torch.Tensor",
    seq_len: int,
    sm_scale: Optional[float] = None,
) -> "torch.Tensor":
    """Unfused PyTorch baseline: HBM FP8-E4M3 LUT dequant -> FP16 SDPA."""
    assert HAS_TORCH
    B, H_q, D = q.shape
    H_kv = k_fp8_u8.shape[1]
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    k_f = (lut_f16[k_fp8_u8[:, :, :seq_len, :].long()].float() * k_scale[:, :, :seq_len].unsqueeze(-1)).to(q.dtype)
    v_f = (lut_f16[v_fp8_u8[:, :, :seq_len, :].long()].float() * v_scale[:, :, :seq_len].unsqueeze(-1)).to(q.dtype)
    return F.scaled_dot_product_attention(
        q.unsqueeze(2), k_f, v_f, scale=scale, enable_gqa=(group > 1)
    ).squeeze(2)


# =============================================================================
# (c1) PagedAttention Block-Table Indexed GQA Decode Reference (FP16 & INT8)
# =============================================================================


def build_paged_kv_cache_fp16_np(
    k_dense: np.ndarray,
    v_dense: np.ndarray,
    context_lens: np.ndarray,
    block_size: int = 16,
    shuffle: bool = True,
    extra_free_blocks: int = 8,
    poison_unused: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack logical KV tensors [B, H_kv, max_seq, D] into a shuffled PagedAttention pool.

    Returns:
        k_pool:       [num_blocks, H_kv, block_size, D] float16
        v_pool:       [num_blocks, H_kv, block_size, D] float16
        block_tables: [B, max_blocks] int32 (unused slots set to -1 sentinel)
    """
    B, H_kv, max_seq, D = k_dense.shape
    lens = np.asarray(context_lens, dtype=np.int32)
    max_ctx = int(np.max(lens)) if B > 0 else 0
    max_blocks = max(1, (max_ctx + block_size - 1) // block_size)

    blocks_per_seq = [(int(l) + block_size - 1) // block_size for l in lens]
    total_active = sum(blocks_per_seq)
    num_blocks = max(1, total_active + extra_free_blocks)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_blocks) if shuffle else np.arange(num_blocks)

    fill_val = np.float16(np.nan) if poison_unused else np.float16(0.0)
    k_pool = np.full((num_blocks, H_kv, block_size, D), fill_val, dtype=np.float16)
    v_pool = np.full((num_blocks, H_kv, block_size, D), fill_val, dtype=np.float16)
    block_tables = np.full((B, max_blocks), -1, dtype=np.int32)

    cursor = 0
    for b in range(B):
        ctx = int(lens[b])
        nb = blocks_per_seq[b]
        for lb in range(nb):
            pb = int(perm[cursor])
            cursor += 1
            block_tables[b, lb] = pb
            t0 = lb * block_size
            t1 = min(ctx, t0 + block_size)
            cnt = t1 - t0
            k_pool[pb, :, :cnt, :] = k_dense[b, :, t0:t1, :].astype(np.float16)
            v_pool[pb, :, :cnt, :] = v_dense[b, :, t0:t1, :].astype(np.float16)

    return k_pool, v_pool, block_tables


def ref_paged_gqa_decode_fp16_np(
    q: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    block_tables: np.ndarray,
    context_lens: np.ndarray,
    sm_scale: Optional[float] = None,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for PagedAttention GQA decode over FP16 physical KV blocks.

    Args:
        q:            [B, H_q, D] FP16
        k_pool:       [num_blocks, H_kv, block_size, D] FP16
        v_pool:       [num_blocks, H_kv, block_size, D] FP16
        block_tables: [B, max_blocks] int32
        context_lens: [B] int32
    """
    B, H_q, D = q.shape
    num_blocks, H_kv, block_size, D2 = k_pool.shape
    assert D == D2 and H_q % H_kv == 0
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    q64 = q.astype(np.float64, copy=False)
    out = np.zeros((B, H_q, D), dtype=np.float64)

    for b in range(B):
        ctx = int(context_lens[b])
        if ctx <= 0:
            continue
        nb = (ctx + block_size - 1) // block_size
        phys_ids = block_tables[b, :nb]
        # Gather physical blocks strictly up to ctx (never touching unused tail slots!)
        k_seq = k_pool[phys_ids].transpose(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :ctx, :].astype(np.float64)
        v_seq = v_pool[phys_ids].transpose(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :ctx, :].astype(np.float64)
        for h_kv in range(H_kv):
            for g in range(group):
                h_q = h_kv * group + g
                scores = np.einsum("sd,d->s", k_seq[h_kv], q64[b, h_q]) * scale
                m = np.max(scores)
                exps = np.exp(scores - m)
                probs = exps / np.sum(exps)
                out[b, h_q] = np.einsum("s,sd->d", probs, v_seq[h_kv])

    return out.astype(out_dtype)


def build_paged_kv_cache_int8_np(
    k_i8_dense: np.ndarray,
    v_i8_dense: np.ndarray,
    k_scale_dense: np.ndarray,
    v_scale_dense: np.ndarray,
    context_lens: np.ndarray,
    block_size: int = 16,
    shuffle: bool = True,
    extra_free_blocks: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack logical INT8 KV tensors into a shuffled PagedAttention physical pool."""
    B, H_kv, max_seq, D = k_i8_dense.shape
    lens = np.asarray(context_lens, dtype=np.int32)
    max_ctx = int(np.max(lens)) if B > 0 else 0
    max_blocks = max(1, (max_ctx + block_size - 1) // block_size)

    blocks_per_seq = [(int(l) + block_size - 1) // block_size for l in lens]
    num_blocks = max(1, sum(blocks_per_seq) + extra_free_blocks)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_blocks) if shuffle else np.arange(num_blocks)

    k_pool = np.full((num_blocks, H_kv, block_size, D), 127, dtype=np.int8)
    v_pool = np.full((num_blocks, H_kv, block_size, D), -127, dtype=np.int8)
    ks_pool = np.full((num_blocks, H_kv, block_size), np.nan, dtype=np.float32)
    vs_pool = np.full((num_blocks, H_kv, block_size), np.nan, dtype=np.float32)
    block_tables = np.full((B, max_blocks), -1, dtype=np.int32)

    cursor = 0
    for b in range(B):
        ctx = int(lens[b])
        nb = blocks_per_seq[b]
        for lb in range(nb):
            pb = int(perm[cursor])
            cursor += 1
            block_tables[b, lb] = pb
            t0 = lb * block_size
            t1 = min(ctx, t0 + block_size)
            cnt = t1 - t0
            k_pool[pb, :, :cnt, :] = k_i8_dense[b, :, t0:t1, :]
            v_pool[pb, :, :cnt, :] = v_i8_dense[b, :, t0:t1, :]
            ks_pool[pb, :, :cnt] = k_scale_dense[b, :, t0:t1]
            vs_pool[pb, :, :cnt] = v_scale_dense[b, :, t0:t1]

    return k_pool, v_pool, ks_pool, vs_pool, block_tables


def ref_paged_gqa_decode_int8_np(
    q: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    ks_pool: np.ndarray,
    vs_pool: np.ndarray,
    block_tables: np.ndarray,
    context_lens: np.ndarray,
    sm_scale: Optional[float] = None,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for PagedAttention GQA decode over INT8 physical KV blocks."""
    B, H_q, D = q.shape
    _, H_kv, block_size, D2 = k_pool.shape
    assert D == D2 and H_q % H_kv == 0
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    q64 = q.astype(np.float64, copy=False)
    out = np.zeros((B, H_q, D), dtype=np.float64)

    for b in range(B):
        ctx = int(context_lens[b])
        if ctx <= 0:
            continue
        nb = (ctx + block_size - 1) // block_size
        phys_ids = block_tables[b, :nb]
        k_i8 = k_pool[phys_ids].transpose(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :ctx, :].astype(np.float64)
        v_i8 = v_pool[phys_ids].transpose(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :ctx, :].astype(np.float64)
        ks = ks_pool[phys_ids].transpose(1, 0, 2).reshape(H_kv, nb * block_size)[:, :ctx].astype(np.float64)
        vs = vs_pool[phys_ids].transpose(1, 0, 2).reshape(H_kv, nb * block_size)[:, :ctx].astype(np.float64)
        k_seq = k_i8 * ks[..., None]
        v_seq = v_i8 * vs[..., None]
        for h_kv in range(H_kv):
            for g in range(group):
                h_q = h_kv * group + g
                scores = np.einsum("sd,d->s", k_seq[h_kv], q64[b, h_q]) * scale
                m = np.max(scores)
                exps = np.exp(scores - m)
                probs = exps / np.sum(exps)
                out[b, h_q] = np.einsum("s,sd->d", probs, v_seq[h_kv])

    return out.astype(out_dtype)


def eager_paged_gqa_decode_fp16_torch(
    q: "torch.Tensor",
    k_pool: "torch.Tensor",
    v_pool: "torch.Tensor",
    block_tables: "torch.Tensor",
    seq_len: int,
    sm_scale: Optional[float] = None,
) -> "torch.Tensor":
    """Unfused PyTorch baseline: gather physical blocks into contiguous KV + SDPA."""
    assert HAS_TORCH
    B, H_q, D = q.shape
    _, H_kv, block_size, _ = k_pool.shape
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    nb = (seq_len + block_size - 1) // block_size
    ids = block_tables[:, :nb].long()  # [B, nb]
    # Gather [B, nb, H_kv, block_size, D] -> [B, H_kv, nb*block_size, D] -> [:seq_len]
    k_g = k_pool[ids].permute(0, 2, 1, 3, 4).reshape(B, H_kv, nb * block_size, D)[:, :, :seq_len, :]
    v_g = v_pool[ids].permute(0, 2, 1, 3, 4).reshape(B, H_kv, nb * block_size, D)[:, :, :seq_len, :]
    return F.scaled_dot_product_attention(
        q.unsqueeze(2), k_g, v_g, scale=scale, enable_gqa=(group > 1)
    ).squeeze(2)


# =============================================================================
# (c2) OCP MXFP4 (E2M1 + E8M0 Shared 32-Element Block Scale) & W4A16 GEMV Ref
# =============================================================================

# Exact OCP MX v1.0 FP4 E2M1 table (all 16 4-bit codes are finite; no NaN/Inf)
MXFP4_E2M1_LUT_F64 = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float64,
)
_MXFP4_POS_VALS = MXFP4_E2M1_LUT_F64[:8].copy()


def decode_e8m0_np(exps: np.ndarray) -> np.ndarray:
    """Exact OCP MX v1.0 E8M0 shared block exponent decode uint8 -> float64.

      - e in [0..254]: 2^(e - 127)
      - e == 255:      NaN
    """
    e = np.asarray(exps, dtype=np.uint8)
    out = np.empty(e.shape, dtype=np.float64)
    is_nan = e == 255
    e_safe = np.where(is_nan, 127, e).astype(np.int32)
    out = np.ldexp(np.ones(e.shape, dtype=np.float64), e_safe - 127)
    return np.where(is_nan, np.nan, out)


def pack_mxfp4_np(w_fp32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize and pack a 2D weight matrix [N, K] into OCP MXFP4 (block size = 32).

    Layout:
        w_packed:    [N, ceil(K / 8)] uint32 (8 E2M1 nibbles per uint32, little-endian)
        e8m0_scales: [N, ceil(K / 32)] uint8 (E8M0 exponent per 32-element block)
    """
    assert w_fp32.ndim == 2
    N, K = w_fp32.shape
    num_blocks = (K + 31) // 32
    k_padded_32 = num_blocks * 32
    k_packed = (K + 7) // 8

    w_pad = np.zeros((N, k_padded_32), dtype=np.float64)
    w_pad[:, :K] = w_fp32.astype(np.float64, copy=False)
    blocks = w_pad.reshape(N, num_blocks, 32)

    amax = np.max(np.abs(blocks), axis=-1)  # [N, num_blocks]
    # OCP MX v1.0 shared exponent selection:
    # Choose smallest power-of-two scale 2^(e-127) such that max_elem <= 6.0 * scale,
    # i.e. e = floor(log2(amax / 6.0)) + 1 + 127 = ceil(log2(amax / 6.0)) + 127
    # Clamped to [0, 254]; for all-zero blocks, set e = 127 (scale = 1.0) and q = 0.
    safe_amax = np.where(amax > 0.0, amax, 1.0)
    raw_exp = np.ceil(np.log2(safe_amax / 6.0)) + 127.0
    e8m0 = np.where(amax > 0.0, np.clip(raw_exp, 0.0, 254.0), 127.0).astype(np.uint8)
    scales64 = decode_e8m0_np(e8m0)  # [N, num_blocks]

    scaled = blocks / scales64[..., None]  # [N, num_blocks, 32]
    sign_bit = np.where(np.signbit(scaled), np.uint8(8), np.uint8(0))
    mag = np.minimum(np.abs(scaled), 6.0)

    idx_hi = np.minimum(np.searchsorted(_MXFP4_POS_VALS, mag, side="left"), 7)
    idx_lo = np.maximum(idx_hi - 1, 0)
    d_lo = np.abs(mag - _MXFP4_POS_VALS[idx_lo])
    d_hi = np.abs(_MXFP4_POS_VALS[idx_hi] - mag)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    codes = (sign_bit | np.where(choose_hi, idx_hi, idx_lo).astype(np.uint8)).reshape(N, k_padded_32)
    # Zero any padding past K
    if K < k_padded_32:
        codes[:, K:] = 0

    k_padded_8 = k_packed * 8
    q_reshaped = codes[:, :k_padded_8].reshape(N, k_packed, 8).astype(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    w_packed = np.bitwise_or.reduce(q_reshaped << shifts[None, None, :], axis=-1).astype(np.uint32)
    return w_packed, e8m0


def dequant_mxfp4_np(
    w_packed: np.ndarray,
    e8m0_scales: np.ndarray,
    K: int,
) -> np.ndarray:
    """Exact FP64 dequantization of OCP MXFP4 weights [N, K_packed] + [N, num_blocks] -> [N, K]."""
    N, k_packed = w_packed.shape
    shifts = np.arange(8, dtype=np.uint32) * 4
    nibbles = ((w_packed[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(N, k_packed * 8)
    nibbles = nibbles[:, :K]
    vals = MXFP4_E2M1_LUT_F64[nibbles]  # [N, K]
    blk_idx = np.arange(K, dtype=np.int64) // 32
    scales = decode_e8m0_np(e8m0_scales)[:, blk_idx]  # [N, K]
    return vals * scales


def ref_mxfp4_gemv_np(
    x: np.ndarray,
    w_packed: np.ndarray,
    e8m0_scales: np.ndarray,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Exact FP64 reference for OCP MXFP4 decode GEMV: Y = X @ dequant_mxfp4(W)^T."""
    B, K = x.shape
    w64 = dequant_mxfp4_np(w_packed, e8m0_scales, K=K)
    y64 = np.einsum("bk,nk->bn", x.astype(np.float64, copy=False), w64)
    return y64.astype(out_dtype)


def eager_mxfp4_gemv_torch(
    x: "torch.Tensor",
    w_packed_i32: "torch.Tensor",
    e8m0_scales_u8: "torch.Tensor",
    fp4_lut_f32: "torch.Tensor",
) -> "torch.Tensor":
    """Unfused PyTorch MPS/CUDA baseline: unpack MXFP4 -> FP16 in HBM + F.linear."""
    assert HAS_TORCH
    B, K = x.shape
    N, k_packed = w_packed_i32.shape
    shifts = torch.arange(0, 32, 4, device=x.device, dtype=torch.int32)
    nib = ((w_packed_i32.unsqueeze(-1) >> shifts) & 0xF).reshape(N, k_packed * 8)[:, :K].long()
    vals = fp4_lut_f32[nib]
    e_i32 = e8m0_scales_u8.to(torch.int32)
    scales_f32 = torch.where(
        e_i32 == 0,
        torch.full_like(e_i32, 2.0 ** -127, dtype=torch.float32),
        (e_i32 << 23).view(torch.float32),
    )
    blk_idx = torch.arange(K, device=x.device, dtype=torch.long) // 32
    w_f16 = (vals * scales_f32[:, blk_idx]).to(x.dtype)
    return F.linear(x, w_f16)


# =============================================================================
# Exact Minimum Algorithmic Roofline Traffic (Bytes) & FLOPs
# =============================================================================


def bytes_mla_absorbed_decode(
    B: int, H: int, seq_len: int, d_c: int = 512, d_rope: int = 64, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM bytes & FLOPs for absorbed MLA decode."""
    read_bytes = (
        B * H * (d_c + d_rope) * elem_bytes
        + B * seq_len * (d_c + d_rope) * elem_bytes
        + B * 4
    )
    write_bytes = B * H * d_c * elem_bytes
    # QK: 2 * B * H * S * (d_c + d_rope); PV: 2 * B * H * S * d_c
    flops = 2 * B * H * seq_len * (2 * d_c + d_rope)
    return int(read_bytes + write_bytes), int(flops)


def bytes_gqa_decode_int4_kv(
    B: int, H_q: int, H_kv: int, seq_len: int, D: int, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM bytes & FLOPs for packed INT4 KV-cache GQA decode."""
    d_packed = (D + 7) // 8
    read_bytes = (
        B * H_q * D * elem_bytes
        + 2 * B * H_kv * seq_len * d_packed * 4
        + 4 * B * H_kv * seq_len * 4  # K_scale, K_zero, V_scale, V_zero (FP32)
        + B * 4
    )
    write_bytes = B * H_q * D * elem_bytes
    flops = 4 * B * H_q * seq_len * D
    return int(read_bytes + write_bytes), int(flops)


def bytes_gqa_decode_fp8_e4m3_kv(
    B: int, H_q: int, H_kv: int, seq_len: int, D: int, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM bytes & FLOPs for OCP FP8-E4M3 KV-cache GQA decode."""
    read_bytes = (
        B * H_q * D * elem_bytes
        + 2 * B * H_kv * seq_len * D * 1
        + 2 * B * H_kv * seq_len * 4  # K_scale, V_scale (FP32)
        + B * 4
    )
    write_bytes = B * H_q * D * elem_bytes
    flops = 4 * B * H_q * seq_len * D
    return int(read_bytes + write_bytes), int(flops)


def bytes_paged_gqa_decode_fp16(
    B: int, H_q: int, H_kv: int, seq_len: int, D: int, block_size: int = 16, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM bytes & FLOPs for FP16 PagedAttention GQA decode."""
    active_blocks = (seq_len + block_size - 1) // block_size
    read_bytes = (
        B * H_q * D * elem_bytes
        + 2 * B * H_kv * seq_len * D * elem_bytes
        + B * active_blocks * 4
        + B * 4
    )
    write_bytes = B * H_q * D * elem_bytes
    flops = 4 * B * H_q * seq_len * D
    return int(read_bytes + write_bytes), int(flops)


def bytes_paged_gqa_decode_int8(
    B: int, H_q: int, H_kv: int, seq_len: int, D: int, block_size: int = 16, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM bytes & FLOPs for INT8 PagedAttention GQA decode."""
    active_blocks = (seq_len + block_size - 1) // block_size
    read_bytes = (
        B * H_q * D * elem_bytes
        + 2 * B * H_kv * seq_len * D * 1
        + 2 * B * H_kv * seq_len * 4
        + B * active_blocks * 4
        + B * 4
    )
    write_bytes = B * H_q * D * elem_bytes
    flops = 4 * B * H_q * seq_len * D
    return int(read_bytes + write_bytes), int(flops)


def bytes_mxfp4_gemv(
    B: int, K: int, N: int, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM bytes & FLOPs for OCP MXFP4 decode GEMV."""
    k_packed = (K + 7) // 8
    num_blocks = (K + 31) // 32
    read_bytes = (
        B * K * elem_bytes
        + N * k_packed * 4
        + N * num_blocks * 1  # E8M0 uint8 block scales
    )
    write_bytes = B * N * elem_bytes
    flops = 2 * B * N * K
    return int(read_bytes + write_bytes), int(flops)


def bytes_w4a16_frontier_gemv(
    B: int, K: int, N: int, group_size: int = 128, elem_bytes: int = 2
) -> Tuple[int, int]:
    """Minimum algorithmic HBM bytes & FLOPs for standalone W4A16 decode GEMV."""
    k_packed = (K + 7) // 8
    num_groups = (K + group_size - 1) // group_size
    read_bytes = (
        B * K * elem_bytes
        + N * k_packed * 4
        + 2 * N * num_groups * 2  # FP16 scales + zeros
    )
    write_bytes = B * N * elem_bytes
    flops = 2 * B * N * K
    return int(read_bytes + write_bytes), int(flops)
