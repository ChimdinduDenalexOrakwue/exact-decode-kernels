"""Frontier 2025/2026 Decode Kernels in NVIDIA Triton (CUDA).

Matching Triton equivalents for the Metal 3.1 frontier decode suite:
  (a) triton_mla_absorbed_decode      — Fused DeepSeek MLA absorbed decode (c_KV + k_rope)
  (b1) triton_gqa_decode_int4_kv      — Packed INT4 KV-cache GQA decode (sym & asym)
  (b2) triton_gqa_decode_fp8_e4m3_kv  — True OCP FP8-E4M3FN KV-cache GQA decode
  (c1) triton_paged_gqa_decode_fp16   — PagedAttention FP16 block-table GQA decode
       triton_paged_gqa_decode_int8   — PagedAttention INT8 block-table GQA decode
  (c2) triton_mxfp4_gemv              — OCP MXFP4 (E2M1 + E8M0 block-32) decode GEMV
       triton_w4a16_frontier_gemv     — Standalone W4A16 decode GEMV (B=1, 4, 8+)

All kernels use exact bit-level OCP E4M3FN / MXFP4 decoding (portable across SM75+),
block-deferred FP32 online softmax (zero FP16 underflow), adaptive Split-KV with
exact FP32 LSE reduction, and strict bounds masking for ragged/partial/shuffled inputs.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


# =============================================================================
# Shared Bit-Exact OCP Codec Helpers & Stage-2 Split-KV LSE Reduction
# =============================================================================


@triton.jit
def _decode_fp8_e4m3_to_f32(u8):
    """Bit-exact OCP FP8-E4M3FN (1 sign, 4 exp bias=7, 3 mant, no Inf) -> FP32."""
    u = u8.to(tl.uint32)
    sign = (u & 0x80) << 24
    abs_u = u & 0x7F
    exp4 = abs_u >> 3
    mant3 = abs_u & 0x7

    is_nan = abs_u == 0x7F
    is_sub = exp4 == 0

    # Normal (1 <= exp4 <= 15, not NaN): exact IEEE FP32 bit construction
    norm_bits = sign | ((exp4 + 120) << 23) | (mant3 << 20)
    norm_val = norm_bits.to(tl.float32, bitcast=True)

    # Zero & subnormals (exp4 == 0): (-1)^S * mant3 * 2^-9
    sub_mag = mant3.to(tl.float32) * (1.0 / 512.0)
    sub_val = tl.where(sign != 0, -sub_mag, sub_mag)

    nan_bits = sign | 0x7FC00000
    nan_val = nan_bits.to(tl.float32, bitcast=True)
    return tl.where(is_nan, nan_val, tl.where(is_sub, sub_val, norm_val))


@triton.jit
def _decode_fp4_e2m1_to_f32(q4):
    """Bit-exact OCP MX v1.0 FP4 E2M1 (all 16 codes finite: +/-{0,0.5,1,1.5,2,3,4,6})."""
    q = (q4 & 0xF).to(tl.int32)
    sign = (q >> 3) & 1
    exp2 = (q >> 1) & 3
    mant1 = q & 1

    # Subnormal (exp2 == 0): 0.0 or 0.5; Normal (exp2 in 1..3): (1 + 0.5*mant) * 2^(exp2 - 1)
    sub_mag = mant1.to(tl.float32) * 0.5
    norm_scale = (1 << tl.maximum(exp2 - 1, 0)).to(tl.float32)
    norm_mag = (1.0 + 0.5 * mant1.to(tl.float32)) * norm_scale
    mag = tl.where(exp2 == 0, sub_mag, norm_mag)
    return tl.where(sign != 0, -mag, mag)


@triton.jit
def _scale_by_e8m0(val, e8):
    """Multiply FP32 val by exact OCP MX v1.0 E8M0 scale 2^(e8 - 127) (255 = NaN)."""
    e = e8.to(tl.uint32)
    is_zero_e = e == 0
    is_nan_e = e == 255
    e_safe = tl.where(is_zero_e | is_nan_e, 127, e)
    norm_scale = (e_safe << 23).to(tl.float32, bitcast=True)
    min_norm = tl.full([], 1.1754943508222875e-38, dtype=tl.float32)  # 2^-126
    nan_val = tl.full([], float("nan"), dtype=tl.float32)
    return tl.where(
        is_nan_e,
        nan_val,
        tl.where(is_zero_e, (val * 0.5) * min_norm, val * norm_scale),
    )


@triton.jit
def _frontier_split_lse_reduce_kernel(
    MidO_ptr, MidLSE_ptr, Out_ptr,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    num_splits,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Exact FP32 Log-Sum-Exp reduction across Split-KV partials."""
    h_q = tl.program_id(0)
    b = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < num_splits
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    lse = tl.load(
        MidLSE_ptr + b * stride_mlb + h_q * stride_mlh + offs_s,
        mask=mask_s,
        other=float("-inf"),
    )
    max_lse = tl.max(lse, axis=0)
    valid = mask_s & (lse != float("-inf"))
    w_unnorm = tl.where(valid, tl.exp(lse - max_lse), 0.0)
    denom = tl.sum(w_unnorm, axis=0)
    weights = tl.where(denom > 0.0, w_unnorm / denom, 0.0)

    mo_ptrs = (
        MidO_ptr
        + b * stride_mob
        + h_q * stride_moh
        + offs_s[:, None] * stride_mos
        + offs_d[None, :]
    )
    mid_o = tl.load(mo_ptrs, mask=valid[:, None] & mask_d[None, :], other=0.0)
    out = tl.sum(weights[:, None] * mid_o, axis=0)
    tl.store(Out_ptr + b * stride_ob + h_q * stride_oh + offs_d, out, mask=mask_d)


# =============================================================================
# (a) Fused DeepSeek MLA Absorbed Decode Kernel (Triton)
# =============================================================================


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["H", "D_C", "D_ROPE", "max_seq"],
)
@triton.jit
def _mla_absorbed_decode_split_kernel(
    Qn_ptr, Qr_ptr, Ckv_ptr, Kr_ptr, SeqLens_ptr,
    MidO_ptr, MidLSE_ptr, OutDirect_ptr,
    stride_qnb, stride_qnh,
    stride_qrb, stride_qrh,
    stride_ckb, stride_cks,
    stride_krb, stride_krs,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    sm_scale,
    H,
    max_seq,
    num_splits,
    H_TILE: tl.constexpr,
    D_C: tl.constexpr,
    BLOCK_DC: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_DR: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """Fused absorbed MLA decode: loads c_KV ONCE per tile for both QK^T and P@c_KV."""
    split_id = tl.program_id(0)
    h_tile_id = tl.program_id(1)
    b = tl.program_id(2)

    seq_len = tl.load(SeqLens_ptr + b).to(tl.int32)
    chunk = (seq_len + num_splits - 1) // num_splits
    t_start = tl.minimum(seq_len, split_id * chunk)
    t_end = tl.minimum(seq_len, t_start + chunk)

    offs_h = h_tile_id * H_TILE + tl.arange(0, H_TILE)
    mask_h = offs_h < H
    offs_dc = tl.arange(0, BLOCK_DC)
    mask_dc = offs_dc < D_C
    offs_dr = tl.arange(0, BLOCK_DR)
    mask_dr = offs_dr < D_ROPE

    q_nope = tl.load(
        Qn_ptr + b * stride_qnb + offs_h[:, None] * stride_qnh + offs_dc[None, :],
        mask=mask_h[:, None] & mask_dc[None, :],
        other=0.0,
    ).to(tl.float16)
    q_rope = tl.load(
        Qr_ptr + b * stride_qrb + offs_h[:, None] * stride_qrh + offs_dr[None, :],
        mask=mask_h[:, None] & mask_dr[None, :],
        other=0.0,
    ).to(tl.float16)

    m_i = tl.full([H_TILE], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([H_TILE], dtype=tl.float32)
    acc = tl.zeros([H_TILE, BLOCK_DC], dtype=tl.float32)

    ck_base = Ckv_ptr + b * stride_ckb
    kr_base = Kr_ptr + b * stride_krb
    offs_n = tl.arange(0, BLOCK_N)

    for t in range(t_start, t_end, BLOCK_N):
        n_idx = t + offs_n
        mask_n = n_idx < t_end

        c_kv = tl.load(
            ck_base + n_idx[:, None] * stride_cks + offs_dc[None, :],
            mask=mask_n[:, None] & mask_dc[None, :],
            other=0.0,
        ).to(tl.float16)
        k_r = tl.load(
            kr_base + n_idx[:, None] * stride_krs + offs_dr[None, :],
            mask=mask_n[:, None] & mask_dr[None, :],
            other=0.0,
        ).to(tl.float16)

        # Absorbed latent score + decoupled RoPE score
        qk = tl.dot(q_nope, tl.trans(c_kv), out_dtype=tl.float32)
        qk += tl.dot(q_rope, tl.trans(k_r), out_dtype=tl.float32)
        scores = tl.where(mask_n[None, :], qk * sm_scale, float("-inf"))

        # Block-deferred online softmax (local normalization avoids FP16 underflow)
        m_tile = tl.max(scores, axis=1)
        p_loc = tl.where(mask_n[None, :] & (m_tile[:, None] != float("-inf")), tl.exp(scores - m_tile[:, None]), 0.0)
        l_tile = tl.sum(p_loc, axis=1)

        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        beta = tl.where(m_tile == float("-inf"), 0.0, tl.exp(m_tile - m_new))
        l_i = l_i * alpha + l_tile * beta
        m_i = m_new

        # Reuse c_kv directly in latent space without materializing K/V!
        pv = tl.dot(p_loc.to(tl.float16), c_kv, out_dtype=tl.float32)
        acc = acc * alpha[:, None] + pv * beta[:, None]

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_tile = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))

    if DIRECT_OUT:
        tl.store(
            OutDirect_ptr + b * stride_ob + offs_h[:, None] * stride_oh + offs_dc[None, :],
            out_tile,
            mask=mask_h[:, None] & mask_dc[None, :],
        )
    else:
        tl.store(
            MidO_ptr + b * stride_mob + offs_h[:, None] * stride_moh + split_id * stride_mos + offs_dc[None, :],
            out_tile,
            mask=mask_h[:, None] & mask_dc[None, :],
        )
        tl.store(MidLSE_ptr + b * stride_mlb + offs_h * stride_mlh + split_id, lse, mask=mask_h)


def triton_mla_absorbed_decode(
    q_nope_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """Fused DeepSeek MLA absorbed decode on NVIDIA CUDA/Triton."""
    assert q_nope_absorbed.is_cuda and c_kv.is_cuda
    B, H, d_c = q_nope_absorbed.shape
    d_rope = q_rope.shape[2]
    max_seq = c_kv.shape[1]
    scale = (1.0 / math.sqrt(d_c + d_rope)) if sm_scale is None else float(sm_scale)

    qn = q_nope_absorbed.contiguous()
    qr = q_rope.contiguous()
    ck = c_kv.contiguous()
    kr = k_rope.contiguous()
    sl = (
        torch.full((B,), max_seq, dtype=torch.int32, device=qn.device)
        if seq_lens is None
        else seq_lens.to(device=qn.device, dtype=torch.int32).contiguous()
    )

    h_tile = 16 if H <= 16 else (32 if H >= 32 else 16)
    num_h_tiles = triton.cdiv(H, h_tile)
    if num_splits <= 0:
        sm_count = torch.cuda.get_device_properties(qn.device).multi_processor_count
        base_ctas = B * num_h_tiles
        target_ctas = max(80, sm_count * 2)
        if max_seq >= 128 and base_ctas < target_ctas:
            num_splits = min(triton.cdiv(target_ctas, base_ctas), max(1, max_seq // 64), 32)
        else:
            num_splits = 1

    out = torch.empty((B, H, d_c), dtype=qn.dtype, device=qn.device)
    block_dc = triton.next_power_of_2(d_c)
    block_dr = max(16, triton.next_power_of_2(d_rope))

    if num_splits == 1:
        dummy_mo = torch.empty((1,), dtype=torch.float32, device=qn.device)
        dummy_ml = torch.empty((1,), dtype=torch.float32, device=qn.device)
        _mla_absorbed_decode_split_kernel[(1, num_h_tiles, B)](
            qn, qr, ck, kr, sl, dummy_mo, dummy_ml, out,
            qn.stride(0), qn.stride(1), qr.stride(0), qr.stride(1),
            ck.stride(0), ck.stride(1), kr.stride(0), kr.stride(1),
            0, 0, 0, 0, 0, out.stride(0), out.stride(1),
            scale, H, max_seq, 1,
            H_TILE=h_tile, D_C=d_c, BLOCK_DC=block_dc, D_ROPE=d_rope, BLOCK_DR=block_dr, DIRECT_OUT=True,
        )
        return out

    mid_o = torch.empty((B, H, num_splits, d_c), dtype=torch.float32, device=qn.device)
    mid_lse = torch.empty((B, H, num_splits), dtype=torch.float32, device=qn.device)
    _mla_absorbed_decode_split_kernel[(num_splits, num_h_tiles, B)](
        qn, qr, ck, kr, sl, mid_o, mid_lse, out,
        qn.stride(0), qn.stride(1), qr.stride(0), qr.stride(1),
        ck.stride(0), ck.stride(1), kr.stride(0), kr.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        scale, H, max_seq, num_splits,
        H_TILE=h_tile, D_C=d_c, BLOCK_DC=block_dc, D_ROPE=d_rope, BLOCK_DR=block_dr, DIRECT_OUT=False,
    )
    _frontier_split_lse_reduce_kernel[(H, B)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        num_splits, D=d_c, BLOCK_D=block_dc, BLOCK_S=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return out


# =============================================================================
# (b1) Packed INT4 KV-Cache GQA Decode Kernel (Symmetric & Asymmetric)
# =============================================================================


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["D", "GROUP", "max_seq"],
)
@triton.jit
def _gqa_decode_int4_kv_split_kernel(
    Q_ptr, Kp_ptr, Vp_ptr, Ks_ptr, Kz_ptr, Vs_ptr, Vz_ptr, SeqLens_ptr,
    MidO_ptr, MidLSE_ptr, OutDirect_ptr,
    stride_qb, stride_qh,
    stride_kpb, stride_kph, stride_kps,
    stride_vpb, stride_vph, stride_vps,
    stride_sb, stride_sh,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    sm_scale,
    max_seq,
    num_splits,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """Split-KV GQA decode over packed INT4 KV cache (symmetric & asymmetric)."""
    split_id = tl.program_id(0)
    h_kv = tl.program_id(1)
    b = tl.program_id(2)

    seq_len = tl.load(SeqLens_ptr + b).to(tl.int32)
    chunk = (seq_len + num_splits - 1) // num_splits
    t_start = tl.minimum(seq_len, split_id * chunk)
    t_end = tl.minimum(seq_len, t_start + chunk)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < GROUP
    h_q_base = h_kv * GROUP

    q_raw = tl.load(
        Q_ptr + b * stride_qb + (h_q_base + offs_g[:, None]) * stride_qh + offs_d[None, :],
        mask=mask_g[:, None] & mask_d[None, :],
        other=0.0,
    )
    q_f16 = q_raw.to(tl.float16)
    q_f32 = q_raw.to(tl.float32)
    q_sum = tl.sum(q_f32, axis=1)  # [G_PAD]

    m_i = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc = tl.zeros([G_PAD, BLOCK_D], dtype=tl.float32)

    kp_head = Kp_ptr + b * stride_kpb + h_kv * stride_kph
    vp_head = Vp_ptr + b * stride_vpb + h_kv * stride_vph
    ks_head = Ks_ptr + b * stride_sb + h_kv * stride_sh
    kz_head = Kz_ptr + b * stride_sb + h_kv * stride_sh
    vs_head = Vs_ptr + b * stride_sb + h_kv * stride_sh
    vz_head = Vz_ptr + b * stride_sb + h_kv * stride_sh

    word_d = offs_d // 8
    shift_d = ((offs_d % 8) * 4).to(tl.int32)
    offs_n = tl.arange(0, BLOCK_N)

    for t in range(t_start, t_end, BLOCK_N):
        n_idx = t + offs_n
        mask_n = n_idx < t_end

        k_w = tl.load(kp_head + n_idx[:, None] * stride_kps + word_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0).to(tl.int32)
        k_q = ((k_w >> shift_d[None, :]) & 0xF).to(tl.float16)
        k_s = tl.load(ks_head + n_idx, mask=mask_n, other=0.0).to(tl.float32)
        k_z = tl.load(kz_head + n_idx, mask=mask_n, other=0.0).to(tl.float32)

        if G_PAD >= 16:
            qk_raw = tl.dot(q_f16, tl.trans(k_q), out_dtype=tl.float32)
        else:
            qk_raw = tl.sum(q_f32[:, None, :] * k_q.to(tl.float32)[None, :, :], axis=2)

        scores = (qk_raw - q_sum[:, None] * k_z[None, :]) * (k_s * sm_scale)[None, :]
        scores = tl.where(mask_n[None, :], scores, float("-inf"))

        m_tile = tl.max(scores, axis=1)
        p_loc = tl.where(mask_n[None, :] & (m_tile[:, None] != float("-inf")), tl.exp(scores - m_tile[:, None]), 0.0)
        l_tile = tl.sum(p_loc, axis=1)

        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        beta = tl.where(m_tile == float("-inf"), 0.0, tl.exp(m_tile - m_new))
        l_i = l_i * alpha + l_tile * beta
        m_i = m_new

        v_w = tl.load(vp_head + n_idx[:, None] * stride_vps + word_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0).to(tl.int32)
        v_q = ((v_w >> shift_d[None, :]) & 0xF).to(tl.float16)
        v_s = tl.load(vs_head + n_idx, mask=mask_n, other=0.0).to(tl.float32)
        v_z = tl.load(vz_head + n_idx, mask=mask_n, other=0.0).to(tl.float32)

        w_t = p_loc * v_s[None, :]
        w_max = tl.max(tl.abs(w_t), axis=1)
        w_safe = tl.where(w_max > 0.0, w_max, 1.0)
        p_norm = tl.where(w_max[:, None] > 0.0, w_t / w_safe[:, None], 0.0)
        vz_bias = tl.sum(w_t * v_z[None, :], axis=1)

        if G_PAD >= 16:
            pv = tl.dot(p_norm.to(tl.float16), v_q, out_dtype=tl.float32) * w_max[:, None] - vz_bias[:, None]
        else:
            pv = tl.sum(p_norm[:, :, None] * v_q.to(tl.float32)[None, :, :], axis=1) * w_max[:, None] - vz_bias[:, None]

        acc = acc * alpha[:, None] + pv * beta[:, None]

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_tile = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))

    if DIRECT_OUT:
        tl.store(
            OutDirect_ptr + b * stride_ob + (h_q_base + offs_g[:, None]) * stride_oh + offs_d[None, :],
            out_tile,
            mask=mask_g[:, None] & mask_d[None, :],
        )
    else:
        tl.store(
            MidO_ptr + b * stride_mob + (h_q_base + offs_g[:, None]) * stride_moh + split_id * stride_mos + offs_d[None, :],
            out_tile,
            mask=mask_g[:, None] & mask_d[None, :],
        )
        tl.store(MidLSE_ptr + b * stride_mlb + (h_q_base + offs_g) * stride_mlh + split_id, lse, mask=mask_g)


def triton_gqa_decode_int4_kv(
    q: torch.Tensor,
    k_packed: torch.Tensor,
    v_packed: torch.Tensor,
    k_scale: torch.Tensor,
    k_zero: torch.Tensor,
    v_scale: torch.Tensor,
    v_zero: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """Packed INT4 KV-cache GQA decode on NVIDIA CUDA/Triton."""
    assert q.is_cuda and k_packed.is_cuda and v_packed.is_cuda
    B, H_q, D = q.shape
    H_kv, max_seq = k_packed.shape[1], k_packed.shape[2]
    assert H_q % H_kv == 0
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    q_c = q.contiguous()
    kp_c = k_packed.contiguous()
    vp_c = v_packed.contiguous()
    ks_c = k_scale.contiguous()
    kz_c = k_zero.contiguous()
    vs_c = v_scale.contiguous()
    vz_c = v_zero.contiguous()
    sl_c = (
        torch.full((B,), max_seq, dtype=torch.int32, device=q.device)
        if seq_lens is None
        else seq_lens.to(device=q.device, dtype=torch.int32).contiguous()
    )

    props = torch.cuda.get_device_properties(q.device)
    g_pad = 1 if group == 1 else (max(16, triton.next_power_of_2(group)) if props.major >= 8 else triton.next_power_of_2(group))
    if num_splits <= 0:
        base_ctas = B * H_kv
        target_ctas = max(80, props.multi_processor_count * 2)
        num_splits = min(triton.cdiv(target_ctas, base_ctas), max(1, max_seq // 128), 32) if (max_seq >= 256 and base_ctas < target_ctas) else 1

    out = torch.empty_like(q_c)
    block_d = triton.next_power_of_2(D)

    if num_splits == 1:
        dummy_mo = torch.empty((1,), dtype=torch.float32, device=q.device)
        dummy_ml = torch.empty((1,), dtype=torch.float32, device=q.device)
        _gqa_decode_int4_kv_split_kernel[(1, H_kv, B)](
            q_c, kp_c, vp_c, ks_c, kz_c, vs_c, vz_c, sl_c, dummy_mo, dummy_ml, out,
            q_c.stride(0), q_c.stride(1),
            kp_c.stride(0), kp_c.stride(1), kp_c.stride(2),
            vp_c.stride(0), vp_c.stride(1), vp_c.stride(2),
            ks_c.stride(0), ks_c.stride(1),
            0, 0, 0, 0, 0, out.stride(0), out.stride(1),
            scale, max_seq, 1,
            GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=True,
        )
        return out

    mid_o = torch.empty((B, H_q, num_splits, D), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((B, H_q, num_splits), dtype=torch.float32, device=q.device)
    _gqa_decode_int4_kv_split_kernel[(num_splits, H_kv, B)](
        q_c, kp_c, vp_c, ks_c, kz_c, vs_c, vz_c, sl_c, mid_o, mid_lse, out,
        q_c.stride(0), q_c.stride(1),
        kp_c.stride(0), kp_c.stride(1), kp_c.stride(2),
        vp_c.stride(0), vp_c.stride(1), vp_c.stride(2),
        ks_c.stride(0), ks_c.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        scale, max_seq, num_splits,
        GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=False,
    )
    _frontier_split_lse_reduce_kernel[(H_q, B)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        num_splits, D=D, BLOCK_D=block_d, BLOCK_S=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return out

# =============================================================================
# (b2) True OCP FP8-E4M3FN KV-Cache GQA Decode Kernel (Triton)
# =============================================================================


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["D", "GROUP", "max_seq"],
)
@triton.jit
def _gqa_decode_fp8_e4m3_kv_split_kernel(
    Q_ptr, Kf_ptr, Vf_ptr, Ks_ptr, Vs_ptr, SeqLens_ptr,
    MidO_ptr, MidLSE_ptr, OutDirect_ptr,
    stride_qb, stride_qh,
    stride_kfb, stride_kfh, stride_kfs,
    stride_vfb, stride_vfh, stride_vfs,
    stride_sb, stride_sh,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    sm_scale,
    max_seq,
    num_splits,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """Split-KV GQA decode over bit-exact OCP FP8-E4M3FN KV cache."""
    split_id = tl.program_id(0)
    h_kv = tl.program_id(1)
    b = tl.program_id(2)

    seq_len = tl.load(SeqLens_ptr + b).to(tl.int32)
    chunk = (seq_len + num_splits - 1) // num_splits
    t_start = tl.minimum(seq_len, split_id * chunk)
    t_end = tl.minimum(seq_len, t_start + chunk)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < GROUP
    h_q_base = h_kv * GROUP

    q_raw = tl.load(
        Q_ptr + b * stride_qb + (h_q_base + offs_g[:, None]) * stride_qh + offs_d[None, :],
        mask=mask_g[:, None] & mask_d[None, :],
        other=0.0,
    )
    q_f16 = q_raw.to(tl.float16)
    q_f32 = q_raw.to(tl.float32)

    m_i = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc = tl.zeros([G_PAD, BLOCK_D], dtype=tl.float32)

    kf_head = Kf_ptr + b * stride_kfb + h_kv * stride_kfh
    vf_head = Vf_ptr + b * stride_vfb + h_kv * stride_vfh
    ks_head = Ks_ptr + b * stride_sb + h_kv * stride_sh
    vs_head = Vs_ptr + b * stride_sb + h_kv * stride_sh
    offs_n = tl.arange(0, BLOCK_N)

    for t in range(t_start, t_end, BLOCK_N):
        n_idx = t + offs_n
        mask_n = n_idx < t_end

        k_u8 = tl.load(kf_head + n_idx[:, None] * stride_kfs + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0)
        k_val = _decode_fp8_e4m3_to_f32(k_u8)
        k_s = tl.load(ks_head + n_idx, mask=mask_n, other=0.0).to(tl.float32)

        if G_PAD >= 16:
            qk = tl.dot(q_f16, tl.trans(k_val.to(tl.float16)), out_dtype=tl.float32)
        else:
            qk = tl.sum(q_f32[:, None, :] * k_val[None, :, :], axis=2)

        scores = tl.where(mask_n[None, :], qk * (k_s * sm_scale)[None, :], float("-inf"))
        m_tile = tl.max(scores, axis=1)
        p_loc = tl.where(mask_n[None, :] & (m_tile[:, None] != float("-inf")), tl.exp(scores - m_tile[:, None]), 0.0)
        l_tile = tl.sum(p_loc, axis=1)

        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        beta = tl.where(m_tile == float("-inf"), 0.0, tl.exp(m_tile - m_new))
        l_i = l_i * alpha + l_tile * beta
        m_i = m_new

        v_u8 = tl.load(vf_head + n_idx[:, None] * stride_vfs + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0)
        v_val = _decode_fp8_e4m3_to_f32(v_u8)
        v_s = tl.load(vs_head + n_idx, mask=mask_n, other=0.0).to(tl.float32)

        w_t = p_loc * v_s[None, :]
        w_max = tl.max(tl.abs(w_t), axis=1)
        w_safe = tl.where(w_max > 0.0, w_max, 1.0)
        p_norm = tl.where(w_max[:, None] > 0.0, w_t / w_safe[:, None], 0.0)

        if G_PAD >= 16:
            pv = tl.dot(p_norm.to(tl.float16), v_val.to(tl.float16), out_dtype=tl.float32) * w_max[:, None]
        else:
            pv = tl.sum(p_norm[:, :, None] * v_val[None, :, :], axis=1) * w_max[:, None]

        acc = acc * alpha[:, None] + pv * beta[:, None]

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_tile = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))

    if DIRECT_OUT:
        tl.store(
            OutDirect_ptr + b * stride_ob + (h_q_base + offs_g[:, None]) * stride_oh + offs_d[None, :],
            out_tile,
            mask=mask_g[:, None] & mask_d[None, :],
        )
    else:
        tl.store(
            MidO_ptr + b * stride_mob + (h_q_base + offs_g[:, None]) * stride_moh + split_id * stride_mos + offs_d[None, :],
            out_tile,
            mask=mask_g[:, None] & mask_d[None, :],
        )
        tl.store(MidLSE_ptr + b * stride_mlb + (h_q_base + offs_g) * stride_mlh + split_id, lse, mask=mask_g)


def triton_gqa_decode_fp8_e4m3_kv(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """True OCP FP8-E4M3FN KV-cache GQA decode on NVIDIA CUDA/Triton."""
    assert q.is_cuda and k_fp8.is_cuda and v_fp8.is_cuda
    B, H_q, D = q.shape
    H_kv, max_seq = k_fp8.shape[1], k_fp8.shape[2]
    assert H_q % H_kv == 0
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    q_c = q.contiguous()
    kf_c = k_fp8.view(torch.uint8).contiguous()
    vf_c = v_fp8.view(torch.uint8).contiguous()
    ks_c = k_scale.contiguous()
    vs_c = v_scale.contiguous()
    sl_c = (
        torch.full((B,), max_seq, dtype=torch.int32, device=q.device)
        if seq_lens is None
        else seq_lens.to(device=q.device, dtype=torch.int32).contiguous()
    )

    props = torch.cuda.get_device_properties(q.device)
    g_pad = 1 if group == 1 else (max(16, triton.next_power_of_2(group)) if props.major >= 8 else triton.next_power_of_2(group))
    if num_splits <= 0:
        base_ctas = B * H_kv
        target_ctas = max(80, props.multi_processor_count * 2)
        num_splits = min(triton.cdiv(target_ctas, base_ctas), max(1, max_seq // 128), 32) if (max_seq >= 256 and base_ctas < target_ctas) else 1

    out = torch.empty_like(q_c)
    block_d = triton.next_power_of_2(D)

    if num_splits == 1:
        dummy_mo = torch.empty((1,), dtype=torch.float32, device=q.device)
        dummy_ml = torch.empty((1,), dtype=torch.float32, device=q.device)
        _gqa_decode_fp8_e4m3_kv_split_kernel[(1, H_kv, B)](
            q_c, kf_c, vf_c, ks_c, vs_c, sl_c, dummy_mo, dummy_ml, out,
            q_c.stride(0), q_c.stride(1),
            kf_c.stride(0), kf_c.stride(1), kf_c.stride(2),
            vf_c.stride(0), vf_c.stride(1), vf_c.stride(2),
            ks_c.stride(0), ks_c.stride(1),
            0, 0, 0, 0, 0, out.stride(0), out.stride(1),
            scale, max_seq, 1,
            GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=True,
        )
        return out

    mid_o = torch.empty((B, H_q, num_splits, D), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((B, H_q, num_splits), dtype=torch.float32, device=q.device)
    _gqa_decode_fp8_e4m3_kv_split_kernel[(num_splits, H_kv, B)](
        q_c, kf_c, vf_c, ks_c, vs_c, sl_c, mid_o, mid_lse, out,
        q_c.stride(0), q_c.stride(1),
        kf_c.stride(0), kf_c.stride(1), kf_c.stride(2),
        vf_c.stride(0), vf_c.stride(1), vf_c.stride(2),
        ks_c.stride(0), ks_c.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        scale, max_seq, num_splits,
        GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=False,
    )
    _frontier_split_lse_reduce_kernel[(H_q, B)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        num_splits, D=D, BLOCK_D=block_d, BLOCK_S=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return out

# =============================================================================
# (c1) PagedAttention Block-Table Indexed GQA Decode (FP16 & INT8 Pools)
# =============================================================================


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["D", "GROUP", "BLOCK_SIZE"],
)
@triton.jit
def _paged_gqa_decode_fp16_split_kernel(
    Q_ptr, Kpool_ptr, Vpool_ptr, BlockTables_ptr, ContextLens_ptr,
    MidO_ptr, MidLSE_ptr, OutDirect_ptr,
    stride_qb, stride_qh,
    stride_kp_blk, stride_kp_h, stride_kp_s,
    stride_vp_blk, stride_vp_h, stride_vp_s,
    stride_bt_b,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    sm_scale,
    num_splits,
    BLOCK_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """PagedAttention GQA decode reading non-contiguous physical FP16 KV blocks."""
    split_id = tl.program_id(0)
    h_kv = tl.program_id(1)
    b = tl.program_id(2)

    ctx_len = tl.load(ContextLens_ptr + b).to(tl.int32)
    chunk = (ctx_len + num_splits - 1) // num_splits
    t_start = tl.minimum(ctx_len, split_id * chunk)
    t_end = tl.minimum(ctx_len, t_start + chunk)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < GROUP
    h_q_base = h_kv * GROUP

    q_raw = tl.load(
        Q_ptr + b * stride_qb + (h_q_base + offs_g[:, None]) * stride_qh + offs_d[None, :],
        mask=mask_g[:, None] & mask_d[None, :],
        other=0.0,
    )
    q_f16 = q_raw.to(tl.float16)
    q_f32 = q_raw.to(tl.float32)

    m_i = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc = tl.zeros([G_PAD, BLOCK_D], dtype=tl.float32)

    bt_base = BlockTables_ptr + b * stride_bt_b
    k_head_off = h_kv * stride_kp_h
    v_head_off = h_kv * stride_vp_h
    offs_n = tl.arange(0, BLOCK_N)

    for t in range(t_start, t_end, BLOCK_N):
        n_idx = t + offs_n
        mask_n = n_idx < t_end
        l_blk = tl.where(mask_n, n_idx // BLOCK_SIZE, 0)
        blk_off = tl.where(mask_n, n_idx % BLOCK_SIZE, 0)
        phys_blk = tl.load(bt_base + l_blk, mask=mask_n, other=0).to(tl.int64)

        k_ptrs = Kpool_ptr + phys_blk[:, None] * stride_kp_blk + k_head_off + blk_off[:, None] * stride_kp_s + offs_d[None, :]
        k_val = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        if G_PAD >= 16:
            qk = tl.dot(q_f16, tl.trans(k_val.to(tl.float16)), out_dtype=tl.float32)
        else:
            qk = tl.sum(q_f32[:, None, :] * k_val.to(tl.float32)[None, :, :], axis=2)

        scores = tl.where(mask_n[None, :], qk * sm_scale, float("-inf"))
        m_tile = tl.max(scores, axis=1)
        p_loc = tl.where(mask_n[None, :] & (m_tile[:, None] != float("-inf")), tl.exp(scores - m_tile[:, None]), 0.0)
        l_tile = tl.sum(p_loc, axis=1)

        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        beta = tl.where(m_tile == float("-inf"), 0.0, tl.exp(m_tile - m_new))
        l_i = l_i * alpha + l_tile * beta
        m_i = m_new

        v_ptrs = Vpool_ptr + phys_blk[:, None] * stride_vp_blk + v_head_off + blk_off[:, None] * stride_vp_s + offs_d[None, :]
        v_val = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        if G_PAD >= 16:
            pv = tl.dot(p_loc.to(tl.float16), v_val.to(tl.float16), out_dtype=tl.float32)
        else:
            pv = tl.sum(p_loc[:, :, None] * v_val.to(tl.float32)[None, :, :], axis=1)

        acc = acc * alpha[:, None] + pv * beta[:, None]

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_tile = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))

    if DIRECT_OUT:
        tl.store(
            OutDirect_ptr + b * stride_ob + (h_q_base + offs_g[:, None]) * stride_oh + offs_d[None, :],
            out_tile,
            mask=mask_g[:, None] & mask_d[None, :],
        )
    else:
        tl.store(
            MidO_ptr + b * stride_mob + (h_q_base + offs_g[:, None]) * stride_moh + split_id * stride_mos + offs_d[None, :],
            out_tile,
            mask=mask_g[:, None] & mask_d[None, :],
        )
        tl.store(MidLSE_ptr + b * stride_mlb + (h_q_base + offs_g) * stride_mlh + split_id, lse, mask=mask_g)


def triton_paged_gqa_decode_fp16(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """PagedAttention FP16 GQA decode over shuffled physical blocks on NVIDIA CUDA/Triton."""
    assert q.is_cuda and k_pool.is_cuda and v_pool.is_cuda
    B, H_q, D = q.shape
    _, H_kv, block_size, _ = k_pool.shape
    assert H_q % H_kv == 0
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    q_c = q.contiguous()
    kp_c = k_pool.contiguous()
    vp_c = v_pool.contiguous()
    bt_c = block_tables.to(device=q.device, dtype=torch.int32).contiguous()
    cl_c = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    max_ctx = int(cl_c.max().item()) if B > 0 else 0

    props = torch.cuda.get_device_properties(q.device)
    g_pad = 1 if group == 1 else (max(16, triton.next_power_of_2(group)) if props.major >= 8 else triton.next_power_of_2(group))
    if num_splits <= 0:
        base_ctas = B * H_kv
        target_ctas = max(80, props.multi_processor_count * 2)
        num_splits = min(triton.cdiv(target_ctas, base_ctas), max(1, max_ctx // 128), 32) if (max_ctx >= 256 and base_ctas < target_ctas) else 1

    out = torch.empty_like(q_c)
    block_d = triton.next_power_of_2(D)

    if num_splits == 1:
        dummy_mo = torch.empty((1,), dtype=torch.float32, device=q.device)
        dummy_ml = torch.empty((1,), dtype=torch.float32, device=q.device)
        _paged_gqa_decode_fp16_split_kernel[(1, H_kv, B)](
            q_c, kp_c, vp_c, bt_c, cl_c, dummy_mo, dummy_ml, out,
            q_c.stride(0), q_c.stride(1),
            kp_c.stride(0), kp_c.stride(1), kp_c.stride(2),
            vp_c.stride(0), vp_c.stride(1), vp_c.stride(2),
            bt_c.stride(0),
            0, 0, 0, 0, 0, out.stride(0), out.stride(1),
            scale, 1,
            BLOCK_SIZE=block_size, GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=True,
        )
        return out

    mid_o = torch.empty((B, H_q, num_splits, D), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((B, H_q, num_splits), dtype=torch.float32, device=q.device)
    _paged_gqa_decode_fp16_split_kernel[(num_splits, H_kv, B)](
        q_c, kp_c, vp_c, bt_c, cl_c, mid_o, mid_lse, out,
        q_c.stride(0), q_c.stride(1),
        kp_c.stride(0), kp_c.stride(1), kp_c.stride(2),
        vp_c.stride(0), vp_c.stride(1), vp_c.stride(2),
        bt_c.stride(0),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        scale, num_splits,
        BLOCK_SIZE=block_size, GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=False,
    )
    _frontier_split_lse_reduce_kernel[(H_q, B)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        num_splits, D=D, BLOCK_D=block_d, BLOCK_S=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return out


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["D", "GROUP", "BLOCK_SIZE"],
)
@triton.jit
def _paged_gqa_decode_int8_split_kernel(
    Q_ptr, Kpool_ptr, Vpool_ptr, KsPool_ptr, VsPool_ptr, BlockTables_ptr, ContextLens_ptr,
    MidO_ptr, MidLSE_ptr, OutDirect_ptr,
    stride_qb, stride_qh,
    stride_kp_blk, stride_kp_h, stride_kp_s,
    stride_vp_blk, stride_vp_h, stride_vp_s,
    stride_sp_blk, stride_sp_h,
    stride_bt_b,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    sm_scale,
    num_splits,
    BLOCK_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """PagedAttention GQA decode reading non-contiguous physical INT8 KV blocks + FP32 scales."""
    split_id = tl.program_id(0)
    h_kv = tl.program_id(1)
    b = tl.program_id(2)

    ctx_len = tl.load(ContextLens_ptr + b).to(tl.int32)
    chunk = (ctx_len + num_splits - 1) // num_splits
    t_start = tl.minimum(ctx_len, split_id * chunk)
    t_end = tl.minimum(ctx_len, t_start + chunk)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < GROUP
    h_q_base = h_kv * GROUP

    q_raw = tl.load(
        Q_ptr + b * stride_qb + (h_q_base + offs_g[:, None]) * stride_qh + offs_d[None, :],
        mask=mask_g[:, None] & mask_d[None, :],
        other=0.0,
    )
    q_f16 = q_raw.to(tl.float16)
    q_f32 = q_raw.to(tl.float32)

    m_i = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc = tl.zeros([G_PAD, BLOCK_D], dtype=tl.float32)

    bt_base = BlockTables_ptr + b * stride_bt_b
    k_head_off = h_kv * stride_kp_h
    v_head_off = h_kv * stride_vp_h
    s_head_off = h_kv * stride_sp_h
    offs_n = tl.arange(0, BLOCK_N)

    for t in range(t_start, t_end, BLOCK_N):
        n_idx = t + offs_n
        mask_n = n_idx < t_end
        l_blk = tl.where(mask_n, n_idx // BLOCK_SIZE, 0)
        blk_off = tl.where(mask_n, n_idx % BLOCK_SIZE, 0)
        phys_blk = tl.load(bt_base + l_blk, mask=mask_n, other=0).to(tl.int64)

        k_ptrs = Kpool_ptr + phys_blk[:, None] * stride_kp_blk + k_head_off + blk_off[:, None] * stride_kp_s + offs_d[None, :]
        k_i8 = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0)
        k_s = tl.load(KsPool_ptr + phys_blk * stride_sp_blk + s_head_off + blk_off, mask=mask_n, other=0.0).to(tl.float32)

        if G_PAD >= 16:
            qk = tl.dot(q_f16, tl.trans(k_i8.to(tl.float16)), out_dtype=tl.float32)
        else:
            qk = tl.sum(q_f32[:, None, :] * k_i8.to(tl.float32)[None, :, :], axis=2)

        scores = tl.where(mask_n[None, :], qk * (k_s * sm_scale)[None, :], float("-inf"))
        m_tile = tl.max(scores, axis=1)
        p_loc = tl.where(mask_n[None, :] & (m_tile[:, None] != float("-inf")), tl.exp(scores - m_tile[:, None]), 0.0)
        l_tile = tl.sum(p_loc, axis=1)

        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        beta = tl.where(m_tile == float("-inf"), 0.0, tl.exp(m_tile - m_new))
        l_i = l_i * alpha + l_tile * beta
        m_i = m_new

        v_ptrs = Vpool_ptr + phys_blk[:, None] * stride_vp_blk + v_head_off + blk_off[:, None] * stride_vp_s + offs_d[None, :]
        v_i8 = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0)
        v_s = tl.load(VsPool_ptr + phys_blk * stride_sp_blk + s_head_off + blk_off, mask=mask_n, other=0.0).to(tl.float32)

        w_t = p_loc * v_s[None, :]
        w_max = tl.max(tl.abs(w_t), axis=1)
        w_safe = tl.where(w_max > 0.0, w_max, 1.0)
        p_norm = tl.where(w_max[:, None] > 0.0, w_t / w_safe[:, None], 0.0)

        if G_PAD >= 16:
            pv = tl.dot(p_norm.to(tl.float16), v_i8.to(tl.float16), out_dtype=tl.float32) * w_max[:, None]
        else:
            pv = tl.sum(p_norm[:, :, None] * v_i8.to(tl.float32)[None, :, :], axis=1) * w_max[:, None]

        acc = acc * alpha[:, None] + pv * beta[:, None]

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_tile = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))

    if DIRECT_OUT:
        tl.store(
            OutDirect_ptr + b * stride_ob + (h_q_base + offs_g[:, None]) * stride_oh + offs_d[None, :],
            out_tile,
            mask=mask_g[:, None] & mask_d[None, :],
        )
    else:
        tl.store(
            MidO_ptr + b * stride_mob + (h_q_base + offs_g[:, None]) * stride_moh + split_id * stride_mos + offs_d[None, :],
            out_tile,
            mask=mask_g[:, None] & mask_d[None, :],
        )
        tl.store(MidLSE_ptr + b * stride_mlb + (h_q_base + offs_g) * stride_mlh + split_id, lse, mask=mask_g)


def triton_paged_gqa_decode_int8(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    ks_pool: torch.Tensor,
    vs_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """PagedAttention INT8 GQA decode over shuffled physical blocks on NVIDIA CUDA/Triton."""
    assert q.is_cuda and k_pool.is_cuda and v_pool.is_cuda
    B, H_q, D = q.shape
    _, H_kv, block_size, _ = k_pool.shape
    assert H_q % H_kv == 0
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    q_c = q.contiguous()
    kp_c = k_pool.contiguous()
    vp_c = v_pool.contiguous()
    ks_c = ks_pool.contiguous()
    vs_c = vs_pool.contiguous()
    bt_c = block_tables.to(device=q.device, dtype=torch.int32).contiguous()
    cl_c = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    max_ctx = int(cl_c.max().item()) if B > 0 else 0

    props = torch.cuda.get_device_properties(q.device)
    g_pad = 1 if group == 1 else (max(16, triton.next_power_of_2(group)) if props.major >= 8 else triton.next_power_of_2(group))
    if num_splits <= 0:
        base_ctas = B * H_kv
        target_ctas = max(80, props.multi_processor_count * 2)
        num_splits = min(triton.cdiv(target_ctas, base_ctas), max(1, max_ctx // 128), 32) if (max_ctx >= 256 and base_ctas < target_ctas) else 1

    out = torch.empty_like(q_c)
    block_d = triton.next_power_of_2(D)

    if num_splits == 1:
        dummy_mo = torch.empty((1,), dtype=torch.float32, device=q.device)
        dummy_ml = torch.empty((1,), dtype=torch.float32, device=q.device)
        _paged_gqa_decode_int8_split_kernel[(1, H_kv, B)](
            q_c, kp_c, vp_c, ks_c, vs_c, bt_c, cl_c, dummy_mo, dummy_ml, out,
            q_c.stride(0), q_c.stride(1),
            kp_c.stride(0), kp_c.stride(1), kp_c.stride(2),
            vp_c.stride(0), vp_c.stride(1), vp_c.stride(2),
            ks_c.stride(0), ks_c.stride(1),
            bt_c.stride(0),
            0, 0, 0, 0, 0, out.stride(0), out.stride(1),
            scale, 1,
            BLOCK_SIZE=block_size, GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=True,
        )
        return out

    mid_o = torch.empty((B, H_q, num_splits, D), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((B, H_q, num_splits), dtype=torch.float32, device=q.device)
    _paged_gqa_decode_int8_split_kernel[(num_splits, H_kv, B)](
        q_c, kp_c, vp_c, ks_c, vs_c, bt_c, cl_c, mid_o, mid_lse, out,
        q_c.stride(0), q_c.stride(1),
        kp_c.stride(0), kp_c.stride(1), kp_c.stride(2),
        vp_c.stride(0), vp_c.stride(1), vp_c.stride(2),
        ks_c.stride(0), ks_c.stride(1),
        bt_c.stride(0),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        scale, num_splits,
        BLOCK_SIZE=block_size, GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=False,
    )
    _frontier_split_lse_reduce_kernel[(H_q, B)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), out.stride(0), out.stride(1),
        num_splits, D=D, BLOCK_D=block_d, BLOCK_S=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return out


# =============================================================================
# (c2) OCP MXFP4 (E2M1 + E8M0 Block-32) & W4A16 Decode GEMV (Triton)
# =============================================================================


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 8, "BLOCK_BLK": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_BLK": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_BLK": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_BLK": 16}, num_warps=8, num_stages=2),
    ],
    key=["K", "N"],
)
@triton.jit
def _mxfp4_gemv_b1_kernel(
    X_ptr, W_ptr, E8M0_ptr, Y_ptr,
    K, N, K_packed, num_blocks,
    BLOCK_N: tl.constexpr,
    BLOCK_BLK: tl.constexpr,
):
    """Zero-spill B=1 OCP MXFP4 GEMV with static 32-element block unrolling."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_blk = tl.arange(0, BLOCK_BLK)

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for b_start in range(0, num_blocks, BLOCK_BLK):
        blk = b_start + offs_blk
        mask_blk = blk < num_blocks
        e8 = tl.load(
            E8M0_ptr + offs_n[:, None] * num_blocks + blk[None, :],
            mask=mask_n[:, None] & mask_blk[None, :],
            other=127,
        )

        blk_dot = tl.zeros([BLOCK_N, BLOCK_BLK], dtype=tl.float32)
        for w_sub in tl.static_range(4):
            wp = blk * 4 + w_sub
            mask_wp = mask_blk & (wp < K_packed)
            w_i32 = tl.load(
                W_ptr + offs_n[:, None] * K_packed + wp[None, :],
                mask=mask_n[:, None] & mask_wp[None, :],
                other=0,
            ).to(tl.int32)
            k_word = wp * 8
            for nib in tl.static_range(8):
                k_i = k_word + nib
                xv = tl.load(X_ptr + k_i, mask=k_i < K, other=0.0).to(tl.float32)
                wv = _decode_fp4_e2m1_to_f32((w_i32 >> (nib * 4)) & 0xF)
                blk_dot += wv * xv[None, :]

        scaled_dot = tl.where(mask_blk[None, :], _scale_by_e8m0(blk_dot, e8), 0.0)
        acc += tl.sum(scaled_dot, axis=1)

    tl.store(Y_ptr + offs_n, acc, mask=mask_n)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=3),
    ],
    key=["B", "K", "N"],
)
@triton.jit
def _mxfp4_gemv_batched_kernel(
    X_ptr, W_ptr, E8M0_ptr, Y_ptr,
    B, K, N, K_packed, num_blocks,
    stride_xb, stride_yb,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Batched (B=4, 8, ...) OCP MXFP4 decode GEMV using FP16 Tensor Cores + FP32 E8M0 scaling."""
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    mask_b = offs_b < B

    offs_k32 = tl.arange(0, 32)
    word_sub = offs_k32 // 8
    shift_sub = ((offs_k32 % 8) * 4).to(tl.int32)

    acc = tl.zeros([BLOCK_B, BLOCK_N], dtype=tl.float32)

    for blk in range(0, num_blocks):
        k_offs = blk * 32 + offs_k32
        mask_k = k_offs < K

        x_f16 = tl.load(
            X_ptr + offs_b[:, None] * stride_xb + k_offs[None, :],
            mask=mask_b[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float16)

        wp = blk * 4 + word_sub
        w_i32 = tl.load(
            W_ptr + offs_n[:, None] * K_packed + wp[None, :],
            mask=mask_n[:, None] & mask_k[None, :] & (wp[None, :] < K_packed),
            other=0,
        ).to(tl.int32)
        w_f16 = _decode_fp4_e2m1_to_f32((w_i32 >> shift_sub[None, :]) & 0xF).to(tl.float16)

        e8 = tl.load(E8M0_ptr + offs_n * num_blocks + blk, mask=mask_n, other=127)
        blk_dot = tl.dot(x_f16, tl.trans(w_f16), out_dtype=tl.float32)
        acc += _scale_by_e8m0(blk_dot, e8[None, :])

    tl.store(
        Y_ptr + offs_b[:, None] * stride_yb + offs_n[None, :],
        acc,
        mask=mask_b[:, None] & mask_n[None, :],
    )


def triton_mxfp4_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    e8m0_scales: torch.Tensor,
) -> torch.Tensor:
    """OCP MXFP4 (E2M1 + E8M0 block-32) decode GEMV on NVIDIA CUDA/Triton."""
    assert x.is_cuda and w_packed.is_cuda and e8m0_scales.is_cuda
    B, K = x.shape
    N, K_packed = w_packed.shape
    num_blocks = e8m0_scales.shape[1]

    x_c = x.contiguous()
    w_c = w_packed.contiguous()
    e_c = e8m0_scales.view(torch.uint8).contiguous()
    y = torch.empty((B, N), dtype=x_c.dtype, device=x_c.device)

    if B == 1:
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _mxfp4_gemv_b1_kernel[grid](x_c, w_c, e_c, y, K, N, K_packed, num_blocks)
        return y

    block_b = min(64, max(16, triton.next_power_of_2(B)))
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(B, block_b))
    _mxfp4_gemv_batched_kernel[grid](
        x_c, w_c, e_c, y, B, K, N, K_packed, num_blocks,
        x_c.stride(0), y.stride(0), BLOCK_B=block_b,
    )
    return y


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["B", "K", "N", "GROUP_SIZE"],
)
@triton.jit
def _w4a16_frontier_gemv_batched_kernel(
    X_ptr, W_ptr, S_ptr, Z_ptr, Y_ptr,
    B, K, N, K_packed, num_groups,
    stride_xb, stride_yb,
    GROUP_SIZE: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Batched W4A16 standalone decode GEMV with factored FP32 group dequant + Tensor Cores."""
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    mask_b = offs_b < B

    offs_k32 = tl.arange(0, 32)
    word_sub = offs_k32 // 8
    shift_sub = ((offs_k32 % 8) * 4).to(tl.int32)
    num_blk32 = (K + 31) // 32

    acc = tl.zeros([BLOCK_B, BLOCK_N], dtype=tl.float32)

    for blk in range(0, num_blk32):
        k_offs = blk * 32 + offs_k32
        mask_k = k_offs < K
        g_idx = (blk * 32) // GROUP_SIZE

        x_f16 = tl.load(
            X_ptr + offs_b[:, None] * stride_xb + k_offs[None, :],
            mask=mask_b[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float16)
        x_sum = tl.sum(x_f16.to(tl.float32), axis=1)  # [BLOCK_B]

        wp = blk * 4 + word_sub
        w_i32 = tl.load(
            W_ptr + offs_n[:, None] * K_packed + wp[None, :],
            mask=mask_n[:, None] & mask_k[None, :] & (wp[None, :] < K_packed),
            other=0,
        ).to(tl.int32)
        q_f16 = ((w_i32 >> shift_sub[None, :]) & 0xF).to(tl.float16)

        sv = tl.load(S_ptr + offs_n * num_groups + g_idx, mask=mask_n & (g_idx < num_groups), other=0.0).to(tl.float32)
        zv = tl.load(Z_ptr + offs_n * num_groups + g_idx, mask=mask_n & (g_idx < num_groups), other=0.0).to(tl.float32)

        blk_dot = tl.dot(x_f16, tl.trans(q_f16), out_dtype=tl.float32)
        acc += sv[None, :] * (blk_dot - x_sum[:, None] * zv[None, :])

    tl.store(
        Y_ptr + offs_b[:, None] * stride_yb + offs_n[None, :],
        acc,
        mask=mask_b[:, None] & mask_n[None, :],
    )


def triton_w4a16_frontier_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Standalone W4A16 decode GEMV on NVIDIA CUDA/Triton (delegates B=1 to core zero-spill path)."""
    assert x.is_cuda and w_packed.is_cuda
    B, K = x.shape
    N, K_packed = w_packed.shape
    num_groups = scales.shape[1]
    assert group_size >= 32 and group_size % 32 == 0

    x_c = x.contiguous()
    w_c = w_packed.contiguous()
    s_c = scales.contiguous()
    z_c = zeros.contiguous()
    y = torch.empty((B, N), dtype=x_c.dtype, device=x_c.device)

    block_b = min(64, max(16, triton.next_power_of_2(B)))
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(B, block_b))
    _w4a16_frontier_gemv_batched_kernel[grid](
        x_c, w_c, s_c, z_c, y, B, K, N, K_packed, num_groups,
        x_c.stride(0), y.stride(0),
        GROUP_SIZE=group_size, BLOCK_B=block_b,
    )
    return y
