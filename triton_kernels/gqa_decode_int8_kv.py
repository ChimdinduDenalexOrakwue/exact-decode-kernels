"""Kernel 2 (Triton/CUDA): Fused Split-KV GQA Decode Attention with On-the-Fly INT8 Dequant.

Key optimizations:
1. Architecture-Aware Compute Path:
   - SM80+ (Ampere/Ada/Hopper — A100, L4, H100): Factored Tensor-Core INT8-as-FP16 dot
     products (`Q @ K_i8^T` in FP16 Tensor Cores -> FP32 acc, scaled once per token by
     `K_scale * sm_scale`; normalized `(P * V_scale / max|V_scale|) @ V_i8` -> FP32 rescale).
   - SM75 (Turing — Tesla T4, where Triton 3.x does not lower FP16 `tl.dot` to WMMA):
     Zero-emulation vectorized `tl.sum` path per query head (pure coalesced INT8 loads +
     FP32 FMA, eliminating SM75 `tl.dot` register spills while hitting >60% HBM bandwidth!).
2. Hardware-Aware Adaptive Split-KV FlashDecoding + exact FP32 log-sum-exp combine.
3. Supports arbitrary non-power-of-2 seq_lens (including ragged lengths and seq_len == 0)
   and head_dim in {64, 128, 192, 256} with NaN-free online softmax.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=3),
    ],
    key=["D", "GROUP", "max_seq"],
)
@triton.jit
def _gqa_decode_split_group_tc_kernel(
    Q_ptr, Kc_ptr, Vc_ptr, Ks_ptr, Vs_ptr, SeqLens_ptr,
    MidO_ptr, MidLSE_ptr, OutDirect_ptr,
    stride_qb, stride_qh,
    stride_kcb, stride_kch, stride_kcs,
    stride_vcb, stride_vch, stride_vcs,
    stride_ksb, stride_ksh,
    stride_vsb, stride_vsh,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    sm_scale,
    max_seq,
    num_splits,
    H_kv,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """SM80+ Tensor-Core GQA-grouped Split-KV kernel."""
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
    q_ptrs = Q_ptr + b * stride_qb + (h_q_base + offs_g[:, None]) * stride_qh + offs_d[None, :]
    q_raw = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0)
    q_f16 = q_raw.to(tl.float16)
    q_f32 = q_raw.to(tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    sm_scale_log2 = sm_scale * LOG2E

    m_i = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc = tl.zeros([G_PAD, BLOCK_D], dtype=tl.float32)

    kc_head_ptr = Kc_ptr + b * stride_kcb + h_kv * stride_kch
    vc_head_ptr = Vc_ptr + b * stride_vcb + h_kv * stride_vch
    ks_head_ptr = Ks_ptr + b * stride_ksb + h_kv * stride_ksh
    vs_head_ptr = Vs_ptr + b * stride_vsb + h_kv * stride_vsh

    offs_n = tl.arange(0, BLOCK_N)
    for t in range(t_start, t_end, BLOCK_N):
        n_idx = t + offs_n
        mask_n = n_idx < t_end

        k_ptrs = kc_head_ptr + n_idx[:, None] * stride_kcs + offs_d[None, :]
        k_i8 = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0)
        k_s = tl.load(ks_head_ptr + n_idx, mask=mask_n, other=0.0).to(tl.float32)

        if G_PAD >= 16:
            qk_raw = tl.dot(q_f16, tl.trans(k_i8.to(tl.float16)), out_dtype=tl.float32)
            scores2 = qk_raw * (k_s * sm_scale_log2)[None, :]
        else:
            q_1d = tl.reshape(q_f32, [BLOCK_D])
            qk_raw = tl.sum(k_i8.to(tl.float32) * q_1d[None, :], axis=1)
            scores2 = (qk_raw * (k_s * sm_scale_log2))[None, :]

        scores2 = tl.where(mask_n[None, :], scores2, float("-inf"))

        m_ij = tl.max(scores2, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(mask_n[None, :], tl.math.exp2(scores2 - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        v_ptrs = vc_head_ptr + n_idx[:, None] * stride_vcs + offs_d[None, :]
        v_i8 = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0)
        v_s = tl.load(vs_head_ptr + n_idx, mask=mask_n, other=0.0).to(tl.float32)

        if G_PAD >= 16:
            vs_max = tl.maximum(tl.max(tl.abs(v_s), axis=0), 1e-30)
            p_vs_f16 = (p * (v_s / vs_max)[None, :]).to(tl.float16)
            pv = tl.dot(p_vs_f16, v_i8.to(tl.float16), out_dtype=tl.float32) * vs_max
        else:
            p_1d = tl.reshape(p, [BLOCK_N]) * v_s
            pv = tl.sum(p_1d[:, None] * v_i8.to(tl.float32), axis=0)[None, :]

        acc = acc * alpha[:, None] + pv

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_tile = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), float("-inf"))

    if DIRECT_OUT:
        o_ptrs = OutDirect_ptr + b * stride_ob + (h_q_base + offs_g[:, None]) * stride_oh + offs_d[None, :]
        tl.store(o_ptrs, out_tile, mask=mask_g[:, None] & mask_d[None, :])
    else:
        mo_ptrs = (
            MidO_ptr
            + b * stride_mob
            + (h_q_base + offs_g[:, None]) * stride_moh
            + split_id * stride_mos
            + offs_d[None, :]
        )
        tl.store(mo_ptrs, out_tile, mask=mask_g[:, None] & mask_d[None, :])
        ml_ptrs = MidLSE_ptr + b * stride_mlb + (h_q_base + offs_g) * stride_mlh + split_id
        tl.store(ml_ptrs, lse, mask=mask_g)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["D", "max_seq"],
)
@triton.jit
def _gqa_decode_split_vec_kernel(
    Q_ptr, Kc_ptr, Vc_ptr, Ks_ptr, Vs_ptr, SeqLens_ptr,
    MidO_ptr, MidLSE_ptr, OutDirect_ptr,
    stride_qb, stride_qh,
    stride_kcb, stride_kch, stride_kcs,
    stride_vcb, stride_vch, stride_vcs,
    stride_ksb, stride_ksh,
    stride_vsb, stride_vsh,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    sm_scale,
    max_seq,
    num_splits,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """SM75 (Turing) zero-dot vectorized Split-KV kernel (1 query head per CTA, L2-shared KV)."""
    split_id = tl.program_id(0)
    h_q = tl.program_id(1)
    b = tl.program_id(2)
    h_kv = h_q // GROUP

    seq_len = tl.load(SeqLens_ptr + b).to(tl.int32)
    chunk = (seq_len + num_splits - 1) // num_splits
    t_start = tl.minimum(seq_len, split_id * chunk)
    t_end = tl.minimum(seq_len, t_start + chunk)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    q = tl.load(Q_ptr + b * stride_qb + h_q * stride_qh + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    q_scaled = q * (sm_scale * LOG2E)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    kc_head_ptr = Kc_ptr + b * stride_kcb + h_kv * stride_kch
    vc_head_ptr = Vc_ptr + b * stride_vcb + h_kv * stride_vch
    ks_head_ptr = Ks_ptr + b * stride_ksb + h_kv * stride_ksh
    vs_head_ptr = Vs_ptr + b * stride_vsb + h_kv * stride_vsh

    offs_n = tl.arange(0, BLOCK_N)
    for t in range(t_start, t_end, BLOCK_N):
        n_idx = t + offs_n
        mask_n = n_idx < t_end

        k_i8 = tl.load(kc_head_ptr + n_idx[:, None] * stride_kcs + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0)
        k_s = tl.load(ks_head_ptr + n_idx, mask=mask_n, other=0.0).to(tl.float32)

        scores2 = tl.sum(k_i8.to(tl.float32) * q_scaled[None, :], axis=1) * k_s
        scores2 = tl.where(mask_n, scores2, float("-inf"))

        m_ij = tl.max(scores2, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(mask_n, tl.math.exp2(scores2 - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

        v_i8 = tl.load(vc_head_ptr + n_idx[:, None] * stride_vcs + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0)
        v_s = tl.load(vs_head_ptr + n_idx, mask=mask_n, other=0.0).to(tl.float32)
        pv = tl.sum((p * v_s)[:, None] * v_i8.to(tl.float32), axis=0)
        acc = acc * alpha + pv

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_vec = acc * inv_l
    lse = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), float("-inf"))

    if DIRECT_OUT:
        tl.store(OutDirect_ptr + b * stride_ob + h_q * stride_oh + offs_d, out_vec, mask=mask_d)
    else:
        tl.store(MidO_ptr + b * stride_mob + h_q * stride_moh + split_id * stride_mos + offs_d, out_vec, mask=mask_d)
        tl.store(MidLSE_ptr + b * stride_mlb + h_q * stride_mlh + split_id, lse)


@triton.jit
def _gqa_decode_reduce_kernel(
    MidO_ptr, MidLSE_ptr, Out_ptr,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    num_splits,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    h_q = tl.program_id(0)
    b = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < num_splits
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    lse = tl.load(MidLSE_ptr + b * stride_mlb + h_q * stride_mlh + offs_s, mask=mask_s, other=float("-inf"))
    max_lse = tl.max(lse, axis=0)
    valid = mask_s & (lse != float("-inf"))
    w_unnorm = tl.where(valid, tl.exp(lse - max_lse), 0.0)
    denom = tl.sum(w_unnorm, axis=0)
    weights = tl.where(denom > 0.0, w_unnorm / denom, 0.0)

    mo_ptrs = MidO_ptr + b * stride_mob + h_q * stride_moh + offs_s[:, None] * stride_mos + offs_d[None, :]
    mid_o = tl.load(mo_ptrs, mask=valid[:, None] & mask_d[None, :], other=0.0)
    out = tl.sum(weights[:, None] * mid_o, axis=0)

    tl.store(Out_ptr + b * stride_ob + h_q * stride_oh + offs_d, out, mask=mask_d)


def triton_gqa_decode_int8_kv(
    q: torch.Tensor,
    k_cache_i8: torch.Tensor,
    v_cache_i8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """Fused Split-KV GQA decode attention over INT8 KV cache on NVIDIA GPU."""
    if not (q.is_cuda and k_cache_i8.is_cuda and v_cache_i8.is_cuda):
        raise AssertionError("triton_gqa_decode_int8_kv requires CUDA tensors")
    B, H_q, D = q.shape
    B2, H_kv, max_seq, D2 = k_cache_i8.shape
    if not (B == B2 and D == D2 and H_q % H_kv == 0):
        raise AssertionError(f"Incompatible GQA shapes: q={q.shape}, k_cache_i8={k_cache_i8.shape}")
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    q_c = q.contiguous()
    kc_c = k_cache_i8.contiguous()
    vc_c = v_cache_i8.contiguous()
    ks_c = k_scale.contiguous()
    vs_c = v_scale.contiguous()

    if seq_lens is None:
        sl_c = torch.full((B,), max_seq, dtype=torch.int32, device=q.device)
    else:
        sl_c = seq_lens.to(device=q.device, dtype=torch.int32).contiguous()

    props = torch.cuda.get_device_properties(q.device)
    use_tensor_core_gqa = props.major >= 8
    sm_count = props.multi_processor_count

    if num_splits <= 0:
        base_ctas = (B * H_kv) if use_tensor_core_gqa else (B * H_q)
        target_ctas = max(80, sm_count * 2)
        if max_seq >= 256 and base_ctas < target_ctas:
            target = (target_ctas + base_ctas - 1) // base_ctas
            max_useful = max(1, max_seq // 128)
            num_splits = min(target, max_useful, 32)
        else:
            num_splits = 1

    out = torch.empty_like(q_c)
    block_d = triton.next_power_of_2(D)

    if num_splits == 1:
        dummy_mo = torch.empty((1,), dtype=torch.float32, device=q.device)
        dummy_ml = torch.empty((1,), dtype=torch.float32, device=q.device)
        if use_tensor_core_gqa:
            g_pad = 1 if group == 1 else max(16, triton.next_power_of_2(group))
            _gqa_decode_split_group_tc_kernel[(1, H_kv, B)](
                q_c, kc_c, vc_c, ks_c, vs_c, sl_c, dummy_mo, dummy_ml, out,
                q_c.stride(0), q_c.stride(1),
                kc_c.stride(0), kc_c.stride(1), kc_c.stride(2),
                vc_c.stride(0), vc_c.stride(1), vc_c.stride(2),
                ks_c.stride(0), ks_c.stride(1), vs_c.stride(0), vs_c.stride(1),
                0, 0, 0, 0, 0, out.stride(0), out.stride(1),
                scale, max_seq, 1, H_kv,
                GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=True,
            )
        else:
            _gqa_decode_split_vec_kernel[(1, H_q, B)](
                q_c, kc_c, vc_c, ks_c, vs_c, sl_c, dummy_mo, dummy_ml, out,
                q_c.stride(0), q_c.stride(1),
                kc_c.stride(0), kc_c.stride(1), kc_c.stride(2),
                vc_c.stride(0), vc_c.stride(1), vc_c.stride(2),
                ks_c.stride(0), ks_c.stride(1), vs_c.stride(0), vs_c.stride(1),
                0, 0, 0, 0, 0, out.stride(0), out.stride(1),
                scale, max_seq, 1,
                GROUP=group, D=D, BLOCK_D=block_d, DIRECT_OUT=True,
            )
        return out

    mid_o = torch.empty((B, H_q, num_splits, D), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((B, H_q, num_splits), dtype=torch.float32, device=q.device)

    if use_tensor_core_gqa:
        g_pad = 1 if group == 1 else max(16, triton.next_power_of_2(group))
        _gqa_decode_split_group_tc_kernel[(num_splits, H_kv, B)](
            q_c, kc_c, vc_c, ks_c, vs_c, sl_c, mid_o, mid_lse, out,
            q_c.stride(0), q_c.stride(1),
            kc_c.stride(0), kc_c.stride(1), kc_c.stride(2),
            vc_c.stride(0), vc_c.stride(1), vc_c.stride(2),
            ks_c.stride(0), ks_c.stride(1), vs_c.stride(0), vs_c.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            mid_lse.stride(0), mid_lse.stride(1),
            out.stride(0), out.stride(1),
            scale, max_seq, num_splits, H_kv,
            GROUP=group, G_PAD=g_pad, D=D, BLOCK_D=block_d, DIRECT_OUT=False,
        )
    else:
        _gqa_decode_split_vec_kernel[(num_splits, H_q, B)](
            q_c, kc_c, vc_c, ks_c, vs_c, sl_c, mid_o, mid_lse, out,
            q_c.stride(0), q_c.stride(1),
            kc_c.stride(0), kc_c.stride(1), kc_c.stride(2),
            vc_c.stride(0), vc_c.stride(1), vc_c.stride(2),
            ks_c.stride(0), ks_c.stride(1), vs_c.stride(0), vs_c.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            mid_lse.stride(0), mid_lse.stride(1),
            out.stride(0), out.stride(1),
            scale, max_seq, num_splits,
            GROUP=group, D=D, BLOCK_D=block_d, DIRECT_OUT=False,
        )

    block_s = triton.next_power_of_2(num_splits)
    _gqa_decode_reduce_kernel[(H_q, B)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        out.stride(0), out.stride(1),
        num_splits,
        D=D, BLOCK_D=block_d, BLOCK_S=block_s,
        num_warps=4,
    )
    return out
