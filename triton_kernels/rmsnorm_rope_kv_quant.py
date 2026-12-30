"""Kernel 1 (Triton/CUDA): Fused RMSNorm + NeoX RoPE + Symmetric INT8 KV-Cache Write.

Eliminates 2-3 global HBM round-trips and reduces ~10 eager PyTorch kernels
(Q/K RMSNorm, Q/K RoPE, K/V absmax reduction, INT8 quantization, KV scatter writes)
into ONE single fused Triton kernel launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import libdevice as _libdevice

    _HAS_LIBDEVICE = True
except Exception:  # pragma: no cover
    try:
        from triton.language.extra import libdevice as _libdevice

        _HAS_LIBDEVICE = True
    except Exception:
        _libdevice = None  # type: ignore
        _HAS_LIBDEVICE = False


@triton.jit
def _round_even(x):
    # IEEE-754 round-to-nearest-even matching torch.round / np.rint
    return _libdevice.rint(x)


@triton.jit
def _overflow_safe_inv_rms(x0, x1, mask, D: tl.constexpr, eps):
    """Overflow/underflow-safe FP32 inverse RMS across paired halves (x0, x1)."""
    abs_max_pair = tl.maximum(tl.abs(x0), tl.abs(x1))
    abs_max_pair = tl.where(mask, abs_max_pair, 0.0)
    amax = tl.max(abs_max_pair, axis=0)

    # Regime 1: large magnitudes (> 1e15) -> scale down by amax before squaring
    inv_a = tl.where(amax > 0.0, 1.0 / amax, 0.0)
    sx0 = tl.where(mask, x0 * inv_a, 0.0)
    sx1 = tl.where(mask, x1 * inv_a, 0.0)
    scaled_ss = tl.sum(sx0 * sx0 + sx1 * sx1, axis=0)
    inv_rms_large = tl.rsqrt(scaled_ss / D + (eps * inv_a) * inv_a) * inv_a

    # Regime 2: normal magnitudes [1e-15, 1e15] -> fast direct FP32 sum-of-squares
    mx0 = tl.where(mask, x0, 0.0)
    mx1 = tl.where(mask, x1, 0.0)
    direct_ss = tl.sum(mx0 * mx0 + mx1 * mx1, axis=0)
    inv_rms_normal = tl.rsqrt(direct_ss / D + eps)

    # Regime 3: tiny/denormal (< 1e-15) or exact zero
    inv_rms_tiny = tl.where(amax > 0.0, tl.rsqrt(eps), 0.0)

    inv_rms = tl.where(amax > 1e15, inv_rms_large, tl.where(amax < 1e-15, inv_rms_tiny, inv_rms_normal))
    return inv_rms


@triton.jit
def _rmsnorm_rope_kv_quant_kernel(
    Q_ptr, K_ptr, V_ptr,
    Wq_ptr, Wk_ptr,
    Cos_ptr, Sin_ptr,
    Pos_ptr,
    Qout_ptr,
    Kcache_ptr, Vcache_ptr,
    Kscale_ptr, Vscale_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_kh,
    stride_vb, stride_vh,
    stride_cs_pos,
    stride_qob, stride_qoh,
    stride_kcb, stride_kch, stride_kcs,
    stride_vcb, stride_vch, stride_vcs,
    stride_ksb, stride_ksh,
    stride_vsb, stride_vsh,
    H_q, H_kv,
    eps,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid_h = tl.program_id(0)
    b = tl.program_id(1)

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_D
    pos = tl.load(Pos_ptr + b).to(tl.int64)

    cs_base = pos * stride_cs_pos
    c = tl.load(Cos_ptr + cs_base + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(Sin_ptr + cs_base + offs, mask=mask, other=0.0).to(tl.float32)

    if pid_h < H_q:
        # ---- Q Head: RMSNorm + RoPE -> Q_out ----
        q_base = b * stride_qb + pid_h * stride_qh
        x0 = tl.load(Q_ptr + q_base + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(Q_ptr + q_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        inv_rms = _overflow_safe_inv_rms(x0, x1, mask, D, eps)

        w0 = tl.load(Wq_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(Wq_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        nx0 = x0 * inv_rms * w0
        nx1 = x1 * inv_rms * w1
        y0 = nx0 * c - nx1 * s
        y1 = nx1 * c + nx0 * s

        qo_base = b * stride_qob + pid_h * stride_qoh
        tl.store(Qout_ptr + qo_base + offs, y0, mask=mask)
        tl.store(Qout_ptr + qo_base + HALF_D + offs, y1, mask=mask)
    else:
        # ---- KV Head: K (RMSNorm + RoPE + INT8) & V (INT8) -> KV Cache ----
        h_kv = pid_h - H_q
        k_base = b * stride_kb + h_kv * stride_kh
        kx0 = tl.load(K_ptr + k_base + offs, mask=mask, other=0.0).to(tl.float32)
        kx1 = tl.load(K_ptr + k_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        inv_rms = _overflow_safe_inv_rms(kx0, kx1, mask, D, eps)
        wk0 = tl.load(Wk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        wk1 = tl.load(Wk_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        nk0 = kx0 * inv_rms * wk0
        nk1 = kx1 * inv_rms * wk1
        ky0 = nk0 * c - nk1 * s
        ky1 = nk1 * c + nk0 * s

        k_amax_pair = tl.where(mask, tl.maximum(tl.abs(ky0), tl.abs(ky1)), 0.0)
        k_amax = tl.max(k_amax_pair, axis=0)
        k_scale = tl.where(k_amax > 0.0, k_amax / 127.0, 1.0)
        inv_ks = 1.0 / k_scale

        kq0 = tl.minimum(tl.maximum(_round_even(ky0 * inv_ks), -127.0), 127.0).to(tl.int8)
        kq1 = tl.minimum(tl.maximum(_round_even(ky1 * inv_ks), -127.0), 127.0).to(tl.int8)

        kc_base = b * stride_kcb + h_kv * stride_kch + pos * stride_kcs
        tl.store(Kcache_ptr + kc_base + offs, kq0, mask=mask)
        tl.store(Kcache_ptr + kc_base + HALF_D + offs, kq1, mask=mask)
        tl.store(Kscale_ptr + b * stride_ksb + h_kv * stride_ksh + pos, k_scale)

        # V quantization + cache scatter write
        v_base = b * stride_vb + h_kv * stride_vh
        v0 = tl.load(V_ptr + v_base + offs, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(V_ptr + v_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        v_amax_pair = tl.where(mask, tl.maximum(tl.abs(v0), tl.abs(v1)), 0.0)
        v_amax = tl.max(v_amax_pair, axis=0)
        v_scale = tl.where(v_amax > 0.0, v_amax / 127.0, 1.0)
        inv_vs = 1.0 / v_scale

        vq0 = tl.minimum(tl.maximum(_round_even(v0 * inv_vs), -127.0), 127.0).to(tl.int8)
        vq1 = tl.minimum(tl.maximum(_round_even(v1 * inv_vs), -127.0), 127.0).to(tl.int8)

        vc_base = b * stride_vcb + h_kv * stride_vch + pos * stride_vcs
        tl.store(Vcache_ptr + vc_base + offs, vq0, mask=mask)
        tl.store(Vcache_ptr + vc_base + HALF_D + offs, vq1, mask=mask)
        tl.store(Vscale_ptr + b * stride_vsb + h_kv * stride_vsh + pos, v_scale)


def triton_rmsnorm_rope_kv_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    k_cache_i8: torch.Tensor,
    v_cache_i8: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused Q/K RMSNorm + NeoX RoPE + INT8 KV-Cache Quantized Scatter Write.

    Mutates k_cache_i8, v_cache_i8, k_scale_cache, v_scale_cache in place at `positions`
    and returns rotated+normalized `q_out` with the same shape and dtype as `q`.
    """
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise AssertionError("triton_rmsnorm_rope_kv_quant requires CUDA tensors")
    if not (q.ndim == 3 and k.ndim == 3 and v.ndim == 3):
        raise AssertionError("triton_rmsnorm_rope_kv_quant requires 3D q, k, v tensors")
    B, H_q, D = q.shape
    B_k, H_kv, D_k = k.shape
    if not (B == B_k and D == D_k and D % 2 == 0):
        raise AssertionError(f"Incompatible shapes or odd D: q={q.shape}, k={k.shape}")
    if not (k_cache_i8.dtype == torch.int8 and v_cache_i8.dtype == torch.int8):
        raise AssertionError("k_cache_i8 and v_cache_i8 must have dtype torch.int8")
    if not (k_scale_cache.dtype == torch.float32 and v_scale_cache.dtype == torch.float32):
        raise AssertionError("k_scale_cache and v_scale_cache must have dtype torch.float32")

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    wq_c = w_q.contiguous()
    wk_c = w_k.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    pos_c = positions.contiguous()

    q_out = torch.empty_like(q_c)
    half_d = D // 2
    block_half = triton.next_power_of_2(half_d)
    num_warps = 2 if block_half <= 64 else 4

    grid = (H_q + H_kv, B)
    _rmsnorm_rope_kv_quant_kernel[grid](
        q_c, k_c, v_c,
        wq_c, wk_c,
        cos_c, sin_c,
        pos_c,
        q_out,
        k_cache_i8, v_cache_i8,
        k_scale_cache, v_scale_cache,
        q_c.stride(0), q_c.stride(1),
        k_c.stride(0), k_c.stride(1),
        v_c.stride(0), v_c.stride(1),
        cos_c.stride(0),
        q_out.stride(0), q_out.stride(1),
        k_cache_i8.stride(0), k_cache_i8.stride(1), k_cache_i8.stride(2),
        v_cache_i8.stride(0), v_cache_i8.stride(1), v_cache_i8.stride(2),
        k_scale_cache.stride(0), k_scale_cache.stride(1),
        v_scale_cache.stride(0), v_scale_cache.stride(1),
        H_q, H_kv,
        float(eps),
        D=D,
        HALF_D=half_d,
        BLOCK_HALF=block_half,
        num_warps=num_warps,
    )
    return q_out
