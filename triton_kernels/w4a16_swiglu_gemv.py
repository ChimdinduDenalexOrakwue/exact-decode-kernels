"""Kernel 3 (Triton/CUDA): Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU Gated MLP.

Key optimizations:
1. Zero-3D-spill B=1 decode path: unrolls the 8 nibbles via `tl.static_range(8)` directly
   over 2D `[BLOCK_N, BLOCK_KP]` tiles (8x lower register footprint, zero local spills!),
   with 128-256B coalesced packed uint32 loads and factored register FMA
   `s * (sum(x * q) - z * sum(x))`.
2. FP16 Tensor Core batched path (B >= 2): dequantizes packed INT4 tiles in registers to
   FP16 and dispatches `tl.dot(x_f16, tl.trans(w_f16), out_dtype=tl.float32)` onto hardware
   Tensor Cores (65 TFLOP/s on T4, 121 on L4, 312 on A100) with exact FP32 accumulation!
3. Fuses gate_proj + up_proj + overflow-safe FP32 SiLU(gate) * up into ONE launch,
   supporting arbitrary odd K & N and group_size in {64, 128}.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _safe_silu(x):
    """Overflow-safe FP32 SiLU(x) = x * sigmoid(x)."""
    pos = x >= 0.0
    pos_val = x / (1.0 + tl.exp(-tl.where(pos, x, 0.0)))
    ex = tl.exp(tl.where(pos, 0.0, x))
    neg_val = x * (ex / (1.0 + ex))
    return tl.where(pos, pos_val, neg_val)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 4, "BLOCK_KP": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 8, "BLOCK_KP": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 8, "BLOCK_KP": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_KP": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_KP": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 32, "BLOCK_KP": 32}, num_warps=4, num_stages=2),
    ],
    key=["K", "N", "GROUP_SIZE"],
)
@triton.jit
def _w4a16_swiglu_gemv_b1_kernel(
    X_ptr,
    Wg_ptr, Sg_ptr, Zg_ptr,
    Wu_ptr, Su_ptr, Zu_ptr,
    Y_ptr,
    K, N, K_packed, num_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KP: tl.constexpr,
):
    """Zero-spill B=1 decode kernel using static nibble unrolling (no 3D register blowup)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kp = tl.arange(0, BLOCK_KP)

    acc_gate = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_N], dtype=tl.float32)

    for kp_start in range(0, K_packed, BLOCK_KP):
        kp = kp_start + offs_kp
        mask_kp = kp < K_packed
        k_base = kp * 8

        # Load packed INT4 weights [BLOCK_N, BLOCK_KP] (256B coalesced when BLOCK_KP=64!)
        w_offs = offs_n[:, None] * K_packed + kp[None, :]
        w_mask = mask_n[:, None] & mask_kp[None, :]
        wg_i32 = tl.load(Wg_ptr + w_offs, mask=w_mask, other=0).to(tl.int32)
        wu_i32 = tl.load(Wu_ptr + w_offs, mask=w_mask, other=0).to(tl.int32)

        # Group scales/zeros per packed word (exact because GROUP_SIZE is a multiple of 8)
        g_idx = k_base // GROUP_SIZE
        g_offs = offs_n[:, None] * num_groups + g_idx[None, :]
        g_mask = mask_n[:, None] & (g_idx[None, :] < num_groups) & mask_kp[None, :]
        sg = tl.load(Sg_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        zg = tl.load(Zg_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        su = tl.load(Su_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        zu = tl.load(Zu_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)

        # Static 8-nibble unroll over pure 2D [BLOCK_N, BLOCK_KP] accumulators (ZERO 3D spill!)
        dot_g = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        dot_u = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        x_sum = tl.zeros([BLOCK_KP], dtype=tl.float32)

        for i in tl.static_range(8):
            k_i = k_base + i
            xv = tl.load(X_ptr + k_i, mask=k_i < K, other=0.0).to(tl.float32)
            x_sum += xv
            qg = ((wg_i32 >> (i * 4)) & 0xF).to(tl.float32)
            qu = ((wu_i32 >> (i * 4)) & 0xF).to(tl.float32)
            dot_g += qg * xv[None, :]
            dot_u += qu * xv[None, :]

        acc_gate += tl.sum(sg * (dot_g - zg * x_sum[None, :]), axis=1)
        acc_up += tl.sum(su * (dot_u - zu * x_sum[None, :]), axis=1)

    y = _safe_silu(acc_gate) * acc_up
    tl.store(Y_ptr + offs_n, y, mask=mask_n)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32, "BLOCK_KP": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_KP": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_KP": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_KP": 16}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_KP": 8}, num_warps=8, num_stages=3),
    ],
    key=["B", "K", "N", "GROUP_SIZE"],
)
@triton.jit
def _w4a16_swiglu_gemm_batched_kernel(
    X_ptr,
    Wg_ptr, Sg_ptr, Zg_ptr,
    Wu_ptr, Su_ptr, Zu_ptr,
    Y_ptr,
    B, K, N, K_packed, num_groups,
    stride_xb, stride_yb,
    GROUP_SIZE: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KP: tl.constexpr,
):
    """Multi-batch (B >= 2) fused W4A16 SwiGLU kernel using FP16 Tensor Cores + FP32 acc."""
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    mask_b = offs_b < B

    offs_kp = tl.arange(0, BLOCK_KP)
    shifts = (tl.arange(0, 8) * 4).to(tl.int32)
    BLOCK_K: tl.constexpr = BLOCK_KP * 8

    acc_gate = tl.zeros([BLOCK_B, BLOCK_N], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_B, BLOCK_N], dtype=tl.float32)

    for kp_start in range(0, K_packed, BLOCK_KP):
        kp = kp_start + offs_kp
        mask_kp = kp < K_packed
        k_offs = kp_start * 8 + tl.arange(0, BLOCK_K)
        mask_k = k_offs < K

        # Load X [BLOCK_B, BLOCK_K] directly in FP16 for Tensor Cores
        x_f16 = tl.load(
            X_ptr + offs_b[:, None] * stride_xb + k_offs[None, :],
            mask=mask_b[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float16)

        # Load packed weights [BLOCK_N, BLOCK_KP] ONCE for all BLOCK_B batch items
        w_offs = offs_n[:, None] * K_packed + kp[None, :]
        w_mask = mask_n[:, None] & mask_kp[None, :]
        wg_i32 = tl.load(Wg_ptr + w_offs, mask=w_mask, other=0).to(tl.int32)
        wu_i32 = tl.load(Wu_ptr + w_offs, mask=w_mask, other=0).to(tl.int32)

        g_idx = (kp * 8) // GROUP_SIZE
        g_offs = offs_n[:, None] * num_groups + g_idx[None, :]
        g_mask = mask_n[:, None] & (g_idx[None, :] < num_groups) & mask_kp[None, :]
        sg = tl.load(Sg_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float16)
        zg = tl.load(Zg_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float16)
        su = tl.load(Su_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float16)
        zu = tl.load(Zu_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float16)

        # Dequantize in registers to FP16 -> Tensor Core HMMA with FP32 accumulator!
        qg = ((wg_i32[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.float16)
        qu = ((wu_i32[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.float16)
        fg = tl.reshape((qg - zg[:, :, None]) * sg[:, :, None], [BLOCK_N, BLOCK_K])
        fu = tl.reshape((qu - zu[:, :, None]) * su[:, :, None], [BLOCK_N, BLOCK_K])

        acc_gate += tl.dot(x_f16, tl.trans(fg), out_dtype=tl.float32)
        acc_up += tl.dot(x_f16, tl.trans(fu), out_dtype=tl.float32)

    y = _safe_silu(acc_gate) * acc_up
    tl.store(
        Y_ptr + offs_b[:, None] * stride_yb + offs_n[None, :],
        y,
        mask=mask_b[:, None] & mask_n[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 4, "BLOCK_KP": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 8, "BLOCK_KP": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_KP": 32}, num_warps=4, num_stages=2),
    ],
    key=["K", "N", "GROUP_SIZE"],
)
@triton.jit
def _w4a16_swiglu_gemv_vec_b4_kernel(
    X_ptr,
    Wg_ptr, Sg_ptr, Zg_ptr,
    Wu_ptr, Su_ptr, Zu_ptr,
    Y_ptr,
    B, K, N, K_packed, num_groups,
    stride_xb, stride_yb,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KP: tl.constexpr,
):
    """SM75 zero-dot batched W4A16 SwiGLU kernel (B_TILE=4): reads weights ONCE per 4 batch items."""
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    b0 = pid_b * 4
    b1 = b0 + 1
    b2 = b0 + 2
    b3 = b0 + 3
    m1 = b1 < B
    m2 = b2 < B
    m3 = b3 < B

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kp = tl.arange(0, BLOCK_KP)

    ag0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    ag1 = tl.zeros([BLOCK_N], dtype=tl.float32)
    ag2 = tl.zeros([BLOCK_N], dtype=tl.float32)
    ag3 = tl.zeros([BLOCK_N], dtype=tl.float32)
    au0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    au1 = tl.zeros([BLOCK_N], dtype=tl.float32)
    au2 = tl.zeros([BLOCK_N], dtype=tl.float32)
    au3 = tl.zeros([BLOCK_N], dtype=tl.float32)

    for kp_start in range(0, K_packed, BLOCK_KP):
        kp = kp_start + offs_kp
        mask_kp = kp < K_packed
        k_base = kp * 8

        w_offs = offs_n[:, None] * K_packed + kp[None, :]
        w_mask = mask_n[:, None] & mask_kp[None, :]
        wg_i32 = tl.load(Wg_ptr + w_offs, mask=w_mask, other=0).to(tl.int32)
        wu_i32 = tl.load(Wu_ptr + w_offs, mask=w_mask, other=0).to(tl.int32)

        g_idx = k_base // GROUP_SIZE
        g_offs = offs_n[:, None] * num_groups + g_idx[None, :]
        g_mask = mask_n[:, None] & (g_idx[None, :] < num_groups) & mask_kp[None, :]
        sg = tl.load(Sg_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        zg = tl.load(Zg_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        su = tl.load(Su_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        zu = tl.load(Zu_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)

        dg0 = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        du0 = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        dg1 = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        du1 = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        dg2 = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        du2 = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        dg3 = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
        du3 = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)

        for i in tl.static_range(8):
            k_i = k_base + i
            mk = k_i < K
            fg = (((wg_i32 >> (i * 4)) & 0xF).to(tl.float32) - zg) * sg
            fu = (((wu_i32 >> (i * 4)) & 0xF).to(tl.float32) - zu) * su

            x0 = tl.load(X_ptr + b0 * stride_xb + k_i, mask=mk, other=0.0).to(tl.float32)
            dg0 += fg * x0[None, :]
            du0 += fu * x0[None, :]
            x1 = tl.load(X_ptr + b1 * stride_xb + k_i, mask=mk & m1, other=0.0).to(tl.float32)
            dg1 += fg * x1[None, :]
            du1 += fu * x1[None, :]
            x2 = tl.load(X_ptr + b2 * stride_xb + k_i, mask=mk & m2, other=0.0).to(tl.float32)
            dg2 += fg * x2[None, :]
            du2 += fu * x2[None, :]
            x3 = tl.load(X_ptr + b3 * stride_xb + k_i, mask=mk & m3, other=0.0).to(tl.float32)
            dg3 += fg * x3[None, :]
            du3 += fu * x3[None, :]

        ag0 += tl.sum(dg0, axis=1)
        au0 += tl.sum(du0, axis=1)
        ag1 += tl.sum(dg1, axis=1)
        au1 += tl.sum(du1, axis=1)
        ag2 += tl.sum(dg2, axis=1)
        au2 += tl.sum(du2, axis=1)
        ag3 += tl.sum(dg3, axis=1)
        au3 += tl.sum(du3, axis=1)

    tl.store(Y_ptr + b0 * stride_yb + offs_n, _safe_silu(ag0) * au0, mask=mask_n)
    if m1:
        tl.store(Y_ptr + b1 * stride_yb + offs_n, _safe_silu(ag1) * au1, mask=mask_n)
    if m2:
        tl.store(Y_ptr + b2 * stride_yb + offs_n, _safe_silu(ag2) * au2, mask=mask_n)
    if m3:
        tl.store(Y_ptr + b3 * stride_yb + offs_n, _safe_silu(ag3) * au3, mask=mask_n)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 16, "BLOCK_KP": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_KP": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_KP": 16}, num_warps=8, num_stages=2),
    ],
    key=["B", "K", "N", "GROUP_SIZE"],
)
@triton.jit
def _w4a16_gemv_kernel(
    X_ptr, W_ptr, S_ptr, Z_ptr, Y_ptr,
    B, K, N, K_packed, num_groups,
    stride_xb, stride_yb,
    GROUP_SIZE: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KP: tl.constexpr,
    IS_B1: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kp = tl.arange(0, BLOCK_KP)
    BLOCK_K: tl.constexpr = BLOCK_KP * 8

    if IS_B1:
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for kp_start in range(0, K_packed, BLOCK_KP):
            kp = kp_start + offs_kp
            mask_kp = kp < K_packed
            k_base = kp * 8

            w_offs = offs_n[:, None] * K_packed + kp[None, :]
            w_mask = mask_n[:, None] & mask_kp[None, :]
            w_i32 = tl.load(W_ptr + w_offs, mask=w_mask, other=0).to(tl.int32)

            g_idx = k_base // GROUP_SIZE
            g_offs = offs_n[:, None] * num_groups + g_idx[None, :]
            g_mask = mask_n[:, None] & (g_idx[None, :] < num_groups) & mask_kp[None, :]
            sv = tl.load(S_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
            zv = tl.load(Z_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)

            dot_v = tl.zeros([BLOCK_N, BLOCK_KP], dtype=tl.float32)
            x_sum = tl.zeros([BLOCK_KP], dtype=tl.float32)
            for i in tl.static_range(8):
                k_i = k_base + i
                xv = tl.load(X_ptr + k_i, mask=k_i < K, other=0.0).to(tl.float32)
                x_sum += xv
                qv = ((w_i32 >> (i * 4)) & 0xF).to(tl.float32)
                dot_v += qv * xv[None, :]
            acc += tl.sum(sv * (dot_v - zv * x_sum[None, :]), axis=1)
        tl.store(Y_ptr + offs_n, acc, mask=mask_n)
    else:
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_b = offs_b < B
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)
        acc = tl.zeros([BLOCK_B, BLOCK_N], dtype=tl.float32)
        for kp_start in range(0, K_packed, BLOCK_KP):
            kp = kp_start + offs_kp
            mask_kp = kp < K_packed
            k_offs = kp_start * 8 + tl.arange(0, BLOCK_K)
            mask_k = k_offs < K
            x_f16 = tl.load(
                X_ptr + offs_b[:, None] * stride_xb + k_offs[None, :],
                mask=mask_b[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float16)
            w_offs = offs_n[:, None] * K_packed + kp[None, :]
            w_mask = mask_n[:, None] & mask_kp[None, :]
            w_i32 = tl.load(W_ptr + w_offs, mask=w_mask, other=0).to(tl.int32)

            g_idx = (kp * 8) // GROUP_SIZE
            g_offs = offs_n[:, None] * num_groups + g_idx[None, :]
            g_mask = mask_n[:, None] & (g_idx[None, :] < num_groups) & mask_kp[None, :]
            sv = tl.load(S_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float16)
            zv = tl.load(Z_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float16)

            qv = ((w_i32[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.float16)
            fv = tl.reshape((qv - zv[:, :, None]) * sv[:, :, None], [BLOCK_N, BLOCK_K])
            acc += tl.dot(x_f16, tl.trans(fv), out_dtype=tl.float32)
        tl.store(
            Y_ptr + offs_b[:, None] * stride_yb + offs_n[None, :],
            acc,
            mask=mask_b[:, None] & mask_n[None, :],
        )


def triton_w4a16_swiglu_gemv(
    x: torch.Tensor,
    w_gate_packed: torch.Tensor,
    s_gate: torch.Tensor,
    z_gate: torch.Tensor,
    w_up_packed: torch.Tensor,
    s_up: torch.Tensor,
    z_up: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Fused W4A16 groupwise INT4 dequant-GEMV + SwiGLU MLP on NVIDIA GPU."""
    if not (x.is_cuda and w_gate_packed.is_cuda and w_up_packed.is_cuda):
        raise AssertionError("triton_w4a16_swiglu_gemv requires CUDA tensors")
    B, K = x.shape
    N, K_packed = w_gate_packed.shape
    num_groups = s_gate.shape[1]
    if not (group_size >= 8 and group_size % 8 == 0):
        raise AssertionError(f"group_size must be a multiple of 8, got {group_size}")

    x_c = x.contiguous()
    wg_c = w_gate_packed.contiguous()
    sg_c = s_gate.contiguous()
    zg_c = z_gate.contiguous()
    wu_c = w_up_packed.contiguous()
    su_c = s_up.contiguous()
    zu_c = z_up.contiguous()

    y = torch.empty((B, N), dtype=x_c.dtype, device=x_c.device)
    props = torch.cuda.get_device_properties(x_c.device)
    use_tensor_core = props.major >= 8

    if B == 1:
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _w4a16_swiglu_gemv_b1_kernel[grid](
            x_c, wg_c, sg_c, zg_c, wu_c, su_c, zu_c, y,
            K, N, K_packed, num_groups,
            GROUP_SIZE=group_size,
        )
        return y

    if not use_tensor_core:
        # SM75 (Turing): avoid scalar-emulated tl.dot; use zero-dot B_TILE=4 kernel
        # amortizing packed INT4 weight reads across 4 batch rows per pass.
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(B, 4))
        _w4a16_swiglu_gemv_vec_b4_kernel[grid](
            x_c, wg_c, sg_c, zg_c, wu_c, su_c, zu_c, y,
            B, K, N, K_packed, num_groups,
            x_c.stride(0), y.stride(0),
            GROUP_SIZE=group_size,
        )
        return y

    block_b = min(64, max(16, triton.next_power_of_2(B)))
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(B, block_b))
    _w4a16_swiglu_gemm_batched_kernel[grid](
        x_c, wg_c, sg_c, zg_c, wu_c, su_c, zu_c, y,
        B, K, N, K_packed, num_groups,
        x_c.stride(0), y.stride(0),
        GROUP_SIZE=group_size,
        BLOCK_B=block_b,
    )
    return y


def triton_w4a16_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Standalone fused W4A16 groupwise INT4 dequant-GEMV on NVIDIA GPU."""
    if not (x.is_cuda and w_packed.is_cuda):
        raise AssertionError("triton_w4a16_gemv requires CUDA tensors")
    B, K = x.shape
    N, K_packed = w_packed.shape
    num_groups = scales.shape[1]
    if not (group_size >= 8 and group_size % 8 == 0):
        raise AssertionError(f"group_size must be a multiple of 8, got {group_size}")

    x_c = x.contiguous()
    w_c = w_packed.contiguous()
    s_c = scales.contiguous()
    z_c = zeros.contiguous()
    y = torch.empty((B, N), dtype=x_c.dtype, device=x_c.device)

    is_b1 = B == 1
    block_b = 1 if is_b1 else min(64, max(16, triton.next_power_of_2(B)))
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), 1 if is_b1 else triton.cdiv(B, block_b))
    _w4a16_gemv_kernel[grid](
        x_c, w_c, s_c, z_c, y,
        B, K, N, K_packed, num_groups,
        x_c.stride(0), y.stride(0),
        GROUP_SIZE=group_size,
        BLOCK_B=block_b,
        IS_B1=is_b1,
    )
    return y
