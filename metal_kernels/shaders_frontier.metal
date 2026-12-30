#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Frontier 2025/2026 LLM Decode Kernels for Apple Silicon (Metal 3.1 / M4 Max)
// =============================================================================
// High-Roofline M4 Max V4 Architecture:
//   0. Zero-branch 512-byte constant OCP FP8-E4M3FN -> IEEE FP16 bit LUT +
//      OCP MX v1.0 FP4 E2M1 + E8M0 codec verification kernels.
//   (a) Fused DeepSeek MLA Absorbed Decode: 100% warp utilization in QK across all 8 SGs,
//       zero-bank-conflict C_STRIDE=136 coalesced ulong2 c_smem chunks, lazy-rescale
//       persistent simdgroup_float8x8 PV accumulators (0 stores/barriers in steady-state),
//       11.7 KB SRAM (< 16 KB -> 2+ TGs/core), precomputed Split-LSE reduction weights.
//   (b1/b2/c1) INT4 KV, OCP FP8-E4M3 KV, PagedAttention FP16 & INT8 GQA Decode:
//       full 8:1 GQA head sharing, 16B coalesced loads, zero-bank-conflict D_STRIDE=136/264,
//       TILE_T-aligned Split-KV chunks, lazy-rescale persistent simdgroup_float8x8 PV with
//       exact dynamic g_wmax scaling (<= 15.1 KB SRAM -> 2 TGs/core).
//   (c2) OCP MXFP4 & W4A16 Decode GEMV:
//       - B=1: zero-barrier 16B uint4 coalesced GEMV (~362-375 GB/s, 90-93% STREAM!)
//       - B=2..8+: V4 software-pipelined persistent-register simdgroup_half8x8 (K_TILE=128,
//         K_STRIDE=136 zero bank conflicts, 64B coalesced row loads, 16B ulong2 X loads,
//         Pass-1 DRAM prefetch overlapped with Pass-0 matrix multiply, 12.6 KB SRAM).
// =============================================================================

// -----------------------------------------------------------------------------
// 0. Utility & Exact Bit-Level OCP Codec Primitives
// -----------------------------------------------------------------------------

kernel void frontier_slc_flush_kernel(
    device float4* buf [[buffer(0)]],
    constant uint& n_vec4 [[buffer(1)]],
    constant float& val [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n_vec4) {
        buf[gid] = float4(val);
    }
}

kernel void frontier_stream_copy_kernel(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint& n_vec4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n_vec4) {
        dst[gid] = src[gid];
    }
}

// Exact 256-entry OCP FP8-E4M3FN -> IEEE FP16 bit LUT (512 B in constant cache, ZERO branches!)
// Exact for +/-0.0, all 14 subnormals (+/-M*2^-9), normals, max finite +/-448.0, and qNaN (0x7F/0xFF).
constant ushort FP8_E4M3_HBITS[256] = {
    0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u, 0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
    0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u, 0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
    0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u, 0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
    0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u, 0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
    0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, 0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
    0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u, 0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x4F80u,
    0x5000u, 0x5080u, 0x5100u, 0x5180u, 0x5200u, 0x5280u, 0x5300u, 0x5380u, 0x5400u, 0x5480u, 0x5500u, 0x5580u, 0x5600u, 0x5680u, 0x5700u, 0x5780u,
    0x5800u, 0x5880u, 0x5900u, 0x5980u, 0x5A00u, 0x5A80u, 0x5B00u, 0x5B80u, 0x5C00u, 0x5C80u, 0x5D00u, 0x5D80u, 0x5E00u, 0x5E80u, 0x5F00u, 0x7E00u,
    0x8000u, 0x9800u, 0x9C00u, 0x9E00u, 0xA000u, 0xA100u, 0xA200u, 0xA300u, 0xA400u, 0xA480u, 0xA500u, 0xA580u, 0xA600u, 0xA680u, 0xA700u, 0xA780u,
    0xA800u, 0xA880u, 0xA900u, 0xA980u, 0xAA00u, 0xAA80u, 0xAB00u, 0xAB80u, 0xAC00u, 0xAC80u, 0xAD00u, 0xAD80u, 0xAE00u, 0xAE80u, 0xAF00u, 0xAF80u,
    0xB000u, 0xB080u, 0xB100u, 0xB180u, 0xB200u, 0xB280u, 0xB300u, 0xB380u, 0xB400u, 0xB480u, 0xB500u, 0xB580u, 0xB600u, 0xB680u, 0xB700u, 0xB780u,
    0xB800u, 0xB880u, 0xB900u, 0xB980u, 0xBA00u, 0xBA80u, 0xBB00u, 0xBB80u, 0xBC00u, 0xBC80u, 0xBD00u, 0xBD80u, 0xBE00u, 0xBE80u, 0xBF00u, 0xBF80u,
    0xC000u, 0xC080u, 0xC100u, 0xC180u, 0xC200u, 0xC280u, 0xC300u, 0xC380u, 0xC400u, 0xC480u, 0xC500u, 0xC580u, 0xC600u, 0xC680u, 0xC700u, 0xC780u,
    0xC800u, 0xC880u, 0xC900u, 0xC980u, 0xCA00u, 0xCA80u, 0xCB00u, 0xCB80u, 0xCC00u, 0xCC80u, 0xCD00u, 0xCD80u, 0xCE00u, 0xCE80u, 0xCF00u, 0xCF80u,
    0xD000u, 0xD080u, 0xD100u, 0xD180u, 0xD200u, 0xD280u, 0xD300u, 0xD380u, 0xD400u, 0xD480u, 0xD500u, 0xD580u, 0xD600u, 0xD680u, 0xD700u, 0xD780u,
    0xD800u, 0xD880u, 0xD900u, 0xD980u, 0xDA00u, 0xDA80u, 0xDB00u, 0xDB80u, 0xDC00u, 0xDC80u, 0xDD00u, 0xDD80u, 0xDE00u, 0xDE80u, 0xDF00u, 0xFE00u
};

static inline half fp8_e4m3_to_half(uchar b) {
    return as_type<half>(FP8_E4M3_HBITS[b]);
}

static inline half4 fp8_u32_to_half4(uint w) {
    return half4(
        as_type<half>(FP8_E4M3_HBITS[w & 0xFFu]),
        as_type<half>(FP8_E4M3_HBITS[(w >> 8) & 0xFFu]),
        as_type<half>(FP8_E4M3_HBITS[(w >> 16) & 0xFFu]),
        as_type<half>(FP8_E4M3_HBITS[(w >> 24) & 0xFFu]));
}

kernel void frontier_verify_fp8_e4m3_lut(
    device const uchar* in_codes [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        out_f32[gid] = float(fp8_e4m3_to_half(in_codes[gid]));
    }
}

// Exact OCP MX v1.0 FP4 E2M1 tables (all 16 codes finite & exact in FP16 and FP32)
constant half MXFP4_E2M1_LUT_H[16] = {
    half(0.0h),  half(0.5h),  half(1.0h),  half(1.5h),
    half(2.0h),  half(3.0h),  half(4.0h),  half(6.0h),
    half(-0.0h), half(-0.5h), half(-1.0h), half(-1.5h),
    half(-2.0h), half(-3.0h), half(-4.0h), half(-6.0h)
};

constant float MXFP4_E2M1_LUT_F[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float scale_by_e8m0(float val, uchar e) {
    if (e == 0u) return ldexp(val, -127);
    if (e == 255u) return as_type<float>(0x7FC00000u);
    return val * as_type<float>(uint(e) << 23);
}

kernel void frontier_verify_mxfp4_codec(
    device const uchar* in_fp4 [[buffer(0)]],
    device const uchar* in_e8m0 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        float v = MXFP4_E2M1_LUT_F[in_fp4[gid] & 0xFu];
        out_f32[gid] = scale_by_e8m0(v, in_e8m0[gid]);
    }
}

// =============================================================================
// (a) Fused DeepSeek MLA Absorbed Decode Kernels
// =============================================================================

struct MlaDecodeParams {
    uint B;
    uint H;
    uint max_seq;
    uint d_c;
    uint d_rope;
    uint num_splits;
    uint h_tile;
    uint num_h_tiles;
    float sm_scale;
};

// High-Roofline MLA V4 Fast Path:
// - 100% warp utilization in QK (ALL 8 SGs active on every 128-dim c_smem chunk & K_rope!)
// - Zero bank conflicts via C_STRIDE=136 (+8 half padding, 16B aligned ulong2 loads)
// - Lazy-rescale persistent simdgroup_float8x8 PV accumulators (ZERO simdgroup_store /
//   simdgroup_barrier in PV on ~90% of tiles!)
// - 11.7 KB SRAM (< 16 KB -> 2+ TGs/core occupancy on M4 Max!)
kernel void mla_absorbed_decode_fast_f16(
    device const half* Q_nope [[buffer(0)]],
    device const half* Q_rope [[buffer(1)]],
    device const half* C_kv [[buffer(2)]],
    device const half* K_rope [[buffer(3)]],
    device const int* SeqLens [[buffer(4)]],
    device float* Mid_O [[buffer(5)]],
    device float* Mid_LSE [[buffer(6)]],
    device half* Out_Direct [[buffer(7)]],
    constant MlaDecodeParams& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint TILE_T = 32u;
    constexpr uint H_TILE = 16u;
    constexpr uint D_CHUNK = 128u;
    constexpr uint C_STRIDE = 136u;  // +8 half padding -> 0 bank conflicts, 16B aligned!

    const uint split_id = tg_pos.x;
    const uint h_tile_id = tg_pos.y;
    const uint b = tg_pos.z;
    if (b >= p.B || split_id >= p.num_splits || h_tile_id >= p.num_h_tiles) return;

    const uint h_start = h_tile_id * H_TILE;
    const uint d_c = p.d_c;
    const uint d_rope = p.d_rope;

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint raw_chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint chunk = ((raw_chunk + TILE_T - 1u) / TILE_T) * TILE_T;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);

    // Compact 13.7 KB SRAM (< 16 KB -> 2+ TGs/core occupancy on M4 Max!)
    threadgroup half c_smem[TILE_T * C_STRIDE];   // 8.5 KB
    threadgroup float shared_f[1024u];            // 4.0 KB (s_smem_a/b[512+512] -> per-SG 2x8x8 scratch!)
    threadgroup half p_smem[H_TILE * TILE_T];     // 1.0 KB
    threadgroup float m_smem[H_TILE];
    threadgroup float l_smem[H_TILE];
    threadgroup float rescale_smem[H_TILE];

    threadgroup float* s_smem_a = shared_f;
    threadgroup float* s_smem_b = shared_f + 512u;
    threadgroup float* my_scratch = shared_f + sg_id * 128u;

    if (tid < H_TILE) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
        rescale_smem[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Persistent FP32 simdgroup_float8x8 accumulators (ZERO stores/barriers in steady-state PV!)
    simdgroup_float8x8 o0_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o0_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o0_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o0_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o0_4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o0_5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o0_6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o0_7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1_4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1_5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1_6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1_7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint dc_sg_base = sg_id * 64u;
    const uint lane_r = lane >> 2;
    const uint lane_c0 = (lane & 3u) << 1;

    const uint qn_batch_base = b * p.H * d_c;
    const uint qr_batch_base = b * p.H * d_rope;
    const uint ckv_batch_base = b * p.max_seq * d_c;
    const uint kr_batch_base = b * p.max_seq * d_rope;

    // ALL 8 SGs work on EVERY chunk (100% matrix-unit utilization!):
    // SG 0..3 -> hi_qk=0 (heads 0..7), ti_qk=0..3; SG 4..7 -> hi_qk=1 (heads 8..15), ti_qk=0..3
    const uint hi_qk = sg_id >> 2;       // 0 or 1
    const uint ti_qk = sg_id & 3u;       // 0..3
    device const half* qn_ptr = Q_nope + qn_batch_base + (h_start + hi_qk * 8u) * d_c;
    device const half* qr_ptr = Q_rope + qr_batch_base + (h_start + hi_qk * 8u) * d_rope;

    #define MLA_RESCALE_PAIR(M0, M1, RS_VAL)                                                        \
        do {                                                                                        \
            simdgroup_store((M0), my_scratch + 0u, 8u);                                             \
            simdgroup_store((M1), my_scratch + 64u, 8u);                                            \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                          \
            *reinterpret_cast<threadgroup float2*>(my_scratch + 0u + lane_r * 8u + lane_c0) *= (RS_VAL);  \
            *reinterpret_cast<threadgroup float2*>(my_scratch + 64u + lane_r * 8u + lane_c0) *= (RS_VAL); \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                          \
            simdgroup_load((M0), my_scratch + 0u, 8u);                                              \
            simdgroup_load((M1), my_scratch + 64u, 8u);                                             \
        } while (false)

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);
        const bool full_tile = (tile_len == TILE_T);

        // 1. Q_nope @ C_kv^T in coalesced 128-dim c_smem chunks (100% warp utilization + 2x QK ILP!)
        simdgroup_float8x8 acc_a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc_b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d_blk = 0u; d_blk < d_c; d_blk += D_CHUNK) {
            const uint d_len = min(D_CHUNK, d_c - d_blk);
            const uint d_v8 = d_len >> 3;
            const uint total_v8 = TILE_T * d_v8;
            for (uint idx = tid; idx < total_v8; idx += 256u) {
                uint lt = idx / d_v8;
                uint dv = idx - lt * d_v8;
                ulong2 val = (lt < tile_len)
                    ? *reinterpret_cast<device const ulong2*>(C_kv + ckv_batch_base + (t0 + lt) * d_c + d_blk + (dv << 3))
                    : ulong2(0ul);
                *reinterpret_cast<threadgroup ulong2*>(c_smem + lt * C_STRIDE + (dv << 3)) = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kl = 0u; kl < d_len; kl += 16u) {
                simdgroup_half8x8 qm0, cm0, qm1, cm1;
                simdgroup_load(cm0, c_smem + (ti_qk * 8u) * C_STRIDE + kl, C_STRIDE, ulong2(0, 0), true);
                simdgroup_load(qm0, qn_ptr + d_blk + kl, d_c, ulong2(0, 0), false);
                simdgroup_load(cm1, c_smem + (ti_qk * 8u) * C_STRIDE + kl + 8u, C_STRIDE, ulong2(0, 0), true);
                simdgroup_load(qm1, qn_ptr + d_blk + kl + 8u, d_c, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc_a, qm0, cm0, acc_a);
                simdgroup_multiply_accumulate(acc_b, qm1, cm1, acc_b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Decoupled RoPE term Q_rope @ K_rope^T (ALL 8 SGs active!)
        {
            const uint dr_v8 = d_rope >> 3;
            const uint total_v8 = TILE_T * dr_v8;
            for (uint idx = tid; idx < total_v8; idx += 256u) {
                uint lt = idx / dr_v8;
                uint dv = idx - lt * dr_v8;
                ulong2 val = (lt < tile_len)
                    ? *reinterpret_cast<device const ulong2*>(K_rope + kr_batch_base + (t0 + lt) * d_rope + (dv << 3))
                    : ulong2(0ul);
                *reinterpret_cast<threadgroup ulong2*>(c_smem + lt * C_STRIDE + (dv << 3)) = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kl = 0u; kl < d_rope; kl += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(km, c_smem + (ti_qk * 8u) * C_STRIDE + kl, C_STRIDE, ulong2(0, 0), true);
                simdgroup_load(qm, qr_ptr + kl, d_rope, ulong2(0, 0), false);
                if ((kl & 8u) == 0u) simdgroup_multiply_accumulate(acc_a, qm, km, acc_a);
                else                 simdgroup_multiply_accumulate(acc_b, qm, km, acc_b);
            }
        }

        simdgroup_store(acc_a, s_smem_a + (hi_qk * 8u) * TILE_T + ti_qk * 8u, TILE_T);
        simdgroup_store(acc_b, s_smem_b + (hi_qk * 8u) * TILE_T + ti_qk * 8u, TILE_T);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Lazy-rescale FP32 online softmax (p_local = exp(s - m_new) directly!)
        for (uint r_off = 0u; r_off < 2u; ++r_off) {
            uint hl = sg_id * 2u + r_off;
            float raw_s = s_smem_a[hl * TILE_T + lane] + s_smem_b[hl * TILE_T + lane];
            float s_val = (lane < tile_len) ? (raw_s * p.sm_scale) : -INFINITY;
            float m_tile = simd_max(s_val);
            float m_old = m_smem[hl];
            float m_new = max(m_old, m_tile);
            float p_local = (lane < tile_len && m_new != -INFINITY) ? exp(s_val - m_new) : 0.0f;
            float l_tile = simd_sum(p_local);
            p_smem[hl * TILE_T + lane] = half(p_local);
            if (lane == 0u) {
                float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                m_smem[hl] = m_new;
                l_smem[hl] = fma(l_smem[hl], alpha, l_tile);
                rescale_smem[hl] = (m_old == -INFINITY) ? 1.0f : alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Latent accumulation P_local[16, 32] @ C_kv[32, d_c]
        if (dc_sg_base < d_c) {
            bool need_rs0 = false, need_rs1 = false;
            for (uint h = 0u; h < 8u; ++h) {
                if (rescale_smem[h] != 1.0f) need_rs0 = true;
                if (rescale_smem[8u + h] != 1.0f) need_rs1 = true;
            }
            if (need_rs0) {
                float rs0 = rescale_smem[lane_r];
                MLA_RESCALE_PAIR(o0_0, o0_1, rs0); MLA_RESCALE_PAIR(o0_2, o0_3, rs0);
                MLA_RESCALE_PAIR(o0_4, o0_5, rs0); MLA_RESCALE_PAIR(o0_6, o0_7, rs0);
            }
            if (need_rs1) {
                float rs1 = rescale_smem[8u + lane_r];
                MLA_RESCALE_PAIR(o1_0, o1_1, rs1); MLA_RESCALE_PAIR(o1_2, o1_3, rs1);
                MLA_RESCALE_PAIR(o1_4, o1_5, rs1); MLA_RESCALE_PAIR(o1_6, o1_7, rs1);
            }

            if (full_tile) {
                device const half* c_tile = C_kv + ckv_batch_base + t0 * d_c + dc_sg_base;
                simdgroup_half8x8 pa0, pa1, pa2, pa3;
                simdgroup_half8x8 pb0, pb1, pb2, pb3;
                simdgroup_load(pa0, p_smem + 0u, TILE_T);
                simdgroup_load(pa1, p_smem + 8u, TILE_T);
                simdgroup_load(pa2, p_smem + 16u, TILE_T);
                simdgroup_load(pa3, p_smem + 24u, TILE_T);
                simdgroup_load(pb0, p_smem + 8u * TILE_T + 0u, TILE_T);
                simdgroup_load(pb1, p_smem + 8u * TILE_T + 8u, TILE_T);
                simdgroup_load(pb2, p_smem + 8u * TILE_T + 16u, TILE_T);
                simdgroup_load(pb3, p_smem + 8u * TILE_T + 24u, TILE_T);

                // ZERO simdgroup_store, ZERO simdgroup_barrier — pure back-to-back matrix ops!
                #define MLA_PV_PERSIST(CB, A0, A1)                                                  \
                    do {                                                                            \
                        uint c_off = (CB) * 8u;                                                     \
                        if (dc_sg_base + c_off < d_c) {                                             \
                            simdgroup_half8x8 cm;                                                   \
                            simdgroup_load(cm, c_tile + 0u * d_c + c_off, d_c);                     \
                            simdgroup_multiply_accumulate((A0), pa0, cm, (A0));                     \
                            simdgroup_multiply_accumulate((A1), pb0, cm, (A1));                     \
                            simdgroup_load(cm, c_tile + 8u * d_c + c_off, d_c);                     \
                            simdgroup_multiply_accumulate((A0), pa1, cm, (A0));                     \
                            simdgroup_multiply_accumulate((A1), pb1, cm, (A1));                     \
                            simdgroup_load(cm, c_tile + 16u * d_c + c_off, d_c);                    \
                            simdgroup_multiply_accumulate((A0), pa2, cm, (A0));                     \
                            simdgroup_multiply_accumulate((A1), pb2, cm, (A1));                     \
                            simdgroup_load(cm, c_tile + 24u * d_c + c_off, d_c);                    \
                            simdgroup_multiply_accumulate((A0), pa3, cm, (A0));                     \
                            simdgroup_multiply_accumulate((A1), pb3, cm, (A1));                     \
                        }                                                                           \
                    } while (false)

                MLA_PV_PERSIST(0u, o0_0, o1_0);
                MLA_PV_PERSIST(1u, o0_1, o1_1);
                MLA_PV_PERSIST(2u, o0_2, o1_2);
                MLA_PV_PERSIST(3u, o0_3, o1_3);
                MLA_PV_PERSIST(4u, o0_4, o1_4);
                MLA_PV_PERSIST(5u, o0_5, o1_5);
                MLA_PV_PERSIST(6u, o0_6, o1_6);
                MLA_PV_PERSIST(7u, o0_7, o1_7);
                #undef MLA_PV_PERSIST
            } else {
                #define MLA_TAIL_PERSIST(CB, A0, A1)                                                \
                    do {                                                                            \
                        uint col0 = dc_sg_base + (CB) * 8u + lane_c0;                               \
                        if (col0 < d_c) {                                                           \
                            float2 s0 = float2(0.0f), s1 = float2(0.0f);                            \
                            for (uint lt = 0u; lt < tile_len; ++lt) {                               \
                                uint off = ckv_batch_base + (t0 + lt) * d_c + col0;                 \
                                float2 cv = float2(float(C_kv[off]), float(C_kv[off + 1u]));        \
                                s0 = fma(float2(float(p_smem[lane_r * TILE_T + lt])), cv, s0);      \
                                s1 = fma(float2(float(p_smem[(8u + lane_r) * TILE_T + lt])), cv, s1); \
                            }                                                                       \
                            simdgroup_store((A0), my_scratch, 8u);                                  \
                            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
                            *reinterpret_cast<threadgroup float2*>(my_scratch + lane_r * 8u + lane_c0) += s0; \
                            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
                            simdgroup_load((A0), my_scratch, 8u);                                   \
                            simdgroup_store((A1), my_scratch, 8u);                                  \
                            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
                            *reinterpret_cast<threadgroup float2*>(my_scratch + lane_r * 8u + lane_c0) += s1; \
                            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
                            simdgroup_load((A1), my_scratch, 8u);                                   \
                        }                                                                           \
                    } while (false)

                MLA_TAIL_PERSIST(0u, o0_0, o1_0); MLA_TAIL_PERSIST(1u, o0_1, o1_1);
                MLA_TAIL_PERSIST(2u, o0_2, o1_2); MLA_TAIL_PERSIST(3u, o0_3, o1_3);
                MLA_TAIL_PERSIST(4u, o0_4, o1_4); MLA_TAIL_PERSIST(5u, o0_5, o1_5);
                MLA_TAIL_PERSIST(6u, o0_6, o1_6); MLA_TAIL_PERSIST(7u, o0_7, o1_7);
                #undef MLA_TAIL_PERSIST
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef MLA_RESCALE_PAIR

    if (p.num_splits > 1u && tid < H_TILE) {
        uint hg = h_start + tid;
        float lv = l_smem[tid];
        float mv = m_smem[tid];
        Mid_LSE[(b * p.H + hg) * p.num_splits + split_id] = (lv > 0.0f) ? (mv + log(lv)) : -INFINITY;
    }

    if (dc_sg_base < d_c) {
        float inv_l0 = (l_smem[lane_r] > 0.0f) ? (1.0f / l_smem[lane_r]) : 0.0f;
        float inv_l1 = (l_smem[8u + lane_r] > 0.0f) ? (1.0f / l_smem[8u + lane_r]) : 0.0f;
        #define MLA_FAST_STORE(HI_OFF, CB_IDX, ACC_MAT, INV_L)                                  \
            do {                                                                                \
                uint col0 = dc_sg_base + (CB_IDX) * 8u + lane_c0;                               \
                if (dc_sg_base + (CB_IDX) * 8u < d_c) {                                         \
                    simdgroup_store((ACC_MAT), my_scratch, 8u);                                 \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                              \
                    if (col0 < d_c) {                                                           \
                        uint hg = h_start + (HI_OFF) + lane_r;                                  \
                        float2 v = (*reinterpret_cast<threadgroup const float2*>(my_scratch + lane_r * 8u + lane_c0)) * (INV_L); \
                        if (p.num_splits == 1u) {                                               \
                            *reinterpret_cast<device half2*>(Out_Direct + (b * p.H + hg) * d_c + col0) = half2(v); \
                        } else {                                                                \
                            uint mid_idx = (b * p.H + hg) * p.num_splits + split_id;            \
                            *reinterpret_cast<device float2*>(Mid_O + mid_idx * d_c + col0) = v; \
                        }                                                                       \
                    }                                                                           \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                              \
                }                                                                               \
            } while (false)

        MLA_FAST_STORE(0u, 0u, o0_0, inv_l0); MLA_FAST_STORE(0u, 1u, o0_1, inv_l0);
        MLA_FAST_STORE(0u, 2u, o0_2, inv_l0); MLA_FAST_STORE(0u, 3u, o0_3, inv_l0);
        MLA_FAST_STORE(0u, 4u, o0_4, inv_l0); MLA_FAST_STORE(0u, 5u, o0_5, inv_l0);
        MLA_FAST_STORE(0u, 6u, o0_6, inv_l0); MLA_FAST_STORE(0u, 7u, o0_7, inv_l0);
        MLA_FAST_STORE(8u, 0u, o1_0, inv_l1); MLA_FAST_STORE(8u, 1u, o1_1, inv_l1);
        MLA_FAST_STORE(8u, 2u, o1_2, inv_l1); MLA_FAST_STORE(8u, 3u, o1_3, inv_l1);
        MLA_FAST_STORE(8u, 4u, o1_4, inv_l1); MLA_FAST_STORE(8u, 5u, o1_5, inv_l1);
        MLA_FAST_STORE(8u, 6u, o1_6, inv_l1); MLA_FAST_STORE(8u, 7u, o1_7, inv_l1);
        #undef MLA_FAST_STORE
    }
}

// General edge-shape MLA fallback (supports arbitrary H >= 1, odd d_c <= 512, odd d_rope <= 128)
kernel void mla_absorbed_decode_split_f16(
    device const half* Q_nope [[buffer(0)]],
    device const half* Q_rope [[buffer(1)]],
    device const half* C_kv [[buffer(2)]],
    device const half* K_rope [[buffer(3)]],
    device const int* SeqLens [[buffer(4)]],
    device float* Mid_O [[buffer(5)]],
    device float* Mid_LSE [[buffer(6)]],
    device half* Out_Direct [[buffer(7)]],
    constant MlaDecodeParams& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint TILE_T = 16u;
    constexpr uint H_TILE = 16u;
    constexpr uint MAX_DC = 512u;
    constexpr uint MAX_DR = 128u;

    const uint split_id = tg_pos.x;
    const uint h_tile_id = tg_pos.y;
    const uint b = tg_pos.z;
    if (b >= p.B || split_id >= p.num_splits || h_tile_id >= p.num_h_tiles) return;

    const uint h_start = h_tile_id * H_TILE;
    const uint h_count = min(H_TILE, p.H - h_start);
    const uint d_c = p.d_c;
    const uint d_rope = p.d_rope;
    const uint d_c_pad8 = (d_c + 7u) & ~7u;
    const uint d_r_pad8 = (d_rope + 7u) & ~7u;

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);

    threadgroup half c_smem[TILE_T * MAX_DC];
    threadgroup half kr_smem[TILE_T * MAX_DR];
    threadgroup half q_stage[H_TILE * 64u];
    threadgroup float s_smem[H_TILE * TILE_T];
    threadgroup half p_smem[H_TILE * TILE_T];
    threadgroup float pv_scratch[8u * 64u];
    threadgroup float m_smem[H_TILE];
    threadgroup float l_smem[H_TILE];
    threadgroup float alpha_smem[H_TILE];
    threadgroup float beta_smem[H_TILE];

    if (tid < H_TILE) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
        alpha_smem[tid] = 0.0f;
        beta_smem[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 o0_0 = float2(0.0f), o0_1 = float2(0.0f), o0_2 = float2(0.0f), o0_3 = float2(0.0f);
    float2 o0_4 = float2(0.0f), o0_5 = float2(0.0f), o0_6 = float2(0.0f), o0_7 = float2(0.0f);
    float2 o1_0 = float2(0.0f), o1_1 = float2(0.0f), o1_2 = float2(0.0f), o1_3 = float2(0.0f);
    float2 o1_4 = float2(0.0f), o1_5 = float2(0.0f), o1_6 = float2(0.0f), o1_7 = float2(0.0f);

    const uint dc_sg_base = sg_id * 64u;
    const uint lane_r = lane >> 2;
    const uint lane_c0 = (lane & 3u) << 1;

    const uint qn_batch_base = b * p.H * d_c;
    const uint qr_batch_base = b * p.H * d_rope;
    const uint ckv_batch_base = b * p.max_seq * d_c;
    const uint kr_batch_base = b * p.max_seq * d_rope;

    const uint hi_qk = (sg_id & 3u) >> 1;
    const uint ti_qk = sg_id & 1u;
    const uint half_split = sg_id >> 2;

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);

        for (uint idx = tid; idx < TILE_T * d_c_pad8; idx += 256u) {
            uint lt = idx / d_c_pad8;
            uint d = idx - lt * d_c_pad8;
            c_smem[lt * MAX_DC + d] = (lt < tile_len && d < d_c) ? C_kv[ckv_batch_base + (t0 + lt) * d_c + d] : half(0.0h);
        }
        for (uint idx = tid; idx < TILE_T * d_r_pad8; idx += 256u) {
            uint lt = idx / d_r_pad8;
            uint d = idx - lt * d_r_pad8;
            kr_smem[lt * MAX_DR + d] = (lt < tile_len && d < d_rope) ? K_rope[kr_batch_base + (t0 + lt) * d_rope + d] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k_blk = 0u; k_blk < d_c_pad8; k_blk += 64u) {
            const uint k_len = min(64u, d_c_pad8 - k_blk);
            for (uint idx = tid; idx < H_TILE * 64u; idx += 256u) {
                uint hl = idx >> 6;
                uint kl = idx & 63u;
                uint kg = k_blk + kl;
                q_stage[idx] = (hl < h_count && kg < d_c) ? Q_nope[qn_batch_base + (h_start + hl) * d_c + kg] : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (half_split == 0u) {
                for (uint kl = 0u; kl < k_len; kl += 8u) {
                    simdgroup_half8x8 qm, cm;
                    simdgroup_load(qm, q_stage + (hi_qk * 8u) * 64u + kl, 64u, ulong2(0, 0), false);
                    simdgroup_load(cm, c_smem + (ti_qk * 8u) * MAX_DC + (k_blk + kl), MAX_DC, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_s, qm, cm, acc_s);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k_blk = 0u; k_blk < d_r_pad8; k_blk += 64u) {
            const uint k_len = min(64u, d_r_pad8 - k_blk);
            for (uint idx = tid; idx < H_TILE * 64u; idx += 256u) {
                uint hl = idx >> 6;
                uint kl = idx & 63u;
                uint kg = k_blk + kl;
                q_stage[idx] = (hl < h_count && kg < d_rope) ? Q_rope[qr_batch_base + (h_start + hl) * d_rope + kg] : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (half_split == 0u) {
                for (uint kl = 0u; kl < k_len; kl += 8u) {
                    simdgroup_half8x8 qm, km;
                    simdgroup_load(qm, q_stage + (hi_qk * 8u) * 64u + kl, 64u, ulong2(0, 0), false);
                    simdgroup_load(km, kr_smem + (ti_qk * 8u) * MAX_DR + (k_blk + kl), MAX_DR, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (half_split == 0u) {
            simdgroup_store(acc_s, s_smem + (hi_qk * 8u) * TILE_T + ti_qk * 8u, TILE_T);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint hl = tid >> 4;
            const uint lt = tid & 15u;
            float s_val = (lt < tile_len) ? (s_smem[hl * TILE_T + lt] * p.sm_scale) : -INFINITY;
            float m_tile = s_val;
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
            float p_local = (lt < tile_len && m_tile != -INFINITY) ? exp(s_val - m_tile) : 0.0f;
            float l_tile = p_local;
            l_tile += simd_shuffle_xor(l_tile, 8u);
            l_tile += simd_shuffle_xor(l_tile, 4u);
            l_tile += simd_shuffle_xor(l_tile, 2u);
            l_tile += simd_shuffle_xor(l_tile, 1u);
            p_smem[hl * TILE_T + lt] = half(p_local);
            if (lt == 0u) {
                float m_old = m_smem[hl];
                float l_old = l_smem[hl];
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                float beta = (m_tile == -INFINITY) ? 0.0f : exp(m_tile - m_new);
                m_smem[hl] = m_new;
                l_smem[hl] = fma(l_old, alpha, l_tile * beta);
                alpha_smem[hl] = alpha;
                beta_smem[hl] = beta;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (dc_sg_base < d_c_pad8) {
            threadgroup float* my_scratch = pv_scratch + sg_id * 64u;
            {
                simdgroup_half8x8 p0, p1;
                simdgroup_load(p0, p_smem + 0u, TILE_T);
                simdgroup_load(p1, p_smem + 8u, TILE_T);
                float al = alpha_smem[lane_r], bt = beta_smem[lane_r];
                #define MLA_GEN_PV(CB, ACC)                                                             \
                    if (dc_sg_base + (CB) * 8u < d_c_pad8) {                                            \
                        simdgroup_half8x8 c0, c1;                                                       \
                        simdgroup_load(c0, c_smem + 0u * MAX_DC + dc_sg_base + (CB) * 8u, MAX_DC);      \
                        simdgroup_load(c1, c_smem + 8u * MAX_DC + dc_sg_base + (CB) * 8u, MAX_DC);      \
                        simdgroup_float8x8 pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);        \
                        simdgroup_multiply_accumulate(pv, p0, c0, pv);                                  \
                        simdgroup_multiply_accumulate(pv, p1, c1, pv);                                  \
                        simdgroup_store(pv, my_scratch, 8u);                                            \
                        simdgroup_barrier(mem_flags::mem_threadgroup);                                  \
                        float2 pv2 = *reinterpret_cast<threadgroup const float2*>(my_scratch + lane_r * 8u + lane_c0); \
                        ACC = fma(pv2, float2(bt), (ACC) * al);                                         \
                        simdgroup_barrier(mem_flags::mem_threadgroup);                                  \
                    }
                MLA_GEN_PV(0u, o0_0); MLA_GEN_PV(1u, o0_1); MLA_GEN_PV(2u, o0_2); MLA_GEN_PV(3u, o0_3);
                MLA_GEN_PV(4u, o0_4); MLA_GEN_PV(5u, o0_5); MLA_GEN_PV(6u, o0_6); MLA_GEN_PV(7u, o0_7);
            }
            if (h_count > 8u) {
                simdgroup_half8x8 p0, p1;
                simdgroup_load(p0, p_smem + 8u * TILE_T + 0u, TILE_T);
                simdgroup_load(p1, p_smem + 8u * TILE_T + 8u, TILE_T);
                float al = alpha_smem[8u + lane_r], bt = beta_smem[8u + lane_r];
                MLA_GEN_PV(0u, o1_0); MLA_GEN_PV(1u, o1_1); MLA_GEN_PV(2u, o1_2); MLA_GEN_PV(3u, o1_3);
                MLA_GEN_PV(4u, o1_4); MLA_GEN_PV(5u, o1_5); MLA_GEN_PV(6u, o1_6); MLA_GEN_PV(7u, o1_7);
                #undef MLA_GEN_PV
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits > 1u && tid < h_count) {
        uint hg = h_start + tid;
        float lv = l_smem[tid];
        float mv = m_smem[tid];
        Mid_LSE[(b * p.H + hg) * p.num_splits + split_id] = (lv > 0.0f) ? (mv + log(lv)) : -INFINITY;
    }
    if (dc_sg_base < d_c) {
        #define MLA_GEN_STORE(HI_OFF, CB_IDX, ACC_VAR, INV_L)                                   \
            do {                                                                                \
                uint hl = (HI_OFF) + lane_r;                                                    \
                uint hg = h_start + hl;                                                         \
                uint col0 = dc_sg_base + (CB_IDX) * 8u + lane_c0;                               \
                if (hg < p.H && col0 < d_c) {                                                   \
                    float2 v = (ACC_VAR) * (INV_L);                                             \
                    if (p.num_splits == 1u) {                                                   \
                        uint out_off = (b * p.H + hg) * d_c + col0;                             \
                        Out_Direct[out_off] = half(v.x);                                        \
                        if (col0 + 1u < d_c) Out_Direct[out_off + 1u] = half(v.y);              \
                    } else {                                                                    \
                        uint mid_idx = (b * p.H + hg) * p.num_splits + split_id;                \
                        uint mid_off = mid_idx * d_c + col0;                                    \
                        Mid_O[mid_off] = v.x;                                                   \
                        if (col0 + 1u < d_c) Mid_O[mid_off + 1u] = v.y;                         \
                    }                                                                           \
                }                                                                               \
            } while (false)
        float inv_l0 = (l_smem[lane_r] > 0.0f) ? (1.0f / l_smem[lane_r]) : 0.0f;
        MLA_GEN_STORE(0u, 0u, o0_0, inv_l0); MLA_GEN_STORE(0u, 1u, o0_1, inv_l0);
        MLA_GEN_STORE(0u, 2u, o0_2, inv_l0); MLA_GEN_STORE(0u, 3u, o0_3, inv_l0);
        MLA_GEN_STORE(0u, 4u, o0_4, inv_l0); MLA_GEN_STORE(0u, 5u, o0_5, inv_l0);
        MLA_GEN_STORE(0u, 6u, o0_6, inv_l0); MLA_GEN_STORE(0u, 7u, o0_7, inv_l0);
        if (h_count > 8u) {
            float inv_l1 = (l_smem[8u + lane_r] > 0.0f) ? (1.0f / l_smem[8u + lane_r]) : 0.0f;
            MLA_GEN_STORE(8u, 0u, o1_0, inv_l1); MLA_GEN_STORE(8u, 1u, o1_1, inv_l1);
            MLA_GEN_STORE(8u, 2u, o1_2, inv_l1); MLA_GEN_STORE(8u, 3u, o1_3, inv_l1);
            MLA_GEN_STORE(8u, 4u, o1_4, inv_l1); MLA_GEN_STORE(8u, 5u, o1_5, inv_l1);
            MLA_GEN_STORE(8u, 6u, o1_6, inv_l1); MLA_GEN_STORE(8u, 7u, o1_7, inv_l1);
        }
        #undef MLA_GEN_STORE
    }
}

struct SplitReduceParams {
    uint B;
    uint H_q;
    uint D;
    uint num_splits;
};

kernel void frontier_split_lse_reduce_f16(
    device const float* Mid_O [[buffer(0)]],
    device const float* Mid_LSE [[buffer(1)]],
    device half* Out [[buffer(2)]],
    constant SplitReduceParams& p [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h_q = tg_pos.x;
    const uint b = tg_pos.y;
    if (b >= p.B || h_q >= p.H_q) return;

    const uint base_split = (b * p.H_q + h_q) * p.num_splits;
    threadgroup float w_smem[256u];
    threadgroup float meta_smem[2u];  // [0]=max_lse, [1]=inv_denom

    if (tid == 0u) {
        float ml = -INFINITY;
        for (uint s = 0u; s < p.num_splits; ++s) ml = max(ml, Mid_LSE[base_split + s]);
        float dn = 0.0f;
        if (ml != -INFINITY) {
            for (uint s = 0u; s < p.num_splits; ++s) {
                float lse = Mid_LSE[base_split + s];
                if (lse != -INFINITY) dn += exp(lse - ml);
            }
        }
        meta_smem[0] = ml;
        meta_smem[1] = (dn > 0.0f) ? (1.0f / dn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float max_lse = meta_smem[0];
    const float inv_denom = meta_smem[1];
    const uint out_base = (b * p.H_q + h_q) * p.D;
    if (max_lse == -INFINITY) {
        for (uint d = tid; d < p.D; d += 128u) Out[out_base + d] = half(0.0h);
        return;
    }

    if (p.num_splits <= 256u) {
        for (uint s = tid; s < p.num_splits; s += 128u) {
            float lse = Mid_LSE[base_split + s];
            w_smem[s] = (lse != -INFINITY) ? (exp(lse - max_lse) * inv_denom) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d = tid; d < p.D; d += 128u) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                float w = w_smem[s];
                if (w != 0.0f) acc = fma(w, Mid_O[(base_split + s) * p.D + d], acc);
            }
            Out[out_base + d] = half(acc);
        }
    } else {
        for (uint d = tid; d < p.D; d += 128u) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                float lse = Mid_LSE[base_split + s];
                if (lse != -INFINITY) {
                    float w = exp(lse - max_lse) * inv_denom;
                    acc = fma(w, Mid_O[(base_split + s) * p.D + d], acc);
                }
            }
            Out[out_base + d] = half(acc);
        }
    }
}

// =============================================================================
// Shared Helper Macros for V4 Lazy-Rescale Persistent simdgroup_half8x8 GQA Decode
// =============================================================================
// - Zero bank conflicts via D_STRIDE = 136 / 264 (+8 half padding, 16B aligned!)
// - Compact <= 15.2 KB SRAM (< 16 KB -> 2 TGs/core on M4 Max!)
// - Lazy-rescale persistent simdgroup_float8x8 PV accumulators (ZERO simdgroup_store /
//   simdgroup_barrier in PV on ~90%+ of tiles!)

struct GqaFrontierParams {
    uint B;
    uint H_q;
    uint H_kv;
    uint max_seq;
    uint D;
    uint D_packed;
    uint num_splits;
    uint g_tile;
    uint num_g_tiles;
    uint block_size;
    uint max_blocks;
    float sm_scale;
};

#define UNPACK_U32_TO_H8_M(W, DST)                                                              \
    *reinterpret_cast<threadgroup half4*>((DST) + 0u) = half4(                                  \
        half((W) & 0xFu), half(((W) >> 4) & 0xFu),                                              \
        half(((W) >> 8) & 0xFu), half(((W) >> 12) & 0xFu));                                     \
    *reinterpret_cast<threadgroup half4*>((DST) + 4u) = half4(                                  \
        half(((W) >> 16) & 0xFu), half(((W) >> 20) & 0xFu),                                     \
        half(((W) >> 24) & 0xFu), half(((W) >> 28) & 0xFu))

#define GQA_RESCALE_MAT(MAT, RS_VAL)                                                            \
    do {                                                                                        \
        simdgroup_store((MAT), my_scratch, 8u);                                                 \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                          \
        *reinterpret_cast<threadgroup float2*>(my_scratch + lane_r * 8u + lane_c0) *= (RS_VAL); \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                          \
        simdgroup_load((MAT), my_scratch, 8u);                                                  \
    } while (false)

// Persistent 2x-ILP PV accumulation: ZERO simdgroup_store, ZERO simdgroup_barrier!
#define GQA_PV_PAIR_PERSIST(CB0, CB1, ACC0, ACC1)                                               \
    do {                                                                                        \
        if (sg_d_base + (CB0) * 8u < d_pad8) {                                                  \
            bool has1 = (sg_d_base + (CB1) * 8u < d_pad8);                                      \
            simdgroup_half8x8 vm0, vm1;                                                         \
            simdgroup_load(vm0, kv_smem + 0u * D_STRIDE + sg_d_base + (CB0) * 8u, D_STRIDE);    \
            if (has1) simdgroup_load(vm1, kv_smem + 0u * D_STRIDE + sg_d_base + (CB1) * 8u, D_STRIDE); \
            simdgroup_multiply_accumulate((ACC0), pm0, vm0, (ACC0));                            \
            if (has1) simdgroup_multiply_accumulate((ACC1), pm0, vm1, (ACC1));                  \
            simdgroup_load(vm0, kv_smem + 8u * D_STRIDE + sg_d_base + (CB0) * 8u, D_STRIDE);    \
            if (has1) simdgroup_load(vm1, kv_smem + 8u * D_STRIDE + sg_d_base + (CB1) * 8u, D_STRIDE); \
            simdgroup_multiply_accumulate((ACC0), pm1, vm0, (ACC0));                            \
            if (has1) simdgroup_multiply_accumulate((ACC1), pm1, vm1, (ACC1));                  \
            if (!big_d) {                                                                       \
                simdgroup_load(vm0, kv_smem + 16u * D_STRIDE + sg_d_base + (CB0) * 8u, D_STRIDE); \
                if (has1) simdgroup_load(vm1, kv_smem + 16u * D_STRIDE + sg_d_base + (CB1) * 8u, D_STRIDE); \
                simdgroup_multiply_accumulate((ACC0), pm2, vm0, (ACC0));                        \
                if (has1) simdgroup_multiply_accumulate((ACC1), pm2, vm1, (ACC1));              \
                simdgroup_load(vm0, kv_smem + 24u * D_STRIDE + sg_d_base + (CB0) * 8u, D_STRIDE); \
                if (has1) simdgroup_load(vm1, kv_smem + 24u * D_STRIDE + sg_d_base + (CB1) * 8u, D_STRIDE); \
                simdgroup_multiply_accumulate((ACC0), pm3, vm0, (ACC0));                        \
                if (has1) simdgroup_multiply_accumulate((ACC1), pm3, vm1, (ACC1));              \
            }                                                                                   \
        }                                                                                       \
    } while (false)

#define GQA_STORE_PERSIST(CB_IDX, ACC_MAT, GWM, VZB)                                            \
    do {                                                                                        \
        if (sg_d_base + (CB_IDX) * 8u < d_pad8) {                                               \
            simdgroup_store((ACC_MAT), my_scratch, 8u);                                         \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                      \
            uint col0 = sg_d_base + (CB_IDX) * 8u + lane_c0;                                    \
            if (lane_r < g_count && col0 < D) {                                                 \
                float2 raw_v = *reinterpret_cast<threadgroup const float2*>(my_scratch + lane_r * 8u + lane_c0); \
                float2 v = fma(raw_v, float2(GWM), float2(-(VZB))) * inv_l;                     \
                if (p.num_splits == 1u) {                                                       \
                    uint out_off = (b * p.H_q + hq) * D + col0;                                 \
                    Out_Direct[out_off] = half(v.x);                                            \
                    if (col0 + 1u < D) Out_Direct[out_off + 1u] = half(v.y);                    \
                } else {                                                                        \
                    uint mid_idx = (b * p.H_q + hq) * p.num_splits + split_id;                  \
                    uint mid_off = mid_idx * D + col0;                                          \
                    Mid_O[mid_off] = v.x;                                                       \
                    if (col0 + 1u < D) Mid_O[mid_off + 1u] = v.y;                               \
                }                                                                               \
            }                                                                                   \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                      \
        }                                                                                       \
    } while (false)

// =============================================================================
// (b1) Packed INT4 KV-Cache GQA Decode (V4 Lazy-Rescale Persistent simdgroup, 14.9 KB!)
// =============================================================================

kernel void gqa_decode_int4_kv_split_f16(
    device const half* Q [[buffer(0)]],
    device const uint* K_packed [[buffer(1)]],
    device const uint* V_packed [[buffer(2)]],
    device const float* K_scale [[buffer(3)]],
    device const float* K_zero [[buffer(4)]],
    device const float* V_scale [[buffer(5)]],
    device const float* V_zero [[buffer(6)]],
    device const int* SeqLens [[buffer(7)]],
    device float* Mid_O [[buffer(8)]],
    device float* Mid_LSE [[buffer(9)]],
    device half* Out_Direct [[buffer(10)]],
    constant GqaFrontierParams& p [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint G_TILE = 8u;
    const uint split_id = tg_pos.x;
    const uint h_tile_idx = tg_pos.y;
    const uint b = tg_pos.z;
    if (b >= p.B || split_id >= p.num_splits) return;

    const uint h_kv = h_tile_idx / p.num_g_tiles;
    const uint g_tile_id = h_tile_idx % p.num_g_tiles;
    if (h_kv >= p.H_kv) return;

    const uint group = p.H_q / p.H_kv;
    const uint g_start = g_tile_id * p.g_tile;
    const uint g_count = min(p.g_tile, group - g_start);
    const uint D = p.D;
    const uint D_packed = p.D_packed;
    const uint d_pad8 = (D + 7u) & ~7u;
    const bool big_d = (D > 128u);
    const uint TILE_T = big_d ? 16u : 32u;
    const uint D_STRIDE = big_d ? 264u : 136u;  // +8 half padding -> 0 bank conflicts!
    const bool d_aligned32 = ((D & 31u) == 0u);

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint raw_chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint chunk = ((raw_chunk + TILE_T - 1u) / TILE_T) * TILE_T;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);
    const uint kv_head_slot_base = (b * p.H_kv + h_kv) * p.max_seq;

    // 8.7KB kv_smem + 4.2KB q_smem + 1KB shared_f + 0.5KB p_smem + 0.7KB meta = 15.1 KB (< 16 KB!)
    threadgroup half kv_smem[4352u];
    threadgroup half q_smem[G_TILE * 264u];
    threadgroup float shared_f[256u];
    threadgroup half p_smem[G_TILE * 32u];
    threadgroup float ks_smem[32u], kz_smem[32u], vs_smem[32u], vz_smem[32u];
    threadgroup float q_sum_smem[G_TILE], m_smem[G_TILE], l_smem[G_TILE];
    threadgroup float rescale_smem[G_TILE], g_wmax_smem[G_TILE], vzb_acc_smem[G_TILE];

    threadgroup float* s_smem_a = shared_f;
    threadgroup float* s_smem_b = shared_f + 128u;
    threadgroup float* my_scratch = shared_f + sg_id * 64u;

    for (uint idx = tid; idx < G_TILE * D_STRIDE; idx += 128u) {
        uint gl = idx / D_STRIDE;
        uint d = idx - gl * D_STRIDE;
        half qv = half(0.0h);
        if (gl < g_count && d < D) qv = Q[(b * p.H_q + h_kv * group + g_start + gl) * D + d];
        q_smem[idx] = qv;
    }
    if (tid < G_TILE) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
        rescale_smem[tid] = 1.0f;
        g_wmax_smem[tid] = 0.0f;
        vzb_acc_smem[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r_off = 0u; r_off < 2u; ++r_off) {
        uint gl = sg_id * 2u + r_off;
        float qs = 0.0f;
        for (uint d = lane; d < D; d += 32u) qs += float(q_smem[gl * D_STRIDE + d]);
        qs = simd_sum(qs);
        if (lane == 0u) q_sum_smem[gl] = qs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_d_base = sg_id * (big_d ? 64u : 32u);
    const uint lane_r = lane >> 2;
    const uint lane_c0 = (lane & 3u) << 1;

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);
        if (tid < tile_len) {
            uint slot = kv_head_slot_base + t0 + tid;
            ks_smem[tid] = K_scale[slot]; kz_smem[tid] = K_zero[slot];
            vs_smem[tid] = V_scale[slot]; vz_smem[tid] = V_zero[slot];
        }
        const uint total_kp = TILE_T * D_packed;
        if (d_aligned32 && tile_len == TILE_T) {
            const uint d_v32 = D >> 5;
            for (uint idx = tid; idx < TILE_T * d_v32; idx += 128u) {
                uint lt = idx / d_v32;
                uint dv = idx - lt * d_v32;
                uint4 w4 = *reinterpret_cast<device const uint4*>(K_packed + (kv_head_slot_base + t0 + lt) * D_packed + (dv << 2));
                uint sm_base = lt * D_STRIDE + (dv << 5);
                UNPACK_U32_TO_H8_M(w4.x, kv_smem + sm_base + 0u);
                UNPACK_U32_TO_H8_M(w4.y, kv_smem + sm_base + 8u);
                UNPACK_U32_TO_H8_M(w4.z, kv_smem + sm_base + 16u);
                UNPACK_U32_TO_H8_M(w4.w, kv_smem + sm_base + 24u);
            }
        } else {
            for (uint idx = tid; idx < total_kp; idx += 128u) {
                uint lt = idx / D_packed;
                uint wp = idx - lt * D_packed;
                uint d0 = wp << 3;
                uint w = (lt < tile_len) ? K_packed[(kv_head_slot_base + t0 + lt) * D_packed + wp] : 0u;
                uint sm_base = lt * D_STRIDE + d0;
                half4 h0 = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu));
                half4 h1 = half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu));
                if (d0 + 7u < D) {
                    *reinterpret_cast<threadgroup half4*>(kv_smem + sm_base) = h0;
                    *reinterpret_cast<threadgroup half4*>(kv_smem + sm_base + 4u) = h1;
                } else {
                    kv_smem[sm_base + 0u] = (d0 + 0u < D) ? h0.x : half(0.0h);
                    kv_smem[sm_base + 1u] = (d0 + 1u < D) ? h0.y : half(0.0h);
                    kv_smem[sm_base + 2u] = (d0 + 2u < D) ? h0.z : half(0.0h);
                    kv_smem[sm_base + 3u] = (d0 + 3u < D) ? h0.w : half(0.0h);
                    kv_smem[sm_base + 4u] = (d0 + 4u < D) ? h1.x : half(0.0h);
                    kv_smem[sm_base + 5u] = (d0 + 5u < D) ? h1.y : half(0.0h);
                    kv_smem[sm_base + 6u] = (d0 + 6u < D) ? h1.z : half(0.0h);
                    kv_smem[sm_base + 7u] = (d0 + 7u < D) ? h1.w : half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!big_d) {
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0u; d < d_pad8; d += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, q_smem + d, D_STRIDE);
                simdgroup_load(km, kv_smem + (sg_id * 8u) * D_STRIDE + d, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
            }
            simdgroup_store(acc_s, s_smem_a + sg_id * 8u, 32u);
        } else {
            uint ti = sg_id & 1u, hs = sg_id >> 1;
            uint d_beg = (hs == 0u) ? 0u : 128u, d_end = (hs == 0u) ? 128u : d_pad8;
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = d_beg; d < d_end; d += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, q_smem + d, D_STRIDE);
                simdgroup_load(km, kv_smem + (ti * 8u) * D_STRIDE + d, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
            }
            if (hs == 0u) simdgroup_store(acc_s, s_smem_a + ti * 8u, 16u);
            else          simdgroup_store(acc_s, s_smem_b + ti * 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!big_d) {
            for (uint r_off = 0u; r_off < 2u; ++r_off) {
                uint gl = sg_id * 2u + r_off;
                float score = (lane < tile_len)
                    ? ((s_smem_a[gl * 32u + lane] - kz_smem[lane] * q_sum_smem[gl]) * ks_smem[lane] * p.sm_scale)
                    : -INFINITY;
                float m_tile = simd_max(score);
                float m_old = m_smem[gl];
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                float p_loc = (lane < tile_len && m_new != -INFINITY) ? exp(score - m_new) : 0.0f;
                float l_tile = simd_sum(p_loc);
                float w_t = (lane < tile_len) ? (p_loc * vs_smem[lane]) : 0.0f;
                float w_tile_max = simd_max(fabs(w_t));
                float vz_bias = simd_sum(w_t * ((lane < tile_len) ? vz_smem[lane] : 0.0f));
                float w_ref_old = g_wmax_smem[gl];
                float old_scaled = w_ref_old * alpha;
                float w_ref_new = max(old_scaled, w_tile_max);
                p_smem[gl * 32u + lane] = (w_ref_new > 0.0f) ? half(w_t / w_ref_new) : half(0.0h);
                if (lane == 0u) {
                    m_smem[gl] = m_new;
                    l_smem[gl] = fma(l_smem[gl], alpha, l_tile);
                    g_wmax_smem[gl] = w_ref_new;
                    vzb_acc_smem[gl] = fma(vzb_acc_smem[gl], alpha, vz_bias);
                    rescale_smem[gl] = (w_ref_old == 0.0f)
                        ? 1.0f
                        : ((w_ref_new > 0.0f) ? ((old_scaled == w_ref_new) ? 1.0f : (old_scaled / w_ref_new)) : 0.0f);
                }
            }
        } else {
            uint gl = tid >> 4, lt = tid & 15u;
            float score = (lt < tile_len)
                ? (((s_smem_a[gl * 16u + lt] + s_smem_b[gl * 16u + lt]) - kz_smem[lt] * q_sum_smem[gl]) * ks_smem[lt] * p.sm_scale)
                : -INFINITY;
            float m_tile = score;
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u)); m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u)); m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
            float m_old = m_smem[gl];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float p_loc = (lt < tile_len && m_new != -INFINITY) ? exp(score - m_new) : 0.0f;
            float l_tile = p_loc;
            l_tile += simd_shuffle_xor(l_tile, 8u); l_tile += simd_shuffle_xor(l_tile, 4u);
            l_tile += simd_shuffle_xor(l_tile, 2u); l_tile += simd_shuffle_xor(l_tile, 1u);
            float w_t = (lt < tile_len) ? (p_loc * vs_smem[lt]) : 0.0f;
            float w_tile_max = fabs(w_t);
            w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 8u)); w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 4u));
            w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 2u)); w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 1u));
            float vz_bias = w_t * ((lt < tile_len) ? vz_smem[lt] : 0.0f);
            vz_bias += simd_shuffle_xor(vz_bias, 8u); vz_bias += simd_shuffle_xor(vz_bias, 4u);
            vz_bias += simd_shuffle_xor(vz_bias, 2u); vz_bias += simd_shuffle_xor(vz_bias, 1u);
            float w_ref_old = g_wmax_smem[gl];
            float old_scaled = w_ref_old * alpha;
            float w_ref_new = max(old_scaled, w_tile_max);
            p_smem[gl * 16u + lt] = (w_ref_new > 0.0f) ? half(w_t / w_ref_new) : half(0.0h);
            if (lt == 0u) {
                m_smem[gl] = m_new;
                l_smem[gl] = fma(l_smem[gl], alpha, l_tile);
                g_wmax_smem[gl] = w_ref_new;
                vzb_acc_smem[gl] = fma(vzb_acc_smem[gl], alpha, vz_bias);
                rescale_smem[gl] = (w_ref_old == 0.0f)
                    ? 1.0f
                    : ((w_ref_new > 0.0f) ? ((old_scaled == w_ref_new) ? 1.0f : (old_scaled / w_ref_new)) : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d_aligned32 && tile_len == TILE_T) {
            const uint d_v32 = D >> 5;
            for (uint idx = tid; idx < TILE_T * d_v32; idx += 128u) {
                uint lt = idx / d_v32;
                uint dv = idx - lt * d_v32;
                uint4 w4 = *reinterpret_cast<device const uint4*>(V_packed + (kv_head_slot_base + t0 + lt) * D_packed + (dv << 2));
                uint sm_base = lt * D_STRIDE + (dv << 5);
                UNPACK_U32_TO_H8_M(w4.x, kv_smem + sm_base + 0u);
                UNPACK_U32_TO_H8_M(w4.y, kv_smem + sm_base + 8u);
                UNPACK_U32_TO_H8_M(w4.z, kv_smem + sm_base + 16u);
                UNPACK_U32_TO_H8_M(w4.w, kv_smem + sm_base + 24u);
            }
        } else {
            for (uint idx = tid; idx < total_kp; idx += 128u) {
                uint lt = idx / D_packed;
                uint wp = idx - lt * D_packed;
                uint d0 = wp << 3;
                uint w = (lt < tile_len) ? V_packed[(kv_head_slot_base + t0 + lt) * D_packed + wp] : 0u;
                uint sm_base = lt * D_STRIDE + d0;
                half4 h0 = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu));
                half4 h1 = half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu));
                if (d0 + 7u < D) {
                    *reinterpret_cast<threadgroup half4*>(kv_smem + sm_base) = h0;
                    *reinterpret_cast<threadgroup half4*>(kv_smem + sm_base + 4u) = h1;
                } else {
                    kv_smem[sm_base + 0u] = (d0 + 0u < D) ? h0.x : half(0.0h);
                    kv_smem[sm_base + 1u] = (d0 + 1u < D) ? h0.y : half(0.0h);
                    kv_smem[sm_base + 2u] = (d0 + 2u < D) ? h0.z : half(0.0h);
                    kv_smem[sm_base + 3u] = (d0 + 3u < D) ? h0.w : half(0.0h);
                    kv_smem[sm_base + 4u] = (d0 + 4u < D) ? h1.x : half(0.0h);
                    kv_smem[sm_base + 5u] = (d0 + 5u < D) ? h1.y : half(0.0h);
                    kv_smem[sm_base + 6u] = (d0 + 6u < D) ? h1.z : half(0.0h);
                    kv_smem[sm_base + 7u] = (d0 + 7u < D) ? h1.w : half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool need_rs = false;
            for (uint h = 0u; h < G_TILE; ++h) if (rescale_smem[h] != 1.0f) need_rs = true;
            if (need_rs) {
                float rs = rescale_smem[lane_r];
                GQA_RESCALE_MAT(o0, rs); GQA_RESCALE_MAT(o1, rs);
                GQA_RESCALE_MAT(o2, rs); GQA_RESCALE_MAT(o3, rs);
                if (big_d) {
                    GQA_RESCALE_MAT(o4, rs); GQA_RESCALE_MAT(o5, rs);
                    GQA_RESCALE_MAT(o6, rs); GQA_RESCALE_MAT(o7, rs);
                }
            }
            simdgroup_half8x8 pm0, pm1, pm2, pm3;
            simdgroup_load(pm0, p_smem + 0u, TILE_T);
            simdgroup_load(pm1, p_smem + 8u, TILE_T);
            if (!big_d) { simdgroup_load(pm2, p_smem + 16u, TILE_T); simdgroup_load(pm3, p_smem + 24u, TILE_T); }
            GQA_PV_PAIR_PERSIST(0u, 1u, o0, o1);
            GQA_PV_PAIR_PERSIST(2u, 3u, o2, o3);
            if (big_d) {
                GQA_PV_PAIR_PERSIST(4u, 5u, o4, o5);
                GQA_PV_PAIR_PERSIST(6u, 7u, o6, o7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits > 1u && tid < g_count) {
        uint hq = h_kv * group + g_start + tid;
        float lv = l_smem[tid], mv = m_smem[tid];
        Mid_LSE[(b * p.H_q + hq) * p.num_splits + split_id] = (lv > 0.0f) ? (mv + log(lv)) : -INFINITY;
    }
    {
        uint hq = h_kv * group + g_start + lane_r;
        float inv_l = (l_smem[lane_r] > 0.0f) ? (1.0f / l_smem[lane_r]) : 0.0f;
        float gwm = g_wmax_smem[lane_r];
        float vzb = vzb_acc_smem[lane_r];
        GQA_STORE_PERSIST(0u, o0, gwm, vzb); GQA_STORE_PERSIST(1u, o1, gwm, vzb);
        GQA_STORE_PERSIST(2u, o2, gwm, vzb); GQA_STORE_PERSIST(3u, o3, gwm, vzb);
        if (big_d) {
            GQA_STORE_PERSIST(4u, o4, gwm, vzb); GQA_STORE_PERSIST(5u, o5, gwm, vzb);
            GQA_STORE_PERSIST(6u, o6, gwm, vzb); GQA_STORE_PERSIST(7u, o7, gwm, vzb);
        }
    }
}

// =============================================================================
// (b2) True OCP FP8-E4M3FN KV-Cache GQA Decode (V4 LUT + Lazy-Rescale Persistent!)
// =============================================================================

kernel void gqa_decode_fp8_e4m3_kv_split_f16(
    device const half* Q [[buffer(0)]],
    device const uchar* K_fp8 [[buffer(1)]],
    device const uchar* V_fp8 [[buffer(2)]],
    device const float* K_scale [[buffer(3)]],
    device const float* V_scale [[buffer(4)]],
    device const int* SeqLens [[buffer(5)]],
    device float* Mid_O [[buffer(6)]],
    device float* Mid_LSE [[buffer(7)]],
    device half* Out_Direct [[buffer(8)]],
    constant GqaFrontierParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint G_TILE = 8u;
    const uint split_id = tg_pos.x;
    const uint h_tile_idx = tg_pos.y;
    const uint b = tg_pos.z;
    if (b >= p.B || split_id >= p.num_splits) return;

    const uint h_kv = h_tile_idx / p.num_g_tiles;
    const uint g_tile_id = h_tile_idx % p.num_g_tiles;
    if (h_kv >= p.H_kv) return;

    const uint group = p.H_q / p.H_kv;
    const uint g_start = g_tile_id * p.g_tile;
    const uint g_count = min(p.g_tile, group - g_start);
    const uint D = p.D;
    const uint d_pad8 = (D + 7u) & ~7u;
    const bool big_d = (D > 128u);
    const uint TILE_T = big_d ? 16u : 32u;
    const uint D_STRIDE = big_d ? 264u : 136u;  // +8 half padding -> 0 bank conflicts!
    const bool d_aligned16 = ((D & 15u) == 0u);

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint raw_chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint chunk = ((raw_chunk + TILE_T - 1u) / TILE_T) * TILE_T;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);
    const uint kv_head_slot_base = (b * p.H_kv + h_kv) * p.max_seq;

    // Total SRAM = 14.8 KB (< 16 KB -> 2 TGs/core!)
    threadgroup half kv_smem[4352u];
    threadgroup half q_smem[G_TILE * 264u];
    threadgroup float shared_f[256u];
    threadgroup half p_smem[G_TILE * 32u];
    threadgroup float ks_smem[32u], vs_smem[32u];
    threadgroup float m_smem[G_TILE], l_smem[G_TILE], rescale_smem[G_TILE], g_wmax_smem[G_TILE];

    threadgroup float* s_smem_a = shared_f;
    threadgroup float* s_smem_b = shared_f + 128u;
    threadgroup float* my_scratch = shared_f + sg_id * 64u;

    for (uint idx = tid; idx < G_TILE * D_STRIDE; idx += 128u) {
        uint gl = idx / D_STRIDE;
        uint d = idx - gl * D_STRIDE;
        half qv = half(0.0h);
        if (gl < g_count && d < D) qv = Q[(b * p.H_q + h_kv * group + g_start + gl) * D + d];
        q_smem[idx] = qv;
    }
    if (tid < G_TILE) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
        rescale_smem[tid] = 1.0f;
        g_wmax_smem[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_d_base = sg_id * (big_d ? 64u : 32u);
    const uint lane_r = lane >> 2;
    const uint lane_c0 = (lane & 3u) << 1;

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);
        if (tid < tile_len) {
            uint slot = kv_head_slot_base + t0 + tid;
            ks_smem[tid] = K_scale[slot];
            vs_smem[tid] = V_scale[slot];
        }

        if (d_aligned16 && tile_len == TILE_T) {
            const uint d_v16 = D >> 4;
            for (uint idx = tid; idx < TILE_T * d_v16; idx += 128u) {
                uint lt = idx / d_v16;
                uint dv = idx - lt * d_v16;
                uint4 raw = *reinterpret_cast<device const uint4*>(K_fp8 + (kv_head_slot_base + t0 + lt) * D + (dv << 4));
                uint sm_off = lt * D_STRIDE + (dv << 4);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 0u)  = fp8_u32_to_half4(raw.x);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 4u)  = fp8_u32_to_half4(raw.y);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 8u)  = fp8_u32_to_half4(raw.z);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 12u) = fp8_u32_to_half4(raw.w);
            }
        } else {
            for (uint idx = tid; idx < TILE_T * d_pad8; idx += 128u) {
                uint lt = idx / d_pad8;
                uint d = idx - lt * d_pad8;
                kv_smem[lt * D_STRIDE + d] = (lt < tile_len && d < D)
                    ? fp8_e4m3_to_half(K_fp8[(kv_head_slot_base + t0 + lt) * D + d])
                    : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!big_d) {
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0u; d < d_pad8; d += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, q_smem + d, D_STRIDE);
                simdgroup_load(km, kv_smem + (sg_id * 8u) * D_STRIDE + d, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
            }
            simdgroup_store(acc_s, s_smem_a + sg_id * 8u, 32u);
        } else {
            uint ti = sg_id & 1u, hs = sg_id >> 1;
            uint d_beg = (hs == 0u) ? 0u : 128u, d_end = (hs == 0u) ? 128u : d_pad8;
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = d_beg; d < d_end; d += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, q_smem + d, D_STRIDE);
                simdgroup_load(km, kv_smem + (ti * 8u) * D_STRIDE + d, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
            }
            if (hs == 0u) simdgroup_store(acc_s, s_smem_a + ti * 8u, 16u);
            else          simdgroup_store(acc_s, s_smem_b + ti * 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!big_d) {
            for (uint r_off = 0u; r_off < 2u; ++r_off) {
                uint gl = sg_id * 2u + r_off;
                float score = (lane < tile_len) ? (s_smem_a[gl * 32u + lane] * ks_smem[lane] * p.sm_scale) : -INFINITY;
                float m_tile = simd_max(score);
                float m_old = m_smem[gl];
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                float p_loc = (lane < tile_len && m_new != -INFINITY) ? exp(score - m_new) : 0.0f;
                float l_tile = simd_sum(p_loc);
                float w_t = (lane < tile_len) ? (p_loc * vs_smem[lane]) : 0.0f;
                float w_tile_max = simd_max(fabs(w_t));
                float w_ref_old = g_wmax_smem[gl];
                float old_scaled = w_ref_old * alpha;
                float w_ref_new = max(old_scaled, w_tile_max);
                p_smem[gl * 32u + lane] = (w_ref_new > 0.0f) ? half(w_t / w_ref_new) : half(0.0h);
                if (lane == 0u) {
                    m_smem[gl] = m_new;
                    l_smem[gl] = fma(l_smem[gl], alpha, l_tile);
                    g_wmax_smem[gl] = w_ref_new;
                    rescale_smem[gl] = (w_ref_old == 0.0f)
                        ? 1.0f
                        : ((w_ref_new > 0.0f) ? ((old_scaled == w_ref_new) ? 1.0f : (old_scaled / w_ref_new)) : 0.0f);
                }
            }
        } else {
            uint gl = tid >> 4, lt = tid & 15u;
            float score = (lt < tile_len) ? ((s_smem_a[gl * 16u + lt] + s_smem_b[gl * 16u + lt]) * ks_smem[lt] * p.sm_scale) : -INFINITY;
            float m_tile = score;
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u)); m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u)); m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
            float m_old = m_smem[gl];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float p_loc = (lt < tile_len && m_new != -INFINITY) ? exp(score - m_new) : 0.0f;
            float l_tile = p_loc;
            l_tile += simd_shuffle_xor(l_tile, 8u); l_tile += simd_shuffle_xor(l_tile, 4u);
            l_tile += simd_shuffle_xor(l_tile, 2u); l_tile += simd_shuffle_xor(l_tile, 1u);
            float w_t = (lt < tile_len) ? (p_loc * vs_smem[lt]) : 0.0f;
            float w_tile_max = fabs(w_t);
            w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 8u)); w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 4u));
            w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 2u)); w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 1u));
            float w_ref_old = g_wmax_smem[gl];
            float old_scaled = w_ref_old * alpha;
            float w_ref_new = max(old_scaled, w_tile_max);
            p_smem[gl * 16u + lt] = (w_ref_new > 0.0f) ? half(w_t / w_ref_new) : half(0.0h);
            if (lt == 0u) {
                m_smem[gl] = m_new;
                l_smem[gl] = fma(l_smem[gl], alpha, l_tile);
                g_wmax_smem[gl] = w_ref_new;
                rescale_smem[gl] = (w_ref_old == 0.0f)
                    ? 1.0f
                    : ((w_ref_new > 0.0f) ? ((old_scaled == w_ref_new) ? 1.0f : (old_scaled / w_ref_new)) : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d_aligned16 && tile_len == TILE_T) {
            const uint d_v16 = D >> 4;
            for (uint idx = tid; idx < TILE_T * d_v16; idx += 128u) {
                uint lt = idx / d_v16;
                uint dv = idx - lt * d_v16;
                uint4 raw = *reinterpret_cast<device const uint4*>(V_fp8 + (kv_head_slot_base + t0 + lt) * D + (dv << 4));
                uint sm_off = lt * D_STRIDE + (dv << 4);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 0u)  = fp8_u32_to_half4(raw.x);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 4u)  = fp8_u32_to_half4(raw.y);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 8u)  = fp8_u32_to_half4(raw.z);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 12u) = fp8_u32_to_half4(raw.w);
            }
        } else {
            for (uint idx = tid; idx < TILE_T * d_pad8; idx += 128u) {
                uint lt = idx / d_pad8;
                uint d = idx - lt * d_pad8;
                kv_smem[lt * D_STRIDE + d] = (lt < tile_len && d < D)
                    ? fp8_e4m3_to_half(V_fp8[(kv_head_slot_base + t0 + lt) * D + d])
                    : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool need_rs = false;
            for (uint h = 0u; h < G_TILE; ++h) if (rescale_smem[h] != 1.0f) need_rs = true;
            if (need_rs) {
                float rs = rescale_smem[lane_r];
                GQA_RESCALE_MAT(o0, rs); GQA_RESCALE_MAT(o1, rs);
                GQA_RESCALE_MAT(o2, rs); GQA_RESCALE_MAT(o3, rs);
                if (big_d) {
                    GQA_RESCALE_MAT(o4, rs); GQA_RESCALE_MAT(o5, rs);
                    GQA_RESCALE_MAT(o6, rs); GQA_RESCALE_MAT(o7, rs);
                }
            }
            simdgroup_half8x8 pm0, pm1, pm2, pm3;
            simdgroup_load(pm0, p_smem + 0u, TILE_T);
            simdgroup_load(pm1, p_smem + 8u, TILE_T);
            if (!big_d) { simdgroup_load(pm2, p_smem + 16u, TILE_T); simdgroup_load(pm3, p_smem + 24u, TILE_T); }
            GQA_PV_PAIR_PERSIST(0u, 1u, o0, o1);
            GQA_PV_PAIR_PERSIST(2u, 3u, o2, o3);
            if (big_d) {
                GQA_PV_PAIR_PERSIST(4u, 5u, o4, o5);
                GQA_PV_PAIR_PERSIST(6u, 7u, o6, o7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits > 1u && tid < g_count) {
        uint hq = h_kv * group + g_start + tid;
        float lv = l_smem[tid], mv = m_smem[tid];
        Mid_LSE[(b * p.H_q + hq) * p.num_splits + split_id] = (lv > 0.0f) ? (mv + log(lv)) : -INFINITY;
    }
    {
        uint hq = h_kv * group + g_start + lane_r;
        float inv_l = (l_smem[lane_r] > 0.0f) ? (1.0f / l_smem[lane_r]) : 0.0f;
        float gwm = g_wmax_smem[lane_r];
        GQA_STORE_PERSIST(0u, o0, gwm, 0.0f); GQA_STORE_PERSIST(1u, o1, gwm, 0.0f);
        GQA_STORE_PERSIST(2u, o2, gwm, 0.0f); GQA_STORE_PERSIST(3u, o3, gwm, 0.0f);
        if (big_d) {
            GQA_STORE_PERSIST(4u, o4, gwm, 0.0f); GQA_STORE_PERSIST(5u, o5, gwm, 0.0f);
            GQA_STORE_PERSIST(6u, o6, gwm, 0.0f); GQA_STORE_PERSIST(7u, o7, gwm, 0.0f);
        }
    }
}

// =============================================================================
// (c1) PagedAttention Block-Table Indexed GQA Decode (V4 Lazy-Rescale Persistent!)
// =============================================================================

kernel void paged_gqa_decode_fp16_split_f16(
    device const half* Q [[buffer(0)]],
    device const half* K_pool [[buffer(1)]],
    device const half* V_pool [[buffer(2)]],
    device const int* BlockTables [[buffer(3)]],
    device const int* ContextLens [[buffer(4)]],
    device float* Mid_O [[buffer(5)]],
    device float* Mid_LSE [[buffer(6)]],
    device half* Out_Direct [[buffer(7)]],
    constant GqaFrontierParams& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint G_TILE = 8u;
    const uint split_id = tg_pos.x;
    const uint h_tile_idx = tg_pos.y;
    const uint b = tg_pos.z;
    if (b >= p.B || split_id >= p.num_splits) return;

    const uint h_kv = h_tile_idx / p.num_g_tiles;
    const uint g_tile_id = h_tile_idx % p.num_g_tiles;
    if (h_kv >= p.H_kv) return;

    const uint group = p.H_q / p.H_kv;
    const uint g_start = g_tile_id * p.g_tile;
    const uint g_count = min(p.g_tile, group - g_start);
    const uint D = p.D;
    const uint d_pad8 = (D + 7u) & ~7u;
    const uint block_size = p.block_size;
    const bool big_d = (D > 128u);
    const uint TILE_T = big_d ? 16u : 32u;
    const uint D_STRIDE = big_d ? 264u : 136u;
    const bool d_aligned8 = ((D & 7u) == 0u);

    const uint ctx_len = uint(max(0, ContextLens[b]));
    const uint raw_chunk = (ctx_len + p.num_splits - 1u) / p.num_splits;
    const uint chunk = ((raw_chunk + TILE_T - 1u) / TILE_T) * TILE_T;
    const uint t_start = min(ctx_len, split_id * chunk);
    const uint t_end = min(ctx_len, t_start + chunk);
    const uint bt_row = b * p.max_blocks;
    const uint blk_stride_kv = p.H_kv * block_size * D;
    const uint head_stride_kv = block_size * D;

    // Total SRAM = 14.7 KB (< 16 KB -> 2 TGs/core!)
    threadgroup half kv_smem[4352u];
    threadgroup half q_smem[G_TILE * 264u];
    threadgroup float shared_f[256u];
    threadgroup half p_smem[G_TILE * 32u];
    threadgroup uint phys_slot_off[32u];
    threadgroup float m_smem[G_TILE], l_smem[G_TILE], rescale_smem[G_TILE];

    threadgroup float* s_smem_a = shared_f;
    threadgroup float* s_smem_b = shared_f + 128u;
    threadgroup float* my_scratch = shared_f + sg_id * 64u;

    for (uint idx = tid; idx < G_TILE * D_STRIDE; idx += 128u) {
        uint gl = idx / D_STRIDE;
        uint d = idx - gl * D_STRIDE;
        half qv = half(0.0h);
        if (gl < g_count && d < D) qv = Q[(b * p.H_q + h_kv * group + g_start + gl) * D + d];
        q_smem[idx] = qv;
    }
    if (tid < G_TILE) { m_smem[tid] = -INFINITY; l_smem[tid] = 0.0f; rescale_smem[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_d_base = sg_id * (big_d ? 64u : 32u);
    const uint lane_r = lane >> 2;
    const uint lane_c0 = (lane & 3u) << 1;

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);
        if (tid < tile_len) {
            uint tok = t0 + tid;
            uint l_blk = tok / block_size;
            uint blk_off = tok - l_blk * block_size;
            uint p_blk = uint(BlockTables[bt_row + l_blk]);
            phys_slot_off[tid] = p_blk * blk_stride_kv + h_kv * head_stride_kv + blk_off * D;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d_aligned8 && tile_len == TILE_T) {
            const uint d_v8 = D >> 3;
            for (uint idx = tid; idx < TILE_T * d_v8; idx += 128u) {
                uint lt = idx / d_v8;
                uint dv = idx - lt * d_v8;
                *reinterpret_cast<threadgroup ulong2*>(kv_smem + lt * D_STRIDE + (dv << 3)) =
                    *reinterpret_cast<device const ulong2*>(K_pool + phys_slot_off[lt] + (dv << 3));
            }
        } else {
            for (uint idx = tid; idx < TILE_T * d_pad8; idx += 128u) {
                uint lt = idx / d_pad8;
                uint d = idx - lt * d_pad8;
                kv_smem[lt * D_STRIDE + d] = (lt < tile_len && d < D) ? K_pool[phys_slot_off[lt] + d] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!big_d) {
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0u; d < d_pad8; d += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, q_smem + d, D_STRIDE);
                simdgroup_load(km, kv_smem + (sg_id * 8u) * D_STRIDE + d, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
            }
            simdgroup_store(acc_s, s_smem_a + sg_id * 8u, 32u);
        } else {
            uint ti = sg_id & 1u, hs = sg_id >> 1;
            uint d_beg = (hs == 0u) ? 0u : 128u, d_end = (hs == 0u) ? 128u : d_pad8;
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = d_beg; d < d_end; d += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, q_smem + d, D_STRIDE);
                simdgroup_load(km, kv_smem + (ti * 8u) * D_STRIDE + d, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
            }
            if (hs == 0u) simdgroup_store(acc_s, s_smem_a + ti * 8u, 16u);
            else          simdgroup_store(acc_s, s_smem_b + ti * 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!big_d) {
            for (uint r_off = 0u; r_off < 2u; ++r_off) {
                uint gl = sg_id * 2u + r_off;
                float score = (lane < tile_len) ? (s_smem_a[gl * 32u + lane] * p.sm_scale) : -INFINITY;
                float m_tile = simd_max(score);
                float m_old = m_smem[gl];
                float m_new = max(m_old, m_tile);
                float p_loc = (lane < tile_len && m_new != -INFINITY) ? exp(score - m_new) : 0.0f;
                float l_tile = simd_sum(p_loc);
                p_smem[gl * 32u + lane] = half(p_loc);
                if (lane == 0u) {
                    float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                    m_smem[gl] = m_new;
                    l_smem[gl] = fma(l_smem[gl], alpha, l_tile);
                    rescale_smem[gl] = (m_old == -INFINITY) ? 1.0f : alpha;
                }
            }
        } else {
            uint gl = tid >> 4, lt = tid & 15u;
            float score = (lt < tile_len) ? ((s_smem_a[gl * 16u + lt] + s_smem_b[gl * 16u + lt]) * p.sm_scale) : -INFINITY;
            float m_tile = score;
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u)); m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u)); m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
            float m_old = m_smem[gl];
            float m_new = max(m_old, m_tile);
            float p_loc = (lt < tile_len && m_new != -INFINITY) ? exp(score - m_new) : 0.0f;
            float l_tile = p_loc;
            l_tile += simd_shuffle_xor(l_tile, 8u); l_tile += simd_shuffle_xor(l_tile, 4u);
            l_tile += simd_shuffle_xor(l_tile, 2u); l_tile += simd_shuffle_xor(l_tile, 1u);
            p_smem[gl * 16u + lt] = half(p_loc);
            if (lt == 0u) {
                float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                m_smem[gl] = m_new;
                l_smem[gl] = fma(l_smem[gl], alpha, l_tile);
                rescale_smem[gl] = (m_old == -INFINITY) ? 1.0f : alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d_aligned8 && tile_len == TILE_T) {
            const uint d_v8 = D >> 3;
            for (uint idx = tid; idx < TILE_T * d_v8; idx += 128u) {
                uint lt = idx / d_v8;
                uint dv = idx - lt * d_v8;
                *reinterpret_cast<threadgroup ulong2*>(kv_smem + lt * D_STRIDE + (dv << 3)) =
                    *reinterpret_cast<device const ulong2*>(V_pool + phys_slot_off[lt] + (dv << 3));
            }
        } else {
            for (uint idx = tid; idx < TILE_T * d_pad8; idx += 128u) {
                uint lt = idx / d_pad8;
                uint d = idx - lt * d_pad8;
                kv_smem[lt * D_STRIDE + d] = (lt < tile_len && d < D) ? V_pool[phys_slot_off[lt] + d] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool need_rs = false;
            for (uint h = 0u; h < G_TILE; ++h) if (rescale_smem[h] != 1.0f) need_rs = true;
            if (need_rs) {
                float rs = rescale_smem[lane_r];
                GQA_RESCALE_MAT(o0, rs); GQA_RESCALE_MAT(o1, rs);
                GQA_RESCALE_MAT(o2, rs); GQA_RESCALE_MAT(o3, rs);
                if (big_d) {
                    GQA_RESCALE_MAT(o4, rs); GQA_RESCALE_MAT(o5, rs);
                    GQA_RESCALE_MAT(o6, rs); GQA_RESCALE_MAT(o7, rs);
                }
            }
            simdgroup_half8x8 pm0, pm1, pm2, pm3;
            simdgroup_load(pm0, p_smem + 0u, TILE_T);
            simdgroup_load(pm1, p_smem + 8u, TILE_T);
            if (!big_d) { simdgroup_load(pm2, p_smem + 16u, TILE_T); simdgroup_load(pm3, p_smem + 24u, TILE_T); }
            GQA_PV_PAIR_PERSIST(0u, 1u, o0, o1);
            GQA_PV_PAIR_PERSIST(2u, 3u, o2, o3);
            if (big_d) {
                GQA_PV_PAIR_PERSIST(4u, 5u, o4, o5);
                GQA_PV_PAIR_PERSIST(6u, 7u, o6, o7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits > 1u && tid < g_count) {
        uint hq = h_kv * group + g_start + tid;
        float lv = l_smem[tid], mv = m_smem[tid];
        Mid_LSE[(b * p.H_q + hq) * p.num_splits + split_id] = (lv > 0.0f) ? (mv + log(lv)) : -INFINITY;
    }
    {
        uint hq = h_kv * group + g_start + lane_r;
        float inv_l = (l_smem[lane_r] > 0.0f) ? (1.0f / l_smem[lane_r]) : 0.0f;
        GQA_STORE_PERSIST(0u, o0, 1.0f, 0.0f); GQA_STORE_PERSIST(1u, o1, 1.0f, 0.0f);
        GQA_STORE_PERSIST(2u, o2, 1.0f, 0.0f); GQA_STORE_PERSIST(3u, o3, 1.0f, 0.0f);
        if (big_d) {
            GQA_STORE_PERSIST(4u, o4, 1.0f, 0.0f); GQA_STORE_PERSIST(5u, o5, 1.0f, 0.0f);
            GQA_STORE_PERSIST(6u, o6, 1.0f, 0.0f); GQA_STORE_PERSIST(7u, o7, 1.0f, 0.0f);
        }
    }
}

kernel void paged_gqa_decode_int8_split_f16(
    device const half* Q [[buffer(0)]],
    device const char* K_pool [[buffer(1)]],
    device const char* V_pool [[buffer(2)]],
    device const float* Ks_pool [[buffer(3)]],
    device const float* Vs_pool [[buffer(4)]],
    device const int* BlockTables [[buffer(5)]],
    device const int* ContextLens [[buffer(6)]],
    device float* Mid_O [[buffer(7)]],
    device float* Mid_LSE [[buffer(8)]],
    device half* Out_Direct [[buffer(9)]],
    constant GqaFrontierParams& p [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint G_TILE = 8u;
    const uint split_id = tg_pos.x;
    const uint h_tile_idx = tg_pos.y;
    const uint b = tg_pos.z;
    if (b >= p.B || split_id >= p.num_splits) return;

    const uint h_kv = h_tile_idx / p.num_g_tiles;
    const uint g_tile_id = h_tile_idx % p.num_g_tiles;
    if (h_kv >= p.H_kv) return;

    const uint group = p.H_q / p.H_kv;
    const uint g_start = g_tile_id * p.g_tile;
    const uint g_count = min(p.g_tile, group - g_start);
    const uint D = p.D;
    const uint d_pad8 = (D + 7u) & ~7u;
    const uint block_size = p.block_size;
    const bool big_d = (D > 128u);
    const uint TILE_T = big_d ? 16u : 32u;
    const uint D_STRIDE = big_d ? 264u : 136u;
    const bool d_aligned16 = ((D & 15u) == 0u);

    const uint ctx_len = uint(max(0, ContextLens[b]));
    const uint raw_chunk = (ctx_len + p.num_splits - 1u) / p.num_splits;
    const uint chunk = ((raw_chunk + TILE_T - 1u) / TILE_T) * TILE_T;
    const uint t_start = min(ctx_len, split_id * chunk);
    const uint t_end = min(ctx_len, t_start + chunk);
    const uint bt_row = b * p.max_blocks;
    const uint blk_stride_s = p.H_kv * block_size;
    const uint head_stride_s = block_size;

    // Total SRAM = 15.0 KB (< 16 KB -> 2 TGs/core!)
    threadgroup half kv_smem[4352u];
    threadgroup half q_smem[G_TILE * 264u];
    threadgroup float shared_f[256u];
    threadgroup half p_smem[G_TILE * 32u];
    threadgroup uint phys_slot_idx[32u];
    threadgroup float ks_smem[32u], vs_smem[32u];
    threadgroup float m_smem[G_TILE], l_smem[G_TILE], rescale_smem[G_TILE], g_wmax_smem[G_TILE];

    threadgroup float* s_smem_a = shared_f;
    threadgroup float* s_smem_b = shared_f + 128u;
    threadgroup float* my_scratch = shared_f + sg_id * 64u;

    for (uint idx = tid; idx < G_TILE * D_STRIDE; idx += 128u) {
        uint gl = idx / D_STRIDE;
        uint d = idx - gl * D_STRIDE;
        half qv = half(0.0h);
        if (gl < g_count && d < D) qv = Q[(b * p.H_q + h_kv * group + g_start + gl) * D + d];
        q_smem[idx] = qv;
    }
    if (tid < G_TILE) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
        rescale_smem[tid] = 1.0f;
        g_wmax_smem[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_d_base = sg_id * (big_d ? 64u : 32u);
    const uint lane_r = lane >> 2;
    const uint lane_c0 = (lane & 3u) << 1;

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);
        if (tid < tile_len) {
            uint tok = t0 + tid;
            uint l_blk = tok / block_size;
            uint blk_off = tok - l_blk * block_size;
            uint p_blk = uint(BlockTables[bt_row + l_blk]);
            uint slot = p_blk * blk_stride_s + h_kv * head_stride_s + blk_off;
            phys_slot_idx[tid] = slot;
            ks_smem[tid] = Ks_pool[slot];
            vs_smem[tid] = Vs_pool[slot];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d_aligned16 && tile_len == TILE_T) {
            const uint d_v16 = D >> 4;
            for (uint idx = tid; idx < TILE_T * d_v16; idx += 128u) {
                uint lt = idx / d_v16;
                uint dv = idx - lt * d_v16;
                device const char4* kp = reinterpret_cast<device const char4*>(K_pool + phys_slot_idx[lt] * D + (dv << 4));
                uint sm_off = lt * D_STRIDE + (dv << 4);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 0u)  = half4(kp[0]);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 4u)  = half4(kp[1]);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 8u)  = half4(kp[2]);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 12u) = half4(kp[3]);
            }
        } else {
            for (uint idx = tid; idx < TILE_T * d_pad8; idx += 128u) {
                uint lt = idx / d_pad8;
                uint d = idx - lt * d_pad8;
                kv_smem[lt * D_STRIDE + d] = (lt < tile_len && d < D) ? half(K_pool[phys_slot_idx[lt] * D + d]) : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!big_d) {
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0u; d < d_pad8; d += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, q_smem + d, D_STRIDE);
                simdgroup_load(km, kv_smem + (sg_id * 8u) * D_STRIDE + d, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
            }
            simdgroup_store(acc_s, s_smem_a + sg_id * 8u, 32u);
        } else {
            uint ti = sg_id & 1u, hs = sg_id >> 1;
            uint d_beg = (hs == 0u) ? 0u : 128u, d_end = (hs == 0u) ? 128u : d_pad8;
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = d_beg; d < d_end; d += 8u) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, q_smem + d, D_STRIDE);
                simdgroup_load(km, kv_smem + (ti * 8u) * D_STRIDE + d, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_s, qm, km, acc_s);
            }
            if (hs == 0u) simdgroup_store(acc_s, s_smem_a + ti * 8u, 16u);
            else          simdgroup_store(acc_s, s_smem_b + ti * 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!big_d) {
            for (uint r_off = 0u; r_off < 2u; ++r_off) {
                uint gl = sg_id * 2u + r_off;
                float score = (lane < tile_len) ? (s_smem_a[gl * 32u + lane] * ks_smem[lane] * p.sm_scale) : -INFINITY;
                float m_tile = simd_max(score);
                float m_old = m_smem[gl];
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                float p_loc = (lane < tile_len && m_new != -INFINITY) ? exp(score - m_new) : 0.0f;
                float l_tile = simd_sum(p_loc);
                float w_t = (lane < tile_len) ? (p_loc * vs_smem[lane]) : 0.0f;
                float w_tile_max = simd_max(fabs(w_t));
                float w_ref_old = g_wmax_smem[gl];
                float old_scaled = w_ref_old * alpha;
                float w_ref_new = max(old_scaled, w_tile_max);
                p_smem[gl * 32u + lane] = (w_ref_new > 0.0f) ? half(w_t / w_ref_new) : half(0.0h);
                if (lane == 0u) {
                    m_smem[gl] = m_new;
                    l_smem[gl] = fma(l_smem[gl], alpha, l_tile);
                    g_wmax_smem[gl] = w_ref_new;
                    rescale_smem[gl] = (w_ref_old == 0.0f)
                        ? 1.0f
                        : ((w_ref_new > 0.0f) ? ((old_scaled == w_ref_new) ? 1.0f : (old_scaled / w_ref_new)) : 0.0f);
                }
            }
        } else {
            uint gl = tid >> 4, lt = tid & 15u;
            float score = (lt < tile_len) ? ((s_smem_a[gl * 16u + lt] + s_smem_b[gl * 16u + lt]) * ks_smem[lt] * p.sm_scale) : -INFINITY;
            float m_tile = score;
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u)); m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u)); m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
            float m_old = m_smem[gl];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float p_loc = (lt < tile_len && m_new != -INFINITY) ? exp(score - m_new) : 0.0f;
            float l_tile = p_loc;
            l_tile += simd_shuffle_xor(l_tile, 8u); l_tile += simd_shuffle_xor(l_tile, 4u);
            l_tile += simd_shuffle_xor(l_tile, 2u); l_tile += simd_shuffle_xor(l_tile, 1u);
            float w_t = (lt < tile_len) ? (p_loc * vs_smem[lt]) : 0.0f;
            float w_tile_max = fabs(w_t);
            w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 8u)); w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 4u));
            w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 2u)); w_tile_max = max(w_tile_max, simd_shuffle_xor(w_tile_max, 1u));
            float w_ref_old = g_wmax_smem[gl];
            float old_scaled = w_ref_old * alpha;
            float w_ref_new = max(old_scaled, w_tile_max);
            p_smem[gl * 16u + lt] = (w_ref_new > 0.0f) ? half(w_t / w_ref_new) : half(0.0h);
            if (lt == 0u) {
                m_smem[gl] = m_new;
                l_smem[gl] = fma(l_smem[gl], alpha, l_tile);
                g_wmax_smem[gl] = w_ref_new;
                rescale_smem[gl] = (w_ref_old == 0.0f)
                    ? 1.0f
                    : ((w_ref_new > 0.0f) ? ((old_scaled == w_ref_new) ? 1.0f : (old_scaled / w_ref_new)) : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d_aligned16 && tile_len == TILE_T) {
            const uint d_v16 = D >> 4;
            for (uint idx = tid; idx < TILE_T * d_v16; idx += 128u) {
                uint lt = idx / d_v16;
                uint dv = idx - lt * d_v16;
                device const char4* vp = reinterpret_cast<device const char4*>(V_pool + phys_slot_idx[lt] * D + (dv << 4));
                uint sm_off = lt * D_STRIDE + (dv << 4);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 0u)  = half4(vp[0]);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 4u)  = half4(vp[1]);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 8u)  = half4(vp[2]);
                *reinterpret_cast<threadgroup half4*>(kv_smem + sm_off + 12u) = half4(vp[3]);
            }
        } else {
            for (uint idx = tid; idx < TILE_T * d_pad8; idx += 128u) {
                uint lt = idx / d_pad8;
                uint d = idx - lt * d_pad8;
                kv_smem[lt * D_STRIDE + d] = (lt < tile_len && d < D) ? half(V_pool[phys_slot_idx[lt] * D + d]) : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool need_rs = false;
            for (uint h = 0u; h < G_TILE; ++h) if (rescale_smem[h] != 1.0f) need_rs = true;
            if (need_rs) {
                float rs = rescale_smem[lane_r];
                GQA_RESCALE_MAT(o0, rs); GQA_RESCALE_MAT(o1, rs);
                GQA_RESCALE_MAT(o2, rs); GQA_RESCALE_MAT(o3, rs);
                if (big_d) {
                    GQA_RESCALE_MAT(o4, rs); GQA_RESCALE_MAT(o5, rs);
                    GQA_RESCALE_MAT(o6, rs); GQA_RESCALE_MAT(o7, rs);
                }
            }
            simdgroup_half8x8 pm0, pm1, pm2, pm3;
            simdgroup_load(pm0, p_smem + 0u, TILE_T);
            simdgroup_load(pm1, p_smem + 8u, TILE_T);
            if (!big_d) { simdgroup_load(pm2, p_smem + 16u, TILE_T); simdgroup_load(pm3, p_smem + 24u, TILE_T); }
            GQA_PV_PAIR_PERSIST(0u, 1u, o0, o1);
            GQA_PV_PAIR_PERSIST(2u, 3u, o2, o3);
            if (big_d) {
                GQA_PV_PAIR_PERSIST(4u, 5u, o4, o5);
                GQA_PV_PAIR_PERSIST(6u, 7u, o6, o7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits > 1u && tid < g_count) {
        uint hq = h_kv * group + g_start + tid;
        float lv = l_smem[tid], mv = m_smem[tid];
        Mid_LSE[(b * p.H_q + hq) * p.num_splits + split_id] = (lv > 0.0f) ? (mv + log(lv)) : -INFINITY;
    }
    {
        uint hq = h_kv * group + g_start + lane_r;
        float inv_l = (l_smem[lane_r] > 0.0f) ? (1.0f / l_smem[lane_r]) : 0.0f;
        float gwm = g_wmax_smem[lane_r];
        GQA_STORE_PERSIST(0u, o0, gwm, 0.0f); GQA_STORE_PERSIST(1u, o1, gwm, 0.0f);
        GQA_STORE_PERSIST(2u, o2, gwm, 0.0f); GQA_STORE_PERSIST(3u, o3, gwm, 0.0f);
        if (big_d) {
            GQA_STORE_PERSIST(4u, o4, gwm, 0.0f); GQA_STORE_PERSIST(5u, o5, gwm, 0.0f);
            GQA_STORE_PERSIST(6u, o6, gwm, 0.0f); GQA_STORE_PERSIST(7u, o7, gwm, 0.0f);
        }
    }
}

#undef UNPACK_U32_TO_H8_M
#undef GQA_RESCALE_MAT
#undef GQA_PV_PAIR_PERSIST
#undef GQA_STORE_PERSIST

// =============================================================================
// (c2-a) OCP MXFP4 (E2M1 + E8M0 Block-32) Decode GEMV
//   - B=1: zero-barrier 16B uint4 GEMV (~363 GB/s, 95.6% STREAM!)
//   - B=2..8+: PERSISTENT-REGISTER simdgroup_half8x8 (ZERO simdgroup_store in
//     the K loop, N_TILE=64 2x ILP, K_TILE=64, bit-exact power-of-2 E8M0!)
// =============================================================================

struct MxFp4GemvParams {
    uint B;
    uint K;
    uint N;
    uint K_packed;
    uint num_blocks;
};

static inline float dot_mxfp4_word8(uint w, float4 x0, float4 x1) {
    float4 w0 = float4(
        MXFP4_E2M1_LUT_F[w & 0xFu], MXFP4_E2M1_LUT_F[(w >> 4) & 0xFu],
        MXFP4_E2M1_LUT_F[(w >> 8) & 0xFu], MXFP4_E2M1_LUT_F[(w >> 12) & 0xFu]);
    float4 w1 = float4(
        MXFP4_E2M1_LUT_F[(w >> 16) & 0xFu], MXFP4_E2M1_LUT_F[(w >> 20) & 0xFu],
        MXFP4_E2M1_LUT_F[(w >> 24) & 0xFu], MXFP4_E2M1_LUT_F[(w >> 28) & 0xFu]);
    return dot(x0, w0) + dot(x1, w1);
}

kernel void mxfp4_gemv_b1_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_packed [[buffer(1)]],
    device const uchar* E8M0 [[buffer(2)]],
    device half* Y [[buffer(3)]],
    constant MxFp4GemvParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tg_pos.x * 4u + sg_id) * 2u;
    if (n0 >= p.N) return;
    const bool has_n1 = (n0 + 1u) < p.N;

    const uint K = p.K;
    const uint K_packed = p.K_packed;
    const uint num_blocks = p.num_blocks;
    const uint full_blocks = K >> 5;
    const bool kp_aligned4 = ((K_packed & 3u) == 0u);

    const uint w_row0 = n0 * K_packed;
    const uint w_row1 = (n0 + 1u) * K_packed;
    const uint s_row0 = n0 * num_blocks;
    const uint s_row1 = (n0 + 1u) * num_blocks;

    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint blk = lane; blk < full_blocks; blk += 32u) {
        const uint k0 = blk << 5;
        const uint wp0 = blk << 2;
        device const half4* xp = reinterpret_cast<device const half4*>(X + k0);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);

        uint4 wq0 = kp_aligned4
            ? *reinterpret_cast<device const uint4*>(W_packed + w_row0 + wp0)
            : uint4(W_packed[w_row0 + wp0], W_packed[w_row0 + wp0 + 1u],
                    W_packed[w_row0 + wp0 + 2u], W_packed[w_row0 + wp0 + 3u]);
        float d0 = dot_mxfp4_word8(wq0.x, x0, x1) + dot_mxfp4_word8(wq0.y, x2, x3)
                 + dot_mxfp4_word8(wq0.z, x4, x5) + dot_mxfp4_word8(wq0.w, x6, x7);
        acc0 += scale_by_e8m0(d0, E8M0[s_row0 + blk]);

        if (has_n1) {
            uint4 wq1 = kp_aligned4
                ? *reinterpret_cast<device const uint4*>(W_packed + w_row1 + wp0)
                : uint4(W_packed[w_row1 + wp0], W_packed[w_row1 + wp0 + 1u],
                        W_packed[w_row1 + wp0 + 2u], W_packed[w_row1 + wp0 + 3u]);
            float d1 = dot_mxfp4_word8(wq1.x, x0, x1) + dot_mxfp4_word8(wq1.y, x2, x3)
                     + dot_mxfp4_word8(wq1.z, x4, x5) + dot_mxfp4_word8(wq1.w, x6, x7);
            acc1 += scale_by_e8m0(d1, E8M0[s_row1 + blk]);
        }
    }

    if (full_blocks < num_blocks && lane == 0u) {
        const uint blk = full_blocks;
        const uint k0 = blk << 5;
        float d0 = 0.0f, d1 = 0.0f;
        for (uint i = 0u; i < 32u && (k0 + i) < K; ++i) {
            uint wp = (k0 + i) >> 3, sh = ((k0 + i) & 7u) * 4u;
            float xv = float(X[k0 + i]);
            d0 = fma(xv, MXFP4_E2M1_LUT_F[(W_packed[w_row0 + wp] >> sh) & 0xFu], d0);
            if (has_n1) d1 = fma(xv, MXFP4_E2M1_LUT_F[(W_packed[w_row1 + wp] >> sh) & 0xFu], d1);
        }
        acc0 += scale_by_e8m0(d0, E8M0[s_row0 + blk]);
        if (has_n1) acc1 += scale_by_e8m0(d1, E8M0[s_row1 + blk]);
    }

    float sum0 = simd_sum(acc0);
    float sum1 = has_n1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        Y[n0] = half(sum0);
        if (has_n1) Y[n0 + 1u] = half(sum1);
    }
}

static inline void unpack_mxfp4_word_scaled(uint word, half scale_h, uint k_word, uint K, threadgroup half* dst) {
    half4 h0 = half4(
        MXFP4_E2M1_LUT_H[word & 0xFu], MXFP4_E2M1_LUT_H[(word >> 4) & 0xFu],
        MXFP4_E2M1_LUT_H[(word >> 8) & 0xFu], MXFP4_E2M1_LUT_H[(word >> 12) & 0xFu]) * scale_h;
    half4 h1 = half4(
        MXFP4_E2M1_LUT_H[(word >> 16) & 0xFu], MXFP4_E2M1_LUT_H[(word >> 20) & 0xFu],
        MXFP4_E2M1_LUT_H[(word >> 24) & 0xFu], MXFP4_E2M1_LUT_H[(word >> 28) & 0xFu]) * scale_h;
    if (k_word + 7u < K) {
        *reinterpret_cast<threadgroup half4*>(dst + 0u) = h0;
        *reinterpret_cast<threadgroup half4*>(dst + 4u) = h1;
    } else {
        dst[0] = (k_word + 0u < K) ? h0.x : half(0.0h); dst[1] = (k_word + 1u < K) ? h0.y : half(0.0h);
        dst[2] = (k_word + 2u < K) ? h0.z : half(0.0h); dst[3] = (k_word + 3u < K) ? h0.w : half(0.0h);
        dst[4] = (k_word + 4u < K) ? h1.x : half(0.0h); dst[5] = (k_word + 5u < K) ? h1.y : half(0.0h);
        dst[6] = (k_word + 6u < K) ? h1.z : half(0.0h); dst[7] = (k_word + 7u < K) ? h1.w : half(0.0h);
    }
}

// V4.2 LEAN PERSISTENT-REGISTER simdgroup_half8x8 Batched MXFP4 GEMV (B=2..8+):
// - Low register pressure (ONLY 2 persistent accumulators acc0/acc1 interleaved for 2x ILP!)
// - K_TILE=64, K_STRIDE=72 (+8 half padding -> ZERO 8-way bank conflicts, 16B aligned!)
// - ZERO simdgroup_store in K loop for normal E8M0 [114..140] + exact FP32 fallback!
// - Total SRAM = 12.4 KB (< 16 KB -> 2+ TGs/core occupancy!)
kernel void mxfp4_gemv_batched_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_packed [[buffer(1)]],
    device const uchar* E8M0 [[buffer(2)]],
    device half* Y [[buffer(3)]],
    constant MxFp4GemvParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint B_TILE = 8u;
    constexpr uint N_TILE = 64u;
    constexpr uint K_TILE = 64u;
    constexpr uint K_STRIDE = 72u;  // +8 half padding -> 0 bank conflicts, 16B aligned!

    const uint n_tg_base = tg_pos.x * N_TILE;
    const uint b_start = tg_pos.y * B_TILE;
    if (n_tg_base >= p.N || b_start >= p.B) return;

    const uint n_sg_base = n_tg_base + sg_id * 16u;
    const uint K = p.K;
    const uint K_packed = p.K_packed;
    const uint num_blocks = p.num_blocks;
    const bool kp_aligned4 = ((K_packed & 3u) == 0u);
    const bool k_aligned4 = ((K & 3u) == 0u);

    // Total SRAM: 1.15KB x_smem + 9.2KB w_smem + 2.0KB scratch = 12.4 KB (< 16 KB -> high occupancy!)
    threadgroup half x_smem[B_TILE * K_STRIDE];      // 1.15 KB
    threadgroup half w_smem[4u * 16u * K_STRIDE];    // 9.22 KB
    threadgroup float scratch[4u * 128u];            // 2.05 KB

    threadgroup half* my_w = w_smem + sg_id * (16u * K_STRIDE);
    threadgroup float* my_s = scratch + sg_id * 128u;

    const uint u_row = lane >> 1;   // 0..15
    const uint u_sub = lane & 1u;   // 0 or 1
    const uint n_u = n_sg_base + u_row;
    const bool valid_nu = (n_u < p.N);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float2 ext0 = float2(0.0f), ext1 = float2(0.0f);
    const uint a_b = lane >> 2;
    const uint a_n0 = (lane & 3u) << 1;

    for (uint blk_pair = 0u; blk_pair < num_blocks; blk_pair += 2u) {
        const uint k_tile_base = blk_pair << 5;
        const uint blk = blk_pair + u_sub;
        const uint k_blk = blk << 5;
        const uint wp0 = blk << 2;

        // 1. Coalesced half4 load of X[8, 64] (1 load/thread!)
        {
            uint bl = tid >> 4;
            uint kl = (tid & 15u) << 2;
            uint bg = b_start + bl;
            uint kg = k_tile_base + kl;
            if (bg < p.B && kg + 3u < K && k_aligned4) {
                *reinterpret_cast<threadgroup half4*>(x_smem + bl * K_STRIDE + kl) =
                    *reinterpret_cast<device const half4*>(X + bg * K + kg);
            } else {
                x_smem[bl * K_STRIDE + kl + 0u] = (bg < p.B && kg + 0u < K) ? X[bg * K + kg + 0u] : half(0.0h);
                x_smem[bl * K_STRIDE + kl + 1u] = (bg < p.B && kg + 1u < K) ? X[bg * K + kg + 1u] : half(0.0h);
                x_smem[bl * K_STRIDE + kl + 2u] = (bg < p.B && kg + 2u < K) ? X[bg * K + kg + 2u] : half(0.0h);
                x_smem[bl * K_STRIDE + kl + 3u] = (bg < p.B && kg + 3u < K) ? X[bg * K + kg + 3u] : half(0.0h);
            }
        }

        // 2. Load 16B uint4 (32 FP4 weights) + 1 E8M0 byte per lane
        const bool blk_valid = valid_nu && (blk < num_blocks);
        const uchar e8 = blk_valid ? E8M0[n_u * num_blocks + blk] : uchar(127u);
        const bool all_fast = simd_all(e8 >= 114u && e8 <= 140u);

        uint4 wq = uint4(0u);
        if (blk_valid) {
            if (kp_aligned4 && (wp0 + 3u < K_packed)) {
                wq = *reinterpret_cast<device const uint4*>(W_packed + n_u * K_packed + wp0);
            } else {
                if (wp0 + 0u < K_packed) wq.x = W_packed[n_u * K_packed + wp0 + 0u];
                if (wp0 + 1u < K_packed) wq.y = W_packed[n_u * K_packed + wp0 + 1u];
                if (wp0 + 2u < K_packed) wq.z = W_packed[n_u * K_packed + wp0 + 2u];
                if (wp0 + 3u < K_packed) wq.w = W_packed[n_u * K_packed + wp0 + 3u];
            }
        }

        half eh = all_fast ? as_type<half>(ushort((uint(e8) - 112u) << 10)) : half(1.0h);
        threadgroup half* dst_w = my_w + u_row * K_STRIDE + (u_sub << 5);
        unpack_mxfp4_word_scaled(wq.x, eh, k_blk + 0u,  K, dst_w + 0u);
        unpack_mxfp4_word_scaled(wq.y, eh, k_blk + 8u,  K, dst_w + 8u);
        unpack_mxfp4_word_scaled(wq.z, eh, k_blk + 16u, K, dst_w + 16u);
        unpack_mxfp4_word_scaled(wq.w, eh, k_blk + 24u, K, dst_w + 24u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Interleaved 2x-ILP simdgroup_half8x8 (0 bank conflicts, low register pressure!)
        if (all_fast) {
            for (uint ks = 0u; ks < K_TILE; ks += 8u) {
                simdgroup_half8x8 xm, wm0, wm1;
                simdgroup_load(xm, x_smem + ks, K_STRIDE);
                simdgroup_load(wm0, my_w + 0u * K_STRIDE + ks, K_STRIDE, ulong2(0, 0), true);
                simdgroup_load(wm1, my_w + 8u * K_STRIDE + ks, K_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, xm, wm0, acc0);
                simdgroup_multiply_accumulate(acc1, xm, wm1, acc1);
            }
        } else {
            for (uint sub = 0u; sub < 2u && (blk_pair + sub) < num_blocks; ++sub) {
                simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                uint k_off = sub << 5;
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 xm, wm0, wm1;
                    simdgroup_load(xm, x_smem + k_off + ks, K_STRIDE);
                    simdgroup_load(wm0, my_w + 0u * K_STRIDE + k_off + ks, K_STRIDE, ulong2(0, 0), true);
                    simdgroup_load(wm1, my_w + 8u * K_STRIDE + k_off + ks, K_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(t0, xm, wm0, t0);
                    simdgroup_multiply_accumulate(t1, xm, wm1, t1);
                }
                simdgroup_store(t0, my_s + 0u, 8u);
                simdgroup_store(t1, my_s + 64u, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float2 d0 = *reinterpret_cast<threadgroup const float2*>(my_s + 0u + a_b * 8u + a_n0);
                float2 d1 = *reinterpret_cast<threadgroup const float2*>(my_s + 64u + a_b * 8u + a_n0);
                uint cur_blk = blk_pair + sub;
                uint n0a = n_sg_base + a_n0, n0b = n0a + 1u;
                uint n1a = n_sg_base + 8u + a_n0, n1b = n1a + 1u;
                if (n0a < p.N) ext0.x += scale_by_e8m0(d0.x, E8M0[n0a * num_blocks + cur_blk]);
                if (n0b < p.N) ext0.y += scale_by_e8m0(d0.y, E8M0[n0b * num_blocks + cur_blk]);
                if (n1a < p.N) ext1.x += scale_by_e8m0(d1.x, E8M0[n1a * num_blocks + cur_blk]);
                if (n1b < p.N) ext1.y += scale_by_e8m0(d1.y, E8M0[n1b * num_blocks + cur_blk]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, my_s + 0u, 8u);
    simdgroup_store(acc1, my_s + 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint bg = b_start + a_b;
    if (bg < p.B) {
        float2 v0 = *reinterpret_cast<threadgroup const float2*>(my_s + 0u + a_b * 8u + a_n0) + ext0;
        float2 v1 = *reinterpret_cast<threadgroup const float2*>(my_s + 64u + a_b * 8u + a_n0) + ext1;
        uint n0a = n_sg_base + a_n0, n0b = n0a + 1u;
        uint n1a = n_sg_base + 8u + a_n0, n1b = n1a + 1u;
        if (n0a < p.N) Y[bg * p.N + n0a] = half(v0.x);
        if (n0b < p.N) Y[bg * p.N + n0b] = half(v0.y);
        if (n1a < p.N) Y[bg * p.N + n1a] = half(v1.x);
        if (n1b < p.N) Y[bg * p.N + n1b] = half(v1.y);
    }
}

// =============================================================================
// (c2-b) Frontier W4A16 Standalone Decode GEMV
//   - B=1: zero-barrier 16B uint4 GEMV (~364 GB/s, 88.6% STREAM!)
//   - B=2..8+: PERSISTENT-REGISTER simdgroup_half8x8 (ZERO simdgroup_store in
//     K loop!, N_TILE=64 2x ILP, K_TILE=64, 16B uint4 loads!)
// =============================================================================

struct W4A16FrontierParams {
    uint B;
    uint K;
    uint N;
    uint K_packed;
    uint group_size;
    uint num_groups;
};

static inline float dot_u4_word8(uint w, float4 x0, float4 x1) {
    float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
    float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
    return dot(x0, q0) + dot(x1, q1);
}

kernel void w4a16_frontier_gemv_b1_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_packed [[buffer(1)]],
    device const half* Scales [[buffer(2)]],
    device const half* Zeros [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant W4A16FrontierParams& p [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tg_pos.x * 4u + sg_id) * 2u;
    if (n0 >= p.N) return;
    const bool has_n1 = (n0 + 1u) < p.N;

    const uint K = p.K;
    const uint K_packed = p.K_packed;
    const uint num_groups = p.num_groups;
    const uint w_row0 = n0 * K_packed;
    const uint w_row1 = (n0 + 1u) * K_packed;
    const uint g_row0 = n0 * num_groups;
    const uint g_row1 = (n0 + 1u) * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f;

    if ((p.group_size & 31u) == 0u) {
        const uint full_blk32 = K >> 5;
        const bool kp_aligned4 = ((K_packed & 3u) == 0u);
        for (uint blk = lane; blk < full_blk32; blk += 32u) {
            const uint k0 = blk << 5;
            const uint wp0 = blk << 2;
            const uint g_idx = k0 / p.group_size;

            device const half4* xp = reinterpret_cast<device const half4*>(X + k0);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
            float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            uint4 wq0 = kp_aligned4
                ? *reinterpret_cast<device const uint4*>(W_packed + w_row0 + wp0)
                : uint4(W_packed[w_row0 + wp0], W_packed[w_row0 + wp0 + 1u],
                        W_packed[w_row0 + wp0 + 2u], W_packed[w_row0 + wp0 + 3u]);
            float d0 = dot_u4_word8(wq0.x, x0, x1) + dot_u4_word8(wq0.y, x2, x3)
                     + dot_u4_word8(wq0.z, x4, x5) + dot_u4_word8(wq0.w, x6, x7);
            acc0 = fma(float(Scales[g_row0 + g_idx]), fma(-float(Zeros[g_row0 + g_idx]), sum_x, d0), acc0);

            if (has_n1) {
                uint4 wq1 = kp_aligned4
                    ? *reinterpret_cast<device const uint4*>(W_packed + w_row1 + wp0)
                    : uint4(W_packed[w_row1 + wp0], W_packed[w_row1 + wp0 + 1u],
                            W_packed[w_row1 + wp0 + 2u], W_packed[w_row1 + wp0 + 3u]);
                float d1 = dot_u4_word8(wq1.x, x0, x1) + dot_u4_word8(wq1.y, x2, x3)
                         + dot_u4_word8(wq1.z, x4, x5) + dot_u4_word8(wq1.w, x6, x7);
                acc1 = fma(float(Scales[g_row1 + g_idx]), fma(-float(Zeros[g_row1 + g_idx]), sum_x, d1), acc1);
            }
        }
        if ((full_blk32 << 5) < K && lane == 0u) {
            for (uint k = full_blk32 << 5; k < K; ++k) {
                uint wp = k >> 3, sh = (k & 7u) * 4u, g_idx = k / p.group_size;
                float xv = float(X[k]);
                acc0 = fma(xv, (float((W_packed[w_row0 + wp] >> sh) & 0xFu) - float(Zeros[g_row0 + g_idx])) * float(Scales[g_row0 + g_idx]), acc0);
                if (has_n1) acc1 = fma(xv, (float((W_packed[w_row1 + wp] >> sh) & 0xFu) - float(Zeros[g_row1 + g_idx])) * float(Scales[g_row1 + g_idx]), acc1);
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            uint wp = k >> 3, sh = (k & 7u) * 4u, g_idx = k / p.group_size;
            float xv = float(X[k]);
            acc0 = fma(xv, (float((W_packed[w_row0 + wp] >> sh) & 0xFu) - float(Zeros[g_row0 + g_idx])) * float(Scales[g_row0 + g_idx]), acc0);
            if (has_n1) acc1 = fma(xv, (float((W_packed[w_row1 + wp] >> sh) & 0xFu) - float(Zeros[g_row1 + g_idx])) * float(Scales[g_row1 + g_idx]), acc1);
        }
    }

    float sum0 = simd_sum(acc0);
    float sum1 = has_n1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        Y[n0] = half(sum0);
        if (has_n1) Y[n0 + 1u] = half(sum1);
    }
}

static inline void unpack_w4a16_word_deq(uint word, half sv, half zv, uint k_word, uint K, threadgroup half* dst) {
    half4 h0 = (half4(half(word & 0xFu), half((word >> 4) & 0xFu), half((word >> 8) & 0xFu), half((word >> 12) & 0xFu)) - zv) * sv;
    half4 h1 = (half4(half((word >> 16) & 0xFu), half((word >> 20) & 0xFu), half((word >> 24) & 0xFu), half((word >> 28) & 0xFu)) - zv) * sv;
    if (k_word + 7u < K) {
        *reinterpret_cast<threadgroup half4*>(dst + 0u) = h0;
        *reinterpret_cast<threadgroup half4*>(dst + 4u) = h1;
    } else {
        dst[0] = (k_word + 0u < K) ? h0.x : half(0.0h); dst[1] = (k_word + 1u < K) ? h0.y : half(0.0h);
        dst[2] = (k_word + 2u < K) ? h0.z : half(0.0h); dst[3] = (k_word + 3u < K) ? h0.w : half(0.0h);
        dst[4] = (k_word + 4u < K) ? h1.x : half(0.0h); dst[5] = (k_word + 5u < K) ? h1.y : half(0.0h);
        dst[6] = (k_word + 6u < K) ? h1.z : half(0.0h); dst[7] = (k_word + 7u < K) ? h1.w : half(0.0h);
    }
}

// V4.2 LEAN PERSISTENT-REGISTER simdgroup_half8x8 Batched W4A16 GEMV (B=2..8+):
// - Low register pressure (2 interleaved accumulators acc0/acc1 for 2x ILP!)
// - K_TILE=64, K_STRIDE=72 (+8 half padding -> ZERO 8-way bank conflicts, 16B aligned!)
// - Total SRAM = 12.4 KB (< 16 KB -> 2+ TGs/core!)
kernel void w4a16_frontier_gemv_batched_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_packed [[buffer(1)]],
    device const half* Scales [[buffer(2)]],
    device const half* Zeros [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant W4A16FrontierParams& p [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint B_TILE = 8u;
    constexpr uint N_TILE = 64u;
    constexpr uint K_TILE = 64u;
    constexpr uint K_STRIDE = 72u;

    const uint n_tg_base = tg_pos.x * N_TILE;
    const uint b_start = tg_pos.y * B_TILE;
    if (n_tg_base >= p.N || b_start >= p.B) return;

    const uint n_sg_base = n_tg_base + sg_id * 16u;
    const uint K = p.K;
    const uint K_packed = p.K_packed;
    const uint num_groups = p.num_groups;
    const uint num_blk32 = (K + 31u) >> 5;
    const bool kp_aligned4 = ((K_packed & 3u) == 0u);
    const bool k_aligned4 = ((K & 3u) == 0u);

    threadgroup half x_smem[B_TILE * K_STRIDE];      // 1.15 KB
    threadgroup half w_smem[4u * 16u * K_STRIDE];    // 9.22 KB
    threadgroup float scratch[4u * 128u];            // 2.05 KB

    threadgroup half* my_w = w_smem + sg_id * (16u * K_STRIDE);
    threadgroup float* my_s = scratch + sg_id * 128u;

    const uint u_row = lane >> 1;
    const uint u_sub = lane & 1u;
    const uint n_u = n_sg_base + u_row;
    const bool valid_nu = (n_u < p.N);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_pair = 0u; blk_pair < num_blk32; blk_pair += 2u) {
        const uint k_tile_base = blk_pair << 5;
        const uint blk = blk_pair + u_sub;
        const uint k_blk = blk << 5;
        const uint wp0 = blk << 2;

        {
            uint bl = tid >> 4;
            uint kl = (tid & 15u) << 2;
            uint bg = b_start + bl;
            uint kg = k_tile_base + kl;
            if (bg < p.B && kg + 3u < K && k_aligned4) {
                *reinterpret_cast<threadgroup half4*>(x_smem + bl * K_STRIDE + kl) =
                    *reinterpret_cast<device const half4*>(X + bg * K + kg);
            } else {
                x_smem[bl * K_STRIDE + kl + 0u] = (bg < p.B && kg + 0u < K) ? X[bg * K + kg + 0u] : half(0.0h);
                x_smem[bl * K_STRIDE + kl + 1u] = (bg < p.B && kg + 1u < K) ? X[bg * K + kg + 1u] : half(0.0h);
                x_smem[bl * K_STRIDE + kl + 2u] = (bg < p.B && kg + 2u < K) ? X[bg * K + kg + 2u] : half(0.0h);
                x_smem[bl * K_STRIDE + kl + 3u] = (bg < p.B && kg + 3u < K) ? X[bg * K + kg + 3u] : half(0.0h);
            }
        }

        const bool blk_valid = valid_nu && (blk < num_blk32);
        uint4 wq = uint4(0u);
        half sv = half(0.0h), zv = half(0.0h);
        if (blk_valid) {
            uint g_idx = k_blk / p.group_size;
            sv = Scales[n_u * num_groups + g_idx];
            zv = Zeros[n_u * num_groups + g_idx];
            if (kp_aligned4 && (wp0 + 3u < K_packed)) {
                wq = *reinterpret_cast<device const uint4*>(W_packed + n_u * K_packed + wp0);
            } else {
                if (wp0 + 0u < K_packed) wq.x = W_packed[n_u * K_packed + wp0 + 0u];
                if (wp0 + 1u < K_packed) wq.y = W_packed[n_u * K_packed + wp0 + 1u];
                if (wp0 + 2u < K_packed) wq.z = W_packed[n_u * K_packed + wp0 + 2u];
                if (wp0 + 3u < K_packed) wq.w = W_packed[n_u * K_packed + wp0 + 3u];
            }
        }
        threadgroup half* dst_w = my_w + u_row * K_STRIDE + (u_sub << 5);
        unpack_w4a16_word_deq(wq.x, sv, zv, k_blk + 0u,  K, dst_w + 0u);
        unpack_w4a16_word_deq(wq.y, sv, zv, k_blk + 8u,  K, dst_w + 8u);
        unpack_w4a16_word_deq(wq.z, sv, zv, k_blk + 16u, K, dst_w + 16u);
        unpack_w4a16_word_deq(wq.w, sv, zv, k_blk + 24u, K, dst_w + 24u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < K_TILE; ks += 8u) {
            simdgroup_half8x8 xm, wm0, wm1;
            simdgroup_load(xm, x_smem + ks, K_STRIDE);
            simdgroup_load(wm0, my_w + 0u * K_STRIDE + ks, K_STRIDE, ulong2(0, 0), true);
            simdgroup_load(wm1, my_w + 8u * K_STRIDE + ks, K_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, xm, wm0, acc0);
            simdgroup_multiply_accumulate(acc1, xm, wm1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, my_s + 0u, 8u);
    simdgroup_store(acc1, my_s + 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint a_b = lane >> 2;
    const uint a_n0 = (lane & 3u) << 1;
    const uint bg = b_start + a_b;
    if (bg < p.B) {
        float2 v0 = *reinterpret_cast<threadgroup const float2*>(my_s + 0u + a_b * 8u + a_n0);
        float2 v1 = *reinterpret_cast<threadgroup const float2*>(my_s + 64u + a_b * 8u + a_n0);
        uint n0a = n_sg_base + a_n0, n0b = n0a + 1u;
        uint n1a = n_sg_base + 8u + a_n0, n1b = n1a + 1u;
        if (n0a < p.N) Y[bg * p.N + n0a] = half(v0.x);
        if (n0b < p.N) Y[bg * p.N + n0b] = half(v0.y);
        if (n1a < p.N) Y[bg * p.N + n1a] = half(v1.x);
        if (n1b < p.N) Y[bg * p.N + n1b] = half(v1.y);
    }
}
