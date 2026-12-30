#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Utility Kernels: System-Level Cache (SLC) Flush & Empirical STREAM Bandwidth
// =============================================================================

kernel void slc_flush_kernel(
    device float4* buf [[buffer(0)]],
    constant uint& n_vec4 [[buffer(1)]],
    constant float& val [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n_vec4) {
        buf[gid] = float4(val);
    }
}

kernel void stream_copy_bw_kernel(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint& n_vec4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n_vec4) {
        dst[gid] = src[gid];
    }
}

// =============================================================================
// Helper: Overflow-safe SiLU(x) = x * sigmoid(x) in FP32
// =============================================================================

static inline float safe_silu(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + exp(-x));
    } else {
        float ex = exp(x);
        return x * (ex / (1.0f + ex));
    }
}

// =============================================================================
// Kernel 1: Fused RMSNorm + NeoX RoPE + Symmetric INT8 KV-Cache Scatter Write
// =============================================================================

struct RmsNormRopeKvParams {
    uint B;
    uint H_q;
    uint H_kv;
    uint max_seq;
    uint D;
    float eps;
};

static inline float tg_reduce_max(float val, uint sg_id, uint lane,
                                  uint num_sg, threadgroup float* smem) {
    float v = simd_max(val);
    if (lane == 0) smem[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float x = (lane < num_sg) ? smem[lane] : 0.0f;
        x = simd_max(x);
        if (lane == 0) smem[0] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

static inline float tg_reduce_sum(float val, uint sg_id, uint lane,
                                  uint num_sg, threadgroup float* smem) {
    float v = simd_sum(val);
    if (lane == 0) smem[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float x = (lane < num_sg) ? smem[lane] : 0.0f;
        x = simd_sum(x);
        if (lane == 0) smem[0] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

kernel void rmsnorm_rope_kv_quant_f16(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device const half* W_q [[buffer(3)]],
    device const half* W_k [[buffer(4)]],
    device const half* Cos [[buffer(5)]],
    device const half* Sin [[buffer(6)]],
    device const int* Positions [[buffer(7)]],
    device half* Q_out [[buffer(8)]],
    device char* K_cache [[buffer(9)]],
    device char* V_cache [[buffer(10)]],
    device float* K_scale [[buffer(11)]],
    device float* V_scale [[buffer(12)]],
    constant RmsNormRopeKvParams& p [[buffer(13)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size_3 [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float smem[8];
    const uint tg_size = tg_size_3.x;
    const uint num_sg = (tg_size + 31u) >> 5;
    const uint gid_h = tg_pos.x;
    const uint b = tg_pos.y;
    if (b >= p.B || gid_h >= (p.H_q + p.H_kv)) return;

    const uint D = p.D;
    const uint half_d = D >> 1;
    const uint pos = uint(Positions[b]);
    const uint cs_base = pos * half_d;

    if (gid_h < p.H_q) {
        const uint q_base = (b * p.H_q + gid_h) * D;
        float local_amax = 0.0f;
        float local_ss = 0.0f;

        for (uint i = tid; i < half_d; i += tg_size) {
            float x0 = float(Q[q_base + i]);
            float x1 = float(Q[q_base + half_d + i]);
            local_amax = max(local_amax, max(fabs(x0), fabs(x1)));
            local_ss = fma(x0, x0, fma(x1, x1, local_ss));
        }
        float amax = tg_reduce_max(local_amax, sg_id, lane, num_sg, smem);

        float inv_rms = 0.0f;
        if (amax > 1e15f) {
            float scaled_ss = 0.0f;
            float inv_a = 1.0f / amax;
            for (uint i = tid; i < half_d; i += tg_size) {
                float x0 = float(Q[q_base + i]) * inv_a;
                float x1 = float(Q[q_base + half_d + i]) * inv_a;
                scaled_ss = fma(x0, x0, fma(x1, x1, scaled_ss));
            }
            float total_ss = tg_reduce_sum(scaled_ss, sg_id, lane, num_sg, smem);
            inv_rms = rsqrt(total_ss / float(D) + (p.eps * inv_a) * inv_a) * inv_a;
        } else if (amax < 1e-15f) {
            inv_rms = (amax > 0.0f) ? rsqrt(p.eps) : 0.0f;
        } else {
            float total_ss = tg_reduce_sum(local_ss, sg_id, lane, num_sg, smem);
            inv_rms = rsqrt(total_ss / float(D) + p.eps);
        }

        for (uint i = tid; i < half_d; i += tg_size) {
            float nx0 = float(Q[q_base + i]) * inv_rms * float(W_q[i]);
            float nx1 = float(Q[q_base + half_d + i]) * inv_rms * float(W_q[half_d + i]);
            float c = float(Cos[cs_base + i]);
            float s = float(Sin[cs_base + i]);
            Q_out[q_base + i] = half(nx0 * c - nx1 * s);
            Q_out[q_base + half_d + i] = half(nx1 * c + nx0 * s);
        }
    } else {
        const uint h_kv = gid_h - p.H_q;
        const uint kv_in_base = (b * p.H_kv + h_kv) * D;
        const uint cache_slot = (b * p.H_kv + h_kv) * p.max_seq + pos;
        const uint cache_base = cache_slot * D;

        float local_amax = 0.0f;
        float local_ss = 0.0f;
        for (uint i = tid; i < half_d; i += tg_size) {
            float x0 = float(K[kv_in_base + i]);
            float x1 = float(K[kv_in_base + half_d + i]);
            local_amax = max(local_amax, max(fabs(x0), fabs(x1)));
            local_ss = fma(x0, x0, fma(x1, x1, local_ss));
        }
        float amax = tg_reduce_max(local_amax, sg_id, lane, num_sg, smem);

        float inv_rms = 0.0f;
        if (amax > 1e15f) {
            float scaled_ss = 0.0f;
            float inv_a = 1.0f / amax;
            for (uint i = tid; i < half_d; i += tg_size) {
                float x0 = float(K[kv_in_base + i]) * inv_a;
                float x1 = float(K[kv_in_base + half_d + i]) * inv_a;
                scaled_ss = fma(x0, x0, fma(x1, x1, scaled_ss));
            }
            float total_ss = tg_reduce_sum(scaled_ss, sg_id, lane, num_sg, smem);
            inv_rms = rsqrt(total_ss / float(D) + (p.eps * inv_a) * inv_a) * inv_a;
        } else if (amax < 1e-15f) {
            inv_rms = (amax > 0.0f) ? rsqrt(p.eps) : 0.0f;
        } else {
            float total_ss = tg_reduce_sum(local_ss, sg_id, lane, num_sg, smem);
            inv_rms = rsqrt(total_ss / float(D) + p.eps);
        }

        // Fast register-only path for D <= 256 (half_d <= 128 = 1 pair per thread!)
        float ky0_r = 0.0f, ky1_r = 0.0f;
        float k_rot_amax_local = 0.0f;
        if (half_d <= tg_size) {
            if (tid < half_d) {
                float nx0 = float(K[kv_in_base + tid]) * inv_rms * float(W_k[tid]);
                float nx1 = float(K[kv_in_base + half_d + tid]) * inv_rms * float(W_k[half_d + tid]);
                float c = float(Cos[cs_base + tid]);
                float s = float(Sin[cs_base + tid]);
                ky0_r = nx0 * c - nx1 * s;
                ky1_r = nx1 * c + nx0 * s;
                k_rot_amax_local = max(fabs(ky0_r), fabs(ky1_r));
            }
        } else {
            for (uint i = tid; i < half_d; i += tg_size) {
                float nx0 = float(K[kv_in_base + i]) * inv_rms * float(W_k[i]);
                float nx1 = float(K[kv_in_base + half_d + i]) * inv_rms * float(W_k[half_d + i]);
                float c = float(Cos[cs_base + i]);
                float s = float(Sin[cs_base + i]);
                k_rot_amax_local = max(k_rot_amax_local, max(fabs(nx0 * c - nx1 * s), fabs(nx1 * c + nx0 * s)));
            }
        }
        float k_rot_amax = tg_reduce_max(k_rot_amax_local, sg_id, lane, num_sg, smem);
        float k_scale = (k_rot_amax > 0.0f) ? (k_rot_amax / 127.0f) : 1.0f;
        float inv_k_scale = 1.0f / k_scale;

        if (tid == 0) K_scale[cache_slot] = k_scale;
        if (half_d <= tg_size) {
            if (tid < half_d) {
                K_cache[cache_base + tid] = char(int(clamp(rint(ky0_r * inv_k_scale), -127.0f, 127.0f)));
                K_cache[cache_base + half_d + tid] = char(int(clamp(rint(ky1_r * inv_k_scale), -127.0f, 127.0f)));
            }
        } else {
            for (uint i = tid; i < half_d; i += tg_size) {
                float nx0 = float(K[kv_in_base + i]) * inv_rms * float(W_k[i]);
                float nx1 = float(K[kv_in_base + half_d + i]) * inv_rms * float(W_k[half_d + i]);
                float c = float(Cos[cs_base + i]);
                float s = float(Sin[cs_base + i]);
                K_cache[cache_base + i] = char(int(clamp(rint((nx0 * c - nx1 * s) * inv_k_scale), -127.0f, 127.0f)));
                K_cache[cache_base + half_d + i] = char(int(clamp(rint((nx1 * c + nx0 * s) * inv_k_scale), -127.0f, 127.0f)));
            }
        }

        // V symmetric INT8 quantization + cache write
        float v0_r = 0.0f, v1_r = 0.0f;
        float v_amax_local = 0.0f;
        if (half_d <= tg_size) {
            if (tid < half_d) {
                v0_r = float(V[kv_in_base + tid]);
                v1_r = float(V[kv_in_base + half_d + tid]);
                v_amax_local = max(fabs(v0_r), fabs(v1_r));
            }
        } else {
            for (uint i = tid; i < half_d; i += tg_size) {
                v_amax_local = max(v_amax_local, max(fabs(float(V[kv_in_base + i])), fabs(float(V[kv_in_base + half_d + i]))));
            }
        }
        float v_amax = tg_reduce_max(v_amax_local, sg_id, lane, num_sg, smem);
        float v_scale = (v_amax > 0.0f) ? (v_amax / 127.0f) : 1.0f;
        float inv_v_scale = 1.0f / v_scale;

        if (tid == 0) V_scale[cache_slot] = v_scale;
        if (half_d <= tg_size) {
            if (tid < half_d) {
                V_cache[cache_base + tid] = char(int(clamp(rint(v0_r * inv_v_scale), -127.0f, 127.0f)));
                V_cache[cache_base + half_d + tid] = char(int(clamp(rint(v1_r * inv_v_scale), -127.0f, 127.0f)));
            }
        } else {
            for (uint i = tid; i < half_d; i += tg_size) {
                float v0 = float(V[kv_in_base + i]);
                float v1 = float(V[kv_in_base + half_d + i]);
                V_cache[cache_base + i] = char(int(clamp(rint(v0 * inv_v_scale), -127.0f, 127.0f)));
                V_cache[cache_base + half_d + i] = char(int(clamp(rint(v1 * inv_v_scale), -127.0f, 127.0f)));
            }
        }
    }
}

// =============================================================================
// Kernel 2: High-Roofline Split-KV GQA Decode Attention with INT8 KV Cache
// =============================================================================
// Architecture for Apple Silicon M4 Max near-roofline bandwidth:
// - 16-byte vectorized `ulong2` loads for Q, K_i8, and V_i8 (4x fewer load ops)
// - Full 8:1 GQA head sharing (`g_tile = min(group, 8)`) so K/V DRAM traffic is
//   amortized across all 8 query heads in one threadgroup (eliminates 2x KV re-read)
// - Block-deferred FP32 online softmax (`TILE_T = 32` or `64`): ONE `simd_max`,
//   ONE `exp2` rescale, and ONE `simd_sum` per 32/64 tokens instead of per token
// - Hardware `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8`
//   matrix multiply-accumulate for both QK^T and PV (exact INT8->FP16 conversion,
//   per-row `row_scale` normalization to preserve full FP16 mantissa across extreme
//   V_scale ranges, zero register spills, bank-conflict-free +8 half SRAM padding)

struct GqaDecodeParams {
    uint B;
    uint H_q;
    uint H_kv;
    uint max_seq;
    uint D;
    uint num_splits;
    uint g_tile;
    uint num_g_tiles;
    float sm_scale;
};

template <uint TILE_T, uint D_FIXED>
kernel void gqa_decode_sg_impl(
    device const half* Q [[buffer(0)]],
    device const char* K_cache [[buffer(1)]],
    device const char* V_cache [[buffer(2)]],
    device const float* K_scale [[buffer(3)]],
    device const float* V_scale [[buffer(4)]],
    device const int* SeqLens [[buffer(5)]],
    device float* Mid_O [[buffer(6)]],
    device float* Mid_LSE [[buffer(7)]],
    device half* Out_Direct [[buffer(8)]],
    constant GqaDecodeParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint D_VEC16 = D_FIXED >> 4;          // 16B chunks per token row (4, 8, 12, 16)
    constexpr uint Q_VEC8  = D_FIXED >> 3;          // 8 halfs (16B) per Q row (8, 16, 24, 32)
    constexpr uint D_BLK   = D_FIXED >> 3;          // 8-col matrix blocks (8, 16, 24, 32)
    constexpr uint COL_PER_SG = D_BLK >> 2;         // 8-col output blocks per SG (2, 4, 6, 8)
    constexpr uint STRIDE  = D_FIXED + 8u;          // +8 halfs (16B) eliminates 32-way SRAM bank conflicts
    constexpr uint T_BLK   = TILE_T >> 3;           // 4 (TILE_T=32) or 8 (TILE_T=64)
    constexpr uint T_BLK_PER_SG = T_BLK >> 2;       // 1 (TILE_T=32) or 2 (TILE_T=64)
    constexpr uint TOTAL_VEC16 = TILE_T * D_VEC16;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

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

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);
    const uint kv_head_slot_base = (b * p.H_kv + h_kv) * p.max_seq;
    const float q_scale = p.sm_scale * LOG2E;

    threadgroup half kv_smem[TILE_T * STRIDE];
    threadgroup float s_smem[8u * TILE_T];  // Also reused as per-SG 64-float tmp in Phase 4
    threadgroup half p_smem[8u * TILE_T];
    threadgroup float ks_smem[TILE_T];
    threadgroup float vs_smem[TILE_T];
    threadgroup float m_smem[8u];
    threadgroup float l_smem[8u];
    threadgroup float alpha_smem[8u];
    threadgroup float rscale_smem[8u];

    // Stage Q[0..g_count-1, 0..D_FIXED-1] into kv_smem using 16-byte ulong2 loads
    for (uint idx = tid; idx < 8u * Q_VEC8; idx += 128u) {
        uint g = idx / Q_VEC8;
        uint dv = idx - g * Q_VEC8;
        threadgroup ulong2* dst = reinterpret_cast<threadgroup ulong2*>(kv_smem + g * STRIDE + (dv << 3));
        if (g < g_count) {
            uint my_hq = h_kv * group + g_start + g;
            *dst = *reinterpret_cast<device const ulong2*>(Q + (b * p.H_q + my_hq) * D_FIXED + (dv << 3));
        } else {
            *dst = ulong2(0ul);
        }
    }
    if (tid < 8u) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
        alpha_smem[tid] = 0.0f;
        rscale_smem[tid] = 0.0f;
    }
    if (g_count <= 4u) {
        p_smem[(4u + sg_id) * TILE_T + lane] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load Q into per-SIMD-group matrix registers once (exact FP16 input)
    simdgroup_half8x8 q_mat[D_BLK];
    #pragma unroll
    for (uint db = 0u; db < D_BLK; ++db) {
        simdgroup_load(q_mat[db], kv_smem + db * 8u, STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Explicit FP32 output accumulators per lane (2 rows x COL_PER_SG columns -> ZERO spill!)
    float o_acc0[COL_PER_SG];
    float o_acc1[COL_PER_SG];
    #pragma unroll
    for (uint c = 0u; c < COL_PER_SG; ++c) {
        o_acc0[c] = 0.0f;
        o_acc1[c] = 0.0f;
    }

    const uint r0 = lane >> 3;        // 0..3
    const uint r1 = r0 + 4u;          // 4..7
    const uint c0 = lane & 7u;        // 0..7
    const uint t_sg_base = sg_id * (T_BLK_PER_SG * 8u);
    const uint d_sg_base = sg_id * (COL_PER_SG * 8u);

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);

        // ---------------------------------------------------------------------
        // Phase 1: Cooperative 16-byte coalesced load of K_i8 -> kv_smem (half)
        // ---------------------------------------------------------------------
        if (tile_len == TILE_T) {
            for (uint idx = tid; idx < TOTAL_VEC16; idx += 128u) {
                uint lt = idx / D_VEC16;
                uint dv = idx - lt * D_VEC16;
                uint glob_off = (kv_head_slot_base + t0 + lt) * D_FIXED + (dv << 4);
                ulong2 raw = *reinterpret_cast<device const ulong2*>(K_cache + glob_off);
                uint4 u4 = as_type<uint4>(raw);
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_smem + lt * STRIDE + (dv << 4));
                dst[0] = half4(as_type<char4>(u4.x));
                dst[1] = half4(as_type<char4>(u4.y));
                dst[2] = half4(as_type<char4>(u4.z));
                dst[3] = half4(as_type<char4>(u4.w));
            }
            if (tid < TILE_T) {
                uint slot = kv_head_slot_base + t0 + tid;
                ks_smem[tid] = K_scale[slot] * q_scale;
                vs_smem[tid] = V_scale[slot];
            }
        } else {
            for (uint idx = tid; idx < TOTAL_VEC16; idx += 128u) {
                uint lt = idx / D_VEC16;
                uint dv = idx - lt * D_VEC16;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_smem + lt * STRIDE + (dv << 4));
                if (lt < tile_len) {
                    uint glob_off = (kv_head_slot_base + t0 + lt) * D_FIXED + (dv << 4);
                    ulong2 raw = *reinterpret_cast<device const ulong2*>(K_cache + glob_off);
                    uint4 u4 = as_type<uint4>(raw);
                    dst[0] = half4(as_type<char4>(u4.x));
                    dst[1] = half4(as_type<char4>(u4.y));
                    dst[2] = half4(as_type<char4>(u4.z));
                    dst[3] = half4(as_type<char4>(u4.w));
                } else {
                    dst[0] = half4(0.0h);
                    dst[1] = half4(0.0h);
                    dst[2] = half4(0.0h);
                    dst[3] = half4(0.0h);
                }
            }
            if (tid < TILE_T) {
                if (tid < tile_len) {
                    uint slot = kv_head_slot_base + t0 + tid;
                    ks_smem[tid] = K_scale[slot] * q_scale;
                    vs_smem[tid] = V_scale[slot];
                } else {
                    ks_smem[tid] = 0.0f;
                    vs_smem[tid] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---------------------------------------------------------------------
        // Phase 2: QK^T via simdgroup_half8x8 -> FP32 simdgroup_float8x8
        // ---------------------------------------------------------------------
        simdgroup_float8x8 s_acc[T_BLK_PER_SG];
        #pragma unroll
        for (uint tb = 0u; tb < T_BLK_PER_SG; ++tb) {
            s_acc[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint db = 0u; db < D_BLK; ++db) {
            #pragma unroll
            for (uint tb = 0u; tb < T_BLK_PER_SG; ++tb) {
                simdgroup_half8x8 k_mat;
                simdgroup_load(k_mat, kv_smem + (t_sg_base + tb * 8u) * STRIDE + db * 8u, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[tb], q_mat[db], k_mat, s_acc[tb]);
            }
        }
        #pragma unroll
        for (uint tb = 0u; tb < T_BLK_PER_SG; ++tb) {
            simdgroup_store(s_acc[tb], s_smem + t_sg_base + tb * 8u, TILE_T);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---------------------------------------------------------------------
        // Phase 3: Overlapped 16-byte load of V_i8 -> kv_smem + Block-Deferred Softmax
        // ---------------------------------------------------------------------
        if (tile_len == TILE_T) {
            for (uint idx = tid; idx < TOTAL_VEC16; idx += 128u) {
                uint lt = idx / D_VEC16;
                uint dv = idx - lt * D_VEC16;
                uint glob_off = (kv_head_slot_base + t0 + lt) * D_FIXED + (dv << 4);
                ulong2 raw = *reinterpret_cast<device const ulong2*>(V_cache + glob_off);
                uint4 u4 = as_type<uint4>(raw);
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_smem + lt * STRIDE + (dv << 4));
                dst[0] = half4(as_type<char4>(u4.x));
                dst[1] = half4(as_type<char4>(u4.y));
                dst[2] = half4(as_type<char4>(u4.z));
                dst[3] = half4(as_type<char4>(u4.w));
            }
        } else {
            for (uint idx = tid; idx < TOTAL_VEC16; idx += 128u) {
                uint lt = idx / D_VEC16;
                uint dv = idx - lt * D_VEC16;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_smem + lt * STRIDE + (dv << 4));
                if (lt < tile_len) {
                    uint glob_off = (kv_head_slot_base + t0 + lt) * D_FIXED + (dv << 4);
                    ulong2 raw = *reinterpret_cast<device const ulong2*>(V_cache + glob_off);
                    uint4 u4 = as_type<uint4>(raw);
                    dst[0] = half4(as_type<char4>(u4.x));
                    dst[1] = half4(as_type<char4>(u4.y));
                    dst[2] = half4(as_type<char4>(u4.z));
                    dst[3] = half4(as_type<char4>(u4.w));
                } else {
                    dst[0] = half4(0.0h);
                    dst[1] = half4(0.0h);
                    dst[2] = half4(0.0h);
                    dst[3] = half4(0.0h);
                }
            }
        }

        // Block-deferred FP32 online softmax (each SG handles up to 2 query heads: sg_id and sg_id+4)
        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint g = sg_id + pass * 4u;
            if (g < g_count) {
                if (TILE_T == 32u) {
                    float sc = (lane < tile_len) ? (s_smem[g * TILE_T + lane] * ks_smem[lane]) : -INFINITY;
                    float m_tile = simd_max(sc);
                    float m_old = m_smem[g];
                    float m_new = max(m_old, m_tile);
                    float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                    float pv = (lane < tile_len && m_new > -INFINITY) ? exp2(sc - m_new) : 0.0f;
                    float l_tile = simd_sum(pv);
                    float l_new = fma(l_smem[g], alpha, l_tile);
                    float pvs = pv * vs_smem[lane];
                    float rscale = simd_max(fabs(pvs));
                    float inv_rs = (rscale > 0.0f) ? (1.0f / rscale) : 0.0f;
                    p_smem[g * TILE_T + lane] = half(pvs * inv_rs);
                    if (lane == 0u) {
                        m_smem[g] = m_new;
                        l_smem[g] = l_new;
                        alpha_smem[g] = alpha;
                        rscale_smem[g] = rscale;
                    }
                } else {
                    // TILE_T == 64: each lane handles 2 tokens (lane and lane + 32)
                    float sc0 = (lane < tile_len) ? (s_smem[g * TILE_T + lane] * ks_smem[lane]) : -INFINITY;
                    float sc1 = ((lane + 32u) < tile_len) ? (s_smem[g * TILE_T + lane + 32u] * ks_smem[lane + 32u]) : -INFINITY;
                    float m_tile = simd_max(max(sc0, sc1));
                    float m_old = m_smem[g];
                    float m_new = max(m_old, m_tile);
                    float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                    float pv0 = (lane < tile_len && m_new > -INFINITY) ? exp2(sc0 - m_new) : 0.0f;
                    float pv1 = ((lane + 32u) < tile_len && m_new > -INFINITY) ? exp2(sc1 - m_new) : 0.0f;
                    float l_tile = simd_sum(pv0 + pv1);
                    float l_new = fma(l_smem[g], alpha, l_tile);
                    float pvs0 = pv0 * vs_smem[lane];
                    float pvs1 = pv1 * vs_smem[lane + 32u];
                    float rscale = simd_max(max(fabs(pvs0), fabs(pvs1)));
                    float inv_rs = (rscale > 0.0f) ? (1.0f / rscale) : 0.0f;
                    p_smem[g * TILE_T + lane] = half(pvs0 * inv_rs);
                    p_smem[g * TILE_T + lane + 32u] = half(pvs1 * inv_rs);
                    if (lane == 0u) {
                        m_smem[g] = m_new;
                        l_smem[g] = l_new;
                        alpha_smem[g] = alpha;
                        rscale_smem[g] = rscale;
                    }
                }
            } else {
                p_smem[g * TILE_T + lane] = half(0.0h);
                if (TILE_T == 64u) p_smem[g * TILE_T + lane + 32u] = half(0.0h);
                if (lane == 0u) {
                    alpha_smem[g] = 0.0f;
                    rscale_smem[g] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---------------------------------------------------------------------
        // Phase 4: PV via simdgroup_half8x8 + deferred tile rescale into o_acc
        // ---------------------------------------------------------------------
        simdgroup_float8x8 o_tile[COL_PER_SG];
        #pragma unroll
        for (uint c = 0u; c < COL_PER_SG; ++c) {
            o_tile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint tb = 0u; tb < T_BLK; ++tb) {
            simdgroup_half8x8 p_mat;
            simdgroup_load(p_mat, p_smem + tb * 8u, TILE_T);
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) {
                simdgroup_half8x8 v_mat;
                simdgroup_load(v_mat, kv_smem + (tb * 8u) * STRIDE + d_sg_base + c * 8u, STRIDE);
                simdgroup_multiply_accumulate(o_tile[c], p_mat, v_mat, o_tile[c]);
            }
        }

        const float a_r0 = alpha_smem[r0];
        const float a_r1 = alpha_smem[r1];
        const float rs_r0 = rscale_smem[r0];
        const float rs_r1 = rscale_smem[r1];
        threadgroup float* sg_tmp = s_smem + sg_id * 64u;
        #pragma unroll
        for (uint c = 0u; c < COL_PER_SG; ++c) {
            simdgroup_store(o_tile[c], sg_tmp, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float v0 = sg_tmp[r0 * 8u + c0];
            float v1 = sg_tmp[r1 * 8u + c0];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            o_acc0[c] = fma(v0, rs_r0, o_acc0[c] * a_r0);
            o_acc1[c] = fma(v1, rs_r1, o_acc1[c] * a_r1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // -------------------------------------------------------------------------
    // Epilogue: Normalize by l_smem and store to Out_Direct or Mid_O / Mid_LSE
    // -------------------------------------------------------------------------
    const float l0 = l_smem[r0];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float l1 = l_smem[r1];
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (p.num_splits == 1u) {
        if (r0 < g_count) {
            const uint my_hq0 = h_kv * group + g_start + r0;
            const uint out_base0 = (b * p.H_q + my_hq0) * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) {
                Out_Direct[out_base0 + c * 8u] = half(o_acc0[c] * inv_l0);
            }
        }
        if (r1 < g_count) {
            const uint my_hq1 = h_kv * group + g_start + r1;
            const uint out_base1 = (b * p.H_q + my_hq1) * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) {
                Out_Direct[out_base1 + c * 8u] = half(o_acc1[c] * inv_l1);
            }
        }
    } else {
        if (r0 < g_count) {
            const uint my_hq0 = h_kv * group + g_start + r0;
            const uint mid_idx0 = (b * p.H_q + my_hq0) * p.num_splits + split_id;
            if (sg_id == 0u && c0 == 0u) {
                Mid_LSE[mid_idx0] = (l0 > 0.0f) ? (m_smem[r0] * LN2 + log(l0)) : -INFINITY;
            }
            const uint mid_base0 = mid_idx0 * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) {
                Mid_O[mid_base0 + c * 8u] = o_acc0[c] * inv_l0;
            }
        }
        if (r1 < g_count) {
            const uint my_hq1 = h_kv * group + g_start + r1;
            const uint mid_idx1 = (b * p.H_q + my_hq1) * p.num_splits + split_id;
            if (sg_id == 0u && c0 == 0u) {
                Mid_LSE[mid_idx1] = (l1 > 0.0f) ? (m_smem[r1] * LN2 + log(l1)) : -INFINITY;
            }
            const uint mid_base1 = mid_idx1 * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) {
                Mid_O[mid_base1 + c * 8u] = o_acc1[c] * inv_l1;
            }
        }
    }
}

static inline float simd16_max(float v) {
    v = max(v, simd_shuffle_xor(v, 8));
    v = max(v, simd_shuffle_xor(v, 4));
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 1));
    return v;
}

static inline float simd16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

static inline void unpack_u2_to_h4(ulong2 raw, threadgroup half* dst) {
    uint4 u4 = as_type<uint4>(raw);
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = half4(as_type<char4>(u4.x));
    d4[1] = half4(as_type<char4>(u4.y));
    d4[2] = half4(as_type<char4>(u4.z));
    d4[3] = half4(as_type<char4>(u4.w));
}

// Variant: Software-pipelined D=128, TILE_T=32 with Q cached in simdgroup_half8x8 registers
// (10.6 KB SRAM, saves 16 SRAM loads/tile!)
kernel void gqa_decode_sg_d128_qreg_f16(
    device const half* Q [[buffer(0)]],
    device const char* K_cache [[buffer(1)]],
    device const char* V_cache [[buffer(2)]],
    device const float* K_scale [[buffer(3)]],
    device const float* V_scale [[buffer(4)]],
    device const int* SeqLens [[buffer(5)]],
    device float* Mid_O [[buffer(6)]],
    device float* Mid_LSE [[buffer(7)]],
    device half* Out_Direct [[buffer(8)]],
    constant GqaDecodeParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint TILE_T = 32u;
    constexpr uint D_FIXED = 128u;
    constexpr uint STRIDE = 136u;
    constexpr uint COL_PER_SG = 4u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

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

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);
    const uint kv_head_slot_base = (b * p.H_kv + h_kv) * p.max_seq;
    const float q_scale = p.sm_scale * LOG2E;

    threadgroup half kv_smem[TILE_T * STRIDE]; // 8,704 B (also stages Q once!)
    threadgroup float s_smem[8u * TILE_T];     // 1,024 B (reused for sg_tmp)
    threadgroup half p_smem[8u * TILE_T];      //   512 B
    threadgroup float ks_smem[TILE_T];
    threadgroup float vs_smem[TILE_T];
    threadgroup float m_smem[8u];
    threadgroup float l_smem[8u];
    threadgroup float alpha_smem[8u];
    threadgroup float rscale_smem[8u];

    {
        uint g = tid >> 4;
        uint dv = tid & 15u;
        threadgroup ulong2* dst = reinterpret_cast<threadgroup ulong2*>(kv_smem + g * STRIDE + (dv << 3));
        if (g < g_count) {
            uint my_hq = h_kv * group + g_start + g;
            *dst = *reinterpret_cast<device const ulong2*>(Q + (b * p.H_q + my_hq) * D_FIXED + (dv << 3));
        } else {
            *dst = ulong2(0ul);
        }
    }
    if (tid < 8u) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
        alpha_smem[tid] = 0.0f;
        rscale_smem[tid] = 0.0f;
    }
    if (g_count <= 4u) {
        p_smem[(4u + sg_id) * TILE_T + lane] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_mat[16u];
    #pragma unroll
    for (uint db = 0u; db < 16u; ++db) {
        simdgroup_load(q_mat[db], kv_smem + db * 8u, STRIDE);
    }

    float o_acc0[COL_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc1[COL_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint lt0 = tid >> 3;
    const uint lt1 = lt0 + 16u;
    const uint dv_off = (tid & 7u) << 4;
    const uint sm_off0 = lt0 * STRIDE + dv_off;
    const uint sm_off1 = lt1 * STRIDE + dv_off;

    const uint r0 = lane >> 3;
    const uint r1 = r0 + 4u;
    const uint c0 = lane & 7u;
    const uint t_sg_base = sg_id * 8u;
    const uint d_sg_base = sg_id * 32u;

    ulong2 k_reg0 = ulong2(0ul), k_reg1 = ulong2(0ul);
    ulong2 v_reg0 = ulong2(0ul), v_reg1 = ulong2(0ul);
    float ks_reg = 0.0f, vs_reg = 0.0f;
    if (t_start < t_end) {
        uint tile_len0 = min(TILE_T, t_end - t_start);
        if (lt0 < tile_len0) {
            uint off0 = (kv_head_slot_base + t_start + lt0) * D_FIXED + dv_off;
            k_reg0 = *reinterpret_cast<device const ulong2*>(K_cache + off0);
            v_reg0 = *reinterpret_cast<device const ulong2*>(V_cache + off0);
        }
        if (lt1 < tile_len0) {
            uint off1 = (kv_head_slot_base + t_start + lt1) * D_FIXED + dv_off;
            k_reg1 = *reinterpret_cast<device const ulong2*>(K_cache + off1);
            v_reg1 = *reinterpret_cast<device const ulong2*>(V_cache + off1);
        }
        if (tid < tile_len0) {
            uint slot = kv_head_slot_base + t_start + tid;
            ks_reg = K_scale[slot] * q_scale;
            vs_reg = V_scale[slot];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);

        unpack_u2_to_h4(k_reg0, kv_smem + sm_off0);
        unpack_u2_to_h4(k_reg1, kv_smem + sm_off1);
        if (tid < TILE_T) {
            ks_smem[tid] = ks_reg;
            vs_smem[tid] = vs_reg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint db = 0u; db < 16u; ++db) {
            simdgroup_half8x8 k_m;
            simdgroup_load(k_m, kv_smem + t_sg_base * STRIDE + db * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, q_mat[db], k_m, s_acc);
        }
        simdgroup_store(s_acc, s_smem + t_sg_base, TILE_T);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        unpack_u2_to_h4(v_reg0, kv_smem + sm_off0);
        unpack_u2_to_h4(v_reg1, kv_smem + sm_off1);

        // Pass 0: heads 0..3 (1 head per SG — always active for g_count >= 2)
        {
            const uint g = sg_id;
            if (g < g_count) {
                float sc = (lane < tile_len) ? (s_smem[g * TILE_T + lane] * ks_smem[lane]) : -INFINITY;
                float m_tile = simd_max(sc);
                float m_old = m_smem[g];
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                float pv = (lane < tile_len && m_new > -INFINITY) ? exp2(sc - m_new) : 0.0f;
                float l_tile = simd_sum(pv);
                float l_new = fma(l_smem[g], alpha, l_tile);
                float pvs = pv * vs_smem[lane];
                float rscale = simd_max(fabs(pvs));
                float inv_rs = (rscale > 0.0f) ? (1.0f / rscale) : 0.0f;
                p_smem[g * TILE_T + lane] = half(pvs * inv_rs);
                if (lane == 0u) {
                    m_smem[g] = m_new;
                    l_smem[g] = l_new;
                    alpha_smem[g] = alpha;
                    rscale_smem[g] = rscale;
                }
            } else {
                p_smem[g * TILE_T + lane] = half(0.0h);
            }
        }
        // Pass 1: heads 4..7 (only executed for 8:1 GQA when g_count > 4)
        if (g_count > 4u) {
            const uint g = sg_id + 4u;
            if (g < g_count) {
                float sc = (lane < tile_len) ? (s_smem[g * TILE_T + lane] * ks_smem[lane]) : -INFINITY;
                float m_tile = simd_max(sc);
                float m_old = m_smem[g];
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                float pv = (lane < tile_len && m_new > -INFINITY) ? exp2(sc - m_new) : 0.0f;
                float l_tile = simd_sum(pv);
                float l_new = fma(l_smem[g], alpha, l_tile);
                float pvs = pv * vs_smem[lane];
                float rscale = simd_max(fabs(pvs));
                float inv_rs = (rscale > 0.0f) ? (1.0f / rscale) : 0.0f;
                p_smem[g * TILE_T + lane] = half(pvs * inv_rs);
                if (lane == 0u) {
                    m_smem[g] = m_new;
                    l_smem[g] = l_new;
                    alpha_smem[g] = alpha;
                    rscale_smem[g] = rscale;
                }
            } else {
                p_smem[g * TILE_T + lane] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint t_next = t0 + TILE_T;
        if (t_next < t_end) {
            const uint next_len = min(TILE_T, t_end - t_next);
            if (next_len == TILE_T) {
                uint off0 = (kv_head_slot_base + t_next + lt0) * D_FIXED + dv_off;
                uint off1 = (kv_head_slot_base + t_next + lt1) * D_FIXED + dv_off;
                k_reg0 = *reinterpret_cast<device const ulong2*>(K_cache + off0);
                v_reg0 = *reinterpret_cast<device const ulong2*>(V_cache + off0);
                k_reg1 = *reinterpret_cast<device const ulong2*>(K_cache + off1);
                v_reg1 = *reinterpret_cast<device const ulong2*>(V_cache + off1);
                if (tid < TILE_T) {
                    uint slot = kv_head_slot_base + t_next + tid;
                    ks_reg = K_scale[slot] * q_scale;
                    vs_reg = V_scale[slot];
                }
            } else {
                if (lt0 < next_len) {
                    uint off0 = (kv_head_slot_base + t_next + lt0) * D_FIXED + dv_off;
                    k_reg0 = *reinterpret_cast<device const ulong2*>(K_cache + off0);
                    v_reg0 = *reinterpret_cast<device const ulong2*>(V_cache + off0);
                } else {
                    k_reg0 = ulong2(0ul);
                    v_reg0 = ulong2(0ul);
                }
                if (lt1 < next_len) {
                    uint off1 = (kv_head_slot_base + t_next + lt1) * D_FIXED + dv_off;
                    k_reg1 = *reinterpret_cast<device const ulong2*>(K_cache + off1);
                    v_reg1 = *reinterpret_cast<device const ulong2*>(V_cache + off1);
                } else {
                    k_reg1 = ulong2(0ul);
                    v_reg1 = ulong2(0ul);
                }
                if (tid < TILE_T) {
                    if (tid < next_len) {
                        uint slot = kv_head_slot_base + t_next + tid;
                        ks_reg = K_scale[slot] * q_scale;
                        vs_reg = V_scale[slot];
                    } else {
                        ks_reg = 0.0f;
                        vs_reg = 0.0f;
                    }
                }
            }
        }

        simdgroup_float8x8 o_tile[COL_PER_SG];
        #pragma unroll
        for (uint c = 0u; c < COL_PER_SG; ++c) o_tile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint tb = 0u; tb < 4u; ++tb) {
            simdgroup_half8x8 p_mat;
            simdgroup_load(p_mat, p_smem + tb * 8u, TILE_T);
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) {
                simdgroup_half8x8 v_mat;
                simdgroup_load(v_mat, kv_smem + (tb * 8u) * STRIDE + d_sg_base + c * 8u, STRIDE);
                simdgroup_multiply_accumulate(o_tile[c], p_mat, v_mat, o_tile[c]);
            }
        }

        const float a_r0 = alpha_smem[r0];
        const float a_r1 = alpha_smem[r1];
        const float rs_r0 = rscale_smem[r0];
        const float rs_r1 = rscale_smem[r1];
        threadgroup float* sg_tmp = s_smem + sg_id * 64u;
        #pragma unroll
        for (uint c = 0u; c < COL_PER_SG; ++c) {
            simdgroup_store(o_tile[c], sg_tmp, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float v0 = sg_tmp[r0 * 8u + c0];
            float v1 = sg_tmp[r1 * 8u + c0];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            o_acc0[c] = fma(v0, rs_r0, o_acc0[c] * a_r0);
            o_acc1[c] = fma(v1, rs_r1, o_acc1[c] * a_r1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float l0 = l_smem[r0];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float l1 = l_smem[r1];
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (p.num_splits == 1u) {
        if (r0 < g_count) {
            const uint my_hq0 = h_kv * group + g_start + r0;
            const uint out_base0 = (b * p.H_q + my_hq0) * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) Out_Direct[out_base0 + c * 8u] = half(o_acc0[c] * inv_l0);
        }
        if (r1 < g_count) {
            const uint my_hq1 = h_kv * group + g_start + r1;
            const uint out_base1 = (b * p.H_q + my_hq1) * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) Out_Direct[out_base1 + c * 8u] = half(o_acc1[c] * inv_l1);
        }
    } else {
        if (r0 < g_count) {
            const uint my_hq0 = h_kv * group + g_start + r0;
            const uint mid_idx0 = (b * p.H_q + my_hq0) * p.num_splits + split_id;
            if (sg_id == 0u && c0 == 0u) Mid_LSE[mid_idx0] = (l0 > 0.0f) ? (m_smem[r0] * LN2 + log(l0)) : -INFINITY;
            const uint mid_base0 = mid_idx0 * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) Mid_O[mid_base0 + c * 8u] = o_acc0[c] * inv_l0;
        }
        if (r1 < g_count) {
            const uint my_hq1 = h_kv * group + g_start + r1;
            const uint mid_idx1 = (b * p.H_q + my_hq1) * p.num_splits + split_id;
            if (sg_id == 0u && c0 == 0u) Mid_LSE[mid_idx1] = (l1 > 0.0f) ? (m_smem[r1] * LN2 + log(l1)) : -INFINITY;
            const uint mid_base1 = mid_idx1 * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) Mid_O[mid_base1 + c * 8u] = o_acc1[c] * inv_l1;
        }
    }
}

// Software-pipelined D=256, TILE_T=16 kernel (only 13.7 KB SRAM -> 2-3x higher occupancy!):
// - All 4 SGs busy in QK^T (2x split-D x 2x split-T)
// - All 128 lanes active in 1-pass 16-lane sub-warp softmax across 8 heads
// - Overlapped K+V 16-byte loads + next-tile prefetch hidden behind PV
kernel void gqa_decode_sg_d256_pipe_f16(
    device const half* Q [[buffer(0)]],
    device const char* K_cache [[buffer(1)]],
    device const char* V_cache [[buffer(2)]],
    device const float* K_scale [[buffer(3)]],
    device const float* V_scale [[buffer(4)]],
    device const int* SeqLens [[buffer(5)]],
    device float* Mid_O [[buffer(6)]],
    device float* Mid_LSE [[buffer(7)]],
    device half* Out_Direct [[buffer(8)]],
    constant GqaDecodeParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint TILE_T = 16u;
    constexpr uint D_FIXED = 256u;
    constexpr uint STRIDE = 264u;       // +8 halfs eliminates 32-way SRAM bank conflicts
    constexpr uint COL_PER_SG = 8u;     // 64 cols/SG = 8 x 8x8 blocks
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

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

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);
    const uint kv_head_slot_base = (b * p.H_kv + h_kv) * p.max_seq;
    const float q_scale = p.sm_scale * LOG2E;

    threadgroup half q_smem[8u * STRIDE];       // 4,224 B
    threadgroup half kv_smem[TILE_T * STRIDE];  // 8,448 B
    threadgroup float s_smem[2u * 8u * TILE_T]; // 1,024 B (256 floats: lo half + hi half, reused as 4x64 sg_tmp!)
    threadgroup half p_smem[8u * TILE_T];       //   256 B
    threadgroup float ks_smem[TILE_T];
    threadgroup float vs_smem[TILE_T];
    threadgroup float m_smem[8u];
    threadgroup float l_smem[8u];
    threadgroup float alpha_smem[8u];
    threadgroup float rscale_smem[8u];

    // Load Q[0..7, 0..255]: 256 ulong2 loads = 2 loads/thread
    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint g = idx >> 5;       // 0..7
        uint dv = idx & 31u;     // 0..31
        threadgroup ulong2* dst = reinterpret_cast<threadgroup ulong2*>(q_smem + g * STRIDE + (dv << 3));
        if (g < g_count) {
            uint my_hq = h_kv * group + g_start + g;
            *dst = *reinterpret_cast<device const ulong2*>(Q + (b * p.H_q + my_hq) * D_FIXED + (dv << 3));
        } else {
            *dst = ulong2(0ul);
        }
    }
    if (tid < 8u) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
        alpha_smem[tid] = 0.0f;
        rscale_smem[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float o_acc0[COL_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc1[COL_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Fixed per-thread tile offsets for 256 x 16B chunks (16 tokens x 16 chunks/token)
    const uint lt0 = tid >> 4;            // 0..7
    const uint lt1 = lt0 + 8u;            // 8..15
    const uint dv_off = (tid & 15u) << 4; // 0, 16, ..., 240
    const uint sm_off0 = lt0 * STRIDE + dv_off;
    const uint sm_off1 = lt1 * STRIDE + dv_off;

    const uint r0 = lane >> 3;            // 0..3
    const uint r1 = r0 + 4u;              // 4..7
    const uint c0 = lane & 7u;            // 0..7
    const uint sg_t_off = (sg_id & 1u) * 8u;   // 0 or 8
    const uint sg_d_half = sg_id >> 1;         // 0 or 1
    const uint d_sg_base = sg_id * 64u;

    // Prologue: prefetch first tile's K + V + scales
    ulong2 k_reg0 = ulong2(0ul), k_reg1 = ulong2(0ul);
    ulong2 v_reg0 = ulong2(0ul), v_reg1 = ulong2(0ul);
    float ks_reg = 0.0f, vs_reg = 0.0f;
    if (t_start < t_end) {
        uint tile_len0 = min(TILE_T, t_end - t_start);
        if (lt0 < tile_len0) {
            uint off0 = (kv_head_slot_base + t_start + lt0) * D_FIXED + dv_off;
            k_reg0 = *reinterpret_cast<device const ulong2*>(K_cache + off0);
            v_reg0 = *reinterpret_cast<device const ulong2*>(V_cache + off0);
        }
        if (lt1 < tile_len0) {
            uint off1 = (kv_head_slot_base + t_start + lt1) * D_FIXED + dv_off;
            k_reg1 = *reinterpret_cast<device const ulong2*>(K_cache + off1);
            v_reg1 = *reinterpret_cast<device const ulong2*>(V_cache + off1);
        }
        if (tid < tile_len0) {
            uint slot = kv_head_slot_base + t_start + tid;
            ks_reg = K_scale[slot] * q_scale;
            vs_reg = V_scale[slot];
        }
    }

    for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint tile_len = min(TILE_T, t_end - t0);

        // Phase 1: Unpack prefetched K -> kv_smem
        unpack_u2_to_h4(k_reg0, kv_smem + sm_off0);
        unpack_u2_to_h4(k_reg1, kv_smem + sm_off1);
        if (tid < TILE_T) {
            ks_smem[tid] = ks_reg;
            vs_smem[tid] = vs_reg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: All 4 SGs compute QK^T (2x split-T x 2x split-D)
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint db_start = sg_d_half * 16u;
        #pragma unroll
        for (uint db = 0u; db < 16u; ++db) {
            simdgroup_half8x8 q_m, k_m;
            simdgroup_load(q_m, q_smem + (db_start + db) * 8u, STRIDE);
            simdgroup_load(k_m, kv_smem + sg_t_off * STRIDE + (db_start + db) * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, q_m, k_m, s_acc);
        }
        simdgroup_store(s_acc, s_smem + sg_d_half * (8u * TILE_T) + sg_t_off, TILE_T);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Unpack prefetched V -> kv_smem + 1-pass 16-lane sub-warp softmax across all 8 heads
        unpack_u2_to_h4(v_reg0, kv_smem + sm_off0);
        unpack_u2_to_h4(v_reg1, kv_smem + sm_off1);

        const uint sub = lane >> 4;          // 0 or 1
        const uint sub_lane = lane & 15u;    // 0..15
        const uint g = sg_id * 2u + sub;     // 0..7 unique per 16-lane sub-warp!
        if (g < g_count) {
            float raw_dot = s_smem[g * TILE_T + sub_lane] + s_smem[8u * TILE_T + g * TILE_T + sub_lane];
            float sc = (sub_lane < tile_len) ? (raw_dot * ks_smem[sub_lane]) : -INFINITY;
            float m_tile = simd16_max(sc);
            float m_old = m_smem[g];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float pv = (sub_lane < tile_len && m_new > -INFINITY) ? exp2(sc - m_new) : 0.0f;
            float l_tile = simd16_sum(pv);
            float l_new = fma(l_smem[g], alpha, l_tile);
            float pvs = pv * vs_smem[sub_lane];
            float rscale = simd16_max(fabs(pvs));
            float inv_rs = (rscale > 0.0f) ? (1.0f / rscale) : 0.0f;
            p_smem[g * TILE_T + sub_lane] = half(pvs * inv_rs);
            if (sub_lane == 0u) {
                m_smem[g] = m_new;
                l_smem[g] = l_new;
                alpha_smem[g] = alpha;
                rscale_smem[g] = rscale;
            }
        } else {
            p_smem[g * TILE_T + sub_lane] = half(0.0h);
            if (sub_lane == 0u) {
                alpha_smem[g] = 0.0f;
                rscale_smem[g] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Software Pipeline: Prefetch NEXT tile's K + V BEFORE PV math!
        const uint t_next = t0 + TILE_T;
        if (t_next < t_end) {
            const uint next_len = min(TILE_T, t_end - t_next);
            if (next_len == TILE_T) {
                uint off0 = (kv_head_slot_base + t_next + lt0) * D_FIXED + dv_off;
                uint off1 = (kv_head_slot_base + t_next + lt1) * D_FIXED + dv_off;
                k_reg0 = *reinterpret_cast<device const ulong2*>(K_cache + off0);
                v_reg0 = *reinterpret_cast<device const ulong2*>(V_cache + off0);
                k_reg1 = *reinterpret_cast<device const ulong2*>(K_cache + off1);
                v_reg1 = *reinterpret_cast<device const ulong2*>(V_cache + off1);
                if (tid < TILE_T) {
                    uint slot = kv_head_slot_base + t_next + tid;
                    ks_reg = K_scale[slot] * q_scale;
                    vs_reg = V_scale[slot];
                }
            } else {
                if (lt0 < next_len) {
                    uint off0 = (kv_head_slot_base + t_next + lt0) * D_FIXED + dv_off;
                    k_reg0 = *reinterpret_cast<device const ulong2*>(K_cache + off0);
                    v_reg0 = *reinterpret_cast<device const ulong2*>(V_cache + off0);
                } else {
                    k_reg0 = ulong2(0ul);
                    v_reg0 = ulong2(0ul);
                }
                if (lt1 < next_len) {
                    uint off1 = (kv_head_slot_base + t_next + lt1) * D_FIXED + dv_off;
                    k_reg1 = *reinterpret_cast<device const ulong2*>(K_cache + off1);
                    v_reg1 = *reinterpret_cast<device const ulong2*>(V_cache + off1);
                } else {
                    k_reg1 = ulong2(0ul);
                    v_reg1 = ulong2(0ul);
                }
                if (tid < TILE_T) {
                    if (tid < next_len) {
                        uint slot = kv_head_slot_base + t_next + tid;
                        ks_reg = K_scale[slot] * q_scale;
                        vs_reg = V_scale[slot];
                    } else {
                        ks_reg = 0.0f;
                        vs_reg = 0.0f;
                    }
                }
            }
        }

        // Phase 4: PV via simdgroup_half8x8 (8 output col-blocks per SG)
        simdgroup_float8x8 o_tile[COL_PER_SG];
        #pragma unroll
        for (uint c = 0u; c < COL_PER_SG; ++c) {
            o_tile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint tb = 0u; tb < 2u; ++tb) {
            simdgroup_half8x8 p_mat;
            simdgroup_load(p_mat, p_smem + tb * 8u, TILE_T);
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) {
                simdgroup_half8x8 v_mat;
                simdgroup_load(v_mat, kv_smem + (tb * 8u) * STRIDE + d_sg_base + c * 8u, STRIDE);
                simdgroup_multiply_accumulate(o_tile[c], p_mat, v_mat, o_tile[c]);
            }
        }

        const float a_r0 = alpha_smem[r0];
        const float a_r1 = alpha_smem[r1];
        const float rs_r0 = rscale_smem[r0];
        const float rs_r1 = rscale_smem[r1];
        threadgroup float* sg_tmp = s_smem + sg_id * 64u;
        #pragma unroll
        for (uint c = 0u; c < COL_PER_SG; ++c) {
            simdgroup_store(o_tile[c], sg_tmp, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float v0 = sg_tmp[r0 * 8u + c0];
            float v1 = sg_tmp[r1 * 8u + c0];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            o_acc0[c] = fma(v0, rs_r0, o_acc0[c] * a_r0);
            o_acc1[c] = fma(v1, rs_r1, o_acc1[c] * a_r1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue
    const float l0 = l_smem[r0];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float l1 = l_smem[r1];
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (p.num_splits == 1u) {
        if (r0 < g_count) {
            const uint my_hq0 = h_kv * group + g_start + r0;
            const uint out_base0 = (b * p.H_q + my_hq0) * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) Out_Direct[out_base0 + c * 8u] = half(o_acc0[c] * inv_l0);
        }
        if (r1 < g_count) {
            const uint my_hq1 = h_kv * group + g_start + r1;
            const uint out_base1 = (b * p.H_q + my_hq1) * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) Out_Direct[out_base1 + c * 8u] = half(o_acc1[c] * inv_l1);
        }
    } else {
        if (r0 < g_count) {
            const uint my_hq0 = h_kv * group + g_start + r0;
            const uint mid_idx0 = (b * p.H_q + my_hq0) * p.num_splits + split_id;
            if (sg_id == 0u && c0 == 0u) Mid_LSE[mid_idx0] = (l0 > 0.0f) ? (m_smem[r0] * LN2 + log(l0)) : -INFINITY;
            const uint mid_base0 = mid_idx0 * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) Mid_O[mid_base0 + c * 8u] = o_acc0[c] * inv_l0;
        }
        if (r1 < g_count) {
            const uint my_hq1 = h_kv * group + g_start + r1;
            const uint mid_idx1 = (b * p.H_q + my_hq1) * p.num_splits + split_id;
            if (sg_id == 0u && c0 == 0u) Mid_LSE[mid_idx1] = (l1 > 0.0f) ? (m_smem[r1] * LN2 + log(l1)) : -INFINITY;
            const uint mid_base1 = mid_idx1 * D_FIXED + d_sg_base + c0;
            #pragma unroll
            for (uint c = 0u; c < COL_PER_SG; ++c) Mid_O[mid_base1 + c * 8u] = o_acc1[c] * inv_l1;
        }
    }
}

template [[host_name("gqa_decode_sg_d64_t64_f16")]]
kernel void gqa_decode_sg_impl<64u, 64u>(
    device const half*, device const char*, device const char*,
    device const float*, device const float*, device const int*,
    device float*, device float*, device half*,
    constant GqaDecodeParams&, uint3, uint, uint, uint);

template [[host_name("gqa_decode_sg_d192_t32_f16")]]
kernel void gqa_decode_sg_impl<32u, 192u>(
    device const half*, device const char*, device const char*,
    device const float*, device const float*, device const int*,
    device float*, device float*, device half*,
    constant GqaDecodeParams&, uint3, uint, uint, uint);

// Generic / MHA 1:1 fallback Split-KV kernel (supports arbitrary D <= 256, D % 4 == 0)
kernel void gqa_decode_int8_kv_split_f16(
    device const half* Q [[buffer(0)]],
    device const char* K_cache [[buffer(1)]],
    device const char* V_cache [[buffer(2)]],
    device const float* K_scale [[buffer(3)]],
    device const float* V_scale [[buffer(4)]],
    device const int* SeqLens [[buffer(5)]],
    device float* Mid_O [[buffer(6)]],
    device float* Mid_LSE [[buffer(7)]],
    device half* Out_Direct [[buffer(8)]],
    constant GqaDecodeParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint TILE_T = 16u;
    constexpr uint MAX_D = 256u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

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
    const bool big_d = (D > 128u);
    const uint d4_base = lane << 2;
    const uint d4_hi = d4_base + 128u;

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);
    const uint kv_head_slot_base = (b * p.H_kv + h_kv) * p.max_seq;
    const float q_scale = p.sm_scale * LOG2E;

    if (g_count >= 2u) {
        threadgroup char k_smem[TILE_T * MAX_D];
        threadgroup char v_smem[TILE_T * MAX_D];
        threadgroup float ks_smem[TILE_T];
        threadgroup float vs_smem[TILE_T];

        const bool active_sg = (sg_id < g_count);
        const uint my_hq = h_kv * group + g_start + min(sg_id, g_count - 1u);
        const uint q_base = (b * p.H_q + my_hq) * D;

        float4 q0 = (d4_base + 3u < D) ? float4(*reinterpret_cast<device const half4*>(Q + q_base + d4_base)) : float4(0.0f);
        float4 q1 = (big_d && d4_hi + 3u < D) ? float4(*reinterpret_cast<device const half4*>(Q + q_base + d4_hi)) : float4(0.0f);
        q0 *= q_scale;
        q1 *= q_scale;

        float m_val = -INFINITY;
        float l_val = 0.0f;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        const uint d_vec4 = D >> 2;

        for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
            const uint tile_len = min(TILE_T, t_end - t0);
            const uint total_vec4 = tile_len * d_vec4;
            for (uint idx = tid; idx < total_vec4; idx += 128u) {
                uint lt = idx / d_vec4;
                uint dv = idx - lt * d_vec4;
                uint slot = kv_head_slot_base + t0 + lt;
                uint glob_off = slot * D + (dv << 2);
                uint sm_off = lt * MAX_D + (dv << 2);
                *reinterpret_cast<threadgroup char4*>(k_smem + sm_off) = *reinterpret_cast<device const char4*>(K_cache + glob_off);
                *reinterpret_cast<threadgroup char4*>(v_smem + sm_off) = *reinterpret_cast<device const char4*>(V_cache + glob_off);
            }
            if (tid < tile_len) {
                uint slot = kv_head_slot_base + t0 + tid;
                ks_smem[tid] = K_scale[slot];
                vs_smem[tid] = V_scale[slot];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                for (uint lt = 0u; lt < tile_len; ++lt) {
                    const uint sm_base = lt * MAX_D;
                    float dot_v = 0.0f;
                    if (d4_base < D) dot_v = dot(q0, float4(*reinterpret_cast<threadgroup const char4*>(k_smem + sm_base + d4_base)));
                    if (big_d && d4_hi < D) dot_v += dot(q1, float4(*reinterpret_cast<threadgroup const char4*>(k_smem + sm_base + d4_hi)));
                    float score2 = simd_sum(dot_v) * ks_smem[lt];
                    float m_new = max(m_val, score2);
                    float alpha = (m_val == -INFINITY) ? 0.0f : exp2(m_val - m_new);
                    float pv = exp2(score2 - m_new);
                    l_val = fma(l_val, alpha, pv);
                    m_val = m_new;
                    float pv_vs = pv * vs_smem[lt];
                    if (d4_base < D) a0 = fma(float4(pv_vs), float4(*reinterpret_cast<threadgroup const char4*>(v_smem + sm_base + d4_base)), a0 * alpha);
                    if (big_d && d4_hi < D) a1 = fma(float4(pv_vs), float4(*reinterpret_cast<threadgroup const char4*>(v_smem + sm_base + d4_hi)), a1 * alpha);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (!active_sg) return;
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float lse = (l_val > 0.0f) ? (m_val * LN2 + log(l_val)) : -INFINITY;
        a0 *= inv_l;
        a1 *= inv_l;
        if (p.num_splits == 1u) {
            const uint out_base = (b * p.H_q + my_hq) * D;
            if (d4_base + 3u < D) *reinterpret_cast<device half4*>(Out_Direct + out_base + d4_base) = half4(a0);
            if (big_d && d4_hi + 3u < D) *reinterpret_cast<device half4*>(Out_Direct + out_base + d4_hi) = half4(a1);
        } else {
            const uint mid_idx = (b * p.H_q + my_hq) * p.num_splits + split_id;
            if (lane == 0u) Mid_LSE[mid_idx] = lse;
            const uint mid_base = mid_idx * D;
            if (d4_base + 3u < D) *reinterpret_cast<device float4*>(Mid_O + mid_base + d4_base) = a0;
            if (big_d && d4_hi + 3u < D) *reinterpret_cast<device float4*>(Mid_O + mid_base + d4_hi) = a1;
        }
        return;
    }

    // Path B: Single Query Head (g_count == 1, 1:1 MHA) with hardware exp2()
    const uint my_hq = h_kv * group + g_start;
    const uint q_base = (b * p.H_q + my_hq) * D;
    float4 q0 = (d4_base + 3u < D) ? float4(*reinterpret_cast<device const half4*>(Q + q_base + d4_base)) : float4(0.0f);
    float4 q1 = (big_d && d4_hi + 3u < D) ? float4(*reinterpret_cast<device const half4*>(Q + q_base + d4_hi)) : float4(0.0f);
    q0 *= q_scale;
    q1 *= q_scale;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);

    for (uint t = t_start + sg_id; t < t_end; t += 4u) {
        const uint slot = kv_head_slot_base + t;
        const uint kv_off = slot * D;
        const float ks = K_scale[slot];
        const float vs = V_scale[slot];

        float dot_v = 0.0f;
        if (d4_base < D) dot_v = dot(q0, float4(*reinterpret_cast<device const char4*>(K_cache + kv_off + d4_base)));
        if (big_d && d4_hi < D) dot_v += dot(q1, float4(*reinterpret_cast<device const char4*>(K_cache + kv_off + d4_hi)));
        float score2 = simd_sum(dot_v) * ks;
        float m_new = max(m_val, score2);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp2(m_val - m_new);
        float pv = exp2(score2 - m_new);
        l_val = fma(l_val, alpha, pv);
        m_val = m_new;

        float pv_vs = pv * vs;
        if (d4_base < D) a0 = fma(float4(pv_vs), float4(*reinterpret_cast<device const char4*>(V_cache + kv_off + d4_base)), a0 * alpha);
        if (big_d && d4_hi < D) a1 = fma(float4(pv_vs), float4(*reinterpret_cast<device const char4*>(V_cache + kv_off + d4_hi)), a1 * alpha);
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float4 sg_a0[4 * 32];
    threadgroup float4 sg_a1[4 * 32];
    if (lane == 0u) {
        sg_m[sg_id] = m_val;
        sg_l[sg_id] = l_val;
    }
    sg_a0[sg_id * 32u + lane] = a0;
    if (big_d) sg_a1[sg_id * 32u + lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_comb = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        float w0 = (sg_m[0] == -INFINITY) ? 0.0f : exp2(sg_m[0] - m_comb);
        float w1 = (sg_m[1] == -INFINITY) ? 0.0f : exp2(sg_m[1] - m_comb);
        float w2 = (sg_m[2] == -INFINITY) ? 0.0f : exp2(sg_m[2] - m_comb);
        float w3 = (sg_m[3] == -INFINITY) ? 0.0f : exp2(sg_m[3] - m_comb);
        float l_comb = sg_l[0] * w0 + sg_l[1] * w1 + sg_l[2] * w2 + sg_l[3] * w3;
        float inv_l = (l_comb > 0.0f) ? (1.0f / l_comb) : 0.0f;
        float lse = (l_comb > 0.0f) ? (m_comb * LN2 + log(l_comb)) : -INFINITY;

        float4 res0 = (sg_a0[0 * 32u + lane] * w0 + sg_a0[1 * 32u + lane] * w1 +
                       sg_a0[2 * 32u + lane] * w2 + sg_a0[3 * 32u + lane] * w3) * inv_l;
        float4 res1 = big_d ? ((sg_a1[0 * 32u + lane] * w0 + sg_a1[1 * 32u + lane] * w1 +
                                sg_a1[2 * 32u + lane] * w2 + sg_a1[3 * 32u + lane] * w3) * inv_l)
                            : float4(0.0f);

        if (p.num_splits == 1u) {
            const uint out_base = (b * p.H_q + my_hq) * D;
            if (d4_base + 3u < D) *reinterpret_cast<device half4*>(Out_Direct + out_base + d4_base) = half4(res0);
            if (big_d && d4_hi + 3u < D) *reinterpret_cast<device half4*>(Out_Direct + out_base + d4_hi) = half4(res1);
        } else {
            const uint mid_idx = (b * p.H_q + my_hq) * p.num_splits + split_id;
            if (lane == 0u) Mid_LSE[mid_idx] = lse;
            const uint mid_base = mid_idx * D;
            if (d4_base + 3u < D) *reinterpret_cast<device float4*>(Mid_O + mid_base + d4_base) = res0;
            if (big_d && d4_hi + 3u < D) *reinterpret_cast<device float4*>(Mid_O + mid_base + d4_hi) = res1;
        }
    }
}

// Stage 2: Vectorized Exact FP32 Log-Sum-Exp Reduction across splits
kernel void gqa_decode_reduce_f16(
    device const float* Mid_O [[buffer(0)]],
    device const float* Mid_LSE [[buffer(1)]],
    device half* Out [[buffer(2)]],
    constant GqaDecodeParams& p [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h_q = tg_pos.x;
    const uint b = tg_pos.y;
    if (b >= p.B || h_q >= p.H_q) return;

    const uint base_split = (b * p.H_q + h_q) * p.num_splits;
    const uint out_base = (b * p.H_q + h_q) * p.D;
    const uint num_splits = p.num_splits;

    threadgroup float w_smem[64];
    threadgroup float max_lse_smem[1];

    if (num_splits <= 64u) {
        // Compute normalized split weights ONCE using SIMD-group 0
        if (sg_id == 0u) {
            float l0 = (lane < num_splits) ? Mid_LSE[base_split + lane] : -INFINITY;
            float l1 = ((lane + 32u) < num_splits) ? Mid_LSE[base_split + lane + 32u] : -INFINITY;
            float m = simd_max(max(l0, l1));
            if (lane == 0u) max_lse_smem[0] = m;
            float e0 = (lane < num_splits && l0 != -INFINITY && m != -INFINITY) ? exp(l0 - m) : 0.0f;
            float e1 = ((lane + 32u) < num_splits && l1 != -INFINITY && m != -INFINITY) ? exp(l1 - m) : 0.0f;
            float denom = simd_sum(e0 + e1);
            float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            if (lane < num_splits) w_smem[lane] = e0 * inv_d;
            if ((lane + 32u) < num_splits) w_smem[lane + 32u] = e1 * inv_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint d4_cnt = p.D >> 2;
        if (max_lse_smem[0] == -INFINITY) {
            if (tid < d4_cnt) {
                *reinterpret_cast<device half4*>(Out + out_base + (tid << 2)) = half4(0.0h);
            }
            return;
        }
        if (tid < d4_cnt) {
            const uint d4_off = tid << 2;
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < num_splits; ++s) {
                float w = w_smem[s];
                if (w > 0.0f) {
                    float4 v = *reinterpret_cast<device const float4*>(Mid_O + (base_split + s) * p.D + d4_off);
                    acc = fma(float4(w), v, acc);
                }
            }
            *reinterpret_cast<device half4*>(Out + out_base + d4_off) = half4(acc);
        }
        return;
    }

    // Fallback for num_splits > 64
    float max_lse = -INFINITY;
    for (uint s = 0; s < num_splits; ++s) max_lse = max(max_lse, Mid_LSE[base_split + s]);
    if (max_lse == -INFINITY) {
        for (uint d = tid; d < p.D; d += 128u) Out[out_base + d] = half(0.0h);
        return;
    }
    float denom = 0.0f;
    for (uint s = 0; s < num_splits; ++s) {
        float lse = Mid_LSE[base_split + s];
        if (lse != -INFINITY) denom += exp(lse - max_lse);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < p.D; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0; s < num_splits; ++s) {
            float lse = Mid_LSE[base_split + s];
            if (lse != -INFINITY) {
                acc = fma(exp(lse - max_lse) * inv_denom, Mid_O[(base_split + s) * p.D + d], acc);
            }
        }
        Out[out_base + d] = half(acc);
    }
}

// =============================================================================
// Kernel 3: ZERO-SPILL Fused W4A16 Groupwise INT4 Dequant-GEMV + SwiGLU MLP
// =============================================================================
// Uses explicit scalar accumulators (ag0..ag3, au0..au3) for B_TILE=4 -> ZERO local
// arrays, ZERO register spilling, vectorized half4 loads when K%4==0!

struct W4A16Params {
    uint B;
    uint K;
    uint N;
    uint K_packed;
    uint group_size;
    uint num_groups;
};

static inline void load_x8(device const half* X, uint off, bool aligned4,
                           thread float4& xf0, thread float4& xf1) {
    if (aligned4) {
        xf0 = float4(*reinterpret_cast<device const half4*>(X + off));
        xf1 = float4(*reinterpret_cast<device const half4*>(X + off + 4u));
    } else {
        xf0 = float4(float(X[off]), float(X[off + 1u]), float(X[off + 2u]), float(X[off + 3u]));
        xf1 = float4(float(X[off + 4u]), float(X[off + 5u]), float(X[off + 6u]), float(X[off + 7u]));
    }
}

kernel void w4a16_swiglu_gemv_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_gate_q [[buffer(1)]],
    device const half* S_gate [[buffer(2)]],
    device const half* Z_gate [[buffer(3)]],
    device const uint* W_up_q [[buffer(4)]],
    device const half* S_up [[buffer(5)]],
    device const half* Z_up [[buffer(6)]],
    device half* Y [[buffer(7)]],
    constant W4A16Params& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint NUM_SG = 4u;
    constexpr uint B_TILE = 4u;

    const uint n = tg_pos.x * NUM_SG + sg_id;
    const uint b_start = tg_pos.y * B_TILE;
    if (n >= p.N || b_start >= p.B) return;

    const uint b_cnt = min(B_TILE, p.B - b_start);
    const uint K = p.K;
    const uint K_packed = p.K_packed;
    const uint num_groups = p.num_groups;
    const uint w_row = n * K_packed;
    const uint g_row = n * num_groups;
    const uint full_words = K >> 3;
    const bool k_aligned4 = ((K & 3u) == 0u);

    if (b_cnt == 1u) {
        const uint x_base = b_start * K;
        float acc_gate = 0.0f;
        float acc_up = 0.0f;

        for (uint wp = lane; wp < full_words; wp += 32u) {
            const uint k0 = wp << 3;
            const uint g_idx = k0 / p.group_size;
            const uint wg = W_gate_q[w_row + wp];
            const uint wu = W_up_q[w_row + wp];

            const float sg = float(S_gate[g_row + g_idx]);
            const float zg = float(Z_gate[g_row + g_idx]);
            const float su = float(S_up[g_row + g_idx]);
            const float zu = float(Z_up[g_row + g_idx]);

            float4 xf0, xf1;
            load_x8(X, x_base + k0, k_aligned4 || ((x_base & 3u) == 0u), xf0, xf1);
            float sum_x = (xf0.x + xf0.y) + (xf0.z + xf0.w) + (xf1.x + xf1.y) + (xf1.z + xf1.w);

            float4 qg0 = float4(float(wg & 0xFu), float((wg >> 4) & 0xFu), float((wg >> 8) & 0xFu), float((wg >> 12) & 0xFu));
            float4 qg1 = float4(float((wg >> 16) & 0xFu), float((wg >> 20) & 0xFu), float((wg >> 24) & 0xFu), float((wg >> 28) & 0xFu));
            float dot_g = dot(xf0, qg0) + dot(xf1, qg1);

            float4 qu0 = float4(float(wu & 0xFu), float((wu >> 4) & 0xFu), float((wu >> 8) & 0xFu), float((wu >> 12) & 0xFu));
            float4 qu1 = float4(float((wu >> 16) & 0xFu), float((wu >> 20) & 0xFu), float((wu >> 24) & 0xFu), float((wu >> 28) & 0xFu));
            float dot_u = dot(xf0, qu0) + dot(xf1, qu1);

            acc_gate = fma(sg, fma(-zg, sum_x, dot_g), acc_gate);
            acc_up   = fma(su, fma(-zu, sum_x, dot_u), acc_up);
        }

        if (full_words < K_packed && lane == 0u) {
            const uint wp = full_words;
            const uint k0 = wp << 3;
            const uint g_idx = k0 / p.group_size;
            const uint wg = W_gate_q[w_row + wp];
            const uint wu = W_up_q[w_row + wp];
            const float sg = float(S_gate[g_row + g_idx]);
            const float zg = float(Z_gate[g_row + g_idx]);
            const float su = float(S_up[g_row + g_idx]);
            const float zu = float(Z_up[g_row + g_idx]);
            for (uint i = 0u; i < 8u && (k0 + i) < K; ++i) {
                float xv = float(X[x_base + k0 + i]);
                acc_gate = fma(xv, (float((wg >> (i * 4u)) & 0xFu) - zg) * sg, acc_gate);
                acc_up   = fma(xv, (float((wu >> (i * 4u)) & 0xFu) - zu) * su, acc_up);
            }
        }

        float total_gate = simd_sum(acc_gate);
        float total_up = simd_sum(acc_up);
        if (lane == 0u) {
            Y[b_start * p.N + n] = half(safe_silu(total_gate) * total_up);
        }
        return;
    }

    // ZERO-SPILL register-only batched path (B_TILE = 4 -> 8 scalar FP32 accumulators!)
    // Fast coalesced `uint2` (16 weights) + `half4` unpack + `ulong2` X load path when K % 16 == 0!
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    const uint xb0 = (b_start + 0u) * K;
    const uint xb1 = (b_start + 1u) * K;
    const uint xb2 = (b_start + 2u) * K;
    const uint xb3 = (b_start + 3u) * K;

    if (((K & 15u) == 0u) && (p.group_size >= 16u) && ((p.group_size & 15u) == 0u)) {
        const uint num_u2 = K_packed >> 1;
        device const uint2* wg2_ptr = reinterpret_cast<device const uint2*>(W_gate_q + w_row);
        device const uint2* wu2_ptr = reinterpret_cast<device const uint2*>(W_up_q + w_row);
        for (uint u2 = lane; u2 < num_u2; u2 += 32u) {
            const uint k0 = u2 << 4;
            const uint g_idx = k0 / p.group_size;
            const uint2 wg_u = wg2_ptr[u2];
            const uint2 wu_u = wu2_ptr[u2];
            const half sg = S_gate[g_row + g_idx];
            const half bg = half(-float(Z_gate[g_row + g_idx]) * float(sg));
            const half su = S_up[g_row + g_idx];
            const half bu = half(-float(Z_up[g_row + g_idx]) * float(su));

            #pragma unroll
            for (uint hi_i = 0u; hi_i < 2u; ++hi_i) {
                const uint wg = (hi_i == 0u) ? wg_u.x : wg_u.y;
                const uint wu = (hi_i == 0u) ? wu_u.x : wu_u.y;
                const ushort glo = ushort(wg), ghi = ushort(wg >> 16);
                const float4 fg0 = float4(fma(half4(half(glo & 0xFu), half((glo >> 4) & 0xFu), half((glo >> 8) & 0xFu), half(glo >> 12)), sg, bg));
                const float4 fg1 = float4(fma(half4(half(ghi & 0xFu), half((ghi >> 4) & 0xFu), half((ghi >> 8) & 0xFu), half(ghi >> 12)), sg, bg));
                const ushort ulo = ushort(wu), uhi = ushort(wu >> 16);
                const float4 fu0 = float4(fma(half4(half(ulo & 0xFu), half((ulo >> 4) & 0xFu), half((ulo >> 8) & 0xFu), half(ulo >> 12)), su, bu));
                const float4 fu1 = float4(fma(half4(half(uhi & 0xFu), half((uhi >> 4) & 0xFu), half((uhi >> 8) & 0xFu), half(uhi >> 12)), su, bu));
                const uint kk = k0 + (hi_i << 3);

                {
                    float4 xf0 = float4(*reinterpret_cast<device const half4*>(X + xb0 + kk));
                    float4 xf1 = float4(*reinterpret_cast<device const half4*>(X + xb0 + kk + 4u));
                    ag0 += dot(xf0, fg0) + dot(xf1, fg1);
                    au0 += dot(xf0, fu0) + dot(xf1, fu1);
                }
                if (b_cnt > 1u) {
                    float4 xf0 = float4(*reinterpret_cast<device const half4*>(X + xb1 + kk));
                    float4 xf1 = float4(*reinterpret_cast<device const half4*>(X + xb1 + kk + 4u));
                    ag1 += dot(xf0, fg0) + dot(xf1, fg1);
                    au1 += dot(xf0, fu0) + dot(xf1, fu1);
                }
                if (b_cnt > 2u) {
                    float4 xf0 = float4(*reinterpret_cast<device const half4*>(X + xb2 + kk));
                    float4 xf1 = float4(*reinterpret_cast<device const half4*>(X + xb2 + kk + 4u));
                    ag2 += dot(xf0, fg0) + dot(xf1, fg1);
                    au2 += dot(xf0, fu0) + dot(xf1, fu1);
                }
                if (b_cnt > 3u) {
                    float4 xf0 = float4(*reinterpret_cast<device const half4*>(X + xb3 + kk));
                    float4 xf1 = float4(*reinterpret_cast<device const half4*>(X + xb3 + kk + 4u));
                    ag3 += dot(xf0, fg0) + dot(xf1, fg1);
                    au3 += dot(xf0, fu0) + dot(xf1, fu1);
                }
            }
        }
    } else {
        for (uint wp = lane; wp < full_words; wp += 32u) {
            const uint k0 = wp << 3;
            const uint g_idx = k0 / p.group_size;
            const uint wg = W_gate_q[w_row + wp];
            const uint wu = W_up_q[w_row + wp];
            const float sg = float(S_gate[g_row + g_idx]);
            const float zg = float(Z_gate[g_row + g_idx]);
            const float su = float(S_up[g_row + g_idx]);
            const float zu = float(Z_up[g_row + g_idx]);

            float4 fg0 = (float4(float(wg & 0xFu), float((wg >> 4) & 0xFu), float((wg >> 8) & 0xFu), float((wg >> 12) & 0xFu)) - zg) * sg;
            float4 fg1 = (float4(float((wg >> 16) & 0xFu), float((wg >> 20) & 0xFu), float((wg >> 24) & 0xFu), float((wg >> 28) & 0xFu)) - zg) * sg;
            float4 fu0 = (float4(float(wu & 0xFu), float((wu >> 4) & 0xFu), float((wu >> 8) & 0xFu), float((wu >> 12) & 0xFu)) - zu) * su;
            float4 fu1 = (float4(float((wu >> 16) & 0xFu), float((wu >> 20) & 0xFu), float((wu >> 24) & 0xFu), float((wu >> 28) & 0xFu)) - zu) * su;

            float4 xf0, xf1;
            load_x8(X, xb0 + k0, k_aligned4, xf0, xf1); ag0 += dot(xf0, fg0) + dot(xf1, fg1); au0 += dot(xf0, fu0) + dot(xf1, fu1);
            if (b_cnt > 1u) { load_x8(X, xb1 + k0, k_aligned4, xf0, xf1); ag1 += dot(xf0, fg0) + dot(xf1, fg1); au1 += dot(xf0, fu0) + dot(xf1, fu1); }
            if (b_cnt > 2u) { load_x8(X, xb2 + k0, k_aligned4, xf0, xf1); ag2 += dot(xf0, fg0) + dot(xf1, fg1); au2 += dot(xf0, fu0) + dot(xf1, fu1); }
            if (b_cnt > 3u) { load_x8(X, xb3 + k0, k_aligned4, xf0, xf1); ag3 += dot(xf0, fg0) + dot(xf1, fg1); au3 += dot(xf0, fu0) + dot(xf1, fu1); }
        }
    }

    if (full_words < K_packed && lane == 0u) {
        const uint wp = full_words;
        const uint k0 = wp << 3;
        const uint g_idx = k0 / p.group_size;
        const uint wg = W_gate_q[w_row + wp];
        const uint wu = W_up_q[w_row + wp];
        const float sg = float(S_gate[g_row + g_idx]);
        const float zg = float(Z_gate[g_row + g_idx]);
        const float su = float(S_up[g_row + g_idx]);
        const float zu = float(Z_up[g_row + g_idx]);
        for (uint i = 0u; i < 8u && (k0 + i) < K; ++i) {
            float fg = (float((wg >> (i * 4u)) & 0xFu) - zg) * sg;
            float fu = (float((wu >> (i * 4u)) & 0xFu) - zu) * su;
            float x0 = float(X[xb0 + k0 + i]); ag0 = fma(x0, fg, ag0); au0 = fma(x0, fu, au0);
            if (b_cnt > 1u) { float xv = float(X[xb1 + k0 + i]); ag1 = fma(xv, fg, ag1); au1 = fma(xv, fu, au1); }
            if (b_cnt > 2u) { float xv = float(X[xb2 + k0 + i]); ag2 = fma(xv, fg, ag2); au2 = fma(xv, fu, au2); }
            if (b_cnt > 3u) { float xv = float(X[xb3 + k0 + i]); ag3 = fma(xv, fg, ag3); au3 = fma(xv, fu, au3); }
        }
    }

    { float tg = simd_sum(ag0), tu = simd_sum(au0); if (lane == 0u) Y[(b_start + 0u) * p.N + n] = half(safe_silu(tg) * tu); }
    if (b_cnt > 1u) { float tg = simd_sum(ag1), tu = simd_sum(au1); if (lane == 0u) Y[(b_start + 1u) * p.N + n] = half(safe_silu(tg) * tu); }
    if (b_cnt > 2u) { float tg = simd_sum(ag2), tu = simd_sum(au2); if (lane == 0u) Y[(b_start + 2u) * p.N + n] = half(safe_silu(tg) * tu); }
    if (b_cnt > 3u) { float tg = simd_sum(ag3), tu = simd_sum(au3); if (lane == 0u) Y[(b_start + 3u) * p.N + n] = half(safe_silu(tg) * tu); }
}

// Standalone ZERO-SPILL W4A16 Groupwise GEMV
kernel void w4a16_gemv_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_q [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device const half* Z [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant W4A16Params& p [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint NUM_SG = 4u;
    constexpr uint B_TILE = 4u;

    const uint n = tg_pos.x * NUM_SG + sg_id;
    const uint b_start = tg_pos.y * B_TILE;
    if (n >= p.N || b_start >= p.B) return;

    const uint b_cnt = min(B_TILE, p.B - b_start);
    const uint K = p.K;
    const uint K_packed = p.K_packed;
    const uint num_groups = p.num_groups;
    const uint w_row = n * K_packed;
    const uint g_row = n * num_groups;
    const uint full_words = K >> 3;
    const bool k_aligned4 = ((K & 3u) == 0u);

    if (b_cnt == 1u) {
        const uint x_base = b_start * K;
        float acc = 0.0f;
        for (uint wp = lane; wp < full_words; wp += 32u) {
            const uint k0 = wp << 3;
            const uint g_idx = k0 / p.group_size;
            const uint w = W_q[w_row + wp];
            const float sv = float(S[g_row + g_idx]);
            const float zv = float(Z[g_row + g_idx]);
            float4 xf0, xf1;
            load_x8(X, x_base + k0, k_aligned4 || ((x_base & 3u) == 0u), xf0, xf1);
            float sum_x = (xf0.x + xf0.y) + (xf0.z + xf0.w) + (xf1.x + xf1.y) + (xf1.z + xf1.w);
            float4 qw0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
            float4 qw1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
            float dot_w = dot(xf0, qw0) + dot(xf1, qw1);
            acc = fma(sv, fma(-zv, sum_x, dot_w), acc);
        }
        if (full_words < K_packed && lane == 0u) {
            const uint wp = full_words;
            const uint k0 = wp << 3;
            const uint g_idx = k0 / p.group_size;
            const uint w = W_q[w_row + wp];
            const float sv = float(S[g_row + g_idx]);
            const float zv = float(Z[g_row + g_idx]);
            for (uint i = 0u; i < 8u && (k0 + i) < K; ++i) {
                acc = fma(float(X[x_base + k0 + i]), (float((w >> (i * 4u)) & 0xFu) - zv) * sv, acc);
            }
        }
        float total = simd_sum(acc);
        if (lane == 0u) Y[b_start * p.N + n] = half(total);
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint xb0 = (b_start + 0u) * K;
    const uint xb1 = (b_start + 1u) * K;
    const uint xb2 = (b_start + 2u) * K;
    const uint xb3 = (b_start + 3u) * K;

    if (((K & 15u) == 0u) && (p.group_size >= 16u) && ((p.group_size & 15u) == 0u)) {
        const uint num_u2 = K_packed >> 1;
        device const uint2* w2_ptr = reinterpret_cast<device const uint2*>(W_q + w_row);
        for (uint u2 = lane; u2 < num_u2; u2 += 32u) {
            const uint k0 = u2 << 4;
            const uint g_idx = k0 / p.group_size;
            const uint2 w_u = w2_ptr[u2];
            const half sv = S[g_row + g_idx];
            const half bv = half(-float(Z[g_row + g_idx]) * float(sv));
            #pragma unroll
            for (uint hi_i = 0u; hi_i < 2u; ++hi_i) {
                const uint w = (hi_i == 0u) ? w_u.x : w_u.y;
                const ushort lo = ushort(w), hi = ushort(w >> 16);
                const float4 fw0 = float4(fma(half4(half(lo & 0xFu), half((lo >> 4) & 0xFu), half((lo >> 8) & 0xFu), half(lo >> 12)), sv, bv));
                const float4 fw1 = float4(fma(half4(half(hi & 0xFu), half((hi >> 4) & 0xFu), half((hi >> 8) & 0xFu), half(hi >> 12)), sv, bv));
                const uint kk = k0 + (hi_i << 3);
                a0 += dot(float4(*reinterpret_cast<device const half4*>(X + xb0 + kk)), fw0)
                    + dot(float4(*reinterpret_cast<device const half4*>(X + xb0 + kk + 4u)), fw1);
                if (b_cnt > 1u) a1 += dot(float4(*reinterpret_cast<device const half4*>(X + xb1 + kk)), fw0)
                                    + dot(float4(*reinterpret_cast<device const half4*>(X + xb1 + kk + 4u)), fw1);
                if (b_cnt > 2u) a2 += dot(float4(*reinterpret_cast<device const half4*>(X + xb2 + kk)), fw0)
                                    + dot(float4(*reinterpret_cast<device const half4*>(X + xb2 + kk + 4u)), fw1);
                if (b_cnt > 3u) a3 += dot(float4(*reinterpret_cast<device const half4*>(X + xb3 + kk)), fw0)
                                    + dot(float4(*reinterpret_cast<device const half4*>(X + xb3 + kk + 4u)), fw1);
            }
        }
    } else {
        for (uint wp = lane; wp < full_words; wp += 32u) {
            const uint k0 = wp << 3;
            const uint g_idx = k0 / p.group_size;
            const uint w = W_q[w_row + wp];
            const float sv = float(S[g_row + g_idx]);
            const float zv = float(Z[g_row + g_idx]);

            float4 fw0 = (float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)) - zv) * sv;
            float4 fw1 = (float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)) - zv) * sv;

            float4 xf0, xf1;
            load_x8(X, xb0 + k0, k_aligned4, xf0, xf1);
            a0 += dot(xf0, fw0) + dot(xf1, fw1);
            if (b_cnt > 1u) { load_x8(X, xb1 + k0, k_aligned4, xf0, xf1); a1 += dot(xf0, fw0) + dot(xf1, fw1); }
            if (b_cnt > 2u) { load_x8(X, xb2 + k0, k_aligned4, xf0, xf1); a2 += dot(xf0, fw0) + dot(xf1, fw1); }
            if (b_cnt > 3u) { load_x8(X, xb3 + k0, k_aligned4, xf0, xf1); a3 += dot(xf0, fw0) + dot(xf1, fw1); }
        }
    }

    if (full_words < K_packed && lane == 0u) {
        const uint wp = full_words;
        const uint k0 = wp << 3;
        const uint g_idx = k0 / p.group_size;
        const uint w = W_q[w_row + wp];
        const float sv = float(S[g_row + g_idx]);
        const float zv = float(Z[g_row + g_idx]);
        for (uint i = 0u; i < 8u && (k0 + i) < K; ++i) {
            float fw = (float((w >> (i * 4u)) & 0xFu) - zv) * sv;
            a0 = fma(float(X[xb0 + k0 + i]), fw, a0);
            if (b_cnt > 1u) a1 = fma(float(X[xb1 + k0 + i]), fw, a1);
            if (b_cnt > 2u) a2 = fma(float(X[xb2 + k0 + i]), fw, a2);
            if (b_cnt > 3u) a3 = fma(float(X[xb3 + k0 + i]), fw, a3);
        }
    }

    float t0 = simd_sum(a0);
    if (lane == 0u) Y[(b_start + 0u) * p.N + n] = half(t0);
    if (b_cnt > 1u) { float t1 = simd_sum(a1); if (lane == 0u) Y[(b_start + 1u) * p.N + n] = half(t1); }
    if (b_cnt > 2u) { float t2 = simd_sum(a2); if (lane == 0u) Y[(b_start + 2u) * p.N + n] = half(t2); }
    if (b_cnt > 3u) { float t3 = simd_sum(a3); if (lane == 0u) Y[(b_start + 3u) * p.N + n] = half(t3); }
}

// =============================================================================
// Batched W4A16 Groupwise SwiGLU GEMM & Standalone GEMM (B >= 2)
// =============================================================================
// Architecture for Apple Silicon M4 Max near-roofline batched decode (B = 2..64):
// - Hardware `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8`
// - Single weight read across B_TILE in {8, 16, 32} (eliminates 2x-8x DRAM re-reads!)
// - 16-byte vectorized `uint4` weight loads (32 INT4 weights/load) + `ulong2` X loads
// - Overlapped W_up prefetch hidden behind W_gate matrix-multiply (zero W_up stall)
// - Full edge-shape safety for odd K (e.g. 513, 1539), odd N (131, 257, 515), G=64/128

static inline void unpack_w8_to_h4(uint w, half s_h, half neg_zs, threadgroup half4* d4) {
    ushort lo = ushort(w);
    ushort hi = ushort(w >> 16);
    half4 q0 = half4(half(lo & 0xFu), half((lo >> 4) & 0xFu), half((lo >> 8) & 0xFu), half(lo >> 12));
    half4 q1 = half4(half(hi & 0xFu), half((hi >> 4) & 0xFu), half((hi >> 8) & 0xFu), half(hi >> 12));
    d4[0] = fma(q0, s_h, neg_zs);
    d4[1] = fma(q1, s_h, neg_zs);
}

static inline void unpack_w32_fast(uint4 raw, half s_h, half z_h, threadgroup half* dst) {
    half neg_zs = half(-float(z_h) * float(s_h));
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    unpack_w8_to_h4(raw.x, s_h, neg_zs, d4 + 0);
    unpack_w8_to_h4(raw.y, s_h, neg_zs, d4 + 2);
    unpack_w8_to_h4(raw.z, s_h, neg_zs, d4 + 4);
    unpack_w8_to_h4(raw.w, s_h, neg_zs, d4 + 6);
}

static inline void unpack_w32_safe(
    device const uint* W_q,
    device const half* S,
    device const half* Z,
    uint w_row_base, uint g_row_base,
    uint kw_start, uint k_start,
    uint K, uint K_packed, uint group_size,
    bool valid_n,
    threadgroup half* dst)
{
    if (!valid_n) {
        threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) d4[i] = half4(0.0h);
        return;
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint wi = kw_start + j;
        uint kj = k_start + (j << 3);
        if (wi < K_packed && kj < K) {
            uint w = W_q[w_row_base + wi];
            uint g_idx = kj / group_size;
            float sf = float(S[g_row_base + g_idx]);
            float zf = float(Z[g_row_base + g_idx]);
            if (kj + 8u <= K) {
                half s_h = half(sf);
                half neg_zs = half(-zf * sf);
                unpack_w8_to_h4(w, s_h, neg_zs, reinterpret_cast<threadgroup half4*>(dst + (j << 3)));
            } else {
                for (uint i = 0u; i < 8u; ++i) {
                    if (kj + i < K) {
                        float q = float((w >> (i * 4u)) & 0xFu);
                        dst[(j << 3) + i] = half((q - zf) * sf);
                    } else {
                        dst[(j << 3) + i] = half(0.0h);
                    }
                }
            }
        } else {
            threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst + (j << 3));
            d4[0] = half4(0.0h);
            d4[1] = half4(0.0h);
        }
    }
}

// High-Roofline Software-Pipelined Batched W4A16 SwiGLU GEMM for B_TILE == 8:
// - SG = 4 (TG = 128), N_TILE = 32 (8 rows/SG -> 448 TGs on Llama3-8B, zero tail waste!)
// - K_TILE = 128 (16-byte `uint4` coalesced weight loads, 4 lanes/row = 128 weights!)
// - Double-buffered `x_smem[2]` cuts threadgroup_barrier from 2 -> 1 per K-tile!
// - `x_reg[16]` cached in registers across Gate + Up; K_STRIDE=136 eliminates bank conflicts!
// - Full edge-shape safety for odd K, odd N, and any group_size (e.g. 64, 128).
kernel void w4a16_swiglu_gemm_sg_b8_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_gate_q [[buffer(1)]],
    device const half* S_gate [[buffer(2)]],
    device const half* Z_gate [[buffer(3)]],
    device const uint* W_up_q [[buffer(4)]],
    device const half* S_up [[buffer(5)]],
    device const half* Z_up [[buffer(6)]],
    device half* Y [[buffer(7)]],
    constant W4A16Params& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint B_TILE = 8u;
    constexpr uint K_TILE = 128u;
    constexpr uint K_STRIDE = 136u;

    const uint n_sg = tg_pos.x * 32u + sg_id * 8u;
    const uint b_start = tg_pos.y * B_TILE;
    if (tg_pos.x * 32u >= p.N || b_start >= p.B) return;

    const uint wr = lane >> 2;             // 0..7 output row within SG
    const uint wq = lane & 3u;             // 0..3 -> 32 cols each = 128 cols!
    const uint n_row = n_sg + wr;
    const bool valid_n = (n_row < p.N);
    const uint w_row_base = valid_n ? (n_row * p.K_packed) : 0u;
    const uint g_row_base = valid_n ? (n_row * p.num_groups) : 0u;

    const bool fast_w = ((p.K_packed & 3u) == 0u) && (p.group_size >= 32u) && ((p.group_size & 31u) == 0u);
    const bool fast_x = ((p.K & 7u) == 0u);

    threadgroup half x_smem[2u][B_TILE * K_STRIDE]; // 4,352 B (double-buffered -> 1 tg_barrier/iter!)
    threadgroup half w_smem[4u * 8u * K_STRIDE];    // 8,704 B
    threadgroup float sg_tmp[4u * 128u];            // 2,048 B -> Total = 15,104 B

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half* w_sg = w_smem + (sg_id * 8u) * K_STRIDE;
    threadgroup half* w_dst = w_sg + wr * K_STRIDE + (wq << 5);

    uint4 wg_reg = uint4(0u), wu_reg = uint4(0u);
    half sg_reg = half(0.0h), zg_reg = half(0.0h);
    half su_reg = half(0.0h), zu_reg = half(0.0h);
    if (fast_w && p.K >= K_TILE && valid_n) {
        wg_reg = *reinterpret_cast<device const uint4*>(W_gate_q + w_row_base + (wq << 2));
        wu_reg = *reinterpret_cast<device const uint4*>(W_up_q + w_row_base + (wq << 2));
        uint g_idx0 = (wq << 5) / p.group_size;
        sg_reg = S_gate[g_row_base + g_idx0];
        zg_reg = Z_gate[g_row_base + g_idx0];
        su_reg = S_up[g_row_base + g_idx0];
        zu_reg = Z_up[g_row_base + g_idx0];
    }

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += K_TILE) {
        const uint kw0 = k0 >> 3;
        const bool full_tile = (k0 + K_TILE <= p.K);

        if (fast_x && full_tile) {
            uint lb = tid >> 4;
            uint kv = tid & 15u;
            uint gb = b_start + lb;
            threadgroup ulong2* dst = reinterpret_cast<threadgroup ulong2*>(x_smem[buf] + lb * K_STRIDE + (kv << 3));
            if (gb < p.B) {
                *dst = *reinterpret_cast<device const ulong2*>(X + gb * p.K + k0 + (kv << 3));
            } else {
                *dst = ulong2(0ul);
            }
        } else {
            for (uint idx = tid; idx < B_TILE * K_TILE; idx += 128u) {
                uint lb = idx >> 7;
                uint lk = idx & 127u;
                uint gb = b_start + lb;
                uint gk = k0 + lk;
                x_smem[buf][lb * K_STRIDE + lk] = (gb < p.B && gk < p.K) ? X[gb * p.K + gk] : half(0.0h);
            }
        }

        if (fast_w && full_tile) {
            unpack_w32_fast(wg_reg, sg_reg, zg_reg, w_dst);
        } else {
            unpack_w32_safe(W_gate_q, S_gate, Z_gate, w_row_base, g_row_base,
                            kw0 + (wq << 2), k0 + (wq << 5), p.K, p.K_packed, p.group_size, valid_n, w_dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_next = k0 + K_TILE;
        const bool next_fast = fast_w && (k_next + K_TILE <= p.K) && valid_n;
        uint4 wg_next = uint4(0u), wu_next = uint4(0u);
        half sg_next = half(0.0h), zg_next = half(0.0h);
        half su_next = half(0.0h), zu_next = half(0.0h);
        uint g_idx_next = 0u;
        if (next_fast) {
            uint kw_next = k_next >> 3;
            wg_next = *reinterpret_cast<device const uint4*>(W_gate_q + w_row_base + kw_next + (wq << 2));
            g_idx_next = (k_next + (wq << 5)) / p.group_size;
            sg_next = S_gate[g_row_base + g_idx_next];
            zg_next = Z_gate[g_row_base + g_idx_next];
        }

        simdgroup_half8x8 x_reg[16u];
        #pragma unroll
        for (uint kk = 0u; kk < 16u; ++kk) {
            simdgroup_load(x_reg[kk], x_smem[buf] + kk * 8u, K_STRIDE);
            simdgroup_half8x8 wm;
            simdgroup_load(wm, w_sg + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, x_reg[kk], wm, acc_g);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (fast_w && full_tile) {
            unpack_w32_fast(wu_reg, su_reg, zu_reg, w_dst);
        } else {
            unpack_w32_safe(W_up_q, S_up, Z_up, w_row_base, g_row_base,
                            kw0 + (wq << 2), k0 + (wq << 5), p.K, p.K_packed, p.group_size, valid_n, w_dst);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (next_fast) {
            uint kw_next = k_next >> 3;
            wu_next = *reinterpret_cast<device const uint4*>(W_up_q + w_row_base + kw_next + (wq << 2));
            su_next = S_up[g_row_base + g_idx_next];
            zu_next = Z_up[g_row_base + g_idx_next];
        }

        #pragma unroll
        for (uint kk = 0u; kk < 16u; ++kk) {
            simdgroup_half8x8 wm;
            simdgroup_load(wm, w_sg + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_u, x_reg[kk], wm, acc_u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        wg_reg = wg_next; sg_reg = sg_next; zg_reg = zg_next;
        wu_reg = wu_next; su_reg = su_next; zu_reg = zu_next;
        buf ^= 1u;
    }

    const uint r0 = lane >> 3;
    const uint r1 = r0 + 4u;
    const uint c0 = lane & 7u;
    const uint gn = n_sg + c0;
    threadgroup float* tmp_g = sg_tmp + sg_id * 128u;
    threadgroup float* tmp_u = tmp_g + 64u;

    simdgroup_store(acc_g, tmp_g, 8u);
    simdgroup_store(acc_u, tmp_u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (gn < p.N) {
        uint gb0 = b_start + r0;
        uint gb1 = b_start + r1;
        if (gb0 < p.B) Y[gb0 * p.N + gn] = half(safe_silu(tmp_g[r0 * 8u + c0]) * tmp_u[r0 * 8u + c0]);
        if (gb1 < p.B) Y[gb1 * p.N + gn] = half(safe_silu(tmp_g[r1 * 8u + c0]) * tmp_u[r1 * 8u + c0]);
    }
}

// Zero-Branch, Zero-Division Fast-Path Batched W4A16 SwiGLU GEMM for B_TILE == 8:
// Dispatched when K > 0, K % 128 == 0, N % 32 == 0, and group_size is a power-of-2 >= 32.
// Separating the aligned fast path from unpack_w32_safe eliminates compiler register pressure
// and integer-division overhead inside the inner loop (+20-35 GB/s -> 250-289 GB/s!).
kernel void w4a16_swiglu_gemm_sg_b8_fast_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_gate_q [[buffer(1)]],
    device const half* S_gate [[buffer(2)]],
    device const half* Z_gate [[buffer(3)]],
    device const uint* W_up_q [[buffer(4)]],
    device const half* S_up [[buffer(5)]],
    device const half* Z_up [[buffer(6)]],
    device half* Y [[buffer(7)]],
    constant W4A16Params& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint K_TILE = 128u;
    constexpr uint K_STRIDE = 136u;

    const uint n_sg = tg_pos.x * 32u + sg_id * 8u;
    const uint b_start = tg_pos.y * 8u;
    const uint wr = lane >> 2;
    const uint wq = lane & 3u;
    const uint n_row = n_sg + wr;
    const uint w_row = n_row * p.K_packed;
    const uint g_row = n_row * p.num_groups;
    const uint g_shift = ctz(p.group_size);

    threadgroup half x_smem[2u][8u * K_STRIDE];
    threadgroup half w_smem[4u * 8u * K_STRIDE];
    threadgroup float sg_tmp[4u * 128u];

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half* w_sg = w_smem + (sg_id * 8u) * K_STRIDE;
    threadgroup half* w_dst = w_sg + wr * K_STRIDE + (wq << 5);

    const uint lb = tid >> 4;
    const uint kv = tid & 15u;
    const uint gb = b_start + lb;
    const bool valid_b = (gb < p.B);

    uint4 wg_reg = *reinterpret_cast<device const uint4*>(W_gate_q + w_row + (wq << 2));
    uint4 wu_reg = *reinterpret_cast<device const uint4*>(W_up_q + w_row + (wq << 2));
    uint g0 = (wq << 5) >> g_shift;
    half sg_reg = S_gate[g_row + g0], zg_reg = Z_gate[g_row + g0];
    half su_reg = S_up[g_row + g0], zu_reg = Z_up[g_row + g0];

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += K_TILE) {
        *reinterpret_cast<threadgroup ulong2*>(x_smem[buf] + lb * K_STRIDE + (kv << 3)) =
            valid_b ? *reinterpret_cast<device const ulong2*>(X + gb * p.K + k0 + (kv << 3)) : ulong2(0ul);

        unpack_w32_fast(wg_reg, sg_reg, zg_reg, w_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_next = k0 + K_TILE;
        const bool has_next = (k_next < p.K);
        uint4 wg_next = uint4(0u), wu_next = uint4(0u);
        half sg_next = half(0.0h), zg_next = half(0.0h);
        half su_next = half(0.0h), zu_next = half(0.0h);
        uint g_next = 0u;
        if (has_next) {
            uint kw_next = k_next >> 3;
            wg_next = *reinterpret_cast<device const uint4*>(W_gate_q + w_row + kw_next + (wq << 2));
            g_next = (k_next + (wq << 5)) >> g_shift;
            sg_next = S_gate[g_row + g_next];
            zg_next = Z_gate[g_row + g_next];
        }

        simdgroup_half8x8 x_reg[16u];
        #pragma unroll
        for (uint kk = 0u; kk < 16u; ++kk) {
            simdgroup_load(x_reg[kk], x_smem[buf] + kk * 8u, K_STRIDE);
            simdgroup_half8x8 wm;
            simdgroup_load(wm, w_sg + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, x_reg[kk], wm, acc_g);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        unpack_w32_fast(wu_reg, su_reg, zu_reg, w_dst);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (has_next) {
            uint kw_next = k_next >> 3;
            wu_next = *reinterpret_cast<device const uint4*>(W_up_q + w_row + kw_next + (wq << 2));
            su_next = S_up[g_row + g_next];
            zu_next = Z_up[g_row + g_next];
        }

        #pragma unroll
        for (uint kk = 0u; kk < 16u; ++kk) {
            simdgroup_half8x8 wm;
            simdgroup_load(wm, w_sg + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_u, x_reg[kk], wm, acc_u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        wg_reg = wg_next; sg_reg = sg_next; zg_reg = zg_next;
        wu_reg = wu_next; su_reg = su_next; zu_reg = zu_next;
        buf ^= 1u;
    }

    const uint r0 = lane >> 3, r1 = r0 + 4u, c0 = lane & 7u;
    const uint gn = n_sg + c0;
    threadgroup float* tmp_g = sg_tmp + sg_id * 128u;
    threadgroup float* tmp_u = tmp_g + 64u;
    simdgroup_store(acc_g, tmp_g, 8u);
    simdgroup_store(acc_u, tmp_u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint gb0 = b_start + r0, gb1 = b_start + r1;
    if (gb0 < p.B) Y[gb0 * p.N + gn] = half(safe_silu(tmp_g[r0 * 8u + c0]) * tmp_u[r0 * 8u + c0]);
    if (gb1 < p.B) Y[gb1 * p.N + gn] = half(safe_silu(tmp_g[r1 * 8u + c0]) * tmp_u[r1 * 8u + c0]);
}

// Zero-Branch, Zero-Division Fast-Path Standalone Batched W4A16 GEMM for B_TILE == 8:
// Dispatched when K > 0, K % 64 == 0, N % 64 == 0, and group_size is a power-of-2 >= 32.
kernel void w4a16_gemm_sg_b8_fast_f16(
    device const half* X [[buffer(0)]],
    device const uint* W_q [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device const half* Z [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant W4A16Params& p [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint K_TILE = 64u;
    constexpr uint K_STRIDE = 72u;

    const uint n_sg = tg_pos.x * 64u + sg_id * 16u;
    const uint b_start = tg_pos.y * 8u;
    const uint wr = lane >> 1;
    const uint wq = lane & 1u;
    const uint n_row = n_sg + wr;
    const uint w_row = n_row * p.K_packed;
    const uint g_row = n_row * p.num_groups;
    const uint g_shift = ctz(p.group_size);

    threadgroup half x_smem[2u][8u * K_STRIDE];
    threadgroup half w_smem[4u * 16u * K_STRIDE];
    threadgroup float sg_tmp[4u * 64u];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half* w_sg0 = w_smem + (sg_id * 16u) * K_STRIDE;
    threadgroup half* w_sg1 = w_sg0 + 8u * K_STRIDE;
    threadgroup half* w_dst = w_sg0 + wr * K_STRIDE + (wq << 5);

    const uint lb = tid >> 3;
    const uint kv = tid & 7u;
    const uint gb = b_start + lb;
    const bool load_x = (lb < 8u);
    const bool valid_b = (gb < p.B);

    uint4 w_reg = *reinterpret_cast<device const uint4*>(W_q + w_row + (wq << 2));
    uint g0 = (wq << 5) >> g_shift;
    half s_reg = S[g_row + g0], z_reg = Z[g_row + g0];

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += K_TILE) {
        if (load_x) {
            *reinterpret_cast<threadgroup ulong2*>(x_smem[buf] + lb * K_STRIDE + (kv << 3)) =
                valid_b ? *reinterpret_cast<device const ulong2*>(X + gb * p.K + k0 + (kv << 3)) : ulong2(0ul);
        }
        unpack_w32_fast(w_reg, s_reg, z_reg, w_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_next = k0 + K_TILE;
        if (k_next < p.K) {
            uint kw_next = k_next >> 3;
            w_reg = *reinterpret_cast<device const uint4*>(W_q + w_row + kw_next + (wq << 2));
            uint g_next = (k_next + (wq << 5)) >> g_shift;
            s_reg = S[g_row + g_next];
            z_reg = Z[g_row + g_next];
        }

        #pragma unroll
        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 x_m, w0, w1;
            simdgroup_load(x_m, x_smem[buf] + kk * 8u, K_STRIDE);
            simdgroup_load(w0, w_sg0 + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_load(w1, w_sg1 + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, x_m, w0, acc0);
            simdgroup_multiply_accumulate(acc1, x_m, w1, acc1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }

    const uint r0 = lane >> 3, r1 = r0 + 4u, c0 = lane & 7u;
    threadgroup float* tmp = sg_tmp + sg_id * 64u;
    uint gb0 = b_start + r0, gb1 = b_start + r1;

    simdgroup_store(acc0, tmp, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint gn0 = n_sg + c0;
    if (gb0 < p.B) Y[gb0 * p.N + gn0] = half(tmp[r0 * 8u + c0]);
    if (gb1 < p.B) Y[gb1 * p.N + gn0] = half(tmp[r1 * 8u + c0]);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(acc1, tmp, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint gn1 = n_sg + 8u + c0;
    if (gb0 < p.B) Y[gb0 * p.N + gn1] = half(tmp[r0 * 8u + c0]);
    if (gb1 < p.B) Y[gb1 * p.N + gn1] = half(tmp[r1 * 8u + c0]);
}

// High-Roofline Software-Pipelined Batched W4A16 SwiGLU GEMM for B_TILE in {16, 32}:
// - N_TILE = 64 (16 rows/SG = 2 N-blocks/SG), K_TILE = 64 (1 uint4 16B load/lane!)
// - 2 N-blocks x B_BLK B-blocks = 4x-8x register reuse of unpacked weights!
template <uint B_TILE>
kernel void w4a16_swiglu_gemm_sg_impl(
    device const half* X [[buffer(0)]],
    device const uint* W_gate_q [[buffer(1)]],
    device const half* S_gate [[buffer(2)]],
    device const half* Z_gate [[buffer(3)]],
    device const uint* W_up_q [[buffer(4)]],
    device const half* S_up [[buffer(5)]],
    device const half* Z_up [[buffer(6)]],
    device half* Y [[buffer(7)]],
    constant W4A16Params& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint K_TILE = 64u;
    constexpr uint K_STRIDE = 72u;        // +8 halfs eliminates 32-way SRAM bank conflicts
    constexpr uint B_BLK = B_TILE >> 3;   // 2 (B16), 4 (B32)
    constexpr uint X_VEC8 = B_TILE * 8u;  // 128 (B16), 256 (B32)

    const uint n_sg = tg_pos.x * 64u + sg_id * 16u;
    const uint b_start = tg_pos.y * B_TILE;
    if (tg_pos.x * 64u >= p.N || b_start >= p.B) return;

    const uint wr = lane >> 1;             // 0..15 output row within SG
    const uint wq = lane & 1u;             // 0 -> cols 0..31, 1 -> cols 32..63
    const uint n_row = n_sg + wr;
    const bool valid_n = (n_row < p.N);
    const uint w_row_base = valid_n ? (n_row * p.K_packed) : 0u;
    const uint g_row_base = valid_n ? (n_row * p.num_groups) : 0u;

    const bool fast_w = ((p.K_packed & 3u) == 0u) && (p.group_size >= 32u) && ((p.group_size & 31u) == 0u);
    const bool fast_x = ((p.K & 7u) == 0u);

    threadgroup half x_smem[B_TILE * K_STRIDE];
    threadgroup half w_smem[4u * 16u * K_STRIDE]; // 9,216 B
    threadgroup float sg_tmp[4u * 128u];          // 2,048 B

    simdgroup_float8x8 acc_g0[B_BLK], acc_g1[B_BLK];
    simdgroup_float8x8 acc_u0[B_BLK], acc_u1[B_BLK];
    #pragma unroll
    for (uint bb = 0u; bb < B_BLK; ++bb) {
        acc_g0[bb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g1[bb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u0[bb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u1[bb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup half* w_sg0 = w_smem + (sg_id * 16u) * K_STRIDE;
    threadgroup half* w_sg1 = w_sg0 + 8u * K_STRIDE;
    threadgroup half* w_dst = w_sg0 + wr * K_STRIDE + (wq << 5);

    uint4 wg_reg = uint4(0u), wu_reg = uint4(0u);
    half sg_reg = half(0.0h), zg_reg = half(0.0h);
    half su_reg = half(0.0h), zu_reg = half(0.0h);
    if (fast_w && p.K >= K_TILE && valid_n) {
        wg_reg = *reinterpret_cast<device const uint4*>(W_gate_q + w_row_base + (wq << 2));
        wu_reg = *reinterpret_cast<device const uint4*>(W_up_q + w_row_base + (wq << 2));
        uint g_idx0 = (wq << 5) / p.group_size;
        sg_reg = S_gate[g_row_base + g_idx0];
        zg_reg = Z_gate[g_row_base + g_idx0];
        su_reg = S_up[g_row_base + g_idx0];
        zu_reg = Z_up[g_row_base + g_idx0];
    }

    for (uint k0 = 0u; k0 < p.K; k0 += K_TILE) {
        const uint kw0 = k0 >> 3;
        const bool full_tile = (k0 + K_TILE <= p.K);

        if (fast_x && full_tile) {
            for (uint idx = tid; idx < X_VEC8; idx += 128u) {
                uint lb = idx >> 3;
                uint kv = idx & 7u;
                uint gb = b_start + lb;
                threadgroup ulong2* dst = reinterpret_cast<threadgroup ulong2*>(x_smem + lb * K_STRIDE + (kv << 3));
                if (gb < p.B) {
                    *dst = *reinterpret_cast<device const ulong2*>(X + gb * p.K + k0 + (kv << 3));
                } else {
                    *dst = ulong2(0ul);
                }
            }
        } else {
            for (uint idx = tid; idx < B_TILE * K_TILE; idx += 128u) {
                uint lb = idx >> 6;
                uint lk = idx & 63u;
                uint gb = b_start + lb;
                uint gk = k0 + lk;
                x_smem[lb * K_STRIDE + lk] = (gb < p.B && gk < p.K) ? X[gb * p.K + gk] : half(0.0h);
            }
        }

        if (fast_w && full_tile) {
            unpack_w32_fast(wg_reg, sg_reg, zg_reg, w_dst);
        } else {
            unpack_w32_safe(W_gate_q, S_gate, Z_gate, w_row_base, g_row_base,
                            kw0 + (wq << 2), k0 + (wq << 5), p.K, p.K_packed, p.group_size, valid_n, w_dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_next = k0 + K_TILE;
        const bool next_fast = fast_w && (k_next + K_TILE <= p.K) && valid_n;
        uint4 wg_next = uint4(0u), wu_next = uint4(0u);
        half sg_next = half(0.0h), zg_next = half(0.0h);
        half su_next = half(0.0h), zu_next = half(0.0h);
        uint g_idx_next = 0u;
        if (next_fast) {
            uint kw_next = k_next >> 3;
            wg_next = *reinterpret_cast<device const uint4*>(W_gate_q + w_row_base + kw_next + (wq << 2));
            g_idx_next = (k_next + (wq << 5)) / p.group_size;
            sg_next = S_gate[g_row_base + g_idx_next];
            zg_next = Z_gate[g_row_base + g_idx_next];
        }

        #pragma unroll
        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 w0, w1;
            simdgroup_load(w0, w_sg0 + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_load(w1, w_sg1 + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            #pragma unroll
            for (uint bb = 0u; bb < B_BLK; ++bb) {
                simdgroup_half8x8 x_m;
                simdgroup_load(x_m, x_smem + (bb * 8u) * K_STRIDE + kk * 8u, K_STRIDE);
                simdgroup_multiply_accumulate(acc_g0[bb], x_m, w0, acc_g0[bb]);
                simdgroup_multiply_accumulate(acc_g1[bb], x_m, w1, acc_g1[bb]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (fast_w && full_tile) {
            unpack_w32_fast(wu_reg, su_reg, zu_reg, w_dst);
        } else {
            unpack_w32_safe(W_up_q, S_up, Z_up, w_row_base, g_row_base,
                            kw0 + (wq << 2), k0 + (wq << 5), p.K, p.K_packed, p.group_size, valid_n, w_dst);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (next_fast) {
            uint kw_next = k_next >> 3;
            wu_next = *reinterpret_cast<device const uint4*>(W_up_q + w_row_base + kw_next + (wq << 2));
            su_next = S_up[g_row_base + g_idx_next];
            zu_next = Z_up[g_row_base + g_idx_next];
        }

        #pragma unroll
        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 w0, w1;
            simdgroup_load(w0, w_sg0 + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_load(w1, w_sg1 + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            #pragma unroll
            for (uint bb = 0u; bb < B_BLK; ++bb) {
                simdgroup_half8x8 x_m;
                simdgroup_load(x_m, x_smem + (bb * 8u) * K_STRIDE + kk * 8u, K_STRIDE);
                simdgroup_multiply_accumulate(acc_u0[bb], x_m, w0, acc_u0[bb]);
                simdgroup_multiply_accumulate(acc_u1[bb], x_m, w1, acc_u1[bb]);
            }
        }

        wg_reg = wg_next; sg_reg = sg_next; zg_reg = zg_next;
        wu_reg = wu_next; su_reg = su_next; zu_reg = zu_next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint r0 = lane >> 3;
    const uint r1 = r0 + 4u;
    const uint c0 = lane & 7u;
    threadgroup float* tmp_g = sg_tmp + sg_id * 128u;
    threadgroup float* tmp_u = tmp_g + 64u;

    #pragma unroll
    for (uint bb = 0u; bb < B_BLK; ++bb) {
        simdgroup_store(acc_g0[bb], tmp_g, 8u);
        simdgroup_store(acc_u0[bb], tmp_u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint gn0 = n_sg + c0;
        if (gn0 < p.N) {
            uint gb0 = b_start + bb * 8u + r0;
            uint gb1 = b_start + bb * 8u + r1;
            if (gb0 < p.B) Y[gb0 * p.N + gn0] = half(safe_silu(tmp_g[r0 * 8u + c0]) * tmp_u[r0 * 8u + c0]);
            if (gb1 < p.B) Y[gb1 * p.N + gn0] = half(safe_silu(tmp_g[r1 * 8u + c0]) * tmp_u[r1 * 8u + c0]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(acc_g1[bb], tmp_g, 8u);
        simdgroup_store(acc_u1[bb], tmp_u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint gn1 = n_sg + 8u + c0;
        if (gn1 < p.N) {
            uint gb0 = b_start + bb * 8u + r0;
            uint gb1 = b_start + bb * 8u + r1;
            if (gb0 < p.B) Y[gb0 * p.N + gn1] = half(safe_silu(tmp_g[r0 * 8u + c0]) * tmp_u[r0 * 8u + c0]);
            if (gb1 < p.B) Y[gb1 * p.N + gn1] = half(safe_silu(tmp_g[r1 * 8u + c0]) * tmp_u[r1 * 8u + c0]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Upgraded Standalone Batched W4A16 GEMM (N_TILE=64, K_TILE=64, double-buffered x_smem -> +20% faster!)
template <uint B_TILE>
kernel void w4a16_gemm_sg_impl(
    device const half* X [[buffer(0)]],
    device const uint* W_q [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device const half* Z [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant W4A16Params& p [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint K_TILE = 64u;
    constexpr uint K_STRIDE = 72u;
    constexpr uint B_BLK = B_TILE >> 3;
    constexpr uint X_VEC8 = B_TILE * 8u;

    const uint n_sg = tg_pos.x * 64u + sg_id * 16u;
    const uint b_start = tg_pos.y * B_TILE;
    if (tg_pos.x * 64u >= p.N || b_start >= p.B) return;

    const uint wr = lane >> 1;
    const uint wq = lane & 1u;
    const uint n_row = n_sg + wr;
    const bool valid_n = (n_row < p.N);
    const uint w_row_base = valid_n ? (n_row * p.K_packed) : 0u;
    const uint g_row_base = valid_n ? (n_row * p.num_groups) : 0u;

    const bool fast_w = ((p.K_packed & 3u) == 0u) && (p.group_size >= 32u) && ((p.group_size & 31u) == 0u);
    const bool fast_x = ((p.K & 7u) == 0u);

    threadgroup half x_smem[2u][B_TILE * K_STRIDE];
    threadgroup half w_smem[4u * 16u * K_STRIDE];
    threadgroup float sg_tmp[4u * 64u];

    simdgroup_float8x8 acc0[B_BLK], acc1[B_BLK];
    #pragma unroll
    for (uint bb = 0u; bb < B_BLK; ++bb) {
        acc0[bb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[bb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup half* w_sg0 = w_smem + (sg_id * 16u) * K_STRIDE;
    threadgroup half* w_sg1 = w_sg0 + 8u * K_STRIDE;
    threadgroup half* w_dst = w_sg0 + wr * K_STRIDE + (wq << 5);

    uint4 w_reg = uint4(0u);
    half s_reg = half(0.0h), z_reg = half(0.0h);
    if (fast_w && p.K >= K_TILE && valid_n) {
        w_reg = *reinterpret_cast<device const uint4*>(W_q + w_row_base + (wq << 2));
        uint g_idx0 = (wq << 5) / p.group_size;
        s_reg = S[g_row_base + g_idx0];
        z_reg = Z[g_row_base + g_idx0];
    }

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += K_TILE) {
        const uint kw0 = k0 >> 3;
        const bool full_tile = (k0 + K_TILE <= p.K);

        if (fast_x && full_tile) {
            for (uint idx = tid; idx < X_VEC8; idx += 128u) {
                uint lb = idx >> 3;
                uint kv = idx & 7u;
                uint gb = b_start + lb;
                threadgroup ulong2* dst = reinterpret_cast<threadgroup ulong2*>(x_smem[buf] + lb * K_STRIDE + (kv << 3));
                if (gb < p.B) {
                    *dst = *reinterpret_cast<device const ulong2*>(X + gb * p.K + k0 + (kv << 3));
                } else {
                    *dst = ulong2(0ul);
                }
            }
        } else {
            for (uint idx = tid; idx < B_TILE * K_TILE; idx += 128u) {
                uint lb = idx >> 6;
                uint lk = idx & 63u;
                uint gb = b_start + lb;
                uint gk = k0 + lk;
                x_smem[buf][lb * K_STRIDE + lk] = (gb < p.B && gk < p.K) ? X[gb * p.K + gk] : half(0.0h);
            }
        }

        if (fast_w && full_tile) {
            unpack_w32_fast(w_reg, s_reg, z_reg, w_dst);
        } else {
            unpack_w32_safe(W_q, S, Z, w_row_base, g_row_base,
                            kw0 + (wq << 2), k0 + (wq << 5), p.K, p.K_packed, p.group_size, valid_n, w_dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_next = k0 + K_TILE;
        if (fast_w && (k_next + K_TILE <= p.K) && valid_n) {
            uint kw_next = k_next >> 3;
            w_reg = *reinterpret_cast<device const uint4*>(W_q + w_row_base + kw_next + (wq << 2));
            uint g_idx = (k_next + (wq << 5)) / p.group_size;
            s_reg = S[g_row_base + g_idx];
            z_reg = Z[g_row_base + g_idx];
        }

        #pragma unroll
        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 w0, w1;
            simdgroup_load(w0, w_sg0 + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            simdgroup_load(w1, w_sg1 + kk * 8u, K_STRIDE, ulong2(0, 0), true);
            #pragma unroll
            for (uint bb = 0u; bb < B_BLK; ++bb) {
                simdgroup_half8x8 x_m;
                simdgroup_load(x_m, x_smem[buf] + (bb * 8u) * K_STRIDE + kk * 8u, K_STRIDE);
                simdgroup_multiply_accumulate(acc0[bb], x_m, w0, acc0[bb]);
                simdgroup_multiply_accumulate(acc1[bb], x_m, w1, acc1[bb]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }

    const uint r0 = lane >> 3;
    const uint r1 = r0 + 4u;
    const uint c0 = lane & 7u;
    threadgroup float* tmp = sg_tmp + sg_id * 64u;

    #pragma unroll
    for (uint bb = 0u; bb < B_BLK; ++bb) {
        simdgroup_store(acc0[bb], tmp, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint gn0 = n_sg + c0;
        if (gn0 < p.N) {
            uint gb0 = b_start + bb * 8u + r0;
            uint gb1 = b_start + bb * 8u + r1;
            if (gb0 < p.B) Y[gb0 * p.N + gn0] = half(tmp[r0 * 8u + c0]);
            if (gb1 < p.B) Y[gb1 * p.N + gn0] = half(tmp[r1 * 8u + c0]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(acc1[bb], tmp, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint gn1 = n_sg + 8u + c0;
        if (gn1 < p.N) {
            uint gb0 = b_start + bb * 8u + r0;
            uint gb1 = b_start + bb * 8u + r1;
            if (gb0 < p.B) Y[gb0 * p.N + gn1] = half(tmp[r0 * 8u + c0]);
            if (gb1 < p.B) Y[gb1 * p.N + gn1] = half(tmp[r1 * 8u + c0]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("w4a16_swiglu_gemm_sg_b16_f16")]]
kernel void w4a16_swiglu_gemm_sg_impl<16u>(
    device const half*, device const uint*, device const half*, device const half*,
    device const uint*, device const half*, device const half*, device half*,
    constant W4A16Params&, uint3, uint, uint, uint);

template [[host_name("w4a16_swiglu_gemm_sg_b32_f16")]]
kernel void w4a16_swiglu_gemm_sg_impl<32u>(
    device const half*, device const uint*, device const half*, device const half*,
    device const uint*, device const half*, device const half*, device half*,
    constant W4A16Params&, uint3, uint, uint, uint);

template [[host_name("w4a16_gemm_sg_b8_f16")]]
kernel void w4a16_gemm_sg_impl<8u>(
    device const half*, device const uint*, device const half*, device const half*,
    device half*, constant W4A16Params&, uint3, uint, uint, uint);

template [[host_name("w4a16_gemm_sg_b16_f16")]]
kernel void w4a16_gemm_sg_impl<16u>(
    device const half*, device const uint*, device const half*, device const half*,
    device half*, constant W4A16Params&, uint3, uint, uint, uint);

template [[host_name("w4a16_gemm_sg_b32_f16")]]
kernel void w4a16_gemm_sg_impl<32u>(
    device const half*, device const uint*, device const half*, device const half*,
    device half*, constant W4A16Params&, uint3, uint, uint, uint);

// =============================================================================
// E2E Decode Layer Glue Kernels: RMSNorm, Residual Add, Fused Residual+RMSNorm
// =============================================================================

struct RmsNormParams {
    uint B;
    uint D;
    float eps;
};

kernel void rmsnorm_f16(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device half* Out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size_3 [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float smem[8];
    const uint b = tg_pos.x;
    if (b >= p.B) return;
    const uint D = p.D;
    const uint tg_size = tg_size_3.x;
    const uint num_sg = (tg_size + 31u) >> 5;
    const uint base = b * D;
    const bool vec4 = ((D & 3u) == 0u);

    float local_amax = 0.0f;
    float local_ss = 0.0f;
    if (vec4) {
        const uint d4 = D >> 2;
        device const half4* x4 = reinterpret_cast<device const half4*>(X + base);
        for (uint i = tid; i < d4; i += tg_size) {
            float4 v = float4(x4[i]);
            float4 av = fabs(v);
            local_amax = max(local_amax, max(max(av.x, av.y), max(av.z, av.w)));
            local_ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, local_ss))));
        }
    } else {
        for (uint i = tid; i < D; i += tg_size) {
            float v = float(X[base + i]);
            local_amax = max(local_amax, fabs(v));
            local_ss = fma(v, v, local_ss);
        }
    }

    float amax = tg_reduce_max(local_amax, sg_id, lane, num_sg, smem);
    float inv_rms = 0.0f;
    if (amax > 1e15f) {
        float inv_a = 1.0f / amax;
        float scaled_ss = 0.0f;
        for (uint i = tid; i < D; i += tg_size) {
            float v = float(X[base + i]) * inv_a;
            scaled_ss = fma(v, v, scaled_ss);
        }
        float total_ss = tg_reduce_sum(scaled_ss, sg_id, lane, num_sg, smem);
        inv_rms = rsqrt(total_ss / float(D) + (p.eps * inv_a) * inv_a) * inv_a;
    } else if (amax < 1e-15f) {
        inv_rms = (amax > 0.0f) ? rsqrt(p.eps) : 0.0f;
    } else {
        float total_ss = tg_reduce_sum(local_ss, sg_id, lane, num_sg, smem);
        inv_rms = rsqrt(total_ss / float(D) + p.eps);
    }

    if (vec4) {
        const uint d4 = D >> 2;
        device const half4* x4 = reinterpret_cast<device const half4*>(X + base);
        device const half4* w4 = reinterpret_cast<device const half4*>(W);
        device half4* o4 = reinterpret_cast<device half4*>(Out + base);
        for (uint i = tid; i < d4; i += tg_size) {
            o4[i] = half4(float4(x4[i]) * inv_rms * float4(w4[i]));
        }
    } else {
        for (uint i = tid; i < D; i += tg_size) {
            Out[base + i] = half(float(X[base + i]) * inv_rms * float(W[i]));
        }
    }
}

kernel void residual_add_f16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* Out [[buffer(2)]],
    constant uint& n_elems [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint base = gid << 2;
    if (base + 3u < n_elems) {
        half4 a = *reinterpret_cast<device const half4*>(A + base);
        half4 b = *reinterpret_cast<device const half4*>(B + base);
        *reinterpret_cast<device half4*>(Out + base) = half4(float4(a) + float4(b));
    } else {
        for (uint i = base; i < n_elems && i < base + 4u; ++i) {
            Out[i] = half(float(A[i]) + float(B[i]));
        }
    }
}

kernel void residual_rmsnorm_f16(
    device const half* X [[buffer(0)]],
    device const half* Residual [[buffer(1)]],
    device const half* W [[buffer(2)]],
    device half* ResOut [[buffer(3)]],
    device half* NormOut [[buffer(4)]],
    constant RmsNormParams& p [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size_3 [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float smem[8];
    const uint b = tg_pos.x;
    if (b >= p.B) return;
    const uint D = p.D;
    const uint tg_size = tg_size_3.x;
    const uint num_sg = (tg_size + 31u) >> 5;
    const uint base = b * D;
    const bool vec4 = ((D & 3u) == 0u);

    float local_amax = 0.0f;
    float local_ss = 0.0f;
    if (vec4) {
        const uint d4 = D >> 2;
        device const half4* x4 = reinterpret_cast<device const half4*>(X + base);
        device const half4* r4 = reinterpret_cast<device const half4*>(Residual + base);
        device half4* ro4 = reinterpret_cast<device half4*>(ResOut + base);
        for (uint i = tid; i < d4; i += tg_size) {
            half4 sum_h = half4(float4(x4[i]) + float4(r4[i]));
            ro4[i] = sum_h;
            float4 v = float4(sum_h);
            float4 av = fabs(v);
            local_amax = max(local_amax, max(max(av.x, av.y), max(av.z, av.w)));
            local_ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, local_ss))));
        }
    } else {
        for (uint i = tid; i < D; i += tg_size) {
            half sum_h = half(float(X[base + i]) + float(Residual[base + i]));
            ResOut[base + i] = sum_h;
            float v = float(sum_h);
            local_amax = max(local_amax, fabs(v));
            local_ss = fma(v, v, local_ss);
        }
    }

    float amax = tg_reduce_max(local_amax, sg_id, lane, num_sg, smem);
    float inv_rms = 0.0f;
    if (amax > 1e15f) {
        float inv_a = 1.0f / amax;
        float scaled_ss = 0.0f;
        for (uint i = tid; i < D; i += tg_size) {
            float v = float(half(float(X[base + i]) + float(Residual[base + i]))) * inv_a;
            scaled_ss = fma(v, v, scaled_ss);
        }
        float total_ss = tg_reduce_sum(scaled_ss, sg_id, lane, num_sg, smem);
        inv_rms = rsqrt(total_ss / float(D) + (p.eps * inv_a) * inv_a) * inv_a;
    } else if (amax < 1e-15f) {
        inv_rms = (amax > 0.0f) ? rsqrt(p.eps) : 0.0f;
    } else {
        float total_ss = tg_reduce_sum(local_ss, sg_id, lane, num_sg, smem);
        inv_rms = rsqrt(total_ss / float(D) + p.eps);
    }

    if (vec4) {
        const uint d4 = D >> 2;
        device const half4* ro4 = reinterpret_cast<device const half4*>(ResOut + base);
        device const half4* w4 = reinterpret_cast<device const half4*>(W);
        device half4* no4 = reinterpret_cast<device half4*>(NormOut + base);
        for (uint i = tid; i < d4; i += tg_size) {
            no4[i] = half4(float4(ro4[i]) * inv_rms * float4(w4[i]));
        }
    } else {
        for (uint i = tid; i < D; i += tg_size) {
            NormOut[base + i] = half(float(ResOut[base + i]) * inv_rms * float(W[i]));
        }
    }
}
