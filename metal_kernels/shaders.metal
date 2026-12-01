#include <metal_stdlib>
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
// Kernel 2: ZERO-SPILL Split-KV GQA Decode Attention with INT8 KV Cache
// =============================================================================
// Architecture for M4 Max near-roofline bandwidth:
// - ZERO local dynamic arrays -> ZERO register spills to device scratch memory!
// - Two clean zero-spill paths inside one threadgroup (TG = 128 threads = 4 SIMD groups):
//   Path A (GQA Cooperative Tile, when g_count >= 2):
//     Each SIMD-group sg_id (0..g_count-1) owns ONE query head in scalar float4
//     registers (q0, q1; a0, a1 -> only 16 registers total for D up to 256!).
//     All 128 threads cooperatively load a tile of TILE_T=16 tokens of K_i8 & V_i8
//     ONCE from unified memory into on-chip threadgroup SRAM (only 8 KB total!),
//     using 100% coalesced char4/uint32 vectorized loads!
//     Every SIMD-group scores & accumulates all 16 tokens from SRAM with ZERO HBM
//     re-reads and writes its own head's output directly (zero cross-SG reduction!).
//   Path B (MHA 1:1, when g_count == 1):
//     All 4 SIMD-groups split tokens t += 4 with explicit scalar float4 registers
//     (q0, q1, a0, a1 — zero spills!) and merge across the 4 SIMD-groups in SRAM.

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
    const uint d4_base = lane << 2;  // Each lane owns contiguous [4*lane .. 4*lane+3] (+128 if D>128)
    const uint d4_hi = d4_base + 128u;

    const uint seq_len = uint(max(0, SeqLens[b]));
    const uint chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = min(seq_len, split_id * chunk);
    const uint t_end = min(seq_len, t_start + chunk);
    const uint kv_head_slot_base = (b * p.H_kv + h_kv) * p.max_seq;

    // -------------------------------------------------------------------------
    // Path A: Cooperative GQA Tile (g_count in {2, 3, 4} — Llama-3 / Qwen-3 / Gemma-3)
    // All 128 threads cooperatively load K_i8 & V_i8 into threadgroup SRAM ONCE;
    // each SIMD-group computes ONE query head in pure float4 registers (ZERO SPILL)!
    // -------------------------------------------------------------------------
    if (g_count >= 2u) {
        threadgroup char k_smem[TILE_T * MAX_D];  // 4 KB
        threadgroup char v_smem[TILE_T * MAX_D];  // 4 KB
        threadgroup float ks_smem[TILE_T];
        threadgroup float vs_smem[TILE_T];

        const bool active_sg = (sg_id < g_count);
        const uint my_hq = h_kv * group + g_start + min(sg_id, g_count - 1u);
        const uint q_base = (b * p.H_q + my_hq) * D;

        // Load this SIMD-group's single query head into 2 float4 registers (8 floats max)
        float4 q0 = float4(0.0f);
        float4 q1 = float4(0.0f);
        if (d4_base + 3u < D) {
            q0 = float4(*reinterpret_cast<device const half4*>(Q + q_base + d4_base));
        } else {
            if (d4_base + 0u < D) q0.x = float(Q[q_base + d4_base + 0u]);
            if (d4_base + 1u < D) q0.y = float(Q[q_base + d4_base + 1u]);
            if (d4_base + 2u < D) q0.z = float(Q[q_base + d4_base + 2u]);
        }
        if (big_d) {
            if (d4_hi + 3u < D) {
                q1 = float4(*reinterpret_cast<device const half4*>(Q + q_base + d4_hi));
            } else {
                if (d4_hi + 0u < D) q1.x = float(Q[q_base + d4_hi + 0u]);
                if (d4_hi + 1u < D) q1.y = float(Q[q_base + d4_hi + 1u]);
                if (d4_hi + 2u < D) q1.z = float(Q[q_base + d4_hi + 2u]);
            }
        }
        // Pre-scale q by sm_scale * log2(e) so inner loop uses single-cycle hardware exp2()!
        constexpr float LOG2E = 1.4426950408889634f;
        constexpr float LN2   = 0.6931471805599453f;
        const float q_scale = p.sm_scale * LOG2E;
        q0 *= q_scale;
        q1 *= q_scale;

        float m_val = -INFINITY;
        float l_val = 0.0f;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);

        const uint d_vec4 = D >> 2;  // D is a multiple of 4 (64, 128, 192, 256)

        for (uint t0 = t_start; t0 < t_end; t0 += TILE_T) {
            const uint tile_len = min(TILE_T, t_end - t0);

            // Cooperative coalesced 4-byte vectorized load of K_i8 & V_i8 into SRAM
            const uint total_vec4 = tile_len * d_vec4;
            for (uint idx = tid; idx < total_vec4; idx += 128u) {
                uint lt = idx / d_vec4;
                uint dv = idx - lt * d_vec4;
                uint slot = kv_head_slot_base + t0 + lt;
                uint glob_off = slot * D + (dv << 2);
                uint sm_off = lt * MAX_D + (dv << 2);
                *reinterpret_cast<threadgroup char4*>(k_smem + sm_off) =
                    *reinterpret_cast<device const char4*>(K_cache + glob_off);
                *reinterpret_cast<threadgroup char4*>(v_smem + sm_off) =
                    *reinterpret_cast<device const char4*>(V_cache + glob_off);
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
                    const float ks = ks_smem[lt];
                    const float vs = vs_smem[lt];

                    float dot_v = 0.0f;
                    if (d4_base < D) {
                        char4 kc0 = *reinterpret_cast<threadgroup const char4*>(k_smem + sm_base + d4_base);
                        dot_v = dot(q0, float4(kc0));
                    }
                    if (big_d && d4_hi < D) {
                        char4 kc1 = *reinterpret_cast<threadgroup const char4*>(k_smem + sm_base + d4_hi);
                        dot_v += dot(q1, float4(kc1));
                    }
                    float score2 = simd_sum(dot_v) * ks;

                    float m_new = max(m_val, score2);
                    float alpha = (m_val == -INFINITY) ? 0.0f : exp2(m_val - m_new);
                    float pv = exp2(score2 - m_new);
                    l_val = fma(l_val, alpha, pv);
                    m_val = m_new;

                    float pv_vs = pv * vs;
                    if (d4_base < D) {
                        char4 vc0 = *reinterpret_cast<threadgroup const char4*>(v_smem + sm_base + d4_base);
                        a0 = fma(float4(pv_vs), float4(vc0), a0 * alpha);
                    }
                    if (big_d && d4_hi < D) {
                        char4 vc1 = *reinterpret_cast<threadgroup const char4*>(v_smem + sm_base + d4_hi);
                        a1 = fma(float4(pv_vs), float4(vc1), a1 * alpha);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (!active_sg) return;

        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        // Convert base-2 max back to natural-log LSE: m_val * ln(2) + log(l_val)
        float lse = (l_val > 0.0f) ? (m_val * LN2 + log(l_val)) : -INFINITY;
        a0 *= inv_l;
        a1 *= inv_l;

        if (p.num_splits == 1u) {
            const uint out_base = (b * p.H_q + my_hq) * D;
            if (d4_base + 3u < D) {
                *reinterpret_cast<device half4*>(Out_Direct + out_base + d4_base) = half4(a0);
            }
            if (big_d && d4_hi + 3u < D) {
                *reinterpret_cast<device half4*>(Out_Direct + out_base + d4_hi) = half4(a1);
            }
        } else {
            const uint mid_idx = (b * p.H_q + my_hq) * p.num_splits + split_id;
            if (lane == 0u) Mid_LSE[mid_idx] = lse;
            const uint mid_base = mid_idx * D;
            if (d4_base + 3u < D) {
                *reinterpret_cast<device float4*>(Mid_O + mid_base + d4_base) = a0;
            }
            if (big_d && d4_hi + 3u < D) {
                *reinterpret_cast<device float4*>(Mid_O + mid_base + d4_hi) = a1;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Path B: Single Query Head (g_count == 1, e.g. 1:1 MHA)
    // All 4 SIMD-groups split tokens t += 4 in pure float4 registers (ZERO SPILL)!
    // -------------------------------------------------------------------------
    const uint my_hq = h_kv * group + g_start;
    const uint q_base = (b * p.H_q + my_hq) * D;
    float4 q0 = (d4_base + 3u < D) ? float4(*reinterpret_cast<device const half4*>(Q + q_base + d4_base)) : float4(0.0f);
    float4 q1 = (big_d && d4_hi + 3u < D) ? float4(*reinterpret_cast<device const half4*>(Q + q_base + d4_hi)) : float4(0.0f);
    q0 *= p.sm_scale;
    q1 *= p.sm_scale;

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
        if (d4_base < D) {
            char4 kc0 = *reinterpret_cast<device const char4*>(K_cache + kv_off + d4_base);
            dot_v = dot(q0, float4(kc0));
        }
        if (big_d && d4_hi < D) {
            char4 kc1 = *reinterpret_cast<device const char4*>(K_cache + kv_off + d4_hi);
            dot_v += dot(q1, float4(kc1));
        }
        float score = simd_sum(dot_v) * ks;
        float m_new = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float pv = exp(score - m_new);
        l_val = fma(l_val, alpha, pv);
        m_val = m_new;

        float pv_vs = pv * vs;
        if (d4_base < D) {
            char4 vc0 = *reinterpret_cast<device const char4*>(V_cache + kv_off + d4_base);
            a0 = fma(float4(pv_vs), float4(vc0), a0 * alpha);
        }
        if (big_d && d4_hi < D) {
            char4 vc1 = *reinterpret_cast<device const char4*>(V_cache + kv_off + d4_hi);
            a1 = fma(float4(pv_vs), float4(vc1), a1 * alpha);
        }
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
        float w0 = (sg_m[0] == -INFINITY) ? 0.0f : exp(sg_m[0] - m_comb);
        float w1 = (sg_m[1] == -INFINITY) ? 0.0f : exp(sg_m[1] - m_comb);
        float w2 = (sg_m[2] == -INFINITY) ? 0.0f : exp(sg_m[2] - m_comb);
        float w3 = (sg_m[3] == -INFINITY) ? 0.0f : exp(sg_m[3] - m_comb);
        float l_comb = sg_l[0] * w0 + sg_l[1] * w1 + sg_l[2] * w2 + sg_l[3] * w3;
        float inv_l = (l_comb > 0.0f) ? (1.0f / l_comb) : 0.0f;
        float lse = (l_comb > 0.0f) ? (m_comb + log(l_comb)) : -INFINITY;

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

// Stage 2: Exact FP32 Log-Sum-Exp Reduction across splits
kernel void gqa_decode_reduce_f16(
    device const float* Mid_O [[buffer(0)]],
    device const float* Mid_LSE [[buffer(1)]],
    device half* Out [[buffer(2)]],
    constant GqaDecodeParams& p [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h_q = tg_pos.x;
    const uint b = tg_pos.y;
    if (b >= p.B || h_q >= p.H_q) return;

    const uint base_split = (b * p.H_q + h_q) * p.num_splits;
    float max_lse = -INFINITY;
    for (uint s = 0; s < p.num_splits; ++s) {
        max_lse = max(max_lse, Mid_LSE[base_split + s]);
    }

    const uint out_base = (b * p.H_q + h_q) * p.D;
    if (max_lse == -INFINITY) {
        for (uint d = tid; d < p.D; d += 128u) Out[out_base + d] = half(0.0f);
        return;
    }

    float denom = 0.0f;
    for (uint s = 0; s < p.num_splits; ++s) {
        float lse = Mid_LSE[base_split + s];
        if (lse != -INFINITY) denom += exp(lse - max_lse);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    for (uint d = tid; d < p.D; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0; s < p.num_splits; ++s) {
            float lse = Mid_LSE[base_split + s];
            if (lse != -INFINITY) {
                float w = exp(lse - max_lse) * inv_denom;
                acc = fma(w, Mid_O[(base_split + s) * p.D + d], acc);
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

    // ZERO-SPILL register-only batched path (B_TILE = 4 -> 8 scalar accumulators!)
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    const uint xb0 = (b_start + 0u) * K;
    const uint xb1 = (b_start + 1u) * K;
    const uint xb2 = (b_start + 2u) * K;
    const uint xb3 = (b_start + 3u) * K;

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

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint xb0 = (b_start + 0u) * K;
    const uint xb1 = (b_start + 1u) * K;
    const uint xb2 = (b_start + 2u) * K;
    const uint xb3 = (b_start + 3u) * K;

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
