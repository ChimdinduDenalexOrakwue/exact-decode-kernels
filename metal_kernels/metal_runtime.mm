// Objective-C++ C-ABI bridge to Apple Metal compute pipelines.
// Provides:
// 1. Stateless execution & cold-cache GPU-timestamped benchmarks (backward-compatible C ABI)
// 2. Persistent GPU-resident MTLBuffer handles (zero per-call alloc/memcpy)
// 3. Single command-buffer multi-op dispatch (MetalCommandBatch) and recorded
//    command-graph replay (MetalGraph) for zero-overhead E2E decode loops.
// 4. 128 MiB System-Level Cache (SLC) flush and empirical STREAM Copy benchmark.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct RmsNormRopeKvParams {
    uint32_t B;
    uint32_t H_q;
    uint32_t H_kv;
    uint32_t max_seq;
    uint32_t D;
    float eps;
};

struct GqaDecodeParams {
    uint32_t B;
    uint32_t H_q;
    uint32_t H_kv;
    uint32_t max_seq;
    uint32_t D;
    uint32_t num_splits;
    uint32_t g_tile;
    uint32_t num_g_tiles;
    float sm_scale;
};

struct W4A16Params {
    uint32_t B;
    uint32_t K;
    uint32_t N;
    uint32_t K_packed;
    uint32_t group_size;
    uint32_t num_groups;
};

struct RmsNormParams {
    uint32_t B;
    uint32_t D;
    float eps;
};

struct PersistentBuffer {
    id<MTLBuffer> buf = nil;
    size_t nbytes = 0;
    int storage_mode = 0;  // 0 = Shared, 1 = Private
};

struct ActiveCommandBatch {
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::chrono::steady_clock::time_point t_begin;
};

enum class OpKind : uint8_t {
    Barrier = 0,
    K1_RmsNormRopeKv = 1,
    K2_GqaDecode = 2,
    K3_W4A16SwiGLU = 3,
    W4A16Gemv = 4,
    RmsNorm = 5,
    ResidualAdd = 6,
    ResidualRmsNorm = 7,
};

struct RecordedOp {
    OpKind kind = OpKind::Barrier;
    // Retain MTLBuffer references directly for fast zero-lookup replay
    id<MTLBuffer> bufs[13] = {
        nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil
    };
    uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0;
    float f0 = 0.0f;
};

struct RecordedGraph {
    std::vector<RecordedOp> ops;
};

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_slc_flush = nil;
    id<MTLComputePipelineState> pso_stream_copy = nil;
    id<MTLComputePipelineState> pso_rmsnorm_rope = nil;
    id<MTLComputePipelineState> pso_gqa_split = nil;
    id<MTLComputePipelineState> pso_gqa_sg_d64_t64 = nil;
    id<MTLComputePipelineState> pso_gqa_sg_d128_qreg = nil;
    id<MTLComputePipelineState> pso_gqa_sg_d192_t32 = nil;
    id<MTLComputePipelineState> pso_gqa_sg_d256_pipe = nil;
    id<MTLComputePipelineState> pso_gqa_reduce = nil;
    id<MTLComputePipelineState> pso_w4a16_swiglu = nil;
    id<MTLComputePipelineState> pso_w4a16_swiglu_b8 = nil;
    id<MTLComputePipelineState> pso_w4a16_swiglu_b8_fast = nil;
    id<MTLComputePipelineState> pso_w4a16_swiglu_b16 = nil;
    id<MTLComputePipelineState> pso_w4a16_swiglu_b32 = nil;
    id<MTLComputePipelineState> pso_w4a16_gemv = nil;
    id<MTLComputePipelineState> pso_w4a16_gemm_b8 = nil;
    id<MTLComputePipelineState> pso_w4a16_gemm_b8_fast = nil;
    id<MTLComputePipelineState> pso_w4a16_gemm_b16 = nil;
    id<MTLComputePipelineState> pso_w4a16_gemm_b32 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_residual_add = nil;
    id<MTLComputePipelineState> pso_residual_rmsnorm = nil;

    // 128 MiB SLC flush buffer (> 2.6x M4 Max 48 MB SLC)
    id<MTLBuffer> flush_buf = nil;
    uint32_t flush_n_vec4 = 0;

    // Reusable persistent Split-KV scratch buffers (zero per-call allocation)
    id<MTLBuffer> gqa_mid_o = nil;
    size_t gqa_mid_o_cap = 0;
    id<MTLBuffer> gqa_mid_lse = nil;
    size_t gqa_mid_lse_cap = 0;

    // Handle tables for persistent buffers, active command batches, and recorded graphs
    std::mutex mu;
    uint64_t next_handle = 1;
    std::unordered_map<uint64_t, PersistentBuffer> buffers;
    std::unordered_map<uint64_t, ActiveCommandBatch> batches;
    std::unordered_map<uint64_t, RecordedGraph> graphs;

    std::string device_name;
    bool initialized = false;
};

MetalContext g_ctx;

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSString* ns_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
    if (!fn) {
        std::cerr << "[metal_runtime] Missing shader function: " << name << std::endl;
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso || err) {
        std::cerr << "[metal_runtime] Pipeline error for " << name << ": "
                  << (err ? [[err localizedDescription] UTF8String] : "unknown") << std::endl;
        return nil;
    }
    return pso;
}

id<MTLBuffer> make_shared_buf(const void* data, size_t nbytes) {
    size_t alloc_bytes = std::max<size_t>(nbytes, 16);
    if (data && nbytes > 0) {
        id<MTLBuffer> buf = [g_ctx.device newBufferWithLength:alloc_bytes
                                                      options:MTLResourceStorageModeShared];
        std::memcpy([buf contents], data, nbytes);
        return buf;
    }
    id<MTLBuffer> buf = [g_ctx.device newBufferWithLength:alloc_bytes
                                                  options:MTLResourceStorageModeShared];
    std::memset([buf contents], 0, alloc_bytes);
    return buf;
}

id<MTLBuffer> make_private_buf_from(const void* data, size_t nbytes) {
    size_t alloc_bytes = std::max<size_t>(nbytes, 16);
    id<MTLBuffer> priv = [g_ctx.device newBufferWithLength:alloc_bytes
                                                   options:MTLResourceStorageModePrivate];
    if (data && nbytes > 0) {
        id<MTLBuffer> stg = make_shared_buf(data, nbytes);
        id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stg sourceOffset:0 toBuffer:priv destinationOffset:0 size:nbytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

void download_buf(id<MTLBuffer> buf, void* dst, size_t nbytes, bool is_private) {
    if (!dst || nbytes == 0) return;
    if (!is_private) {
        std::memcpy(dst, [buf contents], nbytes);
        return;
    }
    id<MTLBuffer> stg = [g_ctx.device newBufferWithLength:std::max<size_t>(nbytes, 16)
                                                  options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:buf sourceOffset:0 toBuffer:stg destinationOffset:0 size:nbytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::memcpy(dst, [stg contents], nbytes);
}

void ensure_gqa_scratch(size_t mid_o_bytes, size_t mid_lse_bytes) {
    if (mid_o_bytes > g_ctx.gqa_mid_o_cap) {
        size_t cap = std::max<size_t>(mid_o_bytes, std::max<size_t>(16ull * 1024ull * 1024ull, g_ctx.gqa_mid_o_cap * 2));
        g_ctx.gqa_mid_o = [g_ctx.device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        g_ctx.gqa_mid_o_cap = cap;
    }
    if (mid_lse_bytes > g_ctx.gqa_mid_lse_cap) {
        size_t cap = std::max<size_t>(mid_lse_bytes, std::max<size_t>(256ull * 1024ull, g_ctx.gqa_mid_lse_cap * 2));
        g_ctx.gqa_mid_lse = [g_ctx.device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        g_ctx.gqa_mid_lse_cap = cap;
    }
}

void flush_slc(float stamp) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_ctx.pso_slc_flush];
        [enc setBuffer:g_ctx.flush_buf offset:0 atIndex:0];
        [enc setBytes:&g_ctx.flush_n_vec4 length:sizeof(uint32_t) atIndex:1];
        [enc setBytes:&stamp length:sizeof(float) atIndex:2];
        MTLSize grid = MTLSizeMake(g_ctx.flush_n_vec4, 1, 1);
        MTLSize tg = MTLSizeMake(256, 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

double cmdbuf_elapsed_ms(id<MTLCommandBuffer> cb,
                         const std::chrono::steady_clock::time_point& t0,
                         const std::chrono::steady_clock::time_point& t1) {
    double gpu_s = [cb GPUEndTime] - [cb GPUStartTime];
    if (gpu_s > 0.0 && gpu_s < 60.0) {
        return gpu_s * 1000.0;
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

id<MTLBuffer> lookup_buf(uint64_t handle) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.buffers.find(handle);
    if (it == g_ctx.buffers.end()) return nil;
    return it->second.buf;
}

// -----------------------------------------------------------------------------
// Unified Kernel Encoding Helpers (shared by stateless, batch, and graph paths)
// -----------------------------------------------------------------------------

void encode_k1_on(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> bQ, id<MTLBuffer> bK, id<MTLBuffer> bV,
    id<MTLBuffer> bWq, id<MTLBuffer> bWk,
    id<MTLBuffer> bCos, id<MTLBuffer> bSin, id<MTLBuffer> bPos,
    id<MTLBuffer> bQout, id<MTLBuffer> bKc, id<MTLBuffer> bVc,
    id<MTLBuffer> bKs, id<MTLBuffer> bVs,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D, float eps)
{
    RmsNormRopeKvParams params{B, H_q, H_kv, max_seq, D, eps};
    MTLSize tgs = MTLSizeMake(H_q + H_kv, B, 1);
    MTLSize tg_size = MTLSizeMake(128, 1, 1);
    [enc setComputePipelineState:g_ctx.pso_rmsnorm_rope];
    [enc setBuffer:bQ offset:0 atIndex:0];
    [enc setBuffer:bK offset:0 atIndex:1];
    [enc setBuffer:bV offset:0 atIndex:2];
    [enc setBuffer:bWq offset:0 atIndex:3];
    [enc setBuffer:bWk offset:0 atIndex:4];
    [enc setBuffer:bCos offset:0 atIndex:5];
    [enc setBuffer:bSin offset:0 atIndex:6];
    [enc setBuffer:bPos offset:0 atIndex:7];
    [enc setBuffer:bQout offset:0 atIndex:8];
    [enc setBuffer:bKc offset:0 atIndex:9];
    [enc setBuffer:bVc offset:0 atIndex:10];
    [enc setBuffer:bKs offset:0 atIndex:11];
    [enc setBuffer:bVs offset:0 atIndex:12];
    [enc setBytes:&params length:sizeof(params) atIndex:13];
    [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg_size];
}

void resolve_k2_plan(
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D,
    uint32_t req_splits,
    uint32_t& out_splits, uint32_t& out_g_tile, uint32_t& out_num_g_tiles,
    bool& out_use_sg)
{
    const uint32_t group = H_q / H_kv;
    out_use_sg = (group >= 2u) && (D == 64u || D == 128u || D == 192u || D == 256u);
    out_g_tile = out_use_sg ? std::min<uint32_t>(group, 8u) : std::min<uint32_t>(group, 4u);
    out_num_g_tiles = (group + out_g_tile - 1u) / out_g_tile;
    uint32_t num_splits = req_splits;
    if (num_splits == 0u) {
        uint32_t base_tgs = B * H_kv * out_num_g_tiles;
        if (max_seq >= 256u) {
            // Align total TGs to exact 40-core M4 Max wave multiples (160 TGs = 4 TGs/core;
            // up to 1280 TGs for larger batched contexts where Stage 2 overhead is tiny).
            uint32_t target_tgs = (base_tgs <= 32u) ? 160u : 1280u;
            uint32_t target = (target_tgs + base_tgs - 1u) / base_tgs;
            uint32_t max_useful = std::max<uint32_t>(1u, max_seq / 100u);
            num_splits = std::min<uint32_t>({target, max_useful, 32u});
            if (num_splits == 0u) num_splits = 1u;
        } else {
            num_splits = 1u;
        }
    }
    out_splits = num_splits;
}

void encode_k2_on(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> bQ, id<MTLBuffer> bKc, id<MTLBuffer> bVc,
    id<MTLBuffer> bKs, id<MTLBuffer> bVs, id<MTLBuffer> bSL, id<MTLBuffer> bOut,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D,
    uint32_t req_splits, float sm_scale)
{
    uint32_t num_splits = 1u, g_tile = 1u, num_g_tiles = 1u;
    bool use_sg = false;
    resolve_k2_plan(B, H_q, H_kv, max_seq, D, req_splits, num_splits, g_tile, num_g_tiles, use_sg);

    const size_t mid_o_bytes = (num_splits > 1u) ? (size_t(B) * H_q * num_splits * D * sizeof(float)) : 16;
    const size_t mid_lse_bytes = (num_splits > 1u) ? (size_t(B) * H_q * num_splits * sizeof(float)) : 16;
    ensure_gqa_scratch(mid_o_bytes, mid_lse_bytes);

    GqaDecodeParams params{B, H_q, H_kv, max_seq, D, num_splits, g_tile, num_g_tiles, sm_scale};
    MTLSize split_tgs = MTLSizeMake(num_splits, H_kv * num_g_tiles, B);
    MTLSize reduce_tgs = MTLSizeMake(H_q, B, 1);
    MTLSize tg_size = MTLSizeMake(128, 1, 1);

    id<MTLComputePipelineState> split_pso = g_ctx.pso_gqa_split;
    if (use_sg) {
        if (D == 64u) {
            split_pso = g_ctx.pso_gqa_sg_d64_t64;
        } else if (D == 128u) {
            split_pso = g_ctx.pso_gqa_sg_d128_qreg;
        } else if (D == 192u) {
            split_pso = g_ctx.pso_gqa_sg_d192_t32;
        } else if (D == 256u) {
            split_pso = g_ctx.pso_gqa_sg_d256_pipe;
        }
    }

    [enc setComputePipelineState:split_pso];
    [enc setBuffer:bQ offset:0 atIndex:0];
    [enc setBuffer:bKc offset:0 atIndex:1];
    [enc setBuffer:bVc offset:0 atIndex:2];
    [enc setBuffer:bKs offset:0 atIndex:3];
    [enc setBuffer:bVs offset:0 atIndex:4];
    [enc setBuffer:bSL offset:0 atIndex:5];
    [enc setBuffer:g_ctx.gqa_mid_o offset:0 atIndex:6];
    [enc setBuffer:g_ctx.gqa_mid_lse offset:0 atIndex:7];
    [enc setBuffer:bOut offset:0 atIndex:8];
    [enc setBytes:&params length:sizeof(params) atIndex:9];
    [enc dispatchThreadgroups:split_tgs threadsPerThreadgroup:tg_size];

    if (num_splits > 1u) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:g_ctx.pso_gqa_reduce];
        [enc setBuffer:g_ctx.gqa_mid_o offset:0 atIndex:0];
        [enc setBuffer:g_ctx.gqa_mid_lse offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        uint32_t red_threads = (num_splits <= 64u) ? ((D <= 128u) ? 32u : 64u) : 128u;
        [enc dispatchThreadgroups:reduce_tgs threadsPerThreadgroup:MTLSizeMake(red_threads, 1, 1)];
    }
}

void encode_k3_on(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> bX,
    id<MTLBuffer> bWg, id<MTLBuffer> bSg, id<MTLBuffer> bZg,
    id<MTLBuffer> bWu, id<MTLBuffer> bSu, id<MTLBuffer> bZu,
    id<MTLBuffer> bY,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups)
{
    W4A16Params params{B, K, N, K_packed, group_size, num_groups};
    MTLSize tg_size = MTLSizeMake(128, 1, 1);

    if (B <= 4u) {
        const uint32_t num_n_tgs = (N + 3u) / 4u;
        MTLSize tgs = MTLSizeMake(num_n_tgs, 1, 1);
        [enc setComputePipelineState:g_ctx.pso_w4a16_swiglu];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bWg offset:0 atIndex:1];
        [enc setBuffer:bSg offset:0 atIndex:2];
        [enc setBuffer:bZg offset:0 atIndex:3];
        [enc setBuffer:bWu offset:0 atIndex:4];
        [enc setBuffer:bSu offset:0 atIndex:5];
        [enc setBuffer:bZu offset:0 atIndex:6];
        [enc setBuffer:bY offset:0 atIndex:7];
        [enc setBytes:&params length:sizeof(params) atIndex:8];
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg_size];
        return;
    }

    // Batched B >= 5: Hardware simdgroup_half8x8 with single-pass weight reads!
    // B <= 8 uses N_TILE=32, K_TILE=128 double-buffered x_smem (1 tg_barrier/iter);
    // aligned power-of-2 group_size shapes route to zero-branch fast kernel (+20-35 GB/s).
    // B > 8 uses N_TILE=64, K_TILE=64 with 4x-8x weight register reuse!
    const bool pow2_g32 = (group_size >= 32u) && ((group_size & (group_size - 1u)) == 0u);
    uint32_t b_tile = 8u;
    uint32_t n_tile = 32u;
    id<MTLComputePipelineState> pso =
        (K > 0u && (K & 127u) == 0u && (N & 31u) == 0u && pow2_g32)
            ? g_ctx.pso_w4a16_swiglu_b8_fast
            : g_ctx.pso_w4a16_swiglu_b8;
    if (B > 16u) {
        b_tile = 32u;
        n_tile = 64u;
        pso = g_ctx.pso_w4a16_swiglu_b32;
    } else if (B > 8u) {
        b_tile = 16u;
        n_tile = 64u;
        pso = g_ctx.pso_w4a16_swiglu_b16;
    }
    const uint32_t num_n_tgs = (N + n_tile - 1u) / n_tile;
    const uint32_t num_b_tgs = (B + b_tile - 1u) / b_tile;
    MTLSize tgs = MTLSizeMake(num_n_tgs, num_b_tgs, 1);

    [enc setComputePipelineState:pso];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bWg offset:0 atIndex:1];
    [enc setBuffer:bSg offset:0 atIndex:2];
    [enc setBuffer:bZg offset:0 atIndex:3];
    [enc setBuffer:bWu offset:0 atIndex:4];
    [enc setBuffer:bSu offset:0 atIndex:5];
    [enc setBuffer:bZu offset:0 atIndex:6];
    [enc setBuffer:bY offset:0 atIndex:7];
    [enc setBytes:&params length:sizeof(params) atIndex:8];
    [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg_size];
}

void encode_w4a16_gemv_on(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> bX, id<MTLBuffer> bW, id<MTLBuffer> bS, id<MTLBuffer> bZ, id<MTLBuffer> bY,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups)
{
    W4A16Params params{B, K, N, K_packed, group_size, num_groups};
    MTLSize tg_size = MTLSizeMake(128, 1, 1);

    if (B <= 4u) {
        const uint32_t num_n_tgs = (N + 3u) / 4u;
        MTLSize tgs = MTLSizeMake(num_n_tgs, 1, 1);
        [enc setComputePipelineState:g_ctx.pso_w4a16_gemv];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBuffer:bZ offset:0 atIndex:3];
        [enc setBuffer:bY offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg_size];
        return;
    }

    const bool pow2_g32 = (group_size >= 32u) && ((group_size & (group_size - 1u)) == 0u);
    uint32_t b_tile = 8u;
    id<MTLComputePipelineState> pso =
        (K > 0u && (K & 63u) == 0u && (N & 63u) == 0u && pow2_g32)
            ? g_ctx.pso_w4a16_gemm_b8_fast
            : g_ctx.pso_w4a16_gemm_b8;
    if (B > 16u) {
        b_tile = 32u;
        pso = g_ctx.pso_w4a16_gemm_b32;
    } else if (B > 8u) {
        b_tile = 16u;
        pso = g_ctx.pso_w4a16_gemm_b16;
    }
    const uint32_t num_n_tgs = (N + 63u) / 64u;
    const uint32_t num_b_tgs = (B + b_tile - 1u) / b_tile;
    MTLSize tgs = MTLSizeMake(num_n_tgs, num_b_tgs, 1);

    [enc setComputePipelineState:pso];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW offset:0 atIndex:1];
    [enc setBuffer:bS offset:0 atIndex:2];
    [enc setBuffer:bZ offset:0 atIndex:3];
    [enc setBuffer:bY offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg_size];
}

void encode_rmsnorm_on(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> bX, id<MTLBuffer> bW, id<MTLBuffer> bOut,
    uint32_t B, uint32_t D, float eps)
{
    RmsNormParams params{B, D, eps};
    MTLSize tgs = MTLSizeMake(B, 1, 1);
    MTLSize tg_size = MTLSizeMake(256, 1, 1);
    [enc setComputePipelineState:g_ctx.pso_rmsnorm];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW offset:0 atIndex:1];
    [enc setBuffer:bOut offset:0 atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg_size];
}

void encode_residual_add_on(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> bA, id<MTLBuffer> bB, id<MTLBuffer> bOut, uint32_t n_elems)
{
    uint32_t n_vec4 = (n_elems + 3u) / 4u;
    if (n_vec4 == 0u) return;
    [enc setComputePipelineState:g_ctx.pso_residual_add];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bB offset:0 atIndex:1];
    [enc setBuffer:bOut offset:0 atIndex:2];
    [enc setBytes:&n_elems length:sizeof(uint32_t) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n_vec4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void encode_residual_rmsnorm_on(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> bX, id<MTLBuffer> bRes, id<MTLBuffer> bW,
    id<MTLBuffer> bResOut, id<MTLBuffer> bNormOut,
    uint32_t B, uint32_t D, float eps)
{
    RmsNormParams params{B, D, eps};
    MTLSize tgs = MTLSizeMake(B, 1, 1);
    MTLSize tg_size = MTLSizeMake(256, 1, 1);
    [enc setComputePipelineState:g_ctx.pso_residual_rmsnorm];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bRes offset:0 atIndex:1];
    [enc setBuffer:bW offset:0 atIndex:2];
    [enc setBuffer:bResOut offset:0 atIndex:3];
    [enc setBuffer:bNormOut offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg_size];
}

void encode_recorded_op(id<MTLComputeCommandEncoder> enc, const RecordedOp& op) {
    switch (op.kind) {
        case OpKind::Barrier:
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            break;
        case OpKind::K1_RmsNormRopeKv:
            encode_k1_on(
                enc,
                op.bufs[0], op.bufs[1], op.bufs[2], op.bufs[3], op.bufs[4],
                op.bufs[5], op.bufs[6], op.bufs[7], op.bufs[8], op.bufs[9],
                op.bufs[10], op.bufs[11], op.bufs[12],
                op.u0, op.u1, op.u2, op.u3, op.u4, op.f0);
            break;
        case OpKind::K2_GqaDecode:
            encode_k2_on(
                enc,
                op.bufs[0], op.bufs[1], op.bufs[2], op.bufs[3], op.bufs[4],
                op.bufs[5], op.bufs[6],
                op.u0, op.u1, op.u2, op.u3, op.u4, op.u5, op.f0);
            break;
        case OpKind::K3_W4A16SwiGLU:
            encode_k3_on(
                enc,
                op.bufs[0], op.bufs[1], op.bufs[2], op.bufs[3],
                op.bufs[4], op.bufs[5], op.bufs[6], op.bufs[7],
                op.u0, op.u1, op.u2, op.u3, op.u4, op.u5);
            break;
        case OpKind::W4A16Gemv:
            encode_w4a16_gemv_on(
                enc,
                op.bufs[0], op.bufs[1], op.bufs[2], op.bufs[3], op.bufs[4],
                op.u0, op.u1, op.u2, op.u3, op.u4, op.u5);
            break;
        case OpKind::RmsNorm:
            encode_rmsnorm_on(enc, op.bufs[0], op.bufs[1], op.bufs[2], op.u0, op.u1, op.f0);
            break;
        case OpKind::ResidualAdd:
            encode_residual_add_on(enc, op.bufs[0], op.bufs[1], op.bufs[2], op.u0);
            break;
        case OpKind::ResidualRmsNorm:
            encode_residual_rmsnorm_on(
                enc, op.bufs[0], op.bufs[1], op.bufs[2], op.bufs[3], op.bufs[4],
                op.u0, op.u1, op.f0);
            break;
    }
}

}  // namespace

extern "C" {

int metal_init(const char* metallib_path) {
    @autoreleasepool {
        if (g_ctx.initialized) return 0;
        g_ctx.device = MTLCreateSystemDefaultDevice();
        if (!g_ctx.device) {
            std::cerr << "[metal_runtime] No Metal GPU device found." << std::endl;
            return -1;
        }
        g_ctx.device_name = [[g_ctx.device name] UTF8String];
        g_ctx.queue = [g_ctx.device newCommandQueue];
        if (!g_ctx.queue) return -2;

        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        g_ctx.library = [g_ctx.device newLibraryWithURL:url error:&err];
        if (!g_ctx.library || err) {
            std::cerr << "[metal_runtime] Failed to load metallib: "
                      << (err ? [[err localizedDescription] UTF8String] : "unknown") << std::endl;
            return -3;
        }

        g_ctx.pso_slc_flush = make_pso(g_ctx.device, g_ctx.library, "slc_flush_kernel");
        g_ctx.pso_stream_copy = make_pso(g_ctx.device, g_ctx.library, "stream_copy_bw_kernel");
        g_ctx.pso_rmsnorm_rope = make_pso(g_ctx.device, g_ctx.library, "rmsnorm_rope_kv_quant_f16");
        g_ctx.pso_gqa_split = make_pso(g_ctx.device, g_ctx.library, "gqa_decode_int8_kv_split_f16");
        g_ctx.pso_gqa_sg_d64_t64 = make_pso(g_ctx.device, g_ctx.library, "gqa_decode_sg_d64_t64_f16");
        g_ctx.pso_gqa_sg_d128_qreg = make_pso(g_ctx.device, g_ctx.library, "gqa_decode_sg_d128_qreg_f16");
        g_ctx.pso_gqa_sg_d192_t32 = make_pso(g_ctx.device, g_ctx.library, "gqa_decode_sg_d192_t32_f16");
        g_ctx.pso_gqa_sg_d256_pipe = make_pso(g_ctx.device, g_ctx.library, "gqa_decode_sg_d256_pipe_f16");
        g_ctx.pso_gqa_reduce = make_pso(g_ctx.device, g_ctx.library, "gqa_decode_reduce_f16");
        g_ctx.pso_w4a16_swiglu = make_pso(g_ctx.device, g_ctx.library, "w4a16_swiglu_gemv_f16");
        g_ctx.pso_w4a16_swiglu_b8 = make_pso(g_ctx.device, g_ctx.library, "w4a16_swiglu_gemm_sg_b8_f16");
        g_ctx.pso_w4a16_swiglu_b8_fast = make_pso(g_ctx.device, g_ctx.library, "w4a16_swiglu_gemm_sg_b8_fast_f16");
        g_ctx.pso_w4a16_swiglu_b16 = make_pso(g_ctx.device, g_ctx.library, "w4a16_swiglu_gemm_sg_b16_f16");
        g_ctx.pso_w4a16_swiglu_b32 = make_pso(g_ctx.device, g_ctx.library, "w4a16_swiglu_gemm_sg_b32_f16");
        g_ctx.pso_w4a16_gemv = make_pso(g_ctx.device, g_ctx.library, "w4a16_gemv_f16");
        g_ctx.pso_w4a16_gemm_b8 = make_pso(g_ctx.device, g_ctx.library, "w4a16_gemm_sg_b8_f16");
        g_ctx.pso_w4a16_gemm_b8_fast = make_pso(g_ctx.device, g_ctx.library, "w4a16_gemm_sg_b8_fast_f16");
        g_ctx.pso_w4a16_gemm_b16 = make_pso(g_ctx.device, g_ctx.library, "w4a16_gemm_sg_b16_f16");
        g_ctx.pso_w4a16_gemm_b32 = make_pso(g_ctx.device, g_ctx.library, "w4a16_gemm_sg_b32_f16");
        g_ctx.pso_rmsnorm = make_pso(g_ctx.device, g_ctx.library, "rmsnorm_f16");
        g_ctx.pso_residual_add = make_pso(g_ctx.device, g_ctx.library, "residual_add_f16");
        g_ctx.pso_residual_rmsnorm = make_pso(g_ctx.device, g_ctx.library, "residual_rmsnorm_f16");

        if (!g_ctx.pso_slc_flush || !g_ctx.pso_stream_copy || !g_ctx.pso_rmsnorm_rope ||
            !g_ctx.pso_gqa_split || !g_ctx.pso_gqa_sg_d64_t64 || !g_ctx.pso_gqa_sg_d128_qreg ||
            !g_ctx.pso_gqa_sg_d192_t32 || !g_ctx.pso_gqa_sg_d256_pipe ||
            !g_ctx.pso_gqa_reduce || !g_ctx.pso_w4a16_swiglu ||
            !g_ctx.pso_w4a16_swiglu_b8 || !g_ctx.pso_w4a16_swiglu_b8_fast ||
            !g_ctx.pso_w4a16_swiglu_b16 || !g_ctx.pso_w4a16_swiglu_b32 ||
            !g_ctx.pso_w4a16_gemv || !g_ctx.pso_w4a16_gemm_b8 || !g_ctx.pso_w4a16_gemm_b8_fast ||
            !g_ctx.pso_w4a16_gemm_b16 || !g_ctx.pso_w4a16_gemm_b32 ||
            !g_ctx.pso_rmsnorm || !g_ctx.pso_residual_add || !g_ctx.pso_residual_rmsnorm) {
            return -4;
        }

        const size_t flush_bytes = 128ull * 1024ull * 1024ull;  // 128 MiB
        g_ctx.flush_buf = [g_ctx.device newBufferWithLength:flush_bytes
                                                    options:MTLResourceStorageModePrivate];
        g_ctx.flush_n_vec4 = static_cast<uint32_t>(flush_bytes / 16ull);
        ensure_gqa_scratch(16ull * 1024ull * 1024ull, 256ull * 1024ull);
        g_ctx.initialized = true;
        return 0;
    }
}

const char* metal_device_name() {
    return g_ctx.initialized ? g_ctx.device_name.c_str() : "UNINITIALIZED";
}

uint64_t metal_recommended_max_working_set_bytes() {
    return g_ctx.initialized ? static_cast<uint64_t>([g_ctx.device recommendedMaxWorkingSetSize]) : 0;
}

void metal_flush_slc(float stamp) {
    if (!g_ctx.initialized) return;
    flush_slc(stamp);
}

// Empirical STREAM copy bandwidth microbenchmark (256 MiB total read+write per iter)
double metal_bench_stream_copy_gb_s(int warmup, int iters) {
    @autoreleasepool {
        if (!g_ctx.initialized) return 0.0;
        const size_t nbytes = 128ull * 1024ull * 1024ull;  // 128 MiB src + 128 MiB dst = 256 MiB
        const uint32_t n_vec4 = static_cast<uint32_t>(nbytes / 16ull);
        id<MTLBuffer> src = [g_ctx.device newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dst = [g_ctx.device newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];

        // Initialize src
        {
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_ctx.pso_slc_flush];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBytes:&n_vec4 length:sizeof(uint32_t) atIndex:1];
            float one = 1.0f;
            [enc setBytes:&one length:sizeof(float) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_vec4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        std::vector<double> times_ms;
        times_ms.reserve(iters);
        for (int i = -warmup; i < iters; ++i) {
            flush_slc(float(i + 10));
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_ctx.pso_stream_copy];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&n_vec4 length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_vec4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (i >= 0) {
                times_ms.push_back(cmdbuf_elapsed_ms(cb, t0, t1));
            }
        }
        std::sort(times_ms.begin(), times_ms.end());
        size_t n = times_ms.size();
        double med_ms = (n == 0) ? 0.0
            : ((n & 1) ? times_ms[n / 2] : 0.5 * (times_ms[n / 2 - 1] + times_ms[n / 2]));
        double total_bytes = double(nbytes) * 2.0;
        return (med_ms > 0.0) ? (total_bytes / (med_ms * 1e6)) : 0.0;
    }
}

// =============================================================================
// Persistent GPU-Resident Buffer Handles (Zero Per-Call Alloc / Memcpy)
// =============================================================================

uint64_t metal_buf_alloc(size_t nbytes, int storage_mode) {
    @autoreleasepool {
        if (!g_ctx.initialized) return 0;
        size_t alloc_bytes = std::max<size_t>(nbytes, 16);
        MTLResourceOptions opts = (storage_mode == 1)
            ? MTLResourceStorageModePrivate
            : MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [g_ctx.device newBufferWithLength:alloc_bytes options:opts];
        if (!buf) return 0;
        if (storage_mode == 0) {
            std::memset([buf contents], 0, alloc_bytes);
        }
        std::lock_guard<std::mutex> lk(g_ctx.mu);
        uint64_t h = g_ctx.next_handle++;
        g_ctx.buffers.emplace(h, PersistentBuffer{buf, nbytes, storage_mode});
        return h;
    }
}

void metal_buf_free(uint64_t handle) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_ctx.mu);
        g_ctx.buffers.erase(handle);
    }
}

size_t metal_buf_size(uint64_t handle) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.buffers.find(handle);
    return (it == g_ctx.buffers.end()) ? 0 : it->second.nbytes;
}

int metal_buf_storage_mode(uint64_t handle) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.buffers.find(handle);
    return (it == g_ctx.buffers.end()) ? -1 : it->second.storage_mode;
}

void* metal_buf_contents(uint64_t handle) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.buffers.find(handle);
    if (it == g_ctx.buffers.end() || it->second.storage_mode != 0) return nullptr;
    return [it->second.buf contents];
}

int metal_buf_upload(uint64_t handle, const void* src, size_t nbytes, size_t dst_offset) {
    @autoreleasepool {
        if (!g_ctx.initialized || (!src && nbytes > 0)) return -1;
        id<MTLBuffer> dst_buf = nil;
        size_t cap = 0;
        int mode = 0;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.buffers.find(handle);
            if (it == g_ctx.buffers.end()) return -2;
            dst_buf = it->second.buf;
            cap = it->second.nbytes;
            mode = it->second.storage_mode;
        }
        if (dst_offset + nbytes > cap) return -3;
        if (nbytes == 0) return 0;

        if (mode == 0) {
            std::memcpy(static_cast<uint8_t*>([dst_buf contents]) + dst_offset, src, nbytes);
            return 0;
        }
        // Private buffer upload via blit staging buffer
        id<MTLBuffer> staging = make_shared_buf(src, nbytes);
        id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:dst_buf destinationOffset:dst_offset size:nbytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return 0;
    }
}

int metal_buf_download(uint64_t handle, void* dst, size_t nbytes, size_t src_offset) {
    @autoreleasepool {
        if (!g_ctx.initialized || (!dst && nbytes > 0)) return -1;
        id<MTLBuffer> src_buf = nil;
        size_t cap = 0;
        int mode = 0;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.buffers.find(handle);
            if (it == g_ctx.buffers.end()) return -2;
            src_buf = it->second.buf;
            cap = it->second.nbytes;
            mode = it->second.storage_mode;
        }
        if (src_offset + nbytes > cap) return -3;
        if (nbytes == 0) return 0;

        if (mode == 0) {
            std::memcpy(dst, static_cast<const uint8_t*>([src_buf contents]) + src_offset, nbytes);
            return 0;
        }
        id<MTLBuffer> staging = make_shared_buf(nullptr, nbytes);
        id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src_buf sourceOffset:src_offset toBuffer:staging destinationOffset:0 size:nbytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(dst, [staging contents], nbytes);
        return 0;
    }
}

int metal_buf_zero(uint64_t handle) {
    @autoreleasepool {
        if (!g_ctx.initialized) return -1;
        id<MTLBuffer> buf = nil;
        size_t nbytes = 0;
        int mode = 0;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.buffers.find(handle);
            if (it == g_ctx.buffers.end()) return -2;
            buf = it->second.buf;
            nbytes = it->second.nbytes;
            mode = it->second.storage_mode;
        }
        if (nbytes == 0) return 0;
        if (mode == 0) {
            std::memset([buf contents], 0, nbytes);
            return 0;
        }
        id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:buf range:NSMakeRange(0, nbytes) value:0];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return 0;
    }
}

// =============================================================================
// Single Command-Buffer Batched Multi-Op Dispatch (Immediate Mode)
// =============================================================================

uint64_t metal_cmd_begin() {
    @autoreleasepool {
        if (!g_ctx.initialized) return 0;
        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        std::lock_guard<std::mutex> lk(g_ctx.mu);
        uint64_t h = g_ctx.next_handle++;
        g_ctx.batches.emplace(h, ActiveCommandBatch{cb, enc, t0});
        return h;
    }
}

int metal_cmd_barrier(uint64_t cmd_handle) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nil;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            enc = it->second.enc;
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return 0;
    }
}

int metal_cmd_encode_k1(
    uint64_t cmd_handle,
    uint64_t hQ, uint64_t hK, uint64_t hV,
    uint64_t hWq, uint64_t hWk,
    uint64_t hCos, uint64_t hSin, uint64_t hPos,
    uint64_t hQout, uint64_t hKc, uint64_t hVc, uint64_t hKs, uint64_t hVs,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D, float eps)
{
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nil;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            enc = it->second.enc;
        }
        id<MTLBuffer> bQ = lookup_buf(hQ), bK = lookup_buf(hK), bV = lookup_buf(hV);
        id<MTLBuffer> bWq = lookup_buf(hWq), bWk = lookup_buf(hWk);
        id<MTLBuffer> bCos = lookup_buf(hCos), bSin = lookup_buf(hSin), bPos = lookup_buf(hPos);
        id<MTLBuffer> bQout = lookup_buf(hQout), bKc = lookup_buf(hKc), bVc = lookup_buf(hVc);
        id<MTLBuffer> bKs = lookup_buf(hKs), bVs = lookup_buf(hVs);
        if (!bQ || !bK || !bV || !bWq || !bWk || !bCos || !bSin || !bPos ||
            !bQout || !bKc || !bVc || !bKs || !bVs) return -2;
        encode_k1_on(enc, bQ, bK, bV, bWq, bWk, bCos, bSin, bPos, bQout, bKc, bVc, bKs, bVs,
                     B, H_q, H_kv, max_seq, D, eps);
        return 0;
    }
}

int metal_cmd_encode_k2(
    uint64_t cmd_handle,
    uint64_t hQ, uint64_t hKc, uint64_t hVc, uint64_t hKs, uint64_t hVs,
    uint64_t hSL, uint64_t hOut,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D,
    uint32_t num_splits, float sm_scale)
{
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nil;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            enc = it->second.enc;
        }
        id<MTLBuffer> bQ = lookup_buf(hQ), bKc = lookup_buf(hKc), bVc = lookup_buf(hVc);
        id<MTLBuffer> bKs = lookup_buf(hKs), bVs = lookup_buf(hVs);
        id<MTLBuffer> bSL = lookup_buf(hSL), bOut = lookup_buf(hOut);
        if (!bQ || !bKc || !bVc || !bKs || !bVs || !bSL || !bOut) return -2;
        encode_k2_on(enc, bQ, bKc, bVc, bKs, bVs, bSL, bOut,
                     B, H_q, H_kv, max_seq, D, num_splits, sm_scale);
        return 0;
    }
}

int metal_cmd_encode_k3(
    uint64_t cmd_handle,
    uint64_t hX,
    uint64_t hWg, uint64_t hSg, uint64_t hZg,
    uint64_t hWu, uint64_t hSu, uint64_t hZu,
    uint64_t hY,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups)
{
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nil;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            enc = it->second.enc;
        }
        id<MTLBuffer> bX = lookup_buf(hX), bY = lookup_buf(hY);
        id<MTLBuffer> bWg = lookup_buf(hWg), bSg = lookup_buf(hSg), bZg = lookup_buf(hZg);
        id<MTLBuffer> bWu = lookup_buf(hWu), bSu = lookup_buf(hSu), bZu = lookup_buf(hZu);
        if (!bX || !bWg || !bSg || !bZg || !bWu || !bSu || !bZu || !bY) return -2;
        encode_k3_on(enc, bX, bWg, bSg, bZg, bWu, bSu, bZu, bY,
                     B, K, N, K_packed, group_size, num_groups);
        return 0;
    }
}

int metal_cmd_encode_w4a16_gemv(
    uint64_t cmd_handle,
    uint64_t hX, uint64_t hW, uint64_t hS, uint64_t hZ, uint64_t hY,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups)
{
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nil;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            enc = it->second.enc;
        }
        id<MTLBuffer> bX = lookup_buf(hX), bW = lookup_buf(hW);
        id<MTLBuffer> bS = lookup_buf(hS), bZ = lookup_buf(hZ), bY = lookup_buf(hY);
        if (!bX || !bW || !bS || !bZ || !bY) return -2;
        encode_w4a16_gemv_on(enc, bX, bW, bS, bZ, bY, B, K, N, K_packed, group_size, num_groups);
        return 0;
    }
}

int metal_cmd_encode_rmsnorm(
    uint64_t cmd_handle,
    uint64_t hX, uint64_t hW, uint64_t hOut,
    uint32_t B, uint32_t D, float eps)
{
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nil;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            enc = it->second.enc;
        }
        id<MTLBuffer> bX = lookup_buf(hX), bW = lookup_buf(hW), bOut = lookup_buf(hOut);
        if (!bX || !bW || !bOut) return -2;
        encode_rmsnorm_on(enc, bX, bW, bOut, B, D, eps);
        return 0;
    }
}

int metal_cmd_encode_residual_add(
    uint64_t cmd_handle,
    uint64_t hA, uint64_t hB, uint64_t hOut, uint32_t n_elems)
{
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nil;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            enc = it->second.enc;
        }
        id<MTLBuffer> bA = lookup_buf(hA), bB = lookup_buf(hB), bOut = lookup_buf(hOut);
        if (!bA || !bB || !bOut) return -2;
        encode_residual_add_on(enc, bA, bB, bOut, n_elems);
        return 0;
    }
}

int metal_cmd_encode_residual_rmsnorm(
    uint64_t cmd_handle,
    uint64_t hX, uint64_t hRes, uint64_t hW, uint64_t hResOut, uint64_t hNormOut,
    uint32_t B, uint32_t D, float eps)
{
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nil;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            enc = it->second.enc;
        }
        id<MTLBuffer> bX = lookup_buf(hX), bRes = lookup_buf(hRes), bW = lookup_buf(hW);
        id<MTLBuffer> bResOut = lookup_buf(hResOut), bNormOut = lookup_buf(hNormOut);
        if (!bX || !bRes || !bW || !bResOut || !bNormOut) return -2;
        encode_residual_rmsnorm_on(enc, bX, bRes, bW, bResOut, bNormOut, B, D, eps);
        return 0;
    }
}

int metal_cmd_commit_and_wait(uint64_t cmd_handle, double* out_gpu_ms, double* out_wall_ms) {
    @autoreleasepool {
        ActiveCommandBatch batch;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return -1;
            batch = std::move(it->second);
            g_ctx.batches.erase(it);
        }
        [batch.enc endEncoding];
        [batch.cb commit];
        [batch.cb waitUntilCompleted];
        auto t1 = std::chrono::steady_clock::now();
        if (out_gpu_ms) *out_gpu_ms = cmdbuf_elapsed_ms(batch.cb, batch.t_begin, t1);
        if (out_wall_ms) *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - batch.t_begin).count();
        return ([batch.cb status] == MTLCommandBufferStatusError) ? -3 : 0;
    }
}

void metal_cmd_discard(uint64_t cmd_handle) {
    @autoreleasepool {
        ActiveCommandBatch batch;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.batches.find(cmd_handle);
            if (it == g_ctx.batches.end()) return;
            batch = std::move(it->second);
            g_ctx.batches.erase(it);
        }
        if (batch.enc) [batch.enc endEncoding];
    }
}

// =============================================================================
// Recorded Command Graph API (Zero Per-Op Python/ctypes/Alloc/Sync Overhead)
// =============================================================================

uint64_t metal_graph_create() {
    if (!g_ctx.initialized) return 0;
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    uint64_t h = g_ctx.next_handle++;
    g_ctx.graphs.emplace(h, RecordedGraph{});
    return h;
}

void metal_graph_destroy(uint64_t graph_handle) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_ctx.mu);
        g_ctx.graphs.erase(graph_handle);
    }
}

void metal_graph_clear(uint64_t graph_handle) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_ctx.mu);
        auto it = g_ctx.graphs.find(graph_handle);
        if (it != g_ctx.graphs.end()) it->second.ops.clear();
    }
}

size_t metal_graph_len(uint64_t graph_handle) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    return (it == g_ctx.graphs.end()) ? 0 : it->second.ops.size();
}

int metal_graph_add_barrier(uint64_t graph_handle) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    if (it == g_ctx.graphs.end()) return -1;
    RecordedOp op;
    op.kind = OpKind::Barrier;
    it->second.ops.push_back(std::move(op));
    return 0;
}

int metal_graph_add_k1(
    uint64_t graph_handle,
    uint64_t hQ, uint64_t hK, uint64_t hV,
    uint64_t hWq, uint64_t hWk,
    uint64_t hCos, uint64_t hSin, uint64_t hPos,
    uint64_t hQout, uint64_t hKc, uint64_t hVc, uint64_t hKs, uint64_t hVs,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D, float eps)
{
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    if (it == g_ctx.graphs.end()) return -1;
    uint64_t hs[13] = {hQ, hK, hV, hWq, hWk, hCos, hSin, hPos, hQout, hKc, hVc, hKs, hVs};
    RecordedOp op;
    op.kind = OpKind::K1_RmsNormRopeKv;
    for (int i = 0; i < 13; ++i) {
        auto bit = g_ctx.buffers.find(hs[i]);
        if (bit == g_ctx.buffers.end()) return -2;
        op.bufs[i] = bit->second.buf;
    }
    op.u0 = B; op.u1 = H_q; op.u2 = H_kv; op.u3 = max_seq; op.u4 = D; op.f0 = eps;
    it->second.ops.push_back(std::move(op));
    return 0;
}

int metal_graph_add_k2(
    uint64_t graph_handle,
    uint64_t hQ, uint64_t hKc, uint64_t hVc, uint64_t hKs, uint64_t hVs,
    uint64_t hSL, uint64_t hOut,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D,
    uint32_t num_splits, float sm_scale)
{
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    if (it == g_ctx.graphs.end()) return -1;
    uint64_t hs[7] = {hQ, hKc, hVc, hKs, hVs, hSL, hOut};
    RecordedOp op;
    op.kind = OpKind::K2_GqaDecode;
    for (int i = 0; i < 7; ++i) {
        auto bit = g_ctx.buffers.find(hs[i]);
        if (bit == g_ctx.buffers.end()) return -2;
        op.bufs[i] = bit->second.buf;
    }
    op.u0 = B; op.u1 = H_q; op.u2 = H_kv; op.u3 = max_seq; op.u4 = D; op.u5 = num_splits; op.f0 = sm_scale;
    it->second.ops.push_back(std::move(op));
    return 0;
}

int metal_graph_add_k3(
    uint64_t graph_handle,
    uint64_t hX,
    uint64_t hWg, uint64_t hSg, uint64_t hZg,
    uint64_t hWu, uint64_t hSu, uint64_t hZu,
    uint64_t hY,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups)
{
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    if (it == g_ctx.graphs.end()) return -1;
    uint64_t hs[8] = {hX, hWg, hSg, hZg, hWu, hSu, hZu, hY};
    RecordedOp op;
    op.kind = OpKind::K3_W4A16SwiGLU;
    for (int i = 0; i < 8; ++i) {
        auto bit = g_ctx.buffers.find(hs[i]);
        if (bit == g_ctx.buffers.end()) return -2;
        op.bufs[i] = bit->second.buf;
    }
    op.u0 = B; op.u1 = K; op.u2 = N; op.u3 = K_packed; op.u4 = group_size; op.u5 = num_groups;
    it->second.ops.push_back(std::move(op));
    return 0;
}

int metal_graph_add_w4a16_gemv(
    uint64_t graph_handle,
    uint64_t hX, uint64_t hW, uint64_t hS, uint64_t hZ, uint64_t hY,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups)
{
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    if (it == g_ctx.graphs.end()) return -1;
    uint64_t hs[5] = {hX, hW, hS, hZ, hY};
    RecordedOp op;
    op.kind = OpKind::W4A16Gemv;
    for (int i = 0; i < 5; ++i) {
        auto bit = g_ctx.buffers.find(hs[i]);
        if (bit == g_ctx.buffers.end()) return -2;
        op.bufs[i] = bit->second.buf;
    }
    op.u0 = B; op.u1 = K; op.u2 = N; op.u3 = K_packed; op.u4 = group_size; op.u5 = num_groups;
    it->second.ops.push_back(std::move(op));
    return 0;
}

int metal_graph_add_rmsnorm(
    uint64_t graph_handle,
    uint64_t hX, uint64_t hW, uint64_t hOut,
    uint32_t B, uint32_t D, float eps)
{
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    if (it == g_ctx.graphs.end()) return -1;
    uint64_t hs[3] = {hX, hW, hOut};
    RecordedOp op;
    op.kind = OpKind::RmsNorm;
    for (int i = 0; i < 3; ++i) {
        auto bit = g_ctx.buffers.find(hs[i]);
        if (bit == g_ctx.buffers.end()) return -2;
        op.bufs[i] = bit->second.buf;
    }
    op.u0 = B; op.u1 = D; op.f0 = eps;
    it->second.ops.push_back(std::move(op));
    return 0;
}

int metal_graph_add_residual_add(
    uint64_t graph_handle,
    uint64_t hA, uint64_t hB, uint64_t hOut, uint32_t n_elems)
{
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    if (it == g_ctx.graphs.end()) return -1;
    uint64_t hs[3] = {hA, hB, hOut};
    RecordedOp op;
    op.kind = OpKind::ResidualAdd;
    for (int i = 0; i < 3; ++i) {
        auto bit = g_ctx.buffers.find(hs[i]);
        if (bit == g_ctx.buffers.end()) return -2;
        op.bufs[i] = bit->second.buf;
    }
    op.u0 = n_elems;
    it->second.ops.push_back(std::move(op));
    return 0;
}

int metal_graph_add_residual_rmsnorm(
    uint64_t graph_handle,
    uint64_t hX, uint64_t hRes, uint64_t hW, uint64_t hResOut, uint64_t hNormOut,
    uint32_t B, uint32_t D, float eps)
{
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto it = g_ctx.graphs.find(graph_handle);
    if (it == g_ctx.graphs.end()) return -1;
    uint64_t hs[5] = {hX, hRes, hW, hResOut, hNormOut};
    RecordedOp op;
    op.kind = OpKind::ResidualRmsNorm;
    for (int i = 0; i < 5; ++i) {
        auto bit = g_ctx.buffers.find(hs[i]);
        if (bit == g_ctx.buffers.end()) return -2;
        op.bufs[i] = bit->second.buf;
    }
    op.u0 = B; op.u1 = D; op.f0 = eps;
    it->second.ops.push_back(std::move(op));
    return 0;
}

int metal_graph_run(
    uint64_t graph_handle,
    int repeat_in_cmdbuf,
    int warmup, int iters, int flush_cache,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_ctx.initialized) return -1;
        std::vector<RecordedOp> ops_copy;
        {
            std::lock_guard<std::mutex> lk(g_ctx.mu);
            auto it = g_ctx.graphs.find(graph_handle);
            if (it == g_ctx.graphs.end()) return -2;
            ops_copy = it->second.ops;
        }
        int reps = std::max(1, repeat_in_cmdbuf);
        int total_runs = (iters > 0) ? (warmup + iters) : 1;

        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < reps; ++r) {
                for (const auto& op : ops_copy) {
                    encode_recorded_op(enc, op);
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();

            if ([cb status] == MTLCommandBufferStatusError) return -3;
            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }
        return 0;
    }
}

// =============================================================================
// Stateless Backward-Compatible Entrypoints (K1, K2, K3, Standalone W4A16 GEMV)
// =============================================================================

int metal_rmsnorm_rope_kv_quant(
    const void* Q, const void* K, const void* V,
    const void* W_q, const void* W_k,
    const void* Cos, const void* Sin,
    const int32_t* Positions,
    void* Q_out,
    int8_t* K_cache, int8_t* V_cache,
    float* K_scale, float* V_scale,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D,
    float eps,
    int warmup, int iters, int flush_cache,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_ctx.initialized) return -1;
        const size_t q_bytes = size_t(B) * H_q * D * 2;
        const size_t kv_bytes = size_t(B) * H_kv * D * 2;
        const size_t w_bytes = size_t(D) * 2;
        const size_t cs_bytes = size_t(max_seq) * (D / 2) * 2;
        const size_t pos_bytes = size_t(B) * sizeof(int32_t);
        const size_t cache_bytes = size_t(B) * H_kv * max_seq * D;
        const size_t scale_bytes = size_t(B) * H_kv * max_seq * sizeof(float);

        const bool use_priv = (iters > 0);
        auto mk_buf = [&](const void* data, size_t nbytes) -> id<MTLBuffer> {
            return use_priv ? make_private_buf_from(data, nbytes) : make_shared_buf(data, nbytes);
        };

        id<MTLBuffer> bQ = mk_buf(Q, q_bytes);
        id<MTLBuffer> bK = mk_buf(K, kv_bytes);
        id<MTLBuffer> bV = mk_buf(V, kv_bytes);
        id<MTLBuffer> bWq = mk_buf(W_q, w_bytes);
        id<MTLBuffer> bWk = mk_buf(W_k, w_bytes);
        id<MTLBuffer> bCos = mk_buf(Cos, cs_bytes);
        id<MTLBuffer> bSin = mk_buf(Sin, cs_bytes);
        id<MTLBuffer> bPos = mk_buf(Positions, pos_bytes);
        id<MTLBuffer> bQout = mk_buf(nullptr, q_bytes);
        id<MTLBuffer> bKc = mk_buf(K_cache, cache_bytes);
        id<MTLBuffer> bVc = mk_buf(V_cache, cache_bytes);
        id<MTLBuffer> bKs = mk_buf(K_scale, scale_bytes);
        id<MTLBuffer> bVs = mk_buf(V_scale, scale_bytes);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_k1_on(enc, bQ, bK, bV, bWq, bWk, bCos, bSin, bPos, bQout, bKc, bVc, bKs, bVs,
                         B, H_q, H_kv, max_seq, D, eps);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();

            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }

        download_buf(bQout, Q_out, q_bytes, use_priv);
        download_buf(bKc, K_cache, cache_bytes, use_priv);
        download_buf(bVc, V_cache, cache_bytes, use_priv);
        download_buf(bKs, K_scale, scale_bytes, use_priv);
        download_buf(bVs, V_scale, scale_bytes, use_priv);
        return 0;
    }
}

int metal_gqa_decode_int8_kv(
    const void* Q,
    const int8_t* K_cache, const int8_t* V_cache,
    const float* K_scale, const float* V_scale,
    const int32_t* SeqLens,
    void* Out,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D,
    uint32_t num_splits, float sm_scale,
    int warmup, int iters, int flush_cache,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_ctx.initialized) return -1;
        const size_t q_bytes = size_t(B) * H_q * D * 2;
        const size_t cache_bytes = size_t(B) * H_kv * max_seq * D;
        const size_t scale_bytes = size_t(B) * H_kv * max_seq * sizeof(float);
        const size_t sl_bytes = size_t(B) * sizeof(int32_t);

        const bool use_priv = (iters > 0);
        auto mk_buf = [&](const void* data, size_t nbytes) -> id<MTLBuffer> {
            return use_priv ? make_private_buf_from(data, nbytes) : make_shared_buf(data, nbytes);
        };

        id<MTLBuffer> bQ = mk_buf(Q, q_bytes);
        id<MTLBuffer> bKc = mk_buf(K_cache, cache_bytes);
        id<MTLBuffer> bVc = mk_buf(V_cache, cache_bytes);
        id<MTLBuffer> bKs = mk_buf(K_scale, scale_bytes);
        id<MTLBuffer> bVs = mk_buf(V_scale, scale_bytes);
        id<MTLBuffer> bSL = mk_buf(SeqLens, sl_bytes);
        id<MTLBuffer> bOut = mk_buf(nullptr, q_bytes);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_k2_on(enc, bQ, bKc, bVc, bKs, bVs, bSL, bOut,
                         B, H_q, H_kv, max_seq, D, num_splits, sm_scale);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();

            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }

        download_buf(bOut, Out, q_bytes, use_priv);
        return 0;
    }
}

int metal_w4a16_swiglu_gemv(
    const void* X,
    const uint32_t* W_gate_q, const void* S_gate, const void* Z_gate,
    const uint32_t* W_up_q, const void* S_up, const void* Z_up,
    void* Y,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups,
    int warmup, int iters, int flush_cache,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_ctx.initialized) return -1;
        const size_t x_bytes = size_t(B) * K * 2;
        const size_t w_bytes = size_t(N) * K_packed * sizeof(uint32_t);
        const size_t g_bytes = size_t(N) * num_groups * 2;
        const size_t y_bytes = size_t(B) * N * 2;

        const bool use_priv = (iters > 0);
        auto mk_buf = [&](const void* data, size_t nbytes) -> id<MTLBuffer> {
            return use_priv ? make_private_buf_from(data, nbytes) : make_shared_buf(data, nbytes);
        };

        id<MTLBuffer> bX = mk_buf(X, x_bytes);
        id<MTLBuffer> bWg = mk_buf(W_gate_q, w_bytes);
        id<MTLBuffer> bSg = mk_buf(S_gate, g_bytes);
        id<MTLBuffer> bZg = mk_buf(Z_gate, g_bytes);
        id<MTLBuffer> bWu = mk_buf(W_up_q, w_bytes);
        id<MTLBuffer> bSu = mk_buf(S_up, g_bytes);
        id<MTLBuffer> bZu = mk_buf(Z_up, g_bytes);
        id<MTLBuffer> bY = mk_buf(nullptr, y_bytes);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_k3_on(enc, bX, bWg, bSg, bZg, bWu, bSu, bZu, bY,
                         B, K, N, K_packed, group_size, num_groups);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();

            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }

        download_buf(bY, Y, y_bytes, use_priv);
        return 0;
    }
}

int metal_w4a16_gemv(
    const void* X,
    const uint32_t* W_q, const void* S, const void* Z,
    void* Y,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups,
    int warmup, int iters, int flush_cache,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_ctx.initialized) return -1;
        const size_t x_bytes = size_t(B) * K * 2;
        const size_t w_bytes = size_t(N) * K_packed * sizeof(uint32_t);
        const size_t g_bytes = size_t(N) * num_groups * 2;
        const size_t y_bytes = size_t(B) * N * 2;

        const bool use_priv = (iters > 0);
        auto mk_buf = [&](const void* data, size_t nbytes) -> id<MTLBuffer> {
            return use_priv ? make_private_buf_from(data, nbytes) : make_shared_buf(data, nbytes);
        };

        id<MTLBuffer> bX = mk_buf(X, x_bytes);
        id<MTLBuffer> bW = mk_buf(W_q, w_bytes);
        id<MTLBuffer> bS = mk_buf(S, g_bytes);
        id<MTLBuffer> bZ = mk_buf(Z, g_bytes);
        id<MTLBuffer> bY = mk_buf(nullptr, y_bytes);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_w4a16_gemv_on(enc, bX, bW, bS, bZ, bY, B, K, N, K_packed, group_size, num_groups);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();

            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }

        download_buf(bY, Y, y_bytes, use_priv);
        return 0;
    }
}

}  // extern "C"
