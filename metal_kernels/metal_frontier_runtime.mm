// Objective-C++ persistent GPU-resident Metal 3.1 runtime for 2025/2026 Frontier
// LLM Decode Kernels (MLA, INT4/FP8-E4M3 KV, PagedAttention, MXFP4 & W4A16 GEMV).
//
// Key design features:
// - Persistent GPU-resident MTLBuffer handles (Shared or Private) allocated ONCE
//   via frontier_buf_alloc / upload / download / free -> ZERO per-call alloc or memcpy!
// - Persistent Split-KV scratch pool (Mid_O, Mid_LSE) grown lazily outside timed loops.
// - Hardware GPUStartTime/GPUEndTime timestamps + synchronized wall time.
// - 128 MiB System-Level Cache (SLC) flush (> 2.6x M4 Max 48 MiB SLC) between cold iters.
// - Multi-op single-MTLCommandBuffer batched dispatch helper for E2E decode loops.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct MlaDecodeParams {
    uint32_t B;
    uint32_t H;
    uint32_t max_seq;
    uint32_t d_c;
    uint32_t d_rope;
    uint32_t num_splits;
    uint32_t h_tile;
    uint32_t num_h_tiles;
    float sm_scale;
};

struct SplitReduceParams {
    uint32_t B;
    uint32_t H_q;
    uint32_t D;
    uint32_t num_splits;
};

struct GqaFrontierParams {
    uint32_t B;
    uint32_t H_q;
    uint32_t H_kv;
    uint32_t max_seq;
    uint32_t D;
    uint32_t D_packed;
    uint32_t num_splits;
    uint32_t g_tile;
    uint32_t num_g_tiles;
    uint32_t block_size;
    uint32_t max_blocks;
    float sm_scale;
};

struct MxFp4GemvParams {
    uint32_t B;
    uint32_t K;
    uint32_t N;
    uint32_t K_packed;
    uint32_t num_blocks;
};

struct W4A16FrontierParams {
    uint32_t B;
    uint32_t K;
    uint32_t N;
    uint32_t K_packed;
    uint32_t group_size;
    uint32_t num_groups;
};

struct BufferRecord {
    id<MTLBuffer> buf = nil;
    size_t nbytes = 0;
    int storage_mode = 0;  // 0 = Shared, 1 = Private
};

struct FrontierMetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLComputePipelineState> pso_slc_flush = nil;
    id<MTLComputePipelineState> pso_stream_copy = nil;
    id<MTLComputePipelineState> pso_verify_fp8 = nil;
    id<MTLComputePipelineState> pso_verify_mxfp4 = nil;

    id<MTLComputePipelineState> pso_mla_fast = nil;
    id<MTLComputePipelineState> pso_mla_split = nil;
    id<MTLComputePipelineState> pso_split_reduce = nil;
    id<MTLComputePipelineState> pso_gqa_int4 = nil;
    id<MTLComputePipelineState> pso_gqa_fp8 = nil;
    id<MTLComputePipelineState> pso_paged_fp16 = nil;
    id<MTLComputePipelineState> pso_paged_int8 = nil;
    id<MTLComputePipelineState> pso_mxfp4_b1 = nil;
    id<MTLComputePipelineState> pso_mxfp4_batched = nil;
    id<MTLComputePipelineState> pso_w4a16_b1 = nil;
    id<MTLComputePipelineState> pso_w4a16_batched = nil;

    // 128 MiB SLC flush buffer (> 2.6x M4 Max 48 MiB SLC)
    id<MTLBuffer> flush_buf = nil;
    uint32_t flush_n_vec4 = 0;

    // Persistent Split-KV scratch pool (zero per-call alloc!)
    id<MTLBuffer> scratch_mid_o = nil;
    size_t scratch_mid_o_bytes = 0;
    id<MTLBuffer> scratch_mid_lse = nil;
    size_t scratch_mid_lse_bytes = 0;

    // Persistent GPU-resident buffer handle registry
    std::unordered_map<uint64_t, BufferRecord> buffers;
    uint64_t next_handle = 1;

    std::string device_name;
    bool initialized = false;
};

FrontierMetalContext g_fctx;

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSString* ns_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
    if (!fn) {
        std::cerr << "[metal_frontier] Missing shader function: " << name << std::endl;
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso || err) {
        std::cerr << "[metal_frontier] Pipeline error for " << name << ": "
                  << (err ? [[err localizedDescription] UTF8String] : "unknown") << std::endl;
        return nil;
    }
    return pso;
}

id<MTLBuffer> lookup_buf(uint64_t handle) {
    auto it = g_fctx.buffers.find(handle);
    if (it == g_fctx.buffers.end()) return nil;
    return it->second.buf;
}

void ensure_split_scratch(size_t mid_o_bytes, size_t mid_lse_bytes) {
    size_t need_o = std::max<size_t>(mid_o_bytes, 64);
    size_t need_lse = std::max<size_t>(mid_lse_bytes, 64);
    if (!g_fctx.scratch_mid_o || g_fctx.scratch_mid_o_bytes < need_o) {
        g_fctx.scratch_mid_o = [g_fctx.device newBufferWithLength:need_o
                                                          options:MTLResourceStorageModePrivate];
        g_fctx.scratch_mid_o_bytes = need_o;
    }
    if (!g_fctx.scratch_mid_lse || g_fctx.scratch_mid_lse_bytes < need_lse) {
        g_fctx.scratch_mid_lse = [g_fctx.device newBufferWithLength:need_lse
                                                            options:MTLResourceStorageModePrivate];
        g_fctx.scratch_mid_lse_bytes = need_lse;
    }
}

void flush_slc(float stamp) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_fctx.pso_slc_flush];
        [enc setBuffer:g_fctx.flush_buf offset:0 atIndex:0];
        [enc setBytes:&g_fctx.flush_n_vec4 length:sizeof(uint32_t) atIndex:1];
        [enc setBytes:&stamp length:sizeof(float) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(g_fctx.flush_n_vec4, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

uint32_t auto_gqa_splits(uint32_t B, uint32_t H_kv, uint32_t num_g_tiles, uint32_t max_seq) {
    uint32_t base_tgs = B * H_kv * num_g_tiles;
    if (max_seq >= 256u && base_tgs < 320u) {
        uint32_t target = (320u + base_tgs - 1u) / base_tgs;
        uint32_t max_useful = std::max<uint32_t>(1u, max_seq / 64u);
        return std::min<uint32_t>({target, max_useful, 64u});
    }
    return 1u;
}

uint32_t auto_mla_splits(uint32_t B, uint32_t num_h_tiles, uint32_t max_seq) {
    uint32_t base_tgs = B * num_h_tiles;
    if (max_seq >= 256u && base_tgs < 160u) {
        uint32_t target = (160u + base_tgs - 1u) / base_tgs;
        uint32_t max_useful = std::max<uint32_t>(1u, max_seq / 128u);
        return std::min<uint32_t>({target, max_useful, 64u});
    }
    return 1u;
}

}  // namespace

extern "C" {

// =============================================================================
// Initialization & Device Queries
// =============================================================================

int frontier_metal_init(const char* metallib_path) {
    @autoreleasepool {
        if (g_fctx.initialized) return 0;
        g_fctx.device = MTLCreateSystemDefaultDevice();
        if (!g_fctx.device) return -1;
        g_fctx.device_name = [[g_fctx.device name] UTF8String];
        g_fctx.queue = [g_fctx.device newCommandQueue];
        if (!g_fctx.queue) return -2;

        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        g_fctx.library = [g_fctx.device newLibraryWithURL:url error:&err];
        if (!g_fctx.library || err) {
            std::cerr << "[metal_frontier] Failed to load metallib: "
                      << (err ? [[err localizedDescription] UTF8String] : "unknown") << std::endl;
            return -3;
        }

        g_fctx.pso_slc_flush     = make_pso(g_fctx.device, g_fctx.library, "frontier_slc_flush_kernel");
        g_fctx.pso_stream_copy   = make_pso(g_fctx.device, g_fctx.library, "frontier_stream_copy_kernel");
        g_fctx.pso_verify_fp8    = make_pso(g_fctx.device, g_fctx.library, "frontier_verify_fp8_e4m3_lut");
        g_fctx.pso_verify_mxfp4  = make_pso(g_fctx.device, g_fctx.library, "frontier_verify_mxfp4_codec");
        g_fctx.pso_mla_fast      = make_pso(g_fctx.device, g_fctx.library, "mla_absorbed_decode_fast_f16");
        g_fctx.pso_mla_split     = make_pso(g_fctx.device, g_fctx.library, "mla_absorbed_decode_split_f16");
        g_fctx.pso_split_reduce  = make_pso(g_fctx.device, g_fctx.library, "frontier_split_lse_reduce_f16");
        g_fctx.pso_gqa_int4      = make_pso(g_fctx.device, g_fctx.library, "gqa_decode_int4_kv_split_f16");
        g_fctx.pso_gqa_fp8       = make_pso(g_fctx.device, g_fctx.library, "gqa_decode_fp8_e4m3_kv_split_f16");
        g_fctx.pso_paged_fp16    = make_pso(g_fctx.device, g_fctx.library, "paged_gqa_decode_fp16_split_f16");
        g_fctx.pso_paged_int8    = make_pso(g_fctx.device, g_fctx.library, "paged_gqa_decode_int8_split_f16");
        g_fctx.pso_mxfp4_b1      = make_pso(g_fctx.device, g_fctx.library, "mxfp4_gemv_b1_f16");
        g_fctx.pso_mxfp4_batched = make_pso(g_fctx.device, g_fctx.library, "mxfp4_gemv_batched_f16");
        g_fctx.pso_w4a16_b1      = make_pso(g_fctx.device, g_fctx.library, "w4a16_frontier_gemv_b1_f16");
        g_fctx.pso_w4a16_batched = make_pso(g_fctx.device, g_fctx.library, "w4a16_frontier_gemv_batched_f16");

        if (!g_fctx.pso_slc_flush || !g_fctx.pso_stream_copy || !g_fctx.pso_verify_fp8 ||
            !g_fctx.pso_verify_mxfp4 || !g_fctx.pso_mla_fast || !g_fctx.pso_mla_split || !g_fctx.pso_split_reduce ||
            !g_fctx.pso_gqa_int4 || !g_fctx.pso_gqa_fp8 || !g_fctx.pso_paged_fp16 ||
            !g_fctx.pso_paged_int8 || !g_fctx.pso_mxfp4_b1 || !g_fctx.pso_mxfp4_batched ||
            !g_fctx.pso_w4a16_b1 || !g_fctx.pso_w4a16_batched) {
            return -4;
        }

        const size_t flush_bytes = 128ull * 1024ull * 1024ull;
        g_fctx.flush_buf = [g_fctx.device newBufferWithLength:flush_bytes
                                                      options:MTLResourceStorageModePrivate];
        g_fctx.flush_n_vec4 = static_cast<uint32_t>(flush_bytes / 16ull);
        ensure_split_scratch(1024, 1024);
        g_fctx.initialized = true;
        return 0;
    }
}

const char* frontier_metal_device_name() {
    return g_fctx.initialized ? g_fctx.device_name.c_str() : "UNINITIALIZED";
}

uint64_t frontier_metal_recommended_max_working_set_bytes() {
    return g_fctx.initialized ? static_cast<uint64_t>([g_fctx.device recommendedMaxWorkingSetSize]) : 0;
}

double frontier_bench_stream_copy_gb_s(int warmup, int iters) {
    @autoreleasepool {
        if (!g_fctx.initialized) return 0.0;
        const size_t nbytes = 128ull * 1024ull * 1024ull;  // 128 MiB src + 128 MiB dst = 256 MiB
        const uint32_t n_vec4 = static_cast<uint32_t>(nbytes / 16ull);
        id<MTLBuffer> src = [g_fctx.device newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dst = [g_fctx.device newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];

        {
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_fctx.pso_slc_flush];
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
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_fctx.pso_stream_copy];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&n_vec4 length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_vec4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (i >= 0) times_ms.push_back(cmdbuf_elapsed_ms(cb, t0, t1));
        }
        std::sort(times_ms.begin(), times_ms.end());
        double med_ms = times_ms[times_ms.size() / 2];
        double total_bytes = double(nbytes) * 2.0;
        return (med_ms > 0.0) ? (total_bytes / (med_ms * 1e6)) : 0.0;
    }
}

// =============================================================================
// Persistent GPU-Resident Buffer Management API
// =============================================================================

uint64_t frontier_buf_alloc(size_t nbytes, int storage_mode) {
    @autoreleasepool {
        if (!g_fctx.initialized) return 0;
        size_t alloc_bytes = std::max<size_t>(nbytes, 16);
        MTLResourceOptions opts = (storage_mode == 1)
            ? MTLResourceStorageModePrivate
            : MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [g_fctx.device newBufferWithLength:alloc_bytes options:opts];
        if (!buf) return 0;
        if (storage_mode == 0) {
            std::memset([buf contents], 0, alloc_bytes);
        }
        uint64_t h = g_fctx.next_handle++;
        g_fctx.buffers[h] = BufferRecord{buf, alloc_bytes, storage_mode};
        return h;
    }
}

int frontier_buf_upload(uint64_t handle, const void* src, size_t nbytes, size_t offset) {
    @autoreleasepool {
        auto it = g_fctx.buffers.find(handle);
        if (it == g_fctx.buffers.end() || !src) return -1;
        if (offset + nbytes > it->second.nbytes) return -2;
        if (nbytes == 0) return 0;

        if (it->second.storage_mode == 0) {
            std::memcpy(static_cast<uint8_t*>([it->second.buf contents]) + offset, src, nbytes);
            return 0;
        }
        // Private GPU buffer: one-time blit staging transfer
        id<MTLBuffer> stage = [g_fctx.device newBufferWithLength:nbytes
                                                         options:MTLResourceStorageModeShared];
        std::memcpy([stage contents], src, nbytes);
        id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stage sourceOffset:0 toBuffer:it->second.buf destinationOffset:offset size:nbytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return 0;
    }
}

int frontier_buf_download(uint64_t handle, void* dst, size_t nbytes, size_t offset) {
    @autoreleasepool {
        auto it = g_fctx.buffers.find(handle);
        if (it == g_fctx.buffers.end() || !dst) return -1;
        if (offset + nbytes > it->second.nbytes) return -2;
        if (nbytes == 0) return 0;

        if (it->second.storage_mode == 0) {
            std::memcpy(dst, static_cast<const uint8_t*>([it->second.buf contents]) + offset, nbytes);
            return 0;
        }
        id<MTLBuffer> stage = [g_fctx.device newBufferWithLength:nbytes
                                                         options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:it->second.buf sourceOffset:offset toBuffer:stage destinationOffset:0 size:nbytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(dst, [stage contents], nbytes);
        return 0;
    }
}

void frontier_buf_free(uint64_t handle) {
    @autoreleasepool {
        g_fctx.buffers.erase(handle);
    }
}

// =============================================================================
// Bit-Exact Codec Verification Dispatchers (OCP FP8-E4M3 & OCP MXFP4)
// =============================================================================

int frontier_verify_fp8_e4m3(const uint8_t* codes, float* out_f32, uint32_t count) {
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bIn = [g_fctx.device newBufferWithLength:std::max<size_t>(count, 16)
                                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [g_fctx.device newBufferWithLength:std::max<size_t>(count * sizeof(float), 16)
                                                        options:MTLResourceStorageModeShared];
        std::memcpy([bIn contents], codes, count);
        id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_fctx.pso_verify_fp8];
        [enc setBuffer:bIn offset:0 atIndex:0];
        [enc setBuffer:bOut offset:0 atIndex:1];
        [enc setBytes:&count length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(count, 256u), 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(out_f32, [bOut contents], count * sizeof(float));
        return 0;
    }
}

int frontier_verify_mxfp4(const uint8_t* fp4_codes, const uint8_t* e8m0_scales, float* out_f32, uint32_t count) {
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bF = [g_fctx.device newBufferWithLength:std::max<size_t>(count, 16)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bE = [g_fctx.device newBufferWithLength:std::max<size_t>(count, 16)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [g_fctx.device newBufferWithLength:std::max<size_t>(count * sizeof(float), 16)
                                                        options:MTLResourceStorageModeShared];
        std::memcpy([bF contents], fp4_codes, count);
        std::memcpy([bE contents], e8m0_scales, count);
        id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_fctx.pso_verify_mxfp4];
        [enc setBuffer:bF offset:0 atIndex:0];
        [enc setBuffer:bE offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBytes:&count length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(count, 256u), 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(out_f32, [bOut contents], count * sizeof(float));
        return 0;
    }
}

// =============================================================================
// (a) Persistent-Buffer DeepSeek MLA Absorbed Decode Dispatch
// =============================================================================

int frontier_mla_absorbed_decode_persistent(
    uint64_t hQ_nope, uint64_t hQ_rope,
    uint64_t hC_kv, uint64_t hK_rope,
    uint64_t hSeqLens, uint64_t hOut,
    uint32_t B, uint32_t H, uint32_t max_seq, uint32_t d_c, uint32_t d_rope,
    uint32_t num_splits, float sm_scale,
    int warmup, int iters, int flush_cache, int ops_per_cb,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bQn = lookup_buf(hQ_nope);
        id<MTLBuffer> bQr = lookup_buf(hQ_rope);
        id<MTLBuffer> bCk = lookup_buf(hC_kv);
        id<MTLBuffer> bKr = lookup_buf(hK_rope);
        id<MTLBuffer> bSL = lookup_buf(hSeqLens);
        id<MTLBuffer> bOut = lookup_buf(hOut);
        if (!bQn || !bQr || !bCk || !bKr || !bSL || !bOut) return -2;

        const uint32_t h_tile = 16u;
        const uint32_t num_h_tiles = (H + h_tile - 1u) / h_tile;
        if (num_splits == 0u) {
            num_splits = auto_mla_splits(B, num_h_tiles, max_seq);
        }
        if (num_splits > 1u) {
            ensure_split_scratch(
                size_t(B) * H * num_splits * d_c * sizeof(float),
                size_t(B) * H * num_splits * sizeof(float));
        }

        MlaDecodeParams params{B, H, max_seq, d_c, d_rope, num_splits, h_tile, num_h_tiles, sm_scale};
        SplitReduceParams rparams{B, H, d_c, num_splits};
        MTLSize split_tgs = MTLSizeMake(num_splits, num_h_tiles, B);
        MTLSize split_tg = MTLSizeMake(256, 1, 1);
        MTLSize red_tgs = MTLSizeMake(H, B, 1);
        MTLSize red_tg = MTLSizeMake(128, 1, 1);
        const int repeats = std::max(1, ops_per_cb);

        const bool use_fast_mla = ((H % 16u) == 0u) && ((d_c % 32u) == 0u) && ((d_rope % 8u) == 0u) && (d_c <= 512u);
        id<MTLComputePipelineState> pso_mla = use_fast_mla ? g_fctx.pso_mla_fast : g_fctx.pso_mla_split;

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) flush_slc(float(i));
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < repeats; ++r) {
                [enc setComputePipelineState:pso_mla];
                [enc setBuffer:bQn offset:0 atIndex:0];
                [enc setBuffer:bQr offset:0 atIndex:1];
                [enc setBuffer:bCk offset:0 atIndex:2];
                [enc setBuffer:bKr offset:0 atIndex:3];
                [enc setBuffer:bSL offset:0 atIndex:4];
                [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:5];
                [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:6];
                [enc setBuffer:bOut offset:0 atIndex:7];
                [enc setBytes:&params length:sizeof(params) atIndex:8];
                [enc dispatchThreadgroups:split_tgs threadsPerThreadgroup:split_tg];
                if (num_splits > 1u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:g_fctx.pso_split_reduce];
                    [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:0];
                    [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:1];
                    [enc setBuffer:bOut offset:0 atIndex:2];
                    [enc setBytes:&rparams length:sizeof(rparams) atIndex:3];
                    [enc dispatchThreadgroups:red_tgs threadsPerThreadgroup:red_tg];
                }
                if (r + 1 < repeats) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1) / double(repeats);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(repeats);
            }
        }
        return 0;
    }
}

// =============================================================================
// (b1) Persistent-Buffer INT4 KV-Cache GQA Decode Dispatch
// =============================================================================

int frontier_gqa_decode_int4_kv_persistent(
    uint64_t hQ, uint64_t hK_packed, uint64_t hV_packed,
    uint64_t hK_scale, uint64_t hK_zero,
    uint64_t hV_scale, uint64_t hV_zero,
    uint64_t hSeqLens, uint64_t hOut,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D,
    uint32_t num_splits, float sm_scale,
    int warmup, int iters, int flush_cache, int ops_per_cb,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bQ = lookup_buf(hQ);
        id<MTLBuffer> bKp = lookup_buf(hK_packed);
        id<MTLBuffer> bVp = lookup_buf(hV_packed);
        id<MTLBuffer> bKs = lookup_buf(hK_scale);
        id<MTLBuffer> bKz = lookup_buf(hK_zero);
        id<MTLBuffer> bVs = lookup_buf(hV_scale);
        id<MTLBuffer> bVz = lookup_buf(hV_zero);
        id<MTLBuffer> bSL = lookup_buf(hSeqLens);
        id<MTLBuffer> bOut = lookup_buf(hOut);
        if (!bQ || !bKp || !bVp || !bKs || !bKz || !bVs || !bVz || !bSL || !bOut) return -2;

        const uint32_t group = H_q / H_kv;
        const uint32_t g_tile = std::min<uint32_t>(group, 8u);
        const uint32_t num_g_tiles = (group + g_tile - 1u) / g_tile;
        const uint32_t d_packed = (D + 7u) / 8u;
        if (num_splits == 0u) {
            num_splits = auto_gqa_splits(B, H_kv, num_g_tiles, max_seq);
        }
        if (num_splits > 1u) {
            ensure_split_scratch(
                size_t(B) * H_q * num_splits * D * sizeof(float),
                size_t(B) * H_q * num_splits * sizeof(float));
        }

        GqaFrontierParams params{B, H_q, H_kv, max_seq, D, d_packed, num_splits, g_tile, num_g_tiles, 0u, 0u, sm_scale};
        SplitReduceParams rparams{B, H_q, D, num_splits};
        MTLSize split_tgs = MTLSizeMake(num_splits, H_kv * num_g_tiles, B);
        MTLSize red_tgs = MTLSizeMake(H_q, B, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        const int repeats = std::max(1, ops_per_cb);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) flush_slc(float(i));
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < repeats; ++r) {
                [enc setComputePipelineState:g_fctx.pso_gqa_int4];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bKp offset:0 atIndex:1];
                [enc setBuffer:bVp offset:0 atIndex:2];
                [enc setBuffer:bKs offset:0 atIndex:3];
                [enc setBuffer:bKz offset:0 atIndex:4];
                [enc setBuffer:bVs offset:0 atIndex:5];
                [enc setBuffer:bVz offset:0 atIndex:6];
                [enc setBuffer:bSL offset:0 atIndex:7];
                [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:8];
                [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:9];
                [enc setBuffer:bOut offset:0 atIndex:10];
                [enc setBytes:&params length:sizeof(params) atIndex:11];
                [enc dispatchThreadgroups:split_tgs threadsPerThreadgroup:tg];
                if (num_splits > 1u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:g_fctx.pso_split_reduce];
                    [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:0];
                    [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:1];
                    [enc setBuffer:bOut offset:0 atIndex:2];
                    [enc setBytes:&rparams length:sizeof(rparams) atIndex:3];
                    [enc dispatchThreadgroups:red_tgs threadsPerThreadgroup:tg];
                }
                if (r + 1 < repeats) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1) / double(repeats);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(repeats);
            }
        }
        return 0;
    }
}

// =============================================================================
// (b2) Persistent-Buffer OCP FP8-E4M3 KV-Cache GQA Decode Dispatch
// =============================================================================

int frontier_gqa_decode_fp8_e4m3_kv_persistent(
    uint64_t hQ, uint64_t hK_fp8, uint64_t hV_fp8,
    uint64_t hK_scale, uint64_t hV_scale,
    uint64_t hSeqLens, uint64_t hOut,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t max_seq, uint32_t D,
    uint32_t num_splits, float sm_scale,
    int warmup, int iters, int flush_cache, int ops_per_cb,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bQ = lookup_buf(hQ);
        id<MTLBuffer> bKf = lookup_buf(hK_fp8);
        id<MTLBuffer> bVf = lookup_buf(hV_fp8);
        id<MTLBuffer> bKs = lookup_buf(hK_scale);
        id<MTLBuffer> bVs = lookup_buf(hV_scale);
        id<MTLBuffer> bSL = lookup_buf(hSeqLens);
        id<MTLBuffer> bOut = lookup_buf(hOut);
        if (!bQ || !bKf || !bVf || !bKs || !bVs || !bSL || !bOut) return -2;

        const uint32_t group = H_q / H_kv;
        const uint32_t g_tile = std::min<uint32_t>(group, 8u);
        const uint32_t num_g_tiles = (group + g_tile - 1u) / g_tile;
        if (num_splits == 0u) {
            num_splits = auto_gqa_splits(B, H_kv, num_g_tiles, max_seq);
        }
        if (num_splits > 1u) {
            ensure_split_scratch(
                size_t(B) * H_q * num_splits * D * sizeof(float),
                size_t(B) * H_q * num_splits * sizeof(float));
        }

        GqaFrontierParams params{B, H_q, H_kv, max_seq, D, 0u, num_splits, g_tile, num_g_tiles, 0u, 0u, sm_scale};
        SplitReduceParams rparams{B, H_q, D, num_splits};
        MTLSize split_tgs = MTLSizeMake(num_splits, H_kv * num_g_tiles, B);
        MTLSize red_tgs = MTLSizeMake(H_q, B, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        const int repeats = std::max(1, ops_per_cb);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) flush_slc(float(i));
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < repeats; ++r) {
                [enc setComputePipelineState:g_fctx.pso_gqa_fp8];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bKf offset:0 atIndex:1];
                [enc setBuffer:bVf offset:0 atIndex:2];
                [enc setBuffer:bKs offset:0 atIndex:3];
                [enc setBuffer:bVs offset:0 atIndex:4];
                [enc setBuffer:bSL offset:0 atIndex:5];
                [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:6];
                [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:7];
                [enc setBuffer:bOut offset:0 atIndex:8];
                [enc setBytes:&params length:sizeof(params) atIndex:9];
                [enc dispatchThreadgroups:split_tgs threadsPerThreadgroup:tg];
                if (num_splits > 1u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:g_fctx.pso_split_reduce];
                    [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:0];
                    [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:1];
                    [enc setBuffer:bOut offset:0 atIndex:2];
                    [enc setBytes:&rparams length:sizeof(rparams) atIndex:3];
                    [enc dispatchThreadgroups:red_tgs threadsPerThreadgroup:tg];
                }
                if (r + 1 < repeats) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1) / double(repeats);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(repeats);
            }
        }
        return 0;
    }
}

// =============================================================================
// (c1) Persistent-Buffer PagedAttention Decode Dispatch (FP16 & INT8)
// =============================================================================

int frontier_paged_gqa_decode_fp16_persistent(
    uint64_t hQ, uint64_t hK_pool, uint64_t hV_pool,
    uint64_t hBlockTables, uint64_t hContextLens, uint64_t hOut,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t D,
    uint32_t block_size, uint32_t max_blocks, uint32_t max_ctx_len,
    uint32_t num_splits, float sm_scale,
    int warmup, int iters, int flush_cache, int ops_per_cb,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bQ = lookup_buf(hQ);
        id<MTLBuffer> bKp = lookup_buf(hK_pool);
        id<MTLBuffer> bVp = lookup_buf(hV_pool);
        id<MTLBuffer> bBT = lookup_buf(hBlockTables);
        id<MTLBuffer> bCL = lookup_buf(hContextLens);
        id<MTLBuffer> bOut = lookup_buf(hOut);
        if (!bQ || !bKp || !bVp || !bBT || !bCL || !bOut) return -2;

        const uint32_t group = H_q / H_kv;
        const uint32_t g_tile = std::min<uint32_t>(group, 8u);
        const uint32_t num_g_tiles = (group + g_tile - 1u) / g_tile;
        if (num_splits == 0u) {
            num_splits = auto_gqa_splits(B, H_kv, num_g_tiles, max_ctx_len);
        }
        if (num_splits > 1u) {
            ensure_split_scratch(
                size_t(B) * H_q * num_splits * D * sizeof(float),
                size_t(B) * H_q * num_splits * sizeof(float));
        }

        GqaFrontierParams params{B, H_q, H_kv, max_ctx_len, D, 0u, num_splits, g_tile, num_g_tiles, block_size, max_blocks, sm_scale};
        SplitReduceParams rparams{B, H_q, D, num_splits};
        MTLSize split_tgs = MTLSizeMake(num_splits, H_kv * num_g_tiles, B);
        MTLSize red_tgs = MTLSizeMake(H_q, B, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        const int repeats = std::max(1, ops_per_cb);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) flush_slc(float(i));
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < repeats; ++r) {
                [enc setComputePipelineState:g_fctx.pso_paged_fp16];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bKp offset:0 atIndex:1];
                [enc setBuffer:bVp offset:0 atIndex:2];
                [enc setBuffer:bBT offset:0 atIndex:3];
                [enc setBuffer:bCL offset:0 atIndex:4];
                [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:5];
                [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:6];
                [enc setBuffer:bOut offset:0 atIndex:7];
                [enc setBytes:&params length:sizeof(params) atIndex:8];
                [enc dispatchThreadgroups:split_tgs threadsPerThreadgroup:tg];
                if (num_splits > 1u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:g_fctx.pso_split_reduce];
                    [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:0];
                    [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:1];
                    [enc setBuffer:bOut offset:0 atIndex:2];
                    [enc setBytes:&rparams length:sizeof(rparams) atIndex:3];
                    [enc dispatchThreadgroups:red_tgs threadsPerThreadgroup:tg];
                }
                if (r + 1 < repeats) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1) / double(repeats);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(repeats);
            }
        }
        return 0;
    }
}

int frontier_paged_gqa_decode_int8_persistent(
    uint64_t hQ, uint64_t hK_pool, uint64_t hV_pool,
    uint64_t hKs_pool, uint64_t hVs_pool,
    uint64_t hBlockTables, uint64_t hContextLens, uint64_t hOut,
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t D,
    uint32_t block_size, uint32_t max_blocks, uint32_t max_ctx_len,
    uint32_t num_splits, float sm_scale,
    int warmup, int iters, int flush_cache, int ops_per_cb,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bQ = lookup_buf(hQ);
        id<MTLBuffer> bKp = lookup_buf(hK_pool);
        id<MTLBuffer> bVp = lookup_buf(hV_pool);
        id<MTLBuffer> bKs = lookup_buf(hKs_pool);
        id<MTLBuffer> bVs = lookup_buf(hVs_pool);
        id<MTLBuffer> bBT = lookup_buf(hBlockTables);
        id<MTLBuffer> bCL = lookup_buf(hContextLens);
        id<MTLBuffer> bOut = lookup_buf(hOut);
        if (!bQ || !bKp || !bVp || !bKs || !bVs || !bBT || !bCL || !bOut) return -2;

        const uint32_t group = H_q / H_kv;
        const uint32_t g_tile = std::min<uint32_t>(group, 8u);
        const uint32_t num_g_tiles = (group + g_tile - 1u) / g_tile;
        if (num_splits == 0u) {
            num_splits = auto_gqa_splits(B, H_kv, num_g_tiles, max_ctx_len);
        }
        if (num_splits > 1u) {
            ensure_split_scratch(
                size_t(B) * H_q * num_splits * D * sizeof(float),
                size_t(B) * H_q * num_splits * sizeof(float));
        }

        GqaFrontierParams params{B, H_q, H_kv, max_ctx_len, D, 0u, num_splits, g_tile, num_g_tiles, block_size, max_blocks, sm_scale};
        SplitReduceParams rparams{B, H_q, D, num_splits};
        MTLSize split_tgs = MTLSizeMake(num_splits, H_kv * num_g_tiles, B);
        MTLSize red_tgs = MTLSizeMake(H_q, B, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        const int repeats = std::max(1, ops_per_cb);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) flush_slc(float(i));
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < repeats; ++r) {
                [enc setComputePipelineState:g_fctx.pso_paged_int8];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bKp offset:0 atIndex:1];
                [enc setBuffer:bVp offset:0 atIndex:2];
                [enc setBuffer:bKs offset:0 atIndex:3];
                [enc setBuffer:bVs offset:0 atIndex:4];
                [enc setBuffer:bBT offset:0 atIndex:5];
                [enc setBuffer:bCL offset:0 atIndex:6];
                [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:7];
                [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:8];
                [enc setBuffer:bOut offset:0 atIndex:9];
                [enc setBytes:&params length:sizeof(params) atIndex:10];
                [enc dispatchThreadgroups:split_tgs threadsPerThreadgroup:tg];
                if (num_splits > 1u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:g_fctx.pso_split_reduce];
                    [enc setBuffer:g_fctx.scratch_mid_o offset:0 atIndex:0];
                    [enc setBuffer:g_fctx.scratch_mid_lse offset:0 atIndex:1];
                    [enc setBuffer:bOut offset:0 atIndex:2];
                    [enc setBytes:&rparams length:sizeof(rparams) atIndex:3];
                    [enc dispatchThreadgroups:red_tgs threadsPerThreadgroup:tg];
                }
                if (r + 1 < repeats) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1) / double(repeats);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(repeats);
            }
        }
        return 0;
    }
}

// =============================================================================
// (c2) Persistent-Buffer OCP MXFP4 & W4A16 Decode GEMV Dispatch (B=1, 4, 8+)
// =============================================================================

int frontier_mxfp4_gemv_persistent(
    uint64_t hX, uint64_t hW_packed, uint64_t hE8M0, uint64_t hY,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed, uint32_t num_blocks,
    int warmup, int iters, int flush_cache, int ops_per_cb,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bX = lookup_buf(hX);
        id<MTLBuffer> bW = lookup_buf(hW_packed);
        id<MTLBuffer> bE = lookup_buf(hE8M0);
        id<MTLBuffer> bY = lookup_buf(hY);
        if (!bX || !bW || !bE || !bY) return -2;

        MxFp4GemvParams params{B, K, N, K_packed, num_blocks};
        id<MTLComputePipelineState> pso = (B == 1u) ? g_fctx.pso_mxfp4_b1 : g_fctx.pso_mxfp4_batched;
        MTLSize tgs = (B == 1u)
            ? MTLSizeMake((N + 7u) / 8u, 1, 1)
            : MTLSizeMake((N + 63u) / 64u, (B + 7u) / 8u, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        const int repeats = std::max(1, ops_per_cb);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) flush_slc(float(i));
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (int r = 0; r < repeats; ++r) {
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bW offset:0 atIndex:1];
                [enc setBuffer:bE offset:0 atIndex:2];
                [enc setBuffer:bY offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg];
                if (r + 1 < repeats) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1) / double(repeats);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(repeats);
            }
        }
        return 0;
    }
}

int frontier_w4a16_gemv_persistent(
    uint64_t hX, uint64_t hW_packed, uint64_t hScales, uint64_t hZeros, uint64_t hY,
    uint32_t B, uint32_t K, uint32_t N, uint32_t K_packed,
    uint32_t group_size, uint32_t num_groups,
    int warmup, int iters, int flush_cache, int ops_per_cb,
    double* out_gpu_ms, double* out_wall_ms)
{
    @autoreleasepool {
        if (!g_fctx.initialized) return -1;
        id<MTLBuffer> bX = lookup_buf(hX);
        id<MTLBuffer> bW = lookup_buf(hW_packed);
        id<MTLBuffer> bS = lookup_buf(hScales);
        id<MTLBuffer> bZ = lookup_buf(hZeros);
        id<MTLBuffer> bY = lookup_buf(hY);
        if (!bX || !bW || !bS || !bZ || !bY) return -2;

        W4A16FrontierParams params{B, K, N, K_packed, group_size, num_groups};
        id<MTLComputePipelineState> pso = (B == 1u) ? g_fctx.pso_w4a16_b1 : g_fctx.pso_w4a16_batched;
        MTLSize tgs = (B == 1u)
            ? MTLSizeMake((N + 7u) / 8u, 1, 1)
            : MTLSizeMake((N + 63u) / 64u, (B + 7u) / 8u, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        const int repeats = std::max(1, ops_per_cb);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) flush_slc(float(i));
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_fctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (int r = 0; r < repeats; ++r) {
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bW offset:0 atIndex:1];
                [enc setBuffer:bS offset:0 atIndex:2];
                [enc setBuffer:bZ offset:0 atIndex:3];
                [enc setBuffer:bY offset:0 atIndex:4];
                [enc setBytes:&params length:sizeof(params) atIndex:5];
                [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg];
                if (r + 1 < repeats) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1) / double(repeats);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(repeats);
            }
        }
        return 0;
    }
}

}  // extern "C"
