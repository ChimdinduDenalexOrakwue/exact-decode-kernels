// Objective-C++ C-ABI bridge to Apple Metal compute pipelines.
// Provides zero-overhead unified-memory dispatch, hardware GPUStartTime/GPUEndTime
// timestamps, and a 128 MB System-Level Cache (SLC) flush between benchmark iterations.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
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

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_slc_flush = nil;
    id<MTLComputePipelineState> pso_stream_copy = nil;
    id<MTLComputePipelineState> pso_rmsnorm_rope = nil;
    id<MTLComputePipelineState> pso_gqa_split = nil;
    id<MTLComputePipelineState> pso_gqa_reduce = nil;
    id<MTLComputePipelineState> pso_w4a16_swiglu = nil;
    id<MTLComputePipelineState> pso_w4a16_gemv = nil;

    // 128 MB SLC flush buffer (> 2.6x M4 Max 48 MB SLC)
    id<MTLBuffer> flush_buf = nil;
    uint32_t flush_n_vec4 = 0;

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
        g_ctx.pso_gqa_reduce = make_pso(g_ctx.device, g_ctx.library, "gqa_decode_reduce_f16");
        g_ctx.pso_w4a16_swiglu = make_pso(g_ctx.device, g_ctx.library, "w4a16_swiglu_gemv_f16");
        g_ctx.pso_w4a16_gemv = make_pso(g_ctx.device, g_ctx.library, "w4a16_gemv_f16");

        if (!g_ctx.pso_slc_flush || !g_ctx.pso_stream_copy || !g_ctx.pso_rmsnorm_rope ||
            !g_ctx.pso_gqa_split || !g_ctx.pso_gqa_reduce || !g_ctx.pso_w4a16_swiglu ||
            !g_ctx.pso_w4a16_gemv) {
            return -4;
        }

        const size_t flush_bytes = 128ull * 1024ull * 1024ull;  // 128 MiB
        g_ctx.flush_buf = [g_ctx.device newBufferWithLength:flush_bytes
                                                    options:MTLResourceStorageModePrivate];
        g_ctx.flush_n_vec4 = static_cast<uint32_t>(flush_bytes / 16ull);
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
        double med_ms = times_ms[times_ms.size() / 2];
        double total_bytes = double(nbytes) * 2.0;
        return (med_ms > 0.0) ? (total_bytes / (med_ms * 1e6)) : 0.0;
    }
}

// =============================================================================
// Kernel 1 Entrypoint: Run + Optional Cold-Cache Benchmark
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

        id<MTLBuffer> bQ = make_shared_buf(Q, q_bytes);
        id<MTLBuffer> bK = make_shared_buf(K, kv_bytes);
        id<MTLBuffer> bV = make_shared_buf(V, kv_bytes);
        id<MTLBuffer> bWq = make_shared_buf(W_q, w_bytes);
        id<MTLBuffer> bWk = make_shared_buf(W_k, w_bytes);
        id<MTLBuffer> bCos = make_shared_buf(Cos, cs_bytes);
        id<MTLBuffer> bSin = make_shared_buf(Sin, cs_bytes);
        id<MTLBuffer> bPos = make_shared_buf(Positions, pos_bytes);
        id<MTLBuffer> bQout = make_shared_buf(nullptr, q_bytes);
        id<MTLBuffer> bKc = make_shared_buf(K_cache, cache_bytes);
        id<MTLBuffer> bVc = make_shared_buf(V_cache, cache_bytes);
        id<MTLBuffer> bKs = make_shared_buf(K_scale, scale_bytes);
        id<MTLBuffer> bVs = make_shared_buf(V_scale, scale_bytes);

        RmsNormRopeKvParams params{B, H_q, H_kv, max_seq, D, eps};
        MTLSize tgs = MTLSizeMake(H_q + H_kv, B, 1);
        MTLSize tg_size = MTLSizeMake(128, 1, 1);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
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

        std::memcpy(Q_out, [bQout contents], q_bytes);
        std::memcpy(K_cache, [bKc contents], cache_bytes);
        std::memcpy(V_cache, [bVc contents], cache_bytes);
        std::memcpy(K_scale, [bKs contents], scale_bytes);
        std::memcpy(V_scale, [bVs contents], scale_bytes);
        return 0;
    }
}

// =============================================================================
// Kernel 2 Entrypoint: Split-KV GQA Decode Attention with INT8 KV Cache
// =============================================================================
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
        const uint32_t group = H_q / H_kv;
        const uint32_t g_tile = std::min<uint32_t>(group, 4u);
        const uint32_t num_g_tiles = (group + g_tile - 1u) / g_tile;
        if (num_splits == 0u) {
            // Saturate all 40 M4 Max GPU cores (~320 threadgroups = 8 TGs/core)
            uint32_t base_tgs = B * H_kv * num_g_tiles;
            if (max_seq >= 256u && base_tgs < 320u) {
                uint32_t target = (320u + base_tgs - 1u) / base_tgs;
                uint32_t max_useful = std::max<uint32_t>(1u, max_seq / 64u);
                num_splits = std::min<uint32_t>({target, max_useful, 64u});
            } else {
                num_splits = 1u;
            }
        }

        const size_t q_bytes = size_t(B) * H_q * D * 2;
        const size_t cache_bytes = size_t(B) * H_kv * max_seq * D;
        const size_t scale_bytes = size_t(B) * H_kv * max_seq * sizeof(float);
        const size_t sl_bytes = size_t(B) * sizeof(int32_t);
        const size_t mid_o_bytes = (num_splits > 1u) ? (size_t(B) * H_q * num_splits * D * sizeof(float)) : 16;
        const size_t mid_lse_bytes = (num_splits > 1u) ? (size_t(B) * H_q * num_splits * sizeof(float)) : 16;

        id<MTLBuffer> bQ = make_shared_buf(Q, q_bytes);
        id<MTLBuffer> bKc = make_shared_buf(K_cache, cache_bytes);
        id<MTLBuffer> bVc = make_shared_buf(V_cache, cache_bytes);
        id<MTLBuffer> bKs = make_shared_buf(K_scale, scale_bytes);
        id<MTLBuffer> bVs = make_shared_buf(V_scale, scale_bytes);
        id<MTLBuffer> bSL = make_shared_buf(SeqLens, sl_bytes);
        id<MTLBuffer> bMidO = [g_ctx.device newBufferWithLength:mid_o_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bMidLSE = [g_ctx.device newBufferWithLength:mid_lse_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bOut = make_shared_buf(nullptr, q_bytes);

        GqaDecodeParams params{B, H_q, H_kv, max_seq, D, num_splits, g_tile, num_g_tiles, sm_scale};
        MTLSize split_tgs = MTLSizeMake(num_splits, H_kv * num_g_tiles, B);
        MTLSize reduce_tgs = MTLSizeMake(H_q, B, 1);
        MTLSize tg_size = MTLSizeMake(128, 1, 1);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:g_ctx.pso_gqa_split];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bKc offset:0 atIndex:1];
                [enc setBuffer:bVc offset:0 atIndex:2];
                [enc setBuffer:bKs offset:0 atIndex:3];
                [enc setBuffer:bVs offset:0 atIndex:4];
                [enc setBuffer:bSL offset:0 atIndex:5];
                [enc setBuffer:bMidO offset:0 atIndex:6];
                [enc setBuffer:bMidLSE offset:0 atIndex:7];
                [enc setBuffer:bOut offset:0 atIndex:8];
                [enc setBytes:&params length:sizeof(params) atIndex:9];
                [enc dispatchThreadgroups:split_tgs threadsPerThreadgroup:tg_size];
                if (num_splits > 1u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:g_ctx.pso_gqa_reduce];
                    [enc setBuffer:bMidO offset:0 atIndex:0];
                    [enc setBuffer:bMidLSE offset:0 atIndex:1];
                    [enc setBuffer:bOut offset:0 atIndex:2];
                    [enc setBytes:&params length:sizeof(params) atIndex:3];
                    [enc dispatchThreadgroups:reduce_tgs threadsPerThreadgroup:tg_size];
                }
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();

            if (iters > 0 && i >= warmup) {
                int idx = i - warmup;
                if (out_gpu_ms) out_gpu_ms[idx] = cmdbuf_elapsed_ms(cb, t0, t1);
                if (out_wall_ms) out_wall_ms[idx] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }

        std::memcpy(Out, [bOut contents], q_bytes);
        return 0;
    }
}

// =============================================================================
// Kernel 3 Entrypoint: Fused W4A16 Groupwise SwiGLU GEMV (+ standalone GEMV)
// =============================================================================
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

        id<MTLBuffer> bX = make_shared_buf(X, x_bytes);
        id<MTLBuffer> bWg = make_shared_buf(W_gate_q, w_bytes);
        id<MTLBuffer> bSg = make_shared_buf(S_gate, g_bytes);
        id<MTLBuffer> bZg = make_shared_buf(Z_gate, g_bytes);
        id<MTLBuffer> bWu = make_shared_buf(W_up_q, w_bytes);
        id<MTLBuffer> bSu = make_shared_buf(S_up, g_bytes);
        id<MTLBuffer> bZu = make_shared_buf(Z_up, g_bytes);
        id<MTLBuffer> bY = make_shared_buf(nullptr, y_bytes);

        W4A16Params params{B, K, N, K_packed, group_size, num_groups};
        const uint32_t num_n_tgs = (N + 3u) / 4u;
        const uint32_t num_b_tgs = (B + 3u) / 4u;
        MTLSize tgs = MTLSizeMake(num_n_tgs, num_b_tgs, 1);
        MTLSize tg_size = MTLSizeMake(128, 1, 1);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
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

        std::memcpy(Y, [bY contents], y_bytes);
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

        id<MTLBuffer> bX = make_shared_buf(X, x_bytes);
        id<MTLBuffer> bW = make_shared_buf(W_q, w_bytes);
        id<MTLBuffer> bS = make_shared_buf(S, g_bytes);
        id<MTLBuffer> bZ = make_shared_buf(Z, g_bytes);
        id<MTLBuffer> bY = make_shared_buf(nullptr, y_bytes);

        W4A16Params params{B, K, N, K_packed, group_size, num_groups};
        const uint32_t num_n_tgs = (N + 3u) / 4u;
        const uint32_t num_b_tgs = (B + 3u) / 4u;
        MTLSize tgs = MTLSizeMake(num_n_tgs, num_b_tgs, 1);
        MTLSize tg_size = MTLSizeMake(128, 1, 1);

        int total_runs = (iters > 0) ? (warmup + iters) : 1;
        for (int i = 0; i < total_runs; ++i) {
            if (flush_cache && iters > 0 && i >= warmup) {
                flush_slc(float(i));
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_ctx.pso_w4a16_gemv];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bS offset:0 atIndex:2];
            [enc setBuffer:bZ offset:0 atIndex:3];
            [enc setBuffer:bY offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg_size];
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

        std::memcpy(Y, [bY contents], y_bytes);
        return 0;
    }
}

}  // extern "C"
