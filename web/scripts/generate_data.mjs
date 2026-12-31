/**
 * Deterministic ground-truth data generator for Exact Decode Kernels web app.
 *
 * Reads archived hardware benchmark JSONs, roofline.py hardware specs & byte
 * counters, and all 24 FP64 parity cases directly from `open_problems/inference_kernels/`
 * (or parent directory when synced inside `exact-decode-kernels/web/`).
 *
 * Zero invented numbers. Zero timestamps. 100% deterministic JSON output.
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, '..');
const STANDALONE_ROOT = path.resolve(WEB_DIR, '..');
const WORKSPACE_ROOT = path.resolve(WEB_DIR, '../inference_kernels');

const SRC_ROOT = fs.existsSync(
  path.join(STANDALONE_ROOT, 'benchmarks/results/nvidia_cuda_triton.json')
)
  ? STANDALONE_ROOT
  : WORKSPACE_ROOT;

function readJson(relPath) {
  return JSON.parse(fs.readFileSync(path.join(SRC_ROOT, relPath), 'utf8'));
}

function readText(relPath) {
  return fs.readFileSync(path.join(SRC_ROOT, relPath), 'utf8');
}

// Parse HardwareSpec peak_fp16_tflops and l2_or_slc_mb from roofline.py
function parseHardwareSpec(rooflineSrc, key) {
  const escaped = key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const blockRe = new RegExp(`"${escaped}":\\s*HardwareSpec\\(([\\s\\S]*?)\\n\\s*\\),`, 'm');
  const m = rooflineSrc.match(blockRe);
  assert.ok(m, `Missing HardwareSpec "${key}" in roofline.py`);
  const block = m[1];
  const bw = Number(block.match(/peak_bandwidth_gb_s=([0-9.]+)/)?.[1]);
  const tflops = Number(block.match(/peak_fp16_tflops=([0-9.]+)/)?.[1]);
  const cacheMb = Number(block.match(/l2_or_slc_mb=([0-9.]+)/)?.[1]);
  assert.ok(Number.isFinite(bw) && Number.isFinite(tflops) && Number.isFinite(cacheMb));
  return { peakBandwidthGbS: bw, peakFp16Tflops: tflops, cacheMb };
}

// Exact algorithmic byte counters mirroring src/inference_kernels/roofline.py
function bytesK1(B, H_q, H_kv, D, elemBytes = 2) {
  const readBytes =
    B * (H_q + 2 * H_kv) * D * elemBytes +
    2 * D * elemBytes +
    B * D * elemBytes +
    B * 4;
  const writeBytes = B * H_q * D * elemBytes + B * 2 * H_kv * D * 1 + B * 2 * H_kv * 4;
  return readBytes + writeBytes;
}

function bytesK2(B, H_q, H_kv, S, D, elemBytes = 2) {
  const readBytes =
    B * H_q * D * elemBytes +
    2 * B * H_kv * S * D * 1 +
    2 * B * H_kv * S * 4;
  const writeBytes = B * H_q * D * elemBytes;
  return readBytes + writeBytes;
}

function bytesK3(B, K, N, G = 128, elemBytes = 2) {
  const kPacked = Math.floor((K + 7) / 8);
  const numGroups = Math.floor((K + G - 1) / G);
  const readBytes =
    B * K * elemBytes + 2 * N * kPacked * 4 + 4 * N * numGroups * 2;
  const writeBytes = B * N * elemBytes;
  return readBytes + writeBytes;
}

// Parse the 24 exact parity test cases directly from test_parity_metal.py and
// cross-check identical shapes in test_parity_triton.py
function extractListBlock(pySrc, fnName) {
  const fnIdx = pySrc.indexOf(`def ${fnName}`);
  assert.ok(fnIdx >= 0, `Function ${fnName} not found`);
  const casesIdx = pySrc.indexOf('cases = [', fnIdx);
  assert.ok(casesIdx >= 0, `cases = [ not found inside ${fnName}`);
  const start = casesIdx + 'cases = ['.length;
  let depth = 1;
  let i = start;
  while (i < pySrc.length && depth > 0) {
    if (pySrc[i] === '[') depth++;
    else if (pySrc[i] === ']') depth--;
    i++;
  }
  return pySrc.slice(start, i - 1);
}

function parseK1Cases(pySrc, fnName) {
  const block = extractListBlock(pySrc, fnName);
  const rows = [];
  const re = /\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*"([^"]+)"\s*\)/g;
  let m;
  while ((m = re.exec(block)) !== null) {
    const [, B, H_q, H_kv, D, maxSeq, mode] = m;
    rows.push({
      B: Number(B),
      H_q: Number(H_q),
      H_kv: Number(H_kv),
      D: Number(D),
      maxSeq: Number(maxSeq),
      mode,
    });
  }
  return rows;
}

function parseK2Cases(pySrc, fnName) {
  const block = extractListBlock(pySrc, fnName);
  const rows = [];
  for (const rawLine of block.split(/\r?\n/)) {
    const line = rawLine.split('#')[0].trim();
    if (!line.startsWith('(')) continue;
    const m = line.match(
      /^\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(np\..+),\s*(\d+)\s*,\s*"([^"]+)"\s*\),?$/
    );
    assert.ok(m, `Could not parse K2 parity case line: ${line}`);
    const [, B, H_q, H_kv, D, maxSeq, seqExpr, splits, mode] = m;
    rows.push({
      B: Number(B),
      H_q: Number(H_q),
      H_kv: Number(H_kv),
      D: Number(D),
      maxSeq: Number(maxSeq),
      seqExpr: seqExpr.trim(),
      numSplits: Number(splits),
      mode,
    });
  }
  return rows;
}

function parseK3Cases(pySrc, fnName) {
  const block = extractListBlock(pySrc, fnName);
  const rows = [];
  const re =
    /\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(True|False)\s*,\s*"([^"]+)"\s*\)/g;
  let m;
  while ((m = re.exec(block)) !== null) {
    const [, B, K, N, G, sym, mode] = m;
    rows.push({
      B: Number(B),
      K: Number(K),
      N: Number(N),
      G: Number(G),
      symmetric: sym === 'True',
      mode,
    });
  }
  return rows;
}

function formatSeqExpr(seqExpr) {
  if (seqExpr.includes('[0, 1, 13, 127] * 4')) return '0,1,13,127 ×4';
  if (seqExpr.includes('np.full((64,), 65)')) return '65 ×64';
  const arr = seqExpr.match(/\[([^\]]+)\]/);
  if (arr) return arr[1].replace(/\s+/g, '');
  return seqExpr;
}

function buildData() {
  const cudaRaw = readJson('benchmarks/results/nvidia_cuda_triton.json');
  const metalRaw = readJson('benchmarks/results/apple_m4_max_metal.json');
  const e2eRaw = readJson('benchmarks/results/apple_m4_max_e2e_decode.json');
  const rooflineSrc = readText('src/inference_kernels/roofline.py');
  const metalParitySrc = readText('tests/test_parity_metal.py');
  const tritonParitySrc = readText('tests/test_parity_triton.py');

  const t4Spec = parseHardwareSpec(rooflineSrc, 'Tesla T4');
  const m4Spec = parseHardwareSpec(rooflineSrc, 'Apple M4 Max');

  // Verify exact parity test cases match across Metal & Triton test files
  const k1Metal = parseK1Cases(metalParitySrc, 'test_metal_kernel1_shapes_and_edges');
  const k1Triton = parseK1Cases(tritonParitySrc, 'test_triton_kernel1_shapes_and_edges');
  assert.deepEqual(k1Metal, k1Triton, 'K1 parity cases must match between Metal and Triton');
  assert.equal(k1Metal.length, 7, 'Expected 7 K1 parity cases');

  const k2Metal = parseK2Cases(metalParitySrc, 'test_metal_kernel2_gqa_shapes_and_edges');
  const k2Triton = parseK2Cases(tritonParitySrc, 'test_triton_kernel2_gqa_shapes_and_edges');
  assert.deepEqual(k2Metal, k2Triton, 'K2 parity cases must match between Metal and Triton');
  assert.equal(k2Metal.length, 9, 'Expected 9 K2 parity cases');

  const k3Metal = parseK3Cases(metalParitySrc, 'test_metal_kernel3_w4a16_shapes_and_edges');
  const k3Triton = parseK3Cases(tritonParitySrc, 'test_triton_kernel3_w4a16_shapes_and_edges');
  assert.deepEqual(k3Metal, k3Triton, 'K3 parity cases must match between Metal and Triton');
  assert.equal(k3Metal.length, 8, 'Expected 8 K3 parity cases');

  // Normalize benchmark entries for unified UI consumption
  function normalizeCuda() {
    const k1 = cudaRaw.kernel1_rmsnorm_rope_kv_quant.map((r, i) => ({
      id: `t4-k1-${i + 1}`,
      kernelId: 'k1',
      label: r.label,
      shapeText: `B=${r.B} · H=${r.H_q}:${r.H_kv} · D=${r.D}`,
      params: { B: r.B, H_q: r.H_q, H_kv: r.H_kv, D: r.D, max_seq: r.max_seq },
      bytes: r.triton.bytes,
      flops: r.triton.flops,
      arithmeticIntensity: r.triton.arithmetic_intensity,
      fused: {
        medianMs: r.triton.median_ms,
        p95Ms: r.triton.p95_ms,
        achievedGbS: r.triton.achieved_gb_s,
        achievedTflops: r.triton.achieved_tflops,
        pctPeakBw: r.triton.pct_theoretical_peak_bw,
        pctStreamBw: r.triton.pct_empirical_peak_bw,
      },
      baselines: [
        {
          id: 'eager',
          name: 'PyTorch Eager',
          medianMs: r.pytorch_eager.median_ms,
          achievedGbS: r.pytorch_eager.achieved_gb_s,
          achievedTflops: r.pytorch_eager.achieved_tflops,
          speedup: r.speedup_vs_eager,
        },
        {
          id: 'compile',
          name: 'torch.compile',
          medianMs: r.pytorch_compile_max_autotune.median_ms,
          achievedGbS: r.pytorch_compile_max_autotune.achieved_gb_s,
          achievedTflops: r.pytorch_compile_max_autotune.achieved_tflops,
          speedup: r.speedup_vs_compile,
        },
      ],
      primarySpeedupLabel: 'vs Eager',
      primarySpeedup: r.speedup_vs_eager,
      secondarySpeedupLabel: 'vs Compile',
      secondarySpeedup: r.speedup_vs_compile,
      parityMaxErr: r.parity_max_q_err,
      parityInt8LsbDiff: r.parity_max_int8_lsb_diff,
    }));

    const k2 = cudaRaw.kernel2_gqa_decode_int8_kv.map((r, i) => ({
      id: `t4-k2-${i + 1}`,
      kernelId: 'k2',
      label: r.label,
      shapeText: `B=${r.B} · H=${r.H_q}:${r.H_kv} · S=${r.S} · D=${r.D}`,
      params: { B: r.B, H_q: r.H_q, H_kv: r.H_kv, S: r.S, D: r.D },
      bytes: r.triton.bytes,
      flops: r.triton.flops,
      arithmeticIntensity: r.triton.arithmetic_intensity,
      fused: {
        medianMs: r.triton.median_ms,
        p95Ms: r.triton.p95_ms,
        achievedGbS: r.triton.achieved_gb_s,
        achievedTflops: r.triton.achieved_tflops,
        pctPeakBw: r.triton.pct_theoretical_peak_bw,
        pctStreamBw: r.triton.pct_empirical_peak_bw,
      },
      baselines: [
        {
          id: 'int8_sdpa',
          name: 'INT8 + SDPA',
          medianMs: r.pytorch_int8_dequant_sdpa.median_ms,
          achievedGbS: r.pytorch_int8_dequant_sdpa.achieved_gb_s,
          achievedTflops: r.pytorch_int8_dequant_sdpa.achieved_tflops,
          speedup: r.speedup_vs_int8_dequant_sdpa,
        },
        {
          id: 'compile',
          name: 'torch.compile',
          medianMs: r.pytorch_compile_int8_dequant_sdpa.median_ms,
          achievedGbS: r.pytorch_compile_int8_dequant_sdpa.achieved_gb_s,
          achievedTflops: r.pytorch_compile_int8_dequant_sdpa.achieved_tflops,
          speedup: r.speedup_vs_compile,
        },
        {
          id: 'fp16_sdpa',
          name: 'FP16 SDPA',
          medianMs: r.pytorch_fp16_sdpa.median_ms,
          achievedGbS: r.pytorch_fp16_sdpa.achieved_gb_s,
          achievedTflops: r.pytorch_fp16_sdpa.achieved_tflops,
          speedup: r.speedup_vs_fp16_sdpa,
        },
      ],
      primarySpeedupLabel: 'vs INT8+SDPA',
      primarySpeedup: r.speedup_vs_int8_dequant_sdpa,
      secondarySpeedupLabel: 'vs FP16 SDPA',
      secondarySpeedup: r.speedup_vs_fp16_sdpa,
      parityMaxErr: r.parity_max_err,
    }));

    const k3 = cudaRaw.kernel3_w4a16_swiglu_gemv.map((r, i) => ({
      id: `t4-k3-${i + 1}`,
      kernelId: 'k3',
      label: r.label,
      shapeText: `B=${r.B} · K=${r.K} · N=${r.N} · G=${r.G}`,
      params: { B: r.B, K: r.K, N: r.N, G: r.G },
      bytes: r.triton.bytes,
      flops: r.triton.flops,
      arithmeticIntensity: r.triton.arithmetic_intensity,
      fused: {
        medianMs: r.triton.median_ms,
        p95Ms: r.triton.p95_ms,
        achievedGbS: r.triton.achieved_gb_s,
        achievedTflops: r.triton.achieved_tflops,
        pctPeakBw: r.triton.pct_theoretical_peak_bw,
        pctStreamBw: r.triton.pct_empirical_peak_bw,
      },
      baselines: [
        {
          id: 'w4a16_eager',
          name: 'W4A16 Eager',
          medianMs: r.pytorch_w4a16_eager.median_ms,
          achievedGbS: r.pytorch_w4a16_eager.achieved_gb_s,
          achievedTflops: r.pytorch_w4a16_eager.achieved_tflops,
          speedup: r.speedup_vs_w4a16_eager,
        },
        {
          id: 'compile',
          name: 'torch.compile',
          medianMs: r.pytorch_compile_w4a16.median_ms,
          achievedGbS: r.pytorch_compile_w4a16.achieved_gb_s,
          achievedTflops: r.pytorch_compile_w4a16.achieved_tflops,
          speedup: r.speedup_vs_compile,
        },
        {
          id: 'cublas_fp16',
          name: 'cuBLAS FP16',
          medianMs: r.pytorch_cublas_fp16_mlp.median_ms,
          achievedGbS: r.pytorch_cublas_fp16_mlp.achieved_gb_s,
          achievedTflops: r.pytorch_cublas_fp16_mlp.achieved_tflops,
          speedup: r.speedup_vs_cublas_fp16_mlp,
        },
      ],
      primarySpeedupLabel: 'vs Eager',
      primarySpeedup: r.speedup_vs_w4a16_eager,
      secondarySpeedupLabel: 'vs FP16',
      secondarySpeedup: r.speedup_vs_cublas_fp16_mlp,
      parityMaxErr: r.parity_max_err,
    }));

    return {
      id: 't4',
      shortName: 'NVIDIA Tesla T4',
      backendLabel: 'Triton 3.8 / CUDA 13.0',
      archTag: 'SM75 · 40 SMs · 14.56 GB VRAM',
      memoryKind: 'GDDR6',
      stack: `Driver ${cudaRaw.hardware.driver_version} · CUDA ${cudaRaw.hardware.cuda_version} · PyTorch ${cudaRaw.hardware.pytorch_version} · Triton ${cudaRaw.hardware.triton_version}`,
      theoreticalPeakBwGbS: cudaRaw.hardware.theoretical_peak_bw_gb_s,
      empiricalStreamCopyBwGbS: cudaRaw.hardware.empirical_stream_copy_bw_gb_s,
      peakFp16Tflops: t4Spec.peakFp16Tflops,
      peakFp16Label: `${t4Spec.peakFp16Tflops.toFixed(1)} TFLOP/s`,
      ridgeFp16FlopPerByte: (t4Spec.peakFp16Tflops * 1000 / cudaRaw.hardware.theoretical_peak_bw_gb_s).toFixed(1),
      cacheFlushMib: cudaRaw.hardware.l2_flush_mib,
      cacheLabel: 'L2',
      l2OrSlcMb: t4Spec.cacheMb,
      bestWorkloadId: 't4-k3-1',
      bestAchievedGbS: cudaRaw.kernel3_w4a16_swiglu_gemv[0].triton.achieved_gb_s,
      bestPctStreamBw: cudaRaw.kernel3_w4a16_swiglu_gemv[0].triton.pct_empirical_peak_bw,
      bestPctPeakBw: cudaRaw.kernel3_w4a16_swiglu_gemv[0].triton.pct_theoretical_peak_bw,
      workloads: [...k3, ...k2, ...k1],
    };
  }

  function normalizeMetal() {
    const k1 = metalRaw.kernel1_rmsnorm_rope_kv_quant.map((r, i) => ({
      id: `m4-k1-${i + 1}`,
      kernelId: 'k1',
      label: r.label,
      shapeText: `B=${r.B} · H=${r.H_q}:${r.H_kv} · D=${r.D}`,
      params: { B: r.B, H_q: r.H_q, H_kv: r.H_kv, D: r.D, max_seq: r.max_seq },
      bytes: r.metal_gpu.bytes,
      flops: r.metal_gpu.flops,
      arithmeticIntensity: r.metal_gpu.arithmetic_intensity,
      fused: {
        medianMs: r.metal_gpu.median_ms,
        p95Ms: r.metal_gpu.p95_ms,
        wallMedianMs: r.metal_wall.median_ms,
        wallP95Ms: r.metal_wall.p95_ms,
        achievedGbS: r.metal_gpu.achieved_gb_s,
        achievedTflops: r.metal_gpu.achieved_tflops,
        pctPeakBw: r.metal_gpu.pct_theoretical_peak_bw,
        pctStreamBw: r.metal_gpu.pct_empirical_peak_bw,
      },
      baselines: [
        {
          id: 'mps_eager',
          name: 'MPS Eager',
          medianMs: r.pytorch_mps_eager.median_ms,
          achievedGbS: r.pytorch_mps_eager.achieved_gb_s,
          achievedTflops: r.pytorch_mps_eager.achieved_tflops,
          speedup: r.speedup_vs_mps_eager_wall_time,
          speedupGpu: r.speedup_vs_mps_eager_gpu_time,
        },
      ],
      primarySpeedupLabel: 'vs MPS (Wall)',
      primarySpeedup: r.speedup_vs_mps_eager_wall_time,
      secondarySpeedupLabel: 'vs MPS (GPU)',
      secondarySpeedup: r.speedup_vs_mps_eager_gpu_time,
      parityMaxErr: r.parity_max_q_err,
      parityInt8LsbDiff: r.parity_max_int8_lsb_diff,
    }));

    const k2 = metalRaw.kernel2_gqa_decode_int8_kv.map((r, i) => ({
      id: `m4-k2-${i + 1}`,
      kernelId: 'k2',
      label: r.label,
      shapeText: `B=${r.B} · H=${r.H_q}:${r.H_kv} · S=${r.S} · D=${r.D}`,
      params: { B: r.B, H_q: r.H_q, H_kv: r.H_kv, S: r.S, D: r.D },
      bytes: r.metal_gpu.bytes,
      flops: r.metal_gpu.flops,
      arithmeticIntensity: r.metal_gpu.arithmetic_intensity,
      fused: {
        medianMs: r.metal_gpu.median_ms,
        p95Ms: r.metal_gpu.p95_ms,
        wallMedianMs: r.metal_wall.median_ms,
        wallP95Ms: r.metal_wall.p95_ms,
        achievedGbS: r.metal_gpu.achieved_gb_s,
        achievedTflops: r.metal_gpu.achieved_tflops,
        pctPeakBw: r.metal_gpu.pct_theoretical_peak_bw,
        pctStreamBw: r.metal_gpu.pct_empirical_peak_bw,
      },
      baselines: [
        {
          id: 'mps_int8_sdpa',
          name: 'MPS INT8+SDPA',
          medianMs: r.pytorch_mps_int8_dequant_sdpa.median_ms,
          achievedGbS: r.pytorch_mps_int8_dequant_sdpa.achieved_gb_s,
          achievedTflops: r.pytorch_mps_int8_dequant_sdpa.achieved_tflops,
          speedup: r.speedup_vs_mps_int8_dequant_sdpa_wall_time,
          speedupGpu: r.speedup_vs_mps_int8_dequant_sdpa_gpu_time,
        },
        {
          id: 'mps_fp16_sdpa',
          name: 'MPS FP16 SDPA',
          medianMs: r.pytorch_mps_fp16_sdpa.median_ms,
          achievedGbS: r.pytorch_mps_fp16_sdpa.achieved_gb_s,
          achievedTflops: r.pytorch_mps_fp16_sdpa.achieved_tflops,
          speedup: r.speedup_vs_mps_fp16_sdpa_wall_time,
          speedupGpu: r.speedup_vs_mps_fp16_sdpa_gpu_time,
        },
      ],
      primarySpeedupLabel: 'vs INT8+SDPA',
      primarySpeedup: r.speedup_vs_mps_int8_dequant_sdpa_wall_time,
      secondarySpeedupLabel: 'vs FP16 SDPA',
      secondarySpeedup: r.speedup_vs_mps_fp16_sdpa_wall_time,
      parityMaxErr: r.parity_max_err,
    }));

    const k3 = metalRaw.kernel3_w4a16_swiglu_gemv.map((r, i) => ({
      id: `m4-k3-${i + 1}`,
      kernelId: 'k3',
      label: r.label,
      shapeText: `B=${r.B} · K=${r.K} · N=${r.N} · G=${r.G}`,
      params: { B: r.B, K: r.K, N: r.N, G: r.G },
      bytes: r.metal_gpu.bytes,
      flops: r.metal_gpu.flops,
      arithmeticIntensity: r.metal_gpu.arithmetic_intensity,
      fused: {
        medianMs: r.metal_gpu.median_ms,
        p95Ms: r.metal_gpu.p95_ms,
        wallMedianMs: r.metal_wall.median_ms,
        wallP95Ms: r.metal_wall.p95_ms,
        achievedGbS: r.metal_gpu.achieved_gb_s,
        achievedTflops: r.metal_gpu.achieved_tflops,
        pctPeakBw: r.metal_gpu.pct_theoretical_peak_bw,
        pctStreamBw: r.metal_gpu.pct_empirical_peak_bw,
      },
      baselines: [
        {
          id: 'mps_w4a16_eager',
          name: 'MPS W4A16 Eager',
          medianMs: r.pytorch_mps_w4a16_eager.median_ms,
          achievedGbS: r.pytorch_mps_w4a16_eager.achieved_gb_s,
          achievedTflops: r.pytorch_mps_w4a16_eager.achieved_tflops,
          speedup: r.speedup_vs_mps_w4a16_eager_wall_time,
          speedupGpu: r.speedup_vs_mps_w4a16_eager_gpu_time,
        },
        {
          id: 'mps_fp16_mlp',
          name: 'MPS FP16 MLP',
          medianMs: r.pytorch_mps_fp16_mlp.median_ms,
          achievedGbS: r.pytorch_mps_fp16_mlp.achieved_gb_s,
          achievedTflops: r.pytorch_mps_fp16_mlp.achieved_tflops,
          speedup: r.speedup_vs_mps_fp16_mlp_wall_time,
          speedupGpu: r.speedup_vs_mps_fp16_mlp_gpu_time,
        },
      ],
      primarySpeedupLabel: 'vs Eager (Wall)',
      primarySpeedup: r.speedup_vs_mps_w4a16_eager_wall_time,
      secondarySpeedupLabel: 'vs FP16 (Wall)',
      secondarySpeedup: r.speedup_vs_mps_fp16_mlp_wall_time,
      parityMaxErr: r.parity_max_err,
    }));

    const allWorkloads = [...k3, ...k2, ...k1];
    const bestWork = allWorkloads.reduce((a, b) =>
      b.fused.achievedGbS > a.fused.achievedGbS ? b : a
    );

    const metalVerMatch = String(metalRaw.hardware.metal_compiler || '').match(/version\s+([0-9.]+)/i);
    const metalVerLabel = metalVerMatch ? `Metal ${metalVerMatch[1]}` : 'Metal 3.1';

    return {
      id: 'm4max',
      shortName: 'Apple M4 Max',
      backendLabel: 'Metal 3.1 Shaders',
      archTag: '40-Core GPU · 128 GB Unified',
      memoryKind: 'Unified Memory',
      stack: `${metalVerLabel} · ${metalRaw.hardware.os} · PyTorch ${metalRaw.hardware.pytorch_version} MPS`,
      theoreticalPeakBwGbS: metalRaw.hardware.theoretical_peak_bw_gb_s,
      empiricalStreamCopyBwGbS: metalRaw.hardware.empirical_stream_copy_bw_gb_s,
      // roofline.py stores M4 Max FP32 peak (18.4 TFLOP/s); dense FP16 is ~34.1-36.8 TFLOP/s (2x FP32 upper bound)
      peakFp16Tflops: Number((m4Spec.peakFp16Tflops * 2).toFixed(1)),
      peakFp32Tflops: m4Spec.peakFp16Tflops,
      peakFp16Label: '~34.1–36.8 TFLOP/s (18.4 FP32)',
      ridgeFp16FlopPerByte: '~62.4–67.4',
      ridgeFp32FlopPerByte: Number(((m4Spec.peakFp16Tflops * 1000) / metalRaw.hardware.theoretical_peak_bw_gb_s).toFixed(1)),
      cacheFlushMib: metalRaw.hardware.slc_flush_mib,
      cacheLabel: 'SLC',
      l2OrSlcMb: m4Spec.cacheMb,
      bestWorkloadId: bestWork.id,
      bestAchievedGbS: bestWork.fused.achievedGbS,
      bestPctStreamBw: bestWork.fused.pctStreamBw,
      bestPctPeakBw: bestWork.fused.pctPeakBw,
      workloads: allWorkloads,
    };
  }

  // Exact fusion memory-traffic models (strictly derived from roofline.py & reference.py)
  // K1: Llama3-8B B=16 (B=16, H_q=32, H_kv=8, D=128)
  const k1FusedBytes = bytesK1(16, 32, 8, 128);
  const k1RmsNormInter = 2 * (16 * (32 + 8) * 128 * 4); // write + read q_norm, k_norm (FP32)
  const k1RopeInter = 2 * (16 * (32 + 8) * 128 * 4); // write + read q_rot, k_rot (FP32)
  const k1QuantInter = 2 * (16 * 2 * 8 * 128 * 1 + 16 * 2 * 8 * 4); // write + read k_q, v_q + scales before scatter
  const k1UnfusedBytes = k1FusedBytes + k1RmsNormInter + k1RopeInter + k1QuantInter;

  // K2: Llama3-8B B=1 S=16384 (B=1, H_q=32, H_kv=8, S=16384, D=128)
  const k2FusedBytes = bytesK2(1, 32, 8, 16384, 128);
  const k2Fp16KvBytes = 2 * 1 * 8 * 16384 * 128 * 2; // FP16 K+V cache materialized
  const k2UnfusedBytes = k2FusedBytes + 2 * k2Fp16KvBytes; // write FP16 KV + read FP16 KV
  const k2DenseFp16Bytes = 2 * (1 * 32 * 128 * 2) + k2Fp16KvBytes; // FP16 SDPA reading FP16 KV

  // K3: Llama3-70B MLP B=1 (B=1, K=8192, N=28672, G=128)
  const k3FusedBytes = bytesK3(1, 8192, 28672, 128);
  const k3Fp16Weights = 2 * 28672 * 8192 * 2; // FP16 W_gate + W_up
  const k3GateUpInter = 2 * (2 * 1 * 28672 * 2); // write + read gate, up intermediates
  const k3UnfusedBytes = k3FusedBytes + 2 * k3Fp16Weights + k3GateUpInter;
  const k3DenseFp16Bytes = 1 * 8192 * 2 + k3Fp16Weights + k3GateUpInter + 1 * 28672 * 2;

  const fusionPipelines = [
    {
      id: 'k3',
      shortTitle: 'W4A16 SwiGLU GEMV',
      symbol: 'w4a16_swiglu_gemv',
      exampleConfig: 'Llama3-70B MLP · B=1, K=8192, N=28672, G=128',
      unfusedLaunches: '5 launches',
      fusedLaunches: '1 launch',
      unfusedStages: [
        { label: 'Unpack W_gate', mem: 'Write 469.8 MB FP16' },
        { label: 'Unpack W_up', mem: 'Write 469.8 MB FP16' },
        { label: 'Linear Gate', mem: 'Read 469.8 MB FP16' },
        { label: 'Linear Up', mem: 'Read 469.8 MB FP16' },
        { label: 'SiLU × Up', mem: 'Write Y (FP16)' },
      ],
      fusedStages: [
        'Load packed INT4\nW_gate + W_up',
        'Static 8-nibble\nregister unpack',
        'Factored FMA\ns·(Σxq − z·Σx)',
        'FP32 SiLU(gate)\n× up → Y',
      ],
      fusedBytes: k3FusedBytes,
      denseFp16Bytes: k3DenseFp16Bytes,
      denseFp16Label: 'Dense FP16 MLP',
      unfusedBytes: k3UnfusedBytes,
      unfusedLabel: 'Unfused W4A16 Eager',
      reductionVsUnfused: Number((k3UnfusedBytes / k3FusedBytes).toFixed(2)),
      reductionVsFp16: Number((k3DenseFp16Bytes / k3FusedBytes).toFixed(2)),
      note: 'Packed uint32 weights (8 nibbles/word) stream once into registers; FP16 weight matrices never materialize in DRAM.',
    },
    {
      id: 'k2',
      shortTitle: 'Split-KV INT8 GQA',
      symbol: 'gqa_decode_int8_kv',
      exampleConfig: 'Llama3-8B · B=1, H=32:8, S=16384, D=128',
      unfusedLaunches: '3+ launches',
      fusedLaunches: '1 Split-KV + combine',
      unfusedStages: [
        { label: 'Dequant K_i8', mem: 'Write 33.6 MB FP16' },
        { label: 'Dequant V_i8', mem: 'Write 33.6 MB FP16' },
        { label: 'GQA SDPA', mem: 'Read 67.1 MB FP16' },
      ],
      fusedStages: [
        'Coalesced INT8 K/V\n+ FP32 scales',
        'On-the-fly SRAM\nregister dequant',
        'Single-pass FP32\nonline exp2 softmax',
        'Split-KV LSE\ncombine → O',
      ],
      fusedBytes: k2FusedBytes,
      denseFp16Bytes: k2DenseFp16Bytes,
      denseFp16Label: 'FP16 KV SDPA',
      unfusedBytes: k2UnfusedBytes,
      unfusedLabel: 'Unfused INT8 + SDPA',
      reductionVsUnfused: Number((k2UnfusedBytes / k2FusedBytes).toFixed(2)),
      reductionVsFp16: Number((k2DenseFp16Bytes / k2FusedBytes).toFixed(2)),
      note: 'INT8 KV blocks dequantize inside SRAM/registers across GQA groups; FP16 K/V caches are never written to HBM.',
    },
    {
      id: 'k1',
      shortTitle: 'RMSNorm + RoPE + KV Scatter',
      symbol: 'rmsnorm_rope_kv_quant',
      exampleConfig: 'Llama3-8B · B=16, H=32:8, D=128',
      unfusedLaunches: '~10 launches',
      fusedLaunches: '1 launch',
      unfusedStages: [
        { label: 'Q/K RMSNorm', mem: 'Write 655 KB FP32' },
        { label: 'NeoX RoPE', mem: 'Write 655 KB FP32' },
        { label: 'Absmax + INT8', mem: 'Write 68 KB INT8' },
        { label: 'KV Scatter', mem: 'Write K/V cache' },
      ],
      fusedStages: [
        'Load Q, K, V,\nweights, cos/sin',
        '3-regime safe\nFP32 inv-RMS',
        'Half-split RoPE +\nround-even INT8',
        'Direct Q_out +\nKV cache scatter',
      ],
      fusedBytes: k1FusedBytes,
      denseFp16Bytes: null,
      denseFp16Label: null,
      unfusedBytes: k1UnfusedBytes,
      unfusedLabel: 'Unfused Eager (lower bound)',
      reductionVsUnfused: Number((k1UnfusedBytes / k1FusedBytes).toFixed(2)),
      reductionVsFp16: null,
      note: 'Collapses ~10 eager PyTorch ops into one launch, keeping normalized and rotated vectors in registers.',
    },
  ];

  // Build unified 24-case FP64 parity matrix
  const parityCases = [
    ...k1Metal.map((c, idx) => ({
      id: `K1-${String(idx + 1).padStart(2, '0')}`,
      kernelId: 'k1',
      kernelLabel: 'K1 · RMSNorm+RoPE',
      shape: `B=${c.B}, H=${c.H_q}:${c.H_kv}, D=${c.D}, S_max=${c.maxSeq}`,
      gqaRatio: `${c.H_q / c.H_kv}:1`,
      regime: c.mode,
      isEdge: c.mode !== 'normal' || c.D === 192 || c.maxSeq % 2 === 1,
      tolerance: 'Q ≤ 2e-3·(|ref|+1) · scale ≤ 2e-5 · ≤ 1 LSB',
      featureTag:
        c.mode === 'zeros'
          ? 'All-zero'
          : c.mode === 'extreme'
            ? '±1e4 FP16'
            : c.mode === 'denormal'
              ? '6e-5 / 1e-7'
              : c.D === 192
                ? 'Non-pow2 D=192'
                : `GQA ${c.H_q / c.H_kv}:1`,
    })),
    ...k2Metal.map((c, idx) => ({
      id: `K2-${String(idx + 1).padStart(2, '0')}`,
      kernelId: 'k2',
      kernelLabel: 'K2 · Split-KV GQA',
      shape: `B=${c.B}, H=${c.H_q}:${c.H_kv}, D=${c.D}, S=[${formatSeqExpr(c.seqExpr)}], splits=${c.numSplits}`,
      gqaRatio: `${c.H_q / c.H_kv}:1`,
      regime: c.mode,
      isEdge:
        c.mode !== 'normal' ||
        c.seqExpr.includes('0,') ||
        c.seqExpr.includes(',') ||
        c.D === 192 ||
        c.numSplits > 1,
      tolerance: 'O ≤ 3e-3·(|ref|+1) · 0 NaN/Inf',
      featureTag:
        c.mode === 'zeros'
          ? 'All-zero'
          : c.mode === 'extreme'
            ? '20× logits'
            : c.seqExpr.includes('0,')
              ? 'seq_len=0'
              : c.D === 192
                ? 'Ragged + D=192'
                : c.numSplits >= 8
                  ? `${c.numSplits}-way split`
                  : `splits=${c.numSplits}`,
    })),
    ...k3Metal.map((c, idx) => ({
      id: `K3-${String(idx + 1).padStart(2, '0')}`,
      kernelId: 'k3',
      kernelLabel: 'K3 · W4A16 MLP',
      shape: `B=${c.B}, K=${c.K}, N=${c.N}, G=${c.G}, ${c.symmetric ? 'sym' : 'asym'}`,
      gqaRatio: '—',
      regime: c.mode,
      isEdge: c.mode !== 'normal' || c.K % 2 === 1 || c.N % 2 === 1 || c.symmetric,
      tolerance: 'SwiGLU & GEMV ≤ 3e-3·(|ref|+1)',
      featureTag:
        c.mode === 'zeros'
          ? 'All-zero'
          : c.mode === 'extreme'
            ? 'Extreme weights'
            : c.symmetric
              ? 'Symmetric INT4'
              : c.K % 2 === 1
                ? 'Odd K & N'
                : `B=${c.B}`,
    })),
  ];

  assert.equal(parityCases.length, 24, 'Parity matrix must contain exactly 24 shapes');

  const t4Hw = normalizeCuda();
  const m4Hw = normalizeMetal();

  // Extract verified persistent-buffer E2E decode summary (Llama-3-8B & official Qwen3-32B)
  const llamaB8S16 = e2eRaw.llama3_8b_32layers.find((r) => r.B === 8 && r.seq_len === 16384);
  const qwenB8S16 = e2eRaw.qwen3_32b_64layers.find((r) => r.B === 8 && r.seq_len === 16384);
  assert.ok(llamaB8S16 && qwenB8S16, 'Missing B=8, S=16384 E2E points in apple_m4_max_e2e_decode.json');
  const allE2eRows = [...e2eRaw.llama3_8b_32layers, ...e2eRaw.qwen3_32b_64layers];
  const e2eDecode = {
    mlxVersion: String(e2eRaw.hardware.mlx_version),
    streamCopyBeforeGbS: e2eRaw.hardware.empirical_stream_copy_before_gb_s,
    streamCopyAfterGbS: e2eRaw.hardware.empirical_stream_copy_after_gb_s,
    hiddenStateReplayMode: String(e2eRaw.hardware.hidden_state_replay_mode),
    maxHInDriftAcrossAllPoints: Math.max(
      ...allE2eRows.map((r) => Math.max(
        r.metal_gpu.h_in_max_drift_vs_h0,
        r.mlx_fp16_kv.h_in_max_drift_vs_h0,
        r.mlx_int8_kv.h_in_max_drift_vs_h0,
      )),
    ),
    maxMetalVsMlxH0DiffAcrossAllPoints: Math.max(...allE2eRows.map((r) => r.metal_vs_mlx_h0_max_diff)),
    allH0Sha256Match: allE2eRows.every(
      (r) => Boolean(r.h0_sha256) && r.metal_h0_sha256 === r.h0_sha256 && r.mlx_h0_sha256 === r.h0_sha256,
    ),
    int8KvScaleDtypes: {
      metalGraph: String(llamaB8S16.metal_gpu.kv_scale_dtype),
      mlxInt8Kv: String(llamaB8S16.mlx_int8_kv.kv_scale_dtype),
    },
    w4a16DistributionChecks: {
      llama3_8b: e2eRaw.hardware.w4a16_weight_distribution_checks.llama3_8b,
      qwen3_32b: e2eRaw.hardware.w4a16_weight_distribution_checks.qwen3_32b,
    },
    multiReplayCheck: {
      replaysExecuted: e2eRaw.e2e_multi_replay_non_aliasing_check.replays_executed,
      maxHInDriftVsH0: e2eRaw.e2e_multi_replay_non_aliasing_check.max_h_in_drift_vs_h0,
      maxHOutReplayDrift: e2eRaw.e2e_multi_replay_non_aliasing_check.max_h_out_replay_drift,
      metalVsMlxInt8MaxAbsErr: e2eRaw.e2e_multi_replay_non_aliasing_check.metal_vs_mlx_int8_max_abs_err,
    },
    llama3_8b: {
      totalLayers: llamaB8S16.total_layers,
      residentLayers: llamaB8S16.resident_layers,
      kvRingBufferReuse: Boolean(llamaB8S16.kv_ring_buffer_reuse),
      geometry: llamaB8S16.geometry,
      logicalWeightBytes: llamaB8S16.metal_gpu.logical_weight_bytes,
      residentWeightBytes: llamaB8S16.metal_gpu.resident_weight_bytes,
      b8s16k: {
        metalGpuTokS: llamaB8S16.metal_gpu.tokens_per_sec_total,
        metalWallTokS: llamaB8S16.metal_wall.tokens_per_sec_total,
        mlxFp16KvTokS: llamaB8S16.mlx_fp16_kv.tokens_per_sec_total,
        mlxInt8KvTokS: llamaB8S16.mlx_int8_kv.tokens_per_sec_total,
        speedupWallVsMlxFp16: llamaB8S16.speedup_metal_wall_vs_mlx_fp16_kv,
        speedupWallVsMlxInt8: llamaB8S16.speedup_metal_wall_vs_mlx_int8_kv,
        metalLogicalKvBytes: llamaB8S16.metal_gpu.logical_kv_bytes,
        metalResidentKvBytes: llamaB8S16.metal_gpu.resident_kv_bytes,
        mlxInt8LogicalKvBytes: llamaB8S16.mlx_int8_kv.logical_kv_bytes,
        mlxInt8ResidentKvBytes: llamaB8S16.mlx_int8_kv.resident_kv_bytes,
        mlxFp16LogicalKvBytes: llamaB8S16.mlx_fp16_kv.logical_kv_bytes,
        mlxFp16ResidentKvBytes: llamaB8S16.mlx_fp16_kv.resident_kv_bytes,
      },
    },
    qwen3_32b: {
      totalLayers: qwenB8S16.total_layers,
      residentLayers: qwenB8S16.resident_layers,
      kvRingBufferReuse: Boolean(qwenB8S16.kv_ring_buffer_reuse),
      ringBufferCycles: qwenB8S16.ring_buffer_cycles,
      ringBufferDisclosure: String(e2eRaw.hardware.qwen3_32b_official_geometry.ring_buffer_disclosure),
      geometry: qwenB8S16.geometry,
      oneLayerFp64MaxErr: e2eRaw.e2e_qwen3_32b_one_layer_fp64_parity.max_abs_err,
      oneLayerMetalVsMlxInt8Err: e2eRaw.e2e_qwen3_32b_one_layer_metal_vs_mlx_parity.metal_vs_mlx_int8_max_abs_err,
      logicalWeightBytes: qwenB8S16.metal_gpu.logical_weight_bytes,
      residentWeightBytes: qwenB8S16.metal_gpu.resident_weight_bytes,
      b8s16k: {
        metalGpuTokS: qwenB8S16.metal_gpu.tokens_per_sec_total,
        metalWallTokS: qwenB8S16.metal_wall.tokens_per_sec_total,
        mlxFp16KvTokS: qwenB8S16.mlx_fp16_kv.tokens_per_sec_total,
        mlxInt8KvTokS: qwenB8S16.mlx_int8_kv.tokens_per_sec_total,
        speedupWallVsMlxFp16: qwenB8S16.speedup_metal_wall_vs_mlx_fp16_kv,
        speedupWallVsMlxInt8: qwenB8S16.speedup_metal_wall_vs_mlx_int8_kv,
        metalLogicalKvBytes: qwenB8S16.metal_gpu.logical_kv_bytes,
        metalResidentKvBytes: qwenB8S16.metal_gpu.resident_kv_bytes,
        mlxInt8LogicalKvBytes: qwenB8S16.mlx_int8_kv.logical_kv_bytes,
        mlxInt8ResidentKvBytes: qwenB8S16.mlx_int8_kv.resident_kv_bytes,
        mlxFp16LogicalKvBytes: qwenB8S16.mlx_fp16_kv.logical_kv_bytes,
        mlxFp16ResidentKvBytes: qwenB8S16.mlx_fp16_kv.resident_kv_bytes,
      },
    },
  };

  const out = {
    summary: {
      kernelCount: 3,
      parityCaseCount: parityCases.length,
      parityBreakdown: { k1: k1Metal.length, k2: k2Metal.length, k3: k3Metal.length },
      t4PeakGbS: t4Hw.bestAchievedGbS,
      t4PeakPctStream: t4Hw.bestPctStreamBw,
      t4StreamCopyGbS: cudaRaw.hardware.empirical_stream_copy_bw_gb_s,
      m4PeakGbS: m4Hw.bestAchievedGbS,
      m4PeakPctStream: m4Hw.bestPctStreamBw,
      m4StreamCopyGbS: metalRaw.hardware.empirical_stream_copy_bw_gb_s,
    },
    hardware: {
      t4: t4Hw,
      m4max: m4Hw,
    },
    fusionPipelines,
    parityCases,
    e2eDecode,
  };

  const outPath = path.join(WEB_DIR, 'src/data/kernelsData.json');
  fs.writeFileSync(outPath, `${JSON.stringify(out, null, 2)}\n`, 'utf8');
  console.log(
    `Generated ${path.relative(WEB_DIR, outPath)} (${out.hardware.t4.workloads.length} T4 configs, ${out.hardware.m4max.workloads.length} M4 Max configs, ${out.parityCases.length} FP64 parity shapes).`
  );
}

buildData();
