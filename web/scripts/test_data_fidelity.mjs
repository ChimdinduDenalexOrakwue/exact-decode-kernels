/**
 * Data Fidelity, Scientific Invariants, SEO, JSON-LD & Anti-Marketing Audit
 * for Exact Decode Kernels web app (`open_problems/kernels_web/` or `web/`).
 *
 * Verifies 100% exact numeric match between `src/data/kernelsData.json` and
 * the archived hardware benchmarks & 24-shape FP64 parity test suites in
 * `open_problems/inference_kernels/` (or parent repo root when synced).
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

const readJson = (absPath) => JSON.parse(fs.readFileSync(absPath, 'utf8'));
const readSrcJson = (relPath) => readJson(path.join(SRC_ROOT, relPath));

function approxEq(a, b, tol = 1e-6, label = '') {
  assert.ok(
    Math.abs(a - b) <= tol,
    `${label}: expected ${a} within ${tol} of ${b} (diff=${Math.abs(a - b)})`
  );
}

console.log('=== Exact Decode Kernels Web Data Fidelity & Hygiene Audit ===');

const data = readJson(path.join(WEB_DIR, 'src/data/kernelsData.json'));
const cuda = readSrcJson('benchmarks/results/nvidia_cuda_triton.json');
const metal = readSrcJson('benchmarks/results/apple_m4_max_metal.json');
const e2e = readSrcJson('benchmarks/results/apple_m4_max_e2e_decode.json');

// 1. Hardware headline & STREAM copy bandwidth fidelity
assert.equal(data.summary.kernelCount, 3, 'Must report exactly 3 fused kernels');
assert.equal(data.summary.parityCaseCount, 24, 'Must embed all 24 FP64 parity shapes');
assert.deepEqual(data.summary.parityBreakdown, { k1: 7, k2: 9, k3: 8 });

approxEq(data.hardware.t4.theoreticalPeakBwGbS, cuda.hardware.theoretical_peak_bw_gb_s, 1e-6, 'T4 theoretical peak BW');
approxEq(data.hardware.t4.empiricalStreamCopyBwGbS, cuda.hardware.empirical_stream_copy_bw_gb_s, 1e-6, 'T4 STREAM copy BW');
approxEq(data.hardware.t4.theoreticalPeakBwGbS, 320.0, 1e-6);
approxEq(data.hardware.t4.empiricalStreamCopyBwGbS, 242.13, 1e-6);
approxEq(data.summary.t4PeakGbS, 242.78, 1e-6, 'T4 best W4A16 BW (242.78 -> 242.8 GB/s)');
approxEq(data.summary.t4PeakPctStream, 100.27, 1e-6, 'T4 best % STREAM (100.27 -> 100.3%)');

approxEq(data.hardware.m4max.theoreticalPeakBwGbS, metal.hardware.theoretical_peak_bw_gb_s, 1e-6, 'M4 Max theoretical peak BW');
approxEq(data.hardware.m4max.empiricalStreamCopyBwGbS, metal.hardware.empirical_stream_copy_bw_gb_s, 1e-6, 'M4 Max STREAM copy BW');
approxEq(data.hardware.m4max.theoreticalPeakBwGbS, 546.0, 1e-6);
approxEq(data.hardware.m4max.empiricalStreamCopyBwGbS, 405.87, 1e-6);
assert.ok(
  data.hardware.m4max.peakFp16Tflops >= 34.1 && data.hardware.m4max.peakFp16Tflops <= 36.8,
  `M4 Max FP16 peak must lie in 34.1..36.8 TFLOP/s (got ${data.hardware.m4max.peakFp16Tflops})`
);
approxEq(data.hardware.m4max.peakFp32Tflops, 18.4, 1e-6, 'M4 Max FP32 peak must be 18.4 TFLOP/s');
assert.ok(
  data.hardware.m4max.peakFp16Label.includes('34.1–36.8') && data.hardware.m4max.peakFp16Label.includes('18.4 FP32'),
  'M4 Max FP16 roof label must clarify ~34.1–36.8 TFLOP/s FP16 vs 18.4 FP32'
);
approxEq(data.summary.m4PeakGbS, 395.04, 1e-6, 'M4 Max best W4A16 BW (395.04 -> 395.0 GB/s)');
approxEq(data.summary.m4PeakPctStream, 97.33, 1e-6, 'M4 Max best % STREAM (97.33 -> 97.3%)');

// 2. Verify every single benchmark entry (14 T4 + 14 M4 Max = 28 configs)
function verifyHardwareEntries(webHw, raw, isCuda) {
  const byId = new Map(webHw.workloads.map((w) => [w.id, w]));
  const prefix = isCuda ? 't4' : 'm4';
  const metricKey = isCuda ? 'triton' : 'metal_gpu';

  // K1 (4 configs)
  assert.equal(raw.kernel1_rmsnorm_rope_kv_quant.length, 4);
  raw.kernel1_rmsnorm_rope_kv_quant.forEach((r, idx) => {
    const w = byId.get(`${prefix}-k1-${idx + 1}`);
    assert.ok(w, `Missing ${prefix}-k1-${idx + 1}`);
    assert.equal(w.label, r.label);
    assert.equal(w.bytes, r[metricKey].bytes);
    assert.equal(w.flops, r[metricKey].flops);
    approxEq(w.fused.medianMs, r[metricKey].median_ms, 1e-6, `${w.id} medianMs`);
    approxEq(w.fused.p95Ms, r[metricKey].p95_ms, 1e-6, `${w.id} p95Ms`);
    approxEq(w.fused.achievedGbS, r[metricKey].achieved_gb_s, 1e-6, `${w.id} achievedGbS`);
    approxEq(w.fused.pctPeakBw, r[metricKey].pct_theoretical_peak_bw, 1e-6, `${w.id} pctPeak`);
    approxEq(w.fused.pctStreamBw, r[metricKey].pct_empirical_peak_bw, 1e-6, `${w.id} pctStream`);
    approxEq(w.parityMaxErr, r.parity_max_q_err, 1e-6, `${w.id} parityMaxErr`);
    assert.equal(w.parityInt8LsbDiff, r.parity_max_int8_lsb_diff);
    if (isCuda) {
      approxEq(w.primarySpeedup, r.speedup_vs_eager, 1e-6, `${w.id} speedup eager`);
      approxEq(w.secondarySpeedup, r.speedup_vs_compile, 1e-6, `${w.id} speedup compile`);
    } else {
      approxEq(w.fused.wallMedianMs, r.metal_wall.median_ms, 1e-6, `${w.id} wallMs`);
      approxEq(w.primarySpeedup, r.speedup_vs_mps_eager_wall_time, 1e-6, `${w.id} speedup wall`);
    }
  });

  // K2 (5 configs)
  assert.equal(raw.kernel2_gqa_decode_int8_kv.length, 5);
  raw.kernel2_gqa_decode_int8_kv.forEach((r, idx) => {
    const w = byId.get(`${prefix}-k2-${idx + 1}`);
    assert.ok(w, `Missing ${prefix}-k2-${idx + 1}`);
    assert.equal(w.label, r.label);
    assert.equal(w.bytes, r[metricKey].bytes);
    assert.equal(w.flops, r[metricKey].flops);
    approxEq(w.fused.medianMs, r[metricKey].median_ms, 1e-6, `${w.id} medianMs`);
    approxEq(w.fused.achievedGbS, r[metricKey].achieved_gb_s, 1e-6, `${w.id} achievedGbS`);
    approxEq(w.fused.pctStreamBw, r[metricKey].pct_empirical_peak_bw, 1e-6, `${w.id} pctStream`);
    approxEq(w.parityMaxErr, r.parity_max_err, 1e-6, `${w.id} parityMaxErr`);
    if (isCuda) {
      approxEq(w.primarySpeedup, r.speedup_vs_int8_dequant_sdpa, 1e-6, `${w.id} vs int8+sdpa`);
      approxEq(w.secondarySpeedup, r.speedup_vs_fp16_sdpa, 1e-6, `${w.id} vs fp16 sdpa`);
    } else {
      approxEq(w.fused.wallMedianMs, r.metal_wall.median_ms, 1e-6, `${w.id} wallMs`);
      approxEq(w.primarySpeedup, r.speedup_vs_mps_int8_dequant_sdpa_wall_time, 1e-6, `${w.id} vs mps int8+sdpa`);
      approxEq(w.secondarySpeedup, r.speedup_vs_mps_fp16_sdpa_wall_time, 1e-6, `${w.id} vs mps fp16`);
    }
  });

  // K3 (5 configs)
  assert.equal(raw.kernel3_w4a16_swiglu_gemv.length, 5);
  raw.kernel3_w4a16_swiglu_gemv.forEach((r, idx) => {
    const w = byId.get(`${prefix}-k3-${idx + 1}`);
    assert.ok(w, `Missing ${prefix}-k3-${idx + 1}`);
    assert.equal(w.label, r.label);
    assert.equal(w.bytes, r[metricKey].bytes);
    assert.equal(w.flops, r[metricKey].flops);
    approxEq(w.fused.medianMs, r[metricKey].median_ms, 1e-6, `${w.id} medianMs`);
    approxEq(w.fused.achievedGbS, r[metricKey].achieved_gb_s, 1e-6, `${w.id} achievedGbS`);
    approxEq(w.fused.pctStreamBw, r[metricKey].pct_empirical_peak_bw, 1e-6, `${w.id} pctStream`);
    approxEq(w.parityMaxErr, r.parity_max_err, 1e-6, `${w.id} parityMaxErr`);
    if (isCuda) {
      approxEq(w.primarySpeedup, r.speedup_vs_w4a16_eager, 1e-6, `${w.id} vs eager`);
      approxEq(w.secondarySpeedup, r.speedup_vs_cublas_fp16_mlp, 1e-6, `${w.id} vs fp16`);
    } else {
      approxEq(w.fused.wallMedianMs, r.metal_wall.median_ms, 1e-6, `${w.id} wallMs`);
      approxEq(w.primarySpeedup, r.speedup_vs_mps_w4a16_eager_wall_time, 1e-6, `${w.id} vs mps eager`);
      approxEq(w.secondarySpeedup, r.speedup_vs_mps_fp16_mlp_wall_time, 1e-6, `${w.id} vs mps fp16`);
    }
  });
}

verifyHardwareEntries(data.hardware.t4, cuda, true);
verifyHardwareEntries(data.hardware.m4max, metal, false);
console.log('✓ Verified all 28/28 hardware benchmark configs (14 Tesla T4 + 14 Apple M4 Max) 100% exact');

// 3. Verify 24 FP64 parity cases & fusion byte traffic formulas
assert.equal(data.parityCases.length, 24, 'Must embed 24 parity shapes');
assert.equal(data.parityCases.filter((c) => c.kernelId === 'k1').length, 7);
assert.equal(data.parityCases.filter((c) => c.kernelId === 'k2').length, 9);
assert.equal(data.parityCases.filter((c) => c.kernelId === 'k3').length, 8);

// Cross-check fusion traffic fusedBytes against archived benchmark byte counts
const fpK1 = data.fusionPipelines.find((p) => p.id === 'k1');
const fpK2 = data.fusionPipelines.find((p) => p.id === 'k2');
const fpK3 = data.fusionPipelines.find((p) => p.id === 'k3');
assert.equal(fpK1.fusedBytes, cuda.kernel1_rmsnorm_rope_kv_quant[1].triton.bytes, 'K1 fusion bytes match Llama3-8B B=16');
assert.equal(fpK2.fusedBytes, cuda.kernel2_gqa_decode_int8_kv[1].triton.bytes, 'K2 fusion bytes match Llama3-8B S=16384');
assert.equal(fpK3.fusedBytes, cuda.kernel3_w4a16_swiglu_gemv[3].triton.bytes, 'K3 fusion bytes match Llama3-70B MLP B=1');
console.log('✓ Verified 24/24 FP64 parity shapes and exact roofline.py fusion byte formulas');

// 3b. Verify E2E decode non-aliasing, official Qwen3-32B n_q=64 geometry, and logical vs resident bytes
const llamaB8S16 = e2e.llama3_8b_32layers.find((r) => r.B === 8 && r.seq_len === 16384);
const qwenB8S16 = e2e.qwen3_32b_64layers.find((r) => r.B === 8 && r.seq_len === 16384);
assert.equal(data.e2eDecode.maxHInDriftAcrossAllPoints, 0.0, 'All timed E2E replays must have 0.0 h_in drift');
assert.equal(data.e2eDecode.maxMetalVsMlxH0DiffAcrossAllPoints, 0.0, 'Metal and MLX timed runners must share bit-identical h0 (0.0 diff)');
assert.equal(data.e2eDecode.allH0Sha256Match, true, 'All 24 E2E points must have matching Metal and MLX h0_sha256');
assert.equal(data.e2eDecode.int8KvScaleDtypes.metalGraph, 'float32', 'MetalGraph INT8 KV scale dtype must be disclosed as float32');
assert.equal(data.e2eDecode.int8KvScaleDtypes.mlxInt8Kv, 'float16', 'MLX INT8-KV scale dtype must be disclosed as float16');
for (const modelKey of ['llama3_8b', 'qwen3_32b']) {
  const chk = data.e2eDecode.w4a16DistributionChecks[modelKey];
  assert.equal(chk.matched_distribution_verified, true, `${modelKey} W4A16 nibble distribution must be verified`);
  assert.ok(chk.metal_topbit_rate >= 0.42 && chk.metal_topbit_rate <= 0.58, `${modelKey} Metal top-bit rate out of range`);
  assert.ok(chk.mlx_topbit_rate >= 0.42 && chk.mlx_topbit_rate <= 0.58, `${modelKey} MLX top-bit rate out of range`);
  assert.equal(chk.metal_lane7_unique_nibbles, 16);
  assert.equal(chk.mlx_lane7_unique_nibbles, 16);
}
assert.equal(data.e2eDecode.multiReplayCheck.maxHInDriftVsH0, 0.0, 'Multi-replay check h_in drift must be 0.0');
assert.equal(data.e2eDecode.multiReplayCheck.maxHOutReplayDrift, 0.0, 'Multi-replay check h_out drift must be 0.0');
assert.equal(data.e2eDecode.qwen3_32b.geometry.n_q, 64, 'Official Qwen3-32B must have n_q=64');
assert.equal(data.e2eDecode.qwen3_32b.geometry.q_dim, 8192, 'Official Qwen3-32B must have q_dim=8192');
assert.equal(data.e2eDecode.qwen3_32b.geometry.d_model, 5120, 'Official Qwen3-32B must have d_model=5120');
assert.equal(data.e2eDecode.qwen3_32b.kvRingBufferReuse, true, 'Qwen3-32B must disclose KV ring-buffer reuse');
assert.equal(data.e2eDecode.qwen3_32b.logicalWeightBytes, qwenB8S16.metal_gpu.logical_weight_bytes);
assert.equal(data.e2eDecode.qwen3_32b.residentWeightBytes, qwenB8S16.metal_gpu.resident_weight_bytes);
assert.equal(data.e2eDecode.qwen3_32b.b8s16k.metalLogicalKvBytes, qwenB8S16.metal_gpu.logical_kv_bytes);
assert.equal(data.e2eDecode.qwen3_32b.b8s16k.metalResidentKvBytes, qwenB8S16.metal_gpu.resident_kv_bytes);
assert.equal(data.e2eDecode.llama3_8b.kvRingBufferReuse, false, 'Llama-3-8B has 32/32 distinct layers');
assert.equal(data.e2eDecode.llama3_8b.b8s16k.metalLogicalKvBytes, llamaB8S16.metal_gpu.logical_kv_bytes);
assert.equal(data.e2eDecode.llama3_8b.b8s16k.metalResidentKvBytes, llamaB8S16.metal_gpu.resident_kv_bytes);
approxEq(data.e2eDecode.llama3_8b.b8s16k.metalWallTokS, llamaB8S16.metal_wall.tokens_per_sec_total, 1e-6);
approxEq(data.e2eDecode.qwen3_32b.b8s16k.metalWallTokS, qwenB8S16.metal_wall.tokens_per_sec_total, 1e-6);
console.log('✓ Verified E2E decode non-aliasing (0.0 drift), Qwen3-32B n_q=64, and distinct logical vs resident bytes');

// 4. Static SEO, JSON-LD, anti-marketing, zero-UI-narration, PII & CSS radius audit
const srcFiles = [];
function collectFiles(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (['node_modules', 'dist'].includes(entry.name)) continue;
      collectFiles(full);
    } else if (/\.(js|ts|tsx|css|html|json)$/.test(entry.name)) {
      srcFiles.push(full);
    }
  }
}
collectFiles(path.join(WEB_DIR, 'src'));
srcFiles.push(path.join(WEB_DIR, 'index.html'));

const forbidden = [
  { re: new RegExp(['', 'Users', ''].join('/')), label: 'local home path (macOS)' },
  { re: new RegExp(['', 'home', ''].join('/')), label: 'local home path (Linux)' },
  { re: /@[a-z0-9.-]+\.(com|edu|org|io)/i, label: 'personal email' },
  { re: /Independent Researcher/i, label: 'placeholder affiliation' },
  { re: /\bin seconds\b/i, label: 'marketing fluff ("in seconds")' },
  { re: /\bin minutes\b/i, label: 'marketing fluff ("in minutes")' },
  { re: /\bzero extra\b/i, label: 'marketing fluff ("zero extra")' },
  { re: /Never take on faith/i, label: 'marketing fluff ("Never take on faith")' },
  { re: /REPRODUCE LOCALLY/i, label: 'ALL-CAPS promotional kicker' },
  { re: /\bOPEN CODE\b/, label: 'ALL-CAPS promotional kicker ("OPEN CODE")' },
  { re: /\bClick any\b/i, label: 'UI self-narration ("Click any")' },
  { re: /\bDrag the slider\b/i, label: 'UI self-narration ("Drag the slider")' },
  { re: /\bSlide below\b/i, label: 'UI self-narration ("Slide below")' },
  { re: /each sit in their own tab/i, label: 'UI self-narration' },
  { re: /research-index-4t5\.pages\.dev/i, label: 'legacy Research Hub URL (must use denalex-computational-science.pages.dev)' },
  { re: /DeepSeek/i, label: 'retracted DeepSeek-V3 MLA 61L baseline claim' },
  { re: /\bMLA\b/, label: 'retracted MLA 61L baseline claim' },
  { re: /754[×x]/i, label: 'retracted strawman 754x dispatch claim' },
  { re: /FP16 Roof 18\.4/i, label: 'incorrect M4 Max FP16 roof 18.4 TFLOP/s (18.4 is FP32)' },
];

for (const file of srcFiles) {
  const content = fs.readFileSync(file, 'utf8');
  for (const { re, label } of forbidden) {
    assert.ok(!re.test(content), `Forbidden ${label} found in ${path.relative(WEB_DIR, file)}`);
  }
}

// Verify CSS border-radius <= 4px
const css = fs.readFileSync(path.join(WEB_DIR, 'src/styles.css'), 'utf8');
for (const m of css.matchAll(/border-radius:\s*([^;]+);/g)) {
  const r = m[1].trim();
  if (r.startsWith('var(')) continue;
  const px = parseFloat(r);
  assert.ok(!r.includes('%') && Number.isFinite(px) && px <= 4, `CSS border-radius exceeds 4px: ${r}`);
}

// Verify clipboard failure fallback
const verifySrc = fs.readFileSync(path.join(WEB_DIR, 'src/components/VerifyAndFooter.tsx'), 'utf8');
assert.ok(verifySrc.includes('Copy failed'), 'VerifyAndFooter.tsx must handle clipboard rejection with "Copy failed"');
assert.ok(verifySrc.includes('ORCID 0009-0003-9851-042X'), 'Footer must include ORCID');

// Verify index.html SEO, GSC tag, canonical, OG/Twitter, JSON-LD
const indexHtml = fs.readFileSync(path.join(WEB_DIR, 'index.html'), 'utf8');
assert.ok(
  indexHtml.includes('<meta name="google-site-verification" content="U-E8xKVDxbhBj_RisvpPZyOuj7DyT2pfe4CWHTujunQ" />'),
  'index.html missing exact google-site-verification tag'
);
assert.ok(
  indexHtml.includes('<link rel="canonical" href="https://exact-decode-kernels.pages.dev/" />'),
  'index.html missing canonical link'
);
assert.ok(
  indexHtml.includes('https://denalex-computational-science.pages.dev/'),
  'index.html missing Research Hub link'
);
assert.ok(
  indexHtml.includes('https://exact-decode-kernels.pages.dev/og-image.png'),
  'index.html missing og-image.png URL'
);
assert.ok(
  indexHtml.includes('https://doi.org/10.5281/zenodo.25245315'),
  'index.html missing live Concept DOI https://doi.org/10.5281/zenodo.25245315'
);
const typesSrc = fs.readFileSync(path.join(WEB_DIR, 'src/data/types.ts'), 'utf8');
assert.ok(
  typesSrc.includes('https://doi.org/10.5281/zenodo.25245315'),
  'src/data/types.ts missing live Concept DOI https://doi.org/10.5281/zenodo.25245315'
);

const ldMatch = indexHtml.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/);
assert.ok(ldMatch, 'index.html missing application/ld+json');
const ld = JSON.parse(ldMatch[1]);
const graph = Array.isArray(ld['@graph']) ? ld['@graph'] : [ld];
const hasType = (node, t) => (Array.isArray(node?.['@type']) ? node['@type'].includes(t) : node?.['@type'] === t);
const webSiteNode = graph.find((n) => hasType(n, 'WebSite'));
const appNode = graph.find((n) => hasType(n, 'WebApplication'));
const personNode = graph.find((n) => hasType(n, 'Person'));
assert.ok(webSiteNode && webSiteNode.url === 'https://exact-decode-kernels.pages.dev/', 'Valid WebSite JSON-LD node');
assert.ok(appNode && appNode.license === 'https://opensource.org/licenses/MIT', 'WebApplication license must be MIT');
assert.equal(
  appNode.codeRepository,
  'https://github.com/ChimdinduDenalexOrakwue/exact-decode-kernels',
  'WebApplication codeRepository must match exact-decode-kernels'
);
assert.ok(
  personNode &&
    personNode.name === 'Chimdindu Denalex Orakwue' &&
    personNode['@id'] === 'https://orcid.org/0009-0003-9851-042X',
  'Person JSON-LD must include author name and ORCID'
);

// Verify public static files
const robotsTxt = fs.readFileSync(path.join(WEB_DIR, 'public/robots.txt'), 'utf8');
assert.ok(robotsTxt.includes('Sitemap: https://exact-decode-kernels.pages.dev/sitemap.xml'));
const sitemapXml = fs.readFileSync(path.join(WEB_DIR, 'public/sitemap.xml'), 'utf8');
assert.ok(sitemapXml.includes('<loc>https://exact-decode-kernels.pages.dev/</loc>'));
assert.ok(sitemapXml.includes('<lastmod>2026-12-05</lastmod>'));
const headersTxt = fs.readFileSync(path.join(WEB_DIR, 'public/_headers'), 'utf8');
assert.ok(headersTxt.includes('https://exact-decode-kernels.pages.dev/*'));
assert.ok(headersTxt.includes('X-Robots-Tag: index, follow'));

const keyFiles = fs
  .readdirSync(path.join(WEB_DIR, 'public'))
  .filter((f) => /^[0-9a-f]{32}\.txt$/.test(f));
assert.equal(keyFiles.length, 1, 'public/ must contain exactly one 32-hex IndexNow key file');
assert.equal(
  fs.readFileSync(path.join(WEB_DIR, 'public', keyFiles[0]), 'utf8').trim(),
  keyFiles[0].replace(/\.txt$/, ''),
  'IndexNow key file content must match its filename'
);

console.log(`✓ Verified SEO, GSC meta tag, JSON-LD, anti-marketing, zero-PII, and CSS invariants across ${srcFiles.length} files`);
console.log('=== ALL EXACT DECODE KERNELS FIDELITY & HYGIENE CHECKS PASSED ===');
