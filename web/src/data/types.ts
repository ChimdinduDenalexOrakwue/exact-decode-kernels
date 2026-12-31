export type HardwareId = 't4' | 'm4max';
export type KernelId = 'k1' | 'k2' | 'k3';
export type KernelFilter = 'all' | KernelId;

export interface BaselineMetric {
  id: string;
  name: string;
  medianMs: number;
  achievedGbS: number;
  achievedTflops: number;
  speedup: number;
  speedupGpu?: number;
}

export interface FusedMetric {
  medianMs: number;
  p95Ms: number;
  wallMedianMs?: number;
  wallP95Ms?: number;
  achievedGbS: number;
  achievedTflops: number;
  pctPeakBw: number;
  pctStreamBw: number;
}

export interface WorkloadEntry {
  id: string;
  kernelId: KernelId;
  label: string;
  shapeText: string;
  params: Record<string, number | undefined>;
  bytes: number;
  flops: number;
  arithmeticIntensity: number;
  fused: FusedMetric;
  baselines: BaselineMetric[];
  primarySpeedupLabel: string;
  primarySpeedup: number;
  secondarySpeedupLabel: string;
  secondarySpeedup: number;
  parityMaxErr: number;
  parityInt8LsbDiff?: number;
}

export interface HardwareDataset {
  id: HardwareId;
  shortName: string;
  backendLabel: string;
  archTag: string;
  memoryKind: string;
  stack: string;
  theoreticalPeakBwGbS: number;
  empiricalStreamCopyBwGbS: number;
  peakFp16Tflops: number;
  peakFp32Tflops?: number;
  peakFp16Label?: string;
  ridgeFp16FlopPerByte?: string;
  ridgeFp32FlopPerByte?: number;
  cacheFlushMib: number;
  cacheLabel: string;
  l2OrSlcMb: number;
  bestWorkloadId: string;
  bestAchievedGbS: number;
  bestPctStreamBw: number;
  bestPctPeakBw: number;
  workloads: WorkloadEntry[];
}

export interface FusionPipeline {
  id: KernelId;
  shortTitle: string;
  symbol: string;
  exampleConfig: string;
  unfusedLaunches: string;
  fusedLaunches: string;
  unfusedStages: Array<{ label: string; mem: string }>;
  fusedStages: string[];
  fusedBytes: number;
  denseFp16Bytes: number | null;
  denseFp16Label: string | null;
  unfusedBytes: number;
  unfusedLabel: string;
  reductionVsUnfused: number;
  reductionVsFp16: number | null;
  note: string;
}

export interface ParityCase {
  id: string;
  kernelId: KernelId;
  kernelLabel: string;
  shape: string;
  gqaRatio: string;
  regime: string;
  isEdge: boolean;
  tolerance: string;
  featureTag: string;
}

export interface E2eModelGeometry {
  d_model: number;
  n_q: number;
  n_kv: number;
  d_head: number;
  q_dim: number;
  d_ff: number;
  G: number;
}

export interface E2ePointMetrics {
  metalGpuTokS: number;
  metalWallTokS: number;
  mlxFp16KvTokS: number;
  mlxInt8KvTokS: number;
  speedupWallVsMlxFp16: number;
  speedupWallVsMlxInt8: number;
  metalLogicalKvBytes: number;
  metalResidentKvBytes: number;
  mlxInt8LogicalKvBytes: number;
  mlxInt8ResidentKvBytes: number;
  mlxFp16LogicalKvBytes: number;
  mlxFp16ResidentKvBytes: number;
}

export interface W4a16DistributionCheck {
  label: string;
  sample_words: number;
  metal_topbit_count: number;
  metal_topbit_rate: number;
  metal_lane7_unique_nibbles: number;
  mlx_topbit_count: number | null;
  mlx_topbit_rate: number | null;
  mlx_lane7_unique_nibbles: number | null;
  matched_distribution_verified: boolean;
}

export interface E2eDecodeSummary {
  mlxVersion: string;
  streamCopyBeforeGbS: number;
  streamCopyAfterGbS: number;
  hiddenStateReplayMode: string;
  maxHInDriftAcrossAllPoints: number;
  maxMetalVsMlxH0DiffAcrossAllPoints: number;
  allH0Sha256Match: boolean;
  int8KvScaleDtypes: {
    metalGraph: string;
    mlxInt8Kv: string;
  };
  w4a16DistributionChecks: {
    llama3_8b: W4a16DistributionCheck;
    qwen3_32b: W4a16DistributionCheck;
  };
  multiReplayCheck: {
    replaysExecuted: number;
    maxHInDriftVsH0: number;
    maxHOutReplayDrift: number;
    metalVsMlxInt8MaxAbsErr: number;
  };
  llama3_8b: {
    totalLayers: number;
    residentLayers: number;
    kvRingBufferReuse: boolean;
    geometry: E2eModelGeometry;
    logicalWeightBytes: number;
    residentWeightBytes: number;
    b8s16k: E2ePointMetrics;
  };
  qwen3_32b: {
    totalLayers: number;
    residentLayers: number;
    kvRingBufferReuse: boolean;
    ringBufferCycles: number;
    ringBufferDisclosure: string;
    geometry: E2eModelGeometry;
    oneLayerFp64MaxErr: number;
    oneLayerMetalVsMlxInt8Err: number;
    logicalWeightBytes: number;
    residentWeightBytes: number;
    b8s16k: E2ePointMetrics;
  };
}

export interface KernelsData {
  summary: {
    kernelCount: number;
    parityCaseCount: number;
    parityBreakdown: { k1: number; k2: number; k3: number };
    t4PeakGbS: number;
    t4PeakPctStream: number;
    t4StreamCopyGbS: number;
    m4PeakGbS: number;
    m4PeakPctStream: number;
    m4StreamCopyGbS: number;
  };
  hardware: Record<HardwareId, HardwareDataset>;
  fusionPipelines: FusionPipeline[];
  parityCases: ParityCase[];
  e2eDecode: E2eDecodeSummary;
}

export const RESEARCH_HUB_URL = 'https://denalex-computational-science.pages.dev/';
export const PAPER_DOI_URL = 'https://doi.org/10.5281/zenodo.25245315';
export const GITHUB_REPO_URL = 'https://github.com/ChimdinduDenalexOrakwue/exact-decode-kernels';
export const ORCID_URL = 'https://orcid.org/0009-0003-9851-042X';
export const CANONICAL_URL = 'https://exact-decode-kernels.pages.dev/';

export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(1)} KB`;
  return `${bytes} B`;
}

export function formatErr(val: number): string {
  if (val === 0) return '0.00e+0';
  return val.toExponential(2);
}
