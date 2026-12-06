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
}

export const RESEARCH_HUB_URL = 'https://denalex-computational-science.pages.dev/';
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
