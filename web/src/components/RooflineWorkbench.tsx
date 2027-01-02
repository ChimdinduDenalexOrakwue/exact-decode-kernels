import { useMemo, useState } from 'react';
import rawData from '../data/kernelsData.json';
import {
  formatBytes,
  formatErr,
  type HardwareId,
  type KernelFilter,
  type KernelsData,
  type WorkloadEntry,
} from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';
import { VideoExplainer } from './VideoExplainer.tsx';

const data = rawData as KernelsData;

const KERNEL_TABS: Array<{ id: KernelFilter; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'k3', label: 'SwiGLU' },
  { id: 'k2', label: 'GQA' },
  { id: 'k1', label: 'RMSNorm' },
];

const KERNEL_BADGE: Record<'k1' | 'k2' | 'k3', string> = {
  k1: 'K1',
  k2: 'K2',
  k3: 'K3',
};

function BandwidthChart({
  workloads,
  selectedId,
  onSelect,
  peakBw,
  streamBw,
}: {
  workloads: WorkloadEntry[];
  selectedId: string;
  onSelect: (id: string) => void;
  peakBw: number;
  streamBw: number;
}) {
  const rowH = 27;
  const padTop = 30;
  const padBottom = 22;
  const padLeft = 208;
  const padRight = 64;
  const width = 680;
  const plotW = width - padLeft - padRight;
  const height = padTop + workloads.length * rowH + padBottom;
  const maxVal = Math.max(peakBw * 1.04, ...workloads.map((w) => w.fused.achievedGbS * 1.08));

  const toX = (gbS: number) => padLeft + (Math.max(0, gbS) / maxVal) * plotW;
  const xStream = toX(streamBw);
  const xPeak = toX(peakBw);

  const ticks = peakBw > 400 ? [0, 150, 300, 450, 546] : [0, 80, 160, 240, 320];

  return (
    <svg
      className="chart-svg"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Achieved memory bandwidth by kernel workload compared with STREAM copy and theoretical peak"
    >
      {/* Vertical grid & ticks */}
      {ticks.map((t) => {
        const x = toX(t);
        return (
          <g key={t}>
            <line
              x1={x}
              y1={padTop - 4}
              x2={x}
              y2={height - padBottom}
              stroke="#ECE9E0"
              strokeWidth="1"
            />
            <text
              x={x}
              y={height - 8}
              textAnchor="middle"
              className="svg-tick mono"
            >
              {t}
            </text>
          </g>
        );
      })}
      <text
        x={width - padRight + 4}
        y={height - 8}
        textAnchor="start"
        className="svg-tick-unit mono"
      >
        GB/s
      </text>

      {/* Empirical STREAM copy reference line */}
      <line
        x1={xStream}
        y1={padTop - 8}
        x2={xStream}
        y2={height - padBottom}
        stroke="#16735B"
        strokeWidth="1.4"
        strokeDasharray="4 3"
      />
      <text
        x={xStream - 4}
        y={16}
        textAnchor="end"
        className="svg-ref-pine mono"
      >
        STREAM {streamBw.toFixed(1)}
      </text>

      {/* Theoretical peak reference line */}
      <line
        x1={xPeak}
        y1={padTop - 8}
        x2={xPeak}
        y2={height - padBottom}
        stroke="#5C6573"
        strokeWidth="1.2"
        strokeDasharray="2 3"
      />
      <text
        x={Math.min(xPeak + 4, width - 6)}
        y={16}
        textAnchor={xPeak + 72 > width ? 'end' : 'start'}
        className="svg-ref-muted mono"
      >
        Peak {peakBw.toFixed(0)}
      </text>

      {/* Rows */}
      {workloads.map((w, idx) => {
        const y = padTop + idx * rowH;
        const active = w.id === selectedId;
        const fusedW = Math.max(2, toX(w.fused.achievedGbS) - padLeft);
        const bestBaseBw = Math.max(...w.baselines.map((b) => b.achievedGbS));
        const eagerBw = w.baselines[0]?.achievedGbS ?? 0;
        const baseW = Math.max(1.5, toX(bestBaseBw) - padLeft);
        const eagerW = Math.max(1.5, toX(eagerBw) - padLeft);

        return (
          <g
            key={w.id}
            className="chart-row-group"
            onClick={() => onSelect(w.id)}
            role="button"
            tabIndex={0}
            aria-label={`${w.label}: ${w.fused.achievedGbS.toFixed(1)} GB/s`}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onSelect(w.id);
              }
            }}
          >
            <rect
              x={2}
              y={y + 1}
              width={width - 4}
              height={rowH - 2}
              rx={2}
              fill={active ? '#EBF6F2' : 'transparent'}
              stroke={active ? '#C0E2D5' : 'transparent'}
              strokeWidth="1"
            />
            {/* Kernel tag */}
            <rect
              x={8}
              y={y + 6}
              width={24}
              height={14}
              rx={2}
              fill={active ? '#16735B' : '#EFECE3'}
            />
            <text
              x={20}
              y={y + 16.5}
              textAnchor="middle"
              className={`svg-ktag mono${active ? ' active' : ''}`}
            >
              {KERNEL_BADGE[w.kernelId]}
            </text>

            {/* Workload label */}
            <text
              x={38}
              y={y + 16.5}
              className={`svg-row-label${active ? ' active' : ''}`}
            >
              {w.label}
            </text>

            {/* Bar track */}
            <rect
              x={padLeft}
              y={y + 5}
              width={plotW}
              height={9.5}
              rx={1.5}
              fill={active ? '#DFECE7' : '#F3F1EA'}
            />
            {/* Fused achieved BW bar */}
            <rect
              x={padLeft}
              y={y + 5}
              width={fusedW}
              height={9.5}
              rx={1.5}
              fill={active ? '#16735B' : '#2C826A'}
            />
            {/* Best baseline thin bar */}
            <rect
              x={padLeft}
              y={y + 16.5}
              width={baseW}
              height={3.5}
              rx={1}
              fill="#2457C5"
              opacity={0.82}
            />
            {/* Eager baseline thin marker */}
            <rect
              x={padLeft}
              y={y + 21}
              width={eagerW}
              height={2.5}
              rx={1}
              fill="#C84B31"
              opacity={0.85}
            />

            {/* Right value */}
            <text
              x={width - 8}
              y={y + 16.5}
              textAnchor="end"
              className={`svg-row-val mono${active ? ' active' : ''}`}
            >
              {w.fused.achievedGbS.toFixed(1)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function LogRooflineChart({
  workloads,
  selectedId,
  onSelect,
  peakBw,
  streamBw,
  peakTflops,
  peakTflopsLabel,
}: {
  workloads: WorkloadEntry[];
  selectedId: string;
  onSelect: (id: string) => void;
  peakBw: number;
  streamBw: number;
  peakTflops: number;
  peakTflopsLabel?: string;
}) {
  const width = 680;
  const height = 372;
  const padLeft = 58;
  const padRight = 24;
  const padTop = 26;
  const padBottom = 42;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const minAi = 1;
  const maxAi = 100;
  const minPerf = 1; // GFLOP/s
  const maxPerf = 100000; // 100 TFLOP/s

  const toX = (ai: number) => {
    const clamped = Math.max(minAi, Math.min(maxAi, ai));
    return padLeft + ((Math.log10(clamped) - Math.log10(minAi)) / (Math.log10(maxAi) - Math.log10(minAi))) * plotW;
  };
  const toY = (gflops: number) => {
    const clamped = Math.max(minPerf, Math.min(maxPerf, gflops));
    return (
      padTop +
      plotH -
      ((Math.log10(clamped) - Math.log10(minPerf)) / (Math.log10(maxPerf) - Math.log10(minPerf))) * plotH
    );
  };

  const peakGflops = peakTflops * 1000;
  const buildCeilingPath = (bw: number) => {
    const pts: string[] = [];
    for (let i = 0; i <= 60; i++) {
      const ai = Math.pow(10, (i / 60) * 2);
      const perf = Math.min(bw * ai, peakGflops);
      pts.push(`${i === 0 ? 'M' : 'L'}${toX(ai).toFixed(1)},${toY(perf).toFixed(1)}`);
    }
    return pts.join(' ');
  };

  const xTicks = [1, 2, 5, 10, 20, 50, 100];
  const yTicks: Array<{ val: number; label: string }> = [
    { val: 1, label: '1' },
    { val: 10, label: '10' },
    { val: 100, label: '100' },
    { val: 1000, label: '1k' },
    { val: 10000, label: '10k' },
    { val: 100000, label: '100k' },
  ];

  const selected = workloads.find((w) => w.id === selectedId) ?? workloads[0];
  const selX = selected ? toX(selected.arithmeticIntensity) : padLeft;
  const selY = selected ? toY(Math.max(minPerf, selected.fused.achievedTflops * 1000)) : padTop;
  const calloutRight = selX < width - 220;

  return (
    <svg
      className="chart-svg"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Log-log roofline chart plotting arithmetic intensity against achieved GFLOP/s"
    >
      {/* Grid */}
      {xTicks.map((t) => {
        const x = toX(t);
        return (
          <g key={`x-${t}`}>
            <line x1={x} y1={padTop} x2={x} y2={padTop + plotH} stroke="#ECE9E0" strokeWidth="1" />
            <text x={x} y={height - 20} textAnchor="middle" className="svg-tick mono">
              {t}
            </text>
          </g>
        );
      })}
      {yTicks.map((t) => {
        const y = toY(t.val);
        return (
          <g key={`y-${t.val}`}>
            <line x1={padLeft} y1={y} x2={width - padRight} y2={y} stroke="#ECE9E0" strokeWidth="1" />
            <text x={padLeft - 8} y={y + 3.5} textAnchor="end" className="svg-tick mono">
              {t.label}
            </text>
          </g>
        );
      })}

      {/* Axes */}
      <line x1={padLeft} y1={padTop} x2={padLeft} y2={padTop + plotH} stroke="#C5C1B5" strokeWidth="1.2" />
      <line x1={padLeft} y1={padTop + plotH} x2={width - padRight} y2={padTop + plotH} stroke="#C5C1B5" strokeWidth="1.2" />

      <text x={padLeft + plotW / 2} y={height - 4} textAnchor="middle" className="svg-axis-label">
        Arithmetic Intensity (FLOP / byte)
      </text>
      <text
        x={14}
        y={padTop + plotH / 2}
        textAnchor="middle"
        transform={`rotate(-90 14 ${padTop + plotH / 2})`}
        className="svg-axis-label"
      >
        GFLOP/s
      </text>

      {/* Hardware Roofs */}
      <path d={buildCeilingPath(peakBw)} fill="none" stroke="#14181F" strokeWidth="1.8" />
      <path d={buildCeilingPath(streamBw)} fill="none" stroke="#16735B" strokeWidth="1.5" strokeDasharray="5 3" />

      {/* Roof annotations */}
      <text
        x={width - padRight - 4}
        y={toY(peakGflops) - 6}
        textAnchor="end"
        className="svg-ref-muted mono"
      >
        FP16 Roof {peakTflopsLabel ?? `${peakTflops.toFixed(1)} TFLOP/s`} · Peak {peakBw.toFixed(0)} GB/s
      </text>
      <text
        x={toX(2.4)}
        y={toY(streamBw * 2.4) + 14}
        textAnchor="start"
        className="svg-ref-pine mono"
      >
        STREAM {streamBw.toFixed(1)} GB/s
      </text>

      {/* Data points */}
      {workloads.map((w) => {
        const x = toX(w.arithmeticIntensity);
        const yFused = toY(Math.max(minPerf, w.fused.achievedTflops * 1000));
        const eager = w.baselines[0];
        const yEager = toY(Math.max(minPerf, (eager?.achievedTflops ?? 0.001) * 1000));
        const active = w.id === selectedId;

        return (
          <g
            key={w.id}
            className="chart-row-group"
            onClick={() => onSelect(w.id)}
            role="button"
            tabIndex={0}
            aria-label={`${w.label}: ${w.fused.achievedGbS.toFixed(1)} GB/s`}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onSelect(w.id);
              }
            }}
          >
            <line
              x1={x}
              y1={yFused}
              x2={x}
              y2={yEager}
              stroke={active ? '#16735B' : '#C5C1B5'}
              strokeWidth={active ? 1.5 : 1}
              strokeDasharray="2 2"
            />
            <circle
              cx={x}
              cy={yEager}
              r={active ? 4 : 3}
              fill="#FAF9F6"
              stroke="#C84B31"
              strokeWidth="1.5"
            />
            {active && (
              <rect
                x={x - 7}
                y={yFused - 7}
                width={14}
                height={14}
                rx={2}
                fill="none"
                stroke="#16735B"
                strokeWidth="1.5"
              />
            )}
            <rect
              x={x - 4}
              y={yFused - 4}
              width={8}
              height={8}
              rx={1}
              fill={active ? '#16735B' : '#2457C5'}
            />
          </g>
        );
      })}

      {/* Active callout */}
      {selected && (
        <g pointerEvents="none">
          <rect
            x={calloutRight ? selX + 12 : selX - 188}
            y={Math.max(padTop + 4, Math.min(selY - 18, padTop + plotH - 42))}
            width={176}
            height={36}
            rx={2}
            fill="#FFFFFF"
            stroke="#16735B"
            strokeWidth="1"
          />
          <text
            x={calloutRight ? selX + 20 : selX - 180}
            y={Math.max(padTop + 4, Math.min(selY - 18, padTop + plotH - 42)) + 14}
            className="svg-callout-title"
          >
            {selected.label.length > 23 ? `${selected.label.slice(0, 22)}…` : selected.label}
          </text>
          <text
            x={calloutRight ? selX + 20 : selX - 180}
            y={Math.max(padTop + 4, Math.min(selY - 18, padTop + plotH - 42)) + 28}
            className="svg-callout-sub mono"
          >
            {selected.fused.achievedGbS.toFixed(1)} GB/s · {selected.fused.pctStreamBw.toFixed(1)}% STREAM
          </text>
        </g>
      )}
    </svg>
  );
}

export function RooflineWorkbench() {
  const [hwId, setHwId] = useState<HardwareId>('t4');
  const [kernelFilter, setKernelFilter] = useState<KernelFilter>('all');
  const [chartMode, setChartMode] = useState<'bandwidth' | 'roofline'>('bandwidth');
  const [selectedByHw, setSelectedByHw] = useState<Record<HardwareId, string>>({
    t4: data.hardware.t4.bestWorkloadId,
    m4max: data.hardware.m4max.bestWorkloadId,
  });

  const hw = data.hardware[hwId];

  const filteredWorkloads = useMemo(() => {
    if (kernelFilter === 'all') return hw.workloads;
    return hw.workloads.filter((w) => w.kernelId === kernelFilter);
  }, [hw, kernelFilter]);

  const activeWorkload = useMemo(() => {
    const chosen = selectedByHw[hwId];
    return filteredWorkloads.find((w) => w.id === chosen) ?? filteredWorkloads[0];
  }, [filteredWorkloads, hwId, selectedByHw]);

  const selectWorkload = (id: string) => {
    setSelectedByHw((prev) => ({ ...prev, [hwId]: id }));
  };

  return (
    <section id="roofline" className="hero-section">
      <div className="container">
        {/* Hero Title */}
        <div className="hero-header">
          <div>
            <h1 className="hero-title">
              GPU Decode Kernels
              <InfoTooltip
                ariaLabel="About fused GPU decode kernels"
                title="Why AI Decoding Waits on Memory"
                content="When a language model writes one token at a time, the GPU spends most of its time hauling weights and cached history from main memory rather than doing math. Combining multiple steps into one on-chip kernel cuts extra memory round-trips so hardware runs closer to its true memory bandwidth while staying numerically exact against 64-bit reference code."
              />
            </h1>
          </div>
        </div>

        {/* Explainer Cinema Stage */}
        <VideoExplainer
          slug="gpu_serving_kernels"
          title="Why Modern GPUs Spend Most of Their Time Waiting for Memory"
          durationLabel="2:46"
          version="198f7881"
        />

        {/* Main Hardware Roofline & Bandwidth Workbench Card */}
        <div className="card workbench-card">
          <div className="workbench-toolbar">
            <div className="toolbar-group" role="tablist" aria-label="GPU Hardware">
              <button
                type="button"
                role="tab"
                aria-selected={hwId === 't4'}
                className={`seg-btn${hwId === 't4' ? ' active' : ''}`}
                onClick={() => setHwId('t4')}
              >
                Tesla T4
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={hwId === 'm4max'}
                className={`seg-btn${hwId === 'm4max' ? ' active' : ''}`}
                onClick={() => setHwId('m4max')}
              >
                M4 Max
              </button>
            </div>

            <div className="toolbar-right">
              <div className="pill-group" role="group" aria-label="Kernel filter">
                {KERNEL_TABS.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    className={`pill-btn${kernelFilter === t.id ? ' active' : ''}`}
                    onClick={() => setKernelFilter(t.id)}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              <div className="pill-group" role="group" aria-label="Chart mode">
                <button
                  type="button"
                  className={`pill-btn${chartMode === 'bandwidth' ? ' active' : ''}`}
                  onClick={() => setChartMode('bandwidth')}
                >
                  Bandwidth
                </button>
                <button
                  type="button"
                  className={`pill-btn${chartMode === 'roofline' ? ' active' : ''}`}
                  onClick={() => setChartMode('roofline')}
                >
                  Roofline
                </button>
              </div>
            </div>
          </div>

          <div className="workbench-grid">
            {/* Left: Interactive SVG Chart */}
            <div className="workbench-chart-pane">
              <div className="pane-header">
                <div className="pane-title-row">
                  <span className="pane-title">
                    {hw.shortName}
                  </span>
                  <InfoTooltip
                    ariaLabel="Hardware specs and cold-cache method"
                    title={`${hw.shortName} Test Method`}
                    content={
                      hw.peakFp32Tflops !== undefined
                        ? `Before every timed run, we flush ${hw.cacheFlushMib} MiB of ${hw.cacheLabel} cache so numbers reflect main-memory speed. M4 Max dense FP16 peak is ~34.1–36.8 TFLOP/s (ridge ${hw.ridgeFp16FlopPerByte} FLOP/byte), while ${hw.peakFp32Tflops.toFixed(1)} TFLOP/s is FP32 (ridge ${hw.ridgeFp32FlopPerByte}). Stack: ${hw.stack}.`
                        : `Before every timed run, we flush ${hw.cacheFlushMib} MiB of ${hw.cacheLabel} cache so numbers reflect real main-memory speed. Bandwidth divides the minimum bytes the math needs by the median GPU kernel time. Stack: ${hw.stack}.`
                    }
                  />
                </div>
              </div>

              <div className="chart-wrap">
                {chartMode === 'bandwidth' ? (
                  <BandwidthChart
                    workloads={filteredWorkloads}
                    selectedId={activeWorkload.id}
                    onSelect={selectWorkload}
                    peakBw={hw.theoreticalPeakBwGbS}
                    streamBw={hw.empiricalStreamCopyBwGbS}
                  />
                ) : (
                  <LogRooflineChart
                    workloads={filteredWorkloads}
                    selectedId={activeWorkload.id}
                    onSelect={selectWorkload}
                    peakBw={hw.theoreticalPeakBwGbS}
                    streamBw={hw.empiricalStreamCopyBwGbS}
                    peakTflops={hw.peakFp16Tflops}
                    peakTflopsLabel={hw.peakFp16Label}
                  />
                )}
              </div>

              <div className="chart-legend">
                <span className="legend-item">
                  <span className="swatch swatch-pine" /> Fused
                </span>
                <span className="legend-item">
                  <span className="swatch swatch-cobalt" /> Best base
                </span>
                <span className="legend-item">
                  <span className="swatch swatch-vermilion" /> Eager
                </span>
              </div>
            </div>

            {/* Right: Workload Inspector */}
            <div className="workbench-inspector-pane">
              <div className="inspector-head">
                <label htmlFor="workload-select" className="inspector-label">
                  Workload
                </label>
                <select
                  id="workload-select"
                  className="workload-select mono"
                  value={activeWorkload.id}
                  onChange={(e) => selectWorkload(e.target.value)}
                >
                  {filteredWorkloads.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="shape-banner mono">
                {activeWorkload.shapeText}
                <InfoTooltip
                  ariaLabel="Benchmark environment stack"
                  title="Test Environment"
                  content={`Measured on ${hw.shortName} using ${hw.stack}.`}
                  align="right"
                />
              </div>

              <dl className="inspector-spec-list">
                <div className="inspector-spec-row">
                  <dt className="inspector-spec-key">Bandwidth</dt>
                  <dd className="inspector-spec-val mono kpi-pine">
                    {activeWorkload.fused.achievedGbS.toFixed(1)} GB/s{' '}
                    <span className="inspector-spec-sub">
                      ({activeWorkload.fused.pctStreamBw.toFixed(1)}% STREAM)
                    </span>
                  </dd>
                </div>

                <div className="inspector-spec-row">
                  <dt className="inspector-spec-key">Latency</dt>
                  <dd className="inspector-spec-val mono">
                    {activeWorkload.fused.medianMs.toFixed(4)} ms{' '}
                    <span className="inspector-spec-sub">
                      (p95 {activeWorkload.fused.p95Ms.toFixed(4)})
                    </span>
                  </dd>
                </div>

                <div className="inspector-spec-row">
                  <dt className="inspector-spec-key">Traffic</dt>
                  <dd className="inspector-spec-val mono">
                    {formatBytes(activeWorkload.bytes)}{' '}
                    <span className="inspector-spec-sub">
                      ({activeWorkload.arithmeticIntensity.toFixed(2)} FLOP/B)
                    </span>
                  </dd>
                </div>

                <div className="inspector-spec-row">
                  <dt className="inspector-spec-key">FP64 Diff</dt>
                  <dd className="inspector-spec-val mono">
                    {formatErr(activeWorkload.parityMaxErr)}{' '}
                    <span className="inspector-spec-sub">
                      (
                      {activeWorkload.parityInt8LsbDiff !== undefined
                        ? `≤${activeWorkload.parityInt8LsbDiff} LSB`
                        : '0 NaN'}
                      )
                    </span>
                  </dd>
                </div>
              </dl>

              <div className="baseline-table-wrap">
                <table className="compact-table">
                  <thead>
                    <tr>
                      <th>Baseline</th>
                      <th className="num">ms</th>
                      <th className="num">GB/s</th>
                      <th className="num">
                        Speedup
                        {hwId === 'm4max' && (
                          <InfoTooltip
                            ariaLabel="Metal Wall vs GPU speedup note"
                            title="Wall Clock vs. GPU Timer"
                            content="Apple Metal speedups compare full end-to-end wall clock time against standard PyTorch MPS wall time. GPU-only hardware-timer speedups are shown in parentheses."
                            align="right"
                          />
                        )}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeWorkload.baselines.map((b) => (
                      <tr key={b.id}>
                        <td>{b.name}</td>
                        <td className="num mono">{b.medianMs.toFixed(3)}</td>
                        <td className="num mono">{b.achievedGbS.toFixed(1)}</td>
                        <td className="num mono">
                          <span className={b.speedup >= 1 ? 'speedup-pos' : 'speedup-neg'}>
                            {b.speedup.toFixed(2)}×
                          </span>
                          {b.speedupGpu !== undefined && (
                            <span className="speedup-gpu"> ({b.speedupGpu.toFixed(1)}×)</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
