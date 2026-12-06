import { useState } from 'react';
import rawData from '../data/kernelsData.json';
import { formatBytes, type KernelId, type KernelsData } from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

const data = rawData as KernelsData;

function splitTwoLines(text: string): [string, string | null] {
  const parts = text.split('\n');
  return [parts[0] ?? text, parts[1] ?? null];
}

export function FusionTrafficSection() {
  const [activeId, setActiveId] = useState<KernelId>('k3');
  const pipeline =
    data.fusionPipelines.find((p) => p.id === activeId) ?? data.fusionPipelines[0];

  const stages = pipeline.unfusedStages;
  const svgW = 920;
  const svgH = 282;
  const padX = 28;
  const innerW = svgW - padX * 2;
  const stageGap = 14;
  const stageW = (innerW - stageGap * (stages.length - 1)) / stages.length;

  const busY = 122;
  const busH = 26;

  const fusedSteps = pipeline.fusedStages;
  const fPadX = 112;
  const fInnerW = svgW - fPadX * 2;
  const fGap = 12;
  const fBoxW = (fInnerW - 24 - fGap * (fusedSteps.length - 1)) / fusedSteps.length;

  const maxBytes = pipeline.unfusedBytes;
  const fusedPct = Math.max(4, (pipeline.fusedBytes / maxBytes) * 100);
  const fp16Pct = pipeline.denseFp16Bytes
    ? Math.max(4, (pipeline.denseFp16Bytes / maxBytes) * 100)
    : 0;

  return (
    <section id="fusion" className="band-section band-tinted">
      <div className="container">
        <div className="section-head">
          <div>
            <h2 className="section-title">Memory-Traffic Fusion</h2>
            <p className="section-sub">
              One register pass removes extra memory reads and writes.
            </p>
          </div>
          <div className="pill-group" role="tablist" aria-label="Kernel fusion pipeline">
            {data.fusionPipelines.map((p) => (
              <button
                key={p.id}
                type="button"
                role="tab"
                aria-selected={p.id === activeId}
                className={`pill-btn${p.id === activeId ? ' active' : ''}`}
                onClick={() => setActiveId(p.id)}
              >
                {p.shortTitle}
              </button>
            ))}
          </div>
        </div>

        <div className="card fusion-card">
          <div className="fusion-meta-row">
            <span className="mono fusion-symbol">{pipeline.symbol}</span>
            <span className="mono fusion-config">{pipeline.exampleConfig}</span>
            <span className="fusion-reduction mono">
              {pipeline.reductionVsUnfused.toFixed(2)}× less traffic
              <InfoTooltip
                ariaLabel="Traffic calculation formula"
                title="Exact Byte Traffic"
                content={pipeline.note}
                align="right"
              />
            </span>
          </div>

          <div className="fusion-svg-wrap">
            <svg
              className="fusion-svg"
              viewBox={`0 0 ${svgW} ${svgH}`}
              role="img"
              aria-label={`Memory traffic comparison for ${pipeline.shortTitle}: unfused round-trips versus single-pass fused kernel`}
            >
              <defs>
                <marker id="arr-verm" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M0,1 L7,4 L0,7 Z" fill="#C84B31" />
                </marker>
                <marker id="arr-pine" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M0,1 L7,4 L0,7 Z" fill="#16735B" />
                </marker>
              </defs>

              {/* Top Band Label */}
              <text x={padX} y={18} className="svg-band-label svg-band-verm">
                Unfused eager ({pipeline.unfusedLaunches})
              </text>

              {/* Unfused Stages + Vermilion DRAM Round-Trips */}
              {stages.map((st, idx) => {
                const x = padX + idx * (stageW + stageGap);
                const cx = x + stageW / 2;
                return (
                  <g key={st.label}>
                    <rect
                      x={x}
                      y={28}
                      width={stageW}
                      height={48}
                      rx={3}
                      fill="#FAF0ED"
                      stroke="#E8CBC2"
                      strokeWidth="1.2"
                    />
                    <text x={cx} y={48} textAnchor="middle" className="svg-box-title">
                      {st.label}
                    </text>
                    <text x={cx} y={64} textAnchor="middle" className="svg-box-sub mono">
                      {st.mem}
                    </text>

                    <line
                      x1={cx - 8}
                      y1={76}
                      x2={cx - 8}
                      y2={busY - 4}
                      stroke="#C84B31"
                      strokeWidth="1.4"
                      markerEnd="url(#arr-verm)"
                    />
                    <line
                      x1={cx + 8}
                      y1={busY - 2}
                      x2={cx + 8}
                      y2={80}
                      stroke="#C84B31"
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                      markerEnd="url(#arr-verm)"
                    />
                  </g>
                );
              })}

              {/* Center Global Memory Bus */}
              <rect
                x={padX}
                y={busY}
                width={innerW}
                height={busH}
                rx={2}
                fill="#161A21"
              />
              <text
                x={svgW / 2}
                y={busY + 17}
                textAnchor="middle"
                className="svg-bus-label mono"
              >
                Global Memory · GDDR6 (T4) / Unified Memory (M4 Max)
              </text>

              {/* Single-Pass Read & Write Arrows */}
              <line
                x1={fPadX - 40}
                y1={busY + busH}
                x2={fPadX - 40}
                y2={204}
                stroke="#16735B"
                strokeWidth="2"
              />
              <line
                x1={fPadX - 40}
                y1={204}
                x2={fPadX - 6}
                y2={204}
                stroke="#16735B"
                strokeWidth="2"
                markerEnd="url(#arr-pine)"
              />
              <text x={fPadX - 46} y={182} textAnchor="end" className="svg-io-tag mono">
                Read 1×
              </text>

              <line
                x1={svgW - fPadX}
                y1={204}
                x2={svgW - fPadX + 40}
                y2={204}
                stroke="#16735B"
                strokeWidth="2"
              />
              <line
                x1={svgW - fPadX + 40}
                y1={204}
                x2={svgW - fPadX + 40}
                y2={busY + busH + 5}
                stroke="#16735B"
                strokeWidth="2"
                markerEnd="url(#arr-pine)"
              />
              <text x={svgW - fPadX + 46} y={182} textAnchor="start" className="svg-io-tag mono">
                Write 1×
              </text>

              {/* Fused Kernel Register/SRAM Enclosure */}
              <rect
                x={fPadX}
                y={164}
                width={fInnerW}
                height={92}
                rx={3}
                fill="#EBF6F2"
                stroke="#16735B"
                strokeWidth="1.5"
              />
              <text x={fPadX + 12} y={182} className="svg-band-label svg-band-pine">
                Fused kernel ({pipeline.fusedLaunches}) · On-chip registers &amp; SRAM
              </text>

              {fusedSteps.map((step, idx) => {
                const x = fPadX + 12 + idx * (fBoxW + fGap);
                const cx = x + fBoxW / 2;
                const [l1, l2] = splitTwoLines(step);
                return (
                  <g key={step}>
                    <rect
                      x={x}
                      y={192}
                      width={fBoxW}
                      height={52}
                      rx={2}
                      fill="#FFFFFF"
                      stroke="#C0E2D5"
                      strokeWidth="1.1"
                    />
                    {l2 ? (
                      <>
                        <text x={cx} y={214} textAnchor="middle" className="svg-fused-step">
                          {l1}
                        </text>
                        <text x={cx} y={230} textAnchor="middle" className="svg-fused-step">
                          {l2}
                        </text>
                      </>
                    ) : (
                      <text x={cx} y={222} textAnchor="middle" className="svg-fused-step">
                        {l1}
                      </text>
                    )}
                  </g>
                );
              })}

              <text x={svgW / 2} y={272} textAnchor="middle" className="svg-caption">
                Intermediates stay on chip instead of writing back to global memory.
              </text>
            </svg>
          </div>

          <div className="traffic-bars">
            <div className="traffic-row">
              <div className="traffic-label">Fused kernel</div>
              <div className="traffic-track">
                <div className="traffic-fill fill-pine" style={{ width: `${fusedPct}%` }} />
              </div>
              <div className="traffic-val mono">{formatBytes(pipeline.fusedBytes)}</div>
            </div>

            {pipeline.denseFp16Bytes !== null && pipeline.denseFp16Label && (
              <div className="traffic-row">
                <div className="traffic-label">{pipeline.denseFp16Label}</div>
                <div className="traffic-track">
                  <div className="traffic-fill fill-cobalt" style={{ width: `${fp16Pct}%` }} />
                </div>
                <div className="traffic-val mono">
                  {formatBytes(pipeline.denseFp16Bytes)} ({pipeline.reductionVsFp16?.toFixed(2)}×)
                </div>
              </div>
            )}

            <div className="traffic-row">
              <div className="traffic-label">{pipeline.unfusedLabel}</div>
              <div className="traffic-track">
                <div className="traffic-fill fill-vermilion" style={{ width: '100%' }} />
              </div>
              <div className="traffic-val mono">
                {formatBytes(pipeline.unfusedBytes)} ({pipeline.reductionVsUnfused.toFixed(2)}×)
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
