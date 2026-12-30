import { useMemo, useState } from 'react';
import rawData from '../data/kernelsData.json';
import type { KernelFilter, KernelsData } from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

const data = rawData as KernelsData;

type RegimeFilter = 'all' | 'edge';

export function ParityMatrixSection() {
  const [kernelFilter, setKernelFilter] = useState<KernelFilter>('k3');
  const [regimeFilter, setRegimeFilter] = useState<RegimeFilter>('all');
  const [expanded, setExpanded] = useState(true);

  const rows = useMemo(() => {
    return data.parityCases.filter((c) => {
      if (kernelFilter !== 'all' && c.kernelId !== kernelFilter) return false;
      if (regimeFilter === 'edge' && !c.isEdge) return false;
      return true;
    });
  }, [kernelFilter, regimeFilter]);

  const visibleRows = expanded || kernelFilter === 'all' || regimeFilter === 'edge' ? rows : rows.slice(0, 4);

  return (
    <section id="parity" className="band-section">
      <div className="container">
        <div className="section-head">
          <div>
            <h2 className="section-title">
              FP64 Parity
              <InfoTooltip
                ariaLabel="FP64 parity suite scope"
                title="Checking Numerical Accuracy"
                content="Faster low-bit GPU kernels must still match standard math. Both Apple Metal and NVIDIA Triton kernels are checked against high-precision 64-bit reference code across regular and edge-case tensor shapes, with zero NaN or infinity errors."
              />
            </h2>
          </div>

          <div className="parity-controls">
            <div className="pill-group" role="group" aria-label="Filter parity by kernel">
              <button
                type="button"
                className={`pill-btn${kernelFilter === 'all' ? ' active' : ''}`}
                onClick={() => setKernelFilter('all')}
              >
                All
              </button>
              <button
                type="button"
                className={`pill-btn${kernelFilter === 'k1' ? ' active' : ''}`}
                onClick={() => setKernelFilter('k1')}
              >
                K1
              </button>
              <button
                type="button"
                className={`pill-btn${kernelFilter === 'k2' ? ' active' : ''}`}
                onClick={() => setKernelFilter('k2')}
              >
                K2
              </button>
              <button
                type="button"
                className={`pill-btn${kernelFilter === 'k3' ? ' active' : ''}`}
                onClick={() => setKernelFilter('k3')}
              >
                K3
              </button>
            </div>

            <div className="pill-group" role="group" aria-label="Filter parity by input regime">
              <button
                type="button"
                className={`pill-btn${regimeFilter === 'all' ? ' active' : ''}`}
                onClick={() => setRegimeFilter('all')}
              >
                All
              </button>
              <button
                type="button"
                className={`pill-btn${regimeFilter === 'edge' ? ' active' : ''}`}
                onClick={() => setRegimeFilter('edge')}
              >
                Edge
              </button>
            </div>
          </div>
        </div>

        <div className="card parity-card">
          <div className="table-scroll">
            <table className="parity-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Shape</th>
                  <th>Case</th>
                  <th className="num">Status</th>
                </tr>
              </thead>
              <tbody>
                {visibleRows.map((c) => (
                  <tr key={c.id}>
                    <td className="mono id-cell">{c.id}</td>
                    <td className="mono shape-cell">{c.shape}</td>
                    <td>
                      <span className={`tag-chip${c.regime !== 'normal' ? ' tag-edge' : ''}`}>
                        {c.featureTag}
                      </span>
                    </td>
                    <td className="num">
                      <span className="pass-pill mono">PASS</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {rows.length > 4 && kernelFilter !== 'all' && regimeFilter === 'all' && (
            <div className="parity-bounds-bar">
              <button
                type="button"
                className="pill-btn mono"
                onClick={() => setExpanded((v) => !v)}
              >
                {expanded ? 'Show 4' : `All ${rows.length}`}
              </button>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
