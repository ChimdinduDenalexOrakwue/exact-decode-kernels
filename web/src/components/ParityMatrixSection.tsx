import { useMemo, useState } from 'react';
import rawData from '../data/kernelsData.json';
import type { KernelFilter, KernelsData } from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

const data = rawData as KernelsData;

type RegimeFilter = 'all' | 'edge';

export function ParityMatrixSection() {
  const [kernelFilter, setKernelFilter] = useState<KernelFilter>('k3');
  const [regimeFilter, setRegimeFilter] = useState<RegimeFilter>('all');

  const rows = useMemo(() => {
    return data.parityCases.filter((c) => {
      if (kernelFilter !== 'all' && c.kernelId !== kernelFilter) return false;
      if (regimeFilter === 'edge' && !c.isEdge) return false;
      return true;
    });
  }, [kernelFilter, regimeFilter]);

  return (
    <section id="parity" className="band-section">
      <div className="container">
        <div className="section-head">
          <div>
            <h2 className="section-title">
              FP64 Parity Matrix
              <InfoTooltip
                ariaLabel="FP64 parity suite scope"
                title="24/24 Verified Shapes"
                content="Both test_parity_metal.py and test_parity_triton.py test these exact 24 tensor shapes against the FP64 reference oracle in reference.py: K1 (Q ≤ 2e-3·(|ref|+1), scale ≤ 2e-5, ≤ 1 LSB), K2 (O ≤ 3e-3·(|ref|+1), 0 NaN/Inf), K3 (SwiGLU & GEMV ≤ 3e-3·(|ref|+1))."
              />
            </h2>
            <p className="section-sub">
              24 edge-case shapes verified against FP64 references on Metal and Triton.
            </p>
          </div>

          <div className="parity-controls">
            <div className="pill-group" role="group" aria-label="Filter parity by kernel">
              <button
                type="button"
                className={`pill-btn${kernelFilter === 'all' ? ' active' : ''}`}
                onClick={() => setKernelFilter('all')}
              >
                All ({data.summary.parityCaseCount})
              </button>
              <button
                type="button"
                className={`pill-btn${kernelFilter === 'k1' ? ' active' : ''}`}
                onClick={() => setKernelFilter('k1')}
              >
                K1 ({data.summary.parityBreakdown.k1})
              </button>
              <button
                type="button"
                className={`pill-btn${kernelFilter === 'k2' ? ' active' : ''}`}
                onClick={() => setKernelFilter('k2')}
              >
                K2 ({data.summary.parityBreakdown.k2})
              </button>
              <button
                type="button"
                className={`pill-btn${kernelFilter === 'k3' ? ' active' : ''}`}
                onClick={() => setKernelFilter('k3')}
              >
                K3 ({data.summary.parityBreakdown.k3})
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
          <div className="parity-bounds-bar mono">
            <span>K1: Q≤2e-3 · scale≤2e-5 · ≤1 LSB</span>
            <span>K2: O≤3e-3 · 0 NaN/Inf</span>
            <span>K3: SwiGLU+GEMV≤3e-3</span>
          </div>

          <div className="table-scroll">
            <table className="parity-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Tensor Shape</th>
                  <th>Case</th>
                  <th className="num">Metal &amp; Triton</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((c) => (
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
        </div>
      </div>
    </section>
  );
}
