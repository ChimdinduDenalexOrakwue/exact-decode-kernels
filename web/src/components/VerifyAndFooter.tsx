import { useState } from 'react';
import {
  GITHUB_REPO_URL,
  ORCID_URL,
  RESEARCH_HUB_URL,
} from '../data/types.ts';
import { CheckIcon, ClipboardIcon, GitHubIcon, GridIcon } from './Icons.tsx';

type VerifyTab = 'verify' | 'pytest' | 'install';
type CopyState = 'idle' | 'copied' | 'failed';

const COMMANDS: Record<VerifyTab, string> = {
  verify: [
    'git clone https://github.com/ChimdinduDenalexOrakwue/exact-decode-kernels.git',
    'cd exact-decode-kernels',
    'python3 verify_kernels.py',
  ].join('\n'),
  pytest: [
    'uv run --offline --no-project --with-editable . --with pytest --with numpy \\',
    '  pytest -v tests/',
  ].join('\n'),
  install: [
    'pip install -e .          # NumPy + Apple Metal (macOS)',
    'pip install -e ".[cuda]"  # PyTorch + Triton (NVIDIA CUDA)',
  ].join('\n'),
};

export function VerifyAndFooter() {
  const [tab, setTab] = useState<VerifyTab>('verify');
  const [copyState, setCopyState] = useState<CopyState>('idle');

  const handleCopy = async () => {
    const text = COMMANDS[tab];
    try {
      if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
        throw new Error('Clipboard unavailable');
      }
      await navigator.clipboard.writeText(text);
      setCopyState('copied');
    } catch {
      setCopyState('failed');
    }
    window.setTimeout(() => setCopyState('idle'), 2000);
  };

  return (
    <>
      <section id="verify" className="band-section band-tinted">
        <div className="container">
          <div className="verify-grid">
            <div className="verify-console-col">
              <h2 className="section-title">Install &amp; Verify</h2>
              <div className="console-box">
                <div className="console-tabs-bar">
                  <div className="console-tabs" role="tablist" aria-label="Verification commands">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === 'verify'}
                      className={`console-tab${tab === 'verify' ? ' active' : ''}`}
                      onClick={() => {
                        setTab('verify');
                        setCopyState('idle');
                      }}
                    >
                      verify_kernels.py
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === 'pytest'}
                      className={`console-tab${tab === 'pytest' ? ' active' : ''}`}
                      onClick={() => {
                        setTab('pytest');
                        setCopyState('idle');
                      }}
                    >
                      pytest (24/24)
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === 'install'}
                      className={`console-tab${tab === 'install' ? ' active' : ''}`}
                      onClick={() => {
                        setTab('install');
                        setCopyState('idle');
                      }}
                    >
                      pip install
                    </button>
                  </div>

                  <button
                    type="button"
                    className={`console-copy-btn mono${copyState === 'failed' ? ' copy-failed' : ''}`}
                    aria-label="Copy command"
                    onClick={handleCopy}
                  >
                    {copyState === 'copied' ? (
                      <>
                        <CheckIcon />
                        <span>Copied</span>
                      </>
                    ) : copyState === 'failed' ? (
                      <span>Copy failed</span>
                    ) : (
                      <>
                        <ClipboardIcon />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>

                <pre className="console-pre">
                  <code>{COMMANDS[tab]}</code>
                </pre>
              </div>
            </div>

            <div className="verify-notes-col">
              <details className="notes-drawer">
                <summary className="notes-summary">
                  <span>Method &amp; hardware notes</span>
                  <span className="notes-chevron mono" aria-hidden="true">+</span>
                </summary>
                <div className="notes-body">
                  <ul className="notes-list">
                    <li>
                      <strong>Cache flush:</strong> Every timed run flushes 128 MiB of L2 (Tesla T4) or SLC (M4 Max) before each iteration.
                    </li>
                    <li>
                      <strong>STREAM copy:</strong> Empirical bandwidth measures direct global-memory copy (242.1 GB/s on T4; 385.5 GB/s on M4 Max).
                    </li>
                    <li>
                      <strong>SM75 vs SM80+:</strong> Triton 3.8 does not lower FP16 <code className="inline-code">tl.dot</code> to SM75 WMMA, so T4 runs a zero-dot FMA path (100.3% STREAM at B=1; compute-bound at B=4/16 vs cuBLAS FP16). SM80+ GPUs dispatch Tensor-Core <code className="inline-code">tl.dot</code>.
                    </li>
                    <li>
                      <strong>Metal timing:</strong> Achieved GB/s uses hardware <code className="inline-code">GPUStartTime</code>/<code className="inline-code">GPUEndTime</code>; MPS speedups compare end-to-end synchronized Wall time.
                    </li>
                    <li>
                      <strong>Numeric safety:</strong> Kernel 1 uses 3-regime FP32 inverse-RMS and round-to-even INT8 quantization; all 24 shapes match FP64 references with zero NaN/Inf.
                    </li>
                  </ul>
                </div>
              </details>
            </div>
          </div>
        </div>
      </section>

      <footer className="site-footer">
        <div className="container">
          <div className="footer-row">
            <div className="footer-author">
              <strong>Chimdindu Denalex Orakwue</strong>
              <span className="footer-dot" aria-hidden="true">·</span>
              <a
                href={ORCID_URL}
                target="_blank"
                rel="noreferrer"
                className="footer-inline-link mono"
              >
                ORCID 0009-0003-9851-042X
              </a>
              <span className="footer-dot" aria-hidden="true">·</span>
              <span>MIT</span>
            </div>

            <div className="footer-links">
              <a
                href={RESEARCH_HUB_URL}
                target="_blank"
                rel="noreferrer"
                className="footer-icon-link"
              >
                <GridIcon color="currentColor" />
                <span>Research Hub</span>
              </a>
              <span className="footer-vrule" aria-hidden="true" />
              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noreferrer"
                className="footer-icon-link"
              >
                <GitHubIcon />
                <span>GitHub</span>
              </a>
            </div>
          </div>
        </div>
      </footer>
    </>
  );
}
