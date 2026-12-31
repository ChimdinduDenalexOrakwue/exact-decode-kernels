import { useState } from 'react';
import rawData from '../data/kernelsData.json';
import {
  formatBytes,
  GITHUB_REPO_URL,
  ORCID_URL,
  PAPER_DOI_URL,
  type KernelsData,
} from '../data/types.ts';
import { CheckIcon, ClipboardIcon, GitHubIcon, OrcidIcon } from './Icons.tsx';
import { FooterSuiteNav } from './ProjectSwitcher.tsx';

const data = rawData as KernelsData;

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
              <h2 className="section-title">Verify</h2>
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
                      CLI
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
                      pytest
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
                      pip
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
                  <span>Notes</span>
                  <span className="notes-chevron mono" aria-hidden="true">+</span>
                </summary>
                <div className="notes-body">
                  <ul className="notes-list">
                    <li>
                      <strong>Cold-cache timing:</strong> Before every timed pass, we flush 128 MiB of GPU cache (L2 on Tesla T4, system cache on M4 Max) so results measure real main-memory speed rather than cached repeats.
                    </li>
                    <li>
                      <strong>STREAM copy speed:</strong> STREAM measures the fastest real-world rate a chip can copy raw bytes across GPU memory ({data.summary.t4StreamCopyGbS.toFixed(1)} GB/s on Tesla T4 and {data.summary.m4StreamCopyGbS.toFixed(1)} GB/s on M4 Max), which is the practical ceiling below theoretical specs.
                    </li>
                    <li>
                      <strong>Older vs. newer NVIDIA GPUs:</strong> Because Triton 3.8 does not use Tensor Cores on older Turing chips (Tesla T4), T4 runs a standard multiply-add path that saturates memory at batch size 1 (100.3% of STREAM) while becoming compute-limited at batch sizes 4 and 16. Newer Ampere and Hopper GPUs (SM80+) automatically use Tensor Cores.
                    </li>
                    <li>
                      <strong>How Apple Metal is timed &amp; FP16 roof:</strong> Bandwidth numbers use exact GPU hardware start/end timestamps, while speedups against PyTorch MPS compare full end-to-end wall clock time. On Apple M4 Max, 18.4 TFLOP/s is the FP32 compute peak (ridge 33.7 FLOP/byte), while dense FP16 sits at ~34.1–36.8 TFLOP/s (ridge ~62.4–67.4 FLOP/byte).
                    </li>
                    <li>
                      <strong>Numerical accuracy (core K1–K3):</strong> Normalization and 8-bit cache packing compute reciprocal square roots in 32-bit math with round-to-even quantization. All 24 regular and edge-case shapes for core Metal 3.1 and CUDA Triton K1–K3 kernels match CPU 64-bit references with zero NaN or infinity errors (K2 max 3.91e-03 on extreme logits; K3 max 4.88e-04).
                    </li>
                    <li>
                      <strong>Full-model comparison against compiled MLX {data.e2eDecode.mlxVersion}:</strong> Both our Metal graph runner and compiled <code className="inline-code">mx.compile</code> MLX receive the exact same 16-bit input tensor (<code className="inline-code">0.0</code> difference and matching SHA-256 across all 24 points, with zero in-place input drift) and matched uniform 4-bit weight distributions. Long-context INT8-KV decode wins range from 1.23× to 1.75× wall-clock speedup. Our Metal INT8 cache stores scales in {data.e2eDecode.int8KvScaleDtypes.metalGraph} while MLX stores scales in {data.e2eDecode.int8KvScaleDtypes.mlxInt8Kv}, reflected directly in reported memory sizes.
                    </li>
                    <li>
                      <strong>Full layers vs. cycled layers (Llama-3 8B &amp; Qwen-3 32B):</strong> Llama-3 8B holds all {data.e2eDecode.llama3_8b.totalLayers} distinct layers in memory ({formatBytes(data.e2eDecode.llama3_8b.logicalWeightBytes)} weights; at batch 8 and 16k context, {data.e2eDecode.llama3_8b.b8s16k.metalWallTokS.toFixed(1)} tok/s wall speed, {data.e2eDecode.llama3_8b.b8s16k.speedupWallVsMlxFp16.toFixed(2)}× vs. MLX 16-bit cache). For the larger 64-layer Qwen-3 32B model ({formatBytes(data.e2eDecode.qwen3_32b.logicalWeightBytes)} total logical weights), our benchmark cycles {data.e2eDecode.qwen3_32b.residentLayers} cold resident layers {data.e2eDecode.qwen3_32b.ringBufferCycles}× to fit laptop memory ({formatBytes(data.e2eDecode.qwen3_32b.residentWeightBytes)} resident weights; {data.e2eDecode.qwen3_32b.b8s16k.metalWallTokS.toFixed(1)} tok/s at batch 8 and 16k context, {data.e2eDecode.qwen3_32b.b8s16k.speedupWallVsMlxFp16.toFixed(2)}× vs. MLX 16-bit cache).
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
          <FooterSuiteNav currentId="kernels" />
          <div className="footer-ants-row">
            <a
              href={PAPER_DOI_URL}
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
              title="Zenodo Concept DOI 10.5281/zenodo.25245315"
            >
              <span>Paper</span>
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
            <span className="footer-vrule" aria-hidden="true" />
            <a
              href={ORCID_URL}
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
              title="ORCID 0009-0003-9851-042X — Chimdindu Denalex Orakwue"
            >
              <OrcidIcon />
              <span>ORCID</span>
            </a>
          </div>
        </div>
      </footer>
    </>
  );
}
