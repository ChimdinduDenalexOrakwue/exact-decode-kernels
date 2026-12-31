import { useState } from 'react';
import { FusionTrafficSection } from './components/FusionTrafficSection.tsx';
import { GitHubIcon, KernelBrandEmblem } from './components/Icons.tsx';
import { ParityMatrixSection } from './components/ParityMatrixSection.tsx';
import { ProjectSwitcher } from './components/ProjectSwitcher.tsx';
import { RooflineWorkbench } from './components/RooflineWorkbench.tsx';
import { VerifyAndFooter } from './components/VerifyAndFooter.tsx';
import { GITHUB_REPO_URL, PAPER_DOI_URL, RESEARCH_HUB_URL } from './data/types.ts';

type ActiveNav = 'roofline' | 'fusion' | 'parity' | 'verify';

export function App() {
  const [activeNav, setActiveNav] = useState<ActiveNav>('roofline');

  return (
    <div className="page-shell">
      <header className="site-header">
        <div className="container header-inner">
          <div className="header-left">
            <div className="header-brand-group">
              <a href={RESEARCH_HUB_URL} className="header-hub-link">
                ← All Research
              </a>
              <span className="header-hub-divider" aria-hidden="true" />
              <a
                href="#roofline"
                className="brand-link"
                onClick={() => setActiveNav('roofline')}
              >
                <KernelBrandEmblem />
                <span>Decode Kernels</span>
              </a>
            </div>

            <nav className="nav-links" aria-label="Primary navigation">
              <a
                href="#roofline"
                className={`nav-link${activeNav === 'roofline' ? ' active' : ''}`}
                onClick={() => setActiveNav('roofline')}
              >
                Roofline
              </a>
              <a
                href="#fusion"
                className={`nav-link${activeNav === 'fusion' ? ' active' : ''}`}
                onClick={() => setActiveNav('fusion')}
              >
                Fusion
              </a>
              <a
                href="#parity"
                className={`nav-link${activeNav === 'parity' ? ' active' : ''}`}
                onClick={() => setActiveNav('parity')}
              >
                Parity
              </a>
              <a
                href="#verify"
                className={`nav-link${activeNav === 'verify' ? ' active' : ''}`}
                onClick={() => setActiveNav('verify')}
              >
                Verify
              </a>
            </nav>
          </div>

          <div className="header-right">
            <ProjectSwitcher currentId="kernels" />
            <a
              href={PAPER_DOI_URL}
              target="_blank"
              rel="noreferrer"
              className="header-ext"
              title="Zenodo Concept DOI 10.5281/zenodo.25245315"
            >
              <span>Paper</span>
            </a>
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="header-ext header-ext-strong"
            >
              <GitHubIcon />
              <span>GitHub</span>
            </a>
          </div>

          <div className="mobile-header-links">
            <a
              href={RESEARCH_HUB_URL}
              className="mobile-hub-link"
              aria-label="All Research Hub"
            >
              ← Hub
            </a>
            <ProjectSwitcher currentId="kernels" compact />
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="mobile-nav-icon"
              aria-label="Exact Decode Kernels on GitHub"
            >
              <GitHubIcon />
            </a>
          </div>
        </div>
      </header>

      <main>
        <RooflineWorkbench />
        <FusionTrafficSection />
        <ParityMatrixSection />
        <VerifyAndFooter />
      </main>
    </div>
  );
}

export default App;
