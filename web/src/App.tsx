import { useState } from 'react';
import { FusionTrafficSection } from './components/FusionTrafficSection.tsx';
import { GitHubIcon, GridIcon, KernelBrandEmblem } from './components/Icons.tsx';
import { ParityMatrixSection } from './components/ParityMatrixSection.tsx';
import { RooflineWorkbench } from './components/RooflineWorkbench.tsx';
import { VerifyAndFooter } from './components/VerifyAndFooter.tsx';
import { GITHUB_REPO_URL, RESEARCH_HUB_URL } from './data/types.ts';

type ActiveNav = 'roofline' | 'fusion' | 'parity' | 'verify';

export function App() {
  const [activeNav, setActiveNav] = useState<ActiveNav>('roofline');

  return (
    <div className="page-shell">
      <header className="site-header">
        <div className="container header-inner">
          <div className="header-left">
            <a
              href="#roofline"
              className="brand-link"
              onClick={() => setActiveNav('roofline')}
            >
              <KernelBrandEmblem />
              <span>Exact Decode Kernels</span>
            </a>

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
                FP64 Parity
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
            <a
              href={RESEARCH_HUB_URL}
              target="_blank"
              rel="noreferrer"
              className="header-ext"
            >
              <GridIcon />
              <span>Research Hub</span>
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
              href="#fusion"
              className="mobile-nav-link"
              onClick={() => setActiveNav('fusion')}
            >
              Fusion
            </a>
            <a
              href="#parity"
              className="mobile-nav-link"
              onClick={() => setActiveNav('parity')}
            >
              Parity
            </a>
            <a
              href={RESEARCH_HUB_URL}
              target="_blank"
              rel="noreferrer"
              className="mobile-nav-link"
            >
              Hub
            </a>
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
