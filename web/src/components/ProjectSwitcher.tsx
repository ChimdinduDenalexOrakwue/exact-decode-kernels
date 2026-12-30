import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

export const RESEARCH_HUB_URL = 'https://denalex-computational-science.pages.dev/';

export type ProjectId =
  | 'hub'
  | 'efficient-learning'
  | 'thermoab'
  | 'thermorna'
  | 'thermoidp'
  | 'openadmet'
  | 'bbb'
  | 'huntington'
  | 'qldpc'
  | 'electrolytes'
  | 'kernels'
  | 'combinatorics'
  | 'lefttosolve'
  | 'history-scripts';

export type ExplorerId =
  | 'efficient-learning'
  | 'thermoab'
  | 'thermorna'
  | 'thermoidp'
  | 'openadmet'
  | 'bbb'
  | 'huntington'
  | 'qldpc'
  | 'electrolytes'
  | 'kernels'
  | 'combinatorics'
  | 'lefttosolve';

export interface ProjectEntry {
  id: ProjectId;
  title: string;
  url: string;
  subtitle: string;
}

export interface ProjectGroup {
  id: string;
  label: string;
  items: readonly ProjectEntry[];
}

export const PROJECT_GROUPS: readonly ProjectGroup[] = [
  {
    id: 'overall-hub',
    label: 'Overall Hub',
    items: [
      {
        id: 'hub',
        title: 'All Research Hub',
        url: RESEARCH_HUB_URL,
        subtitle: 'All 12 tools, papers & videos',
      },
    ],
  },
  {
    id: 'efficient-ai',
    label: 'Efficient AI',
    items: [
      {
        id: 'efficient-learning',
        title: 'Efficient Learning Lab',
        url: 'https://denalex-efficient-learning.pages.dev',
        subtitle: '5 faster, smaller AI papers',
      },
    ],
  },
  {
    id: 'proteins-rna',
    label: 'Proteins & RNA',
    items: [
      {
        id: 'thermoab',
        title: 'ThermoAb',
        url: 'https://thermoab.dev',
        subtitle: 'Antibody stability and clumping physics',
      },
      {
        id: 'thermorna',
        title: 'ThermoRNA',
        url: 'https://thermorna.com',
        subtitle: 'RNA folding and loop protection',
      },
      {
        id: 'thermoidp',
        title: 'ThermoIDP',
        url: 'https://thermoidp.com',
        subtitle: 'Flexible proteins, droplets & tangles',
      },
    ],
  },
  {
    id: 'drug-safety-brain',
    label: 'Drug Safety & Brain',
    items: [
      {
        id: 'openadmet',
        title: 'OpenADMET',
        url: 'https://openadmet-physics.pages.dev',
        subtitle: 'Drug safety and liver tests',
      },
      {
        id: 'bbb',
        title: 'Blood-Brain Barrier',
        url: 'https://bbb-kpuu.pages.dev',
        subtitle: 'How medicines enter brain tissue',
      },
      {
        id: 'huntington',
        title: "Huntington's DNA Kinetics",
        url: 'https://huntington-kinetics.pages.dev',
        subtitle: 'DNA repeat growth & proofs',
      },
    ],
  },
  {
    id: 'quantum-materials-hardware',
    label: 'Quantum, Materials & Hardware',
    items: [
      {
        id: 'qldpc',
        title: 'Quantum Error Codes',
        url: 'https://qldpc-codes.pages.dev',
        subtitle: 'Two-layer quantum bit protection',
      },
      {
        id: 'electrolytes',
        title: 'Solid Battery Crystals',
        url: 'https://solid-electrolytes.pages.dev',
        subtitle: '305 sulfur-free lithium crystals',
      },
      {
        id: 'kernels',
        title: 'GPU Serving Kernels',
        url: 'https://exact-decode-kernels.pages.dev',
        subtitle: 'Memory-speed AI chip kernels',
      },
    ],
  },
  {
    id: 'math-history',
    label: 'Math & History',
    items: [
      {
        id: 'combinatorics',
        title: 'DNA Storage Bounds',
        url: 'https://combinatorial-certificates.pages.dev',
        subtitle: 'Proved limits for DNA storage',
      },
      {
        id: 'lefttosolve',
        title: 'LeftToSolve Math Proofs',
        url: 'https://open-math-agents.pages.dev',
        subtitle: '16 machine-checked Lean 4 proofs',
      },
      {
        id: 'history-scripts',
        title: 'History & Ancient Scripts',
        url: 'https://denalex-computational-science.pages.dev/#history-scripts',
        subtitle: '1520 cipher, khipus & Linear A',
      },
    ],
  },
] as const;

export const EXPLORER_SEQUENCE: readonly { id: ExplorerId; title: string; url: string }[] = [
  { id: 'efficient-learning', title: 'Efficient Learning Lab', url: 'https://denalex-efficient-learning.pages.dev' },
  { id: 'thermoab', title: 'ThermoAb', url: 'https://thermoab.dev' },
  { id: 'thermorna', title: 'ThermoRNA', url: 'https://thermorna.com' },
  { id: 'thermoidp', title: 'ThermoIDP', url: 'https://thermoidp.com' },
  { id: 'openadmet', title: 'OpenADMET', url: 'https://openadmet-physics.pages.dev' },
  { id: 'bbb', title: 'Blood-Brain Barrier', url: 'https://bbb-kpuu.pages.dev' },
  { id: 'huntington', title: "Huntington's DNA Kinetics", url: 'https://huntington-kinetics.pages.dev' },
  { id: 'qldpc', title: 'Quantum Error Codes', url: 'https://qldpc-codes.pages.dev' },
  { id: 'electrolytes', title: 'Solid Battery Crystals', url: 'https://solid-electrolytes.pages.dev' },
  { id: 'kernels', title: 'GPU Serving Kernels', url: 'https://exact-decode-kernels.pages.dev' },
  { id: 'combinatorics', title: 'DNA Storage Bounds', url: 'https://combinatorial-certificates.pages.dev' },
  { id: 'lefttosolve', title: 'LeftToSolve Math Proofs', url: 'https://open-math-agents.pages.dev' },
] as const;

export function getAdjacentProjects(currentId: ExplorerId) {
  const idx = EXPLORER_SEQUENCE.findIndex((item) => item.id === currentId);
  const safeIdx = idx >= 0 ? idx : 0;
  const total = EXPLORER_SEQUENCE.length;
  return {
    prev: EXPLORER_SEQUENCE[(safeIdx - 1 + total) % total],
    next: EXPLORER_SEQUENCE[(safeIdx + 1) % total],
  };
}

interface MenuGeometry {
  top: number;
  left: number;
  width: number;
  maxHeight: number;
}

function computeMenuGeometry(trigger: HTMLButtonElement): MenuGeometry {
  const rect = trigger.getBoundingClientRect();
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const width = Math.min(vw >= 640 ? 520 : 340, vw - 24);
  const left = Math.max(12, Math.min(rect.right - width, vw - width - 12));
  const top = rect.bottom + 8;
  const maxHeight = Math.max(180, Math.min(540, vh - top - 16));
  return { top, left, width, maxHeight };
}

interface ProjectSwitcherProps {
  currentId: ProjectId;
  compact?: boolean;
}

export function ProjectSwitcher({ currentId, compact = false }: ProjectSwitcherProps) {
  const [open, setOpen] = useState(false);
  const [geometry, setGeometry] = useState<MenuGeometry | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const menuId = useId();

  const updateGeometry = useCallback(() => {
    if (!triggerRef.current) return;
    setGeometry(computeMenuGeometry(triggerRef.current));
  }, []);

  const handleToggle = () => {
    if (open) {
      setOpen(false);
      return;
    }
    if (triggerRef.current) {
      setGeometry(computeMenuGeometry(triggerRef.current));
    }
    setOpen(true);
  };

  useLayoutEffect(() => {
    if (open) {
      updateGeometry();
    }
  }, [open, updateGeometry]);

  useEffect(() => {
    if (!open) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (!target) return;
      if (triggerRef.current?.contains(target) || menuRef.current?.contains(target)) {
        return;
      }
      setOpen(false);
    };

    const onResize = () => {
      setOpen(false);
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('resize', onResize);

    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('resize', onResize);
    };
  }, [open]);

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={`project-switcher-btn${compact ? ' project-switcher-btn-compact' : ''}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={handleToggle}
      >
        <span>Projects</span>
        <svg
          className="project-switcher-chevron"
          width="11"
          height="11"
          viewBox="0 0 12 12"
          fill="none"
          aria-hidden="true"
        >
          <path
            d="M2.5 4.5L6 8L9.5 4.5"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="square"
            strokeLinejoin="miter"
          />
        </svg>
      </button>

      {open &&
        geometry &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={menuRef}
            id={menuId}
            role="menu"
            aria-label="Research projects"
            className="project-switcher-menu"
            style={{
              top: `${geometry.top}px`,
              left: `${geometry.left}px`,
              width: `${geometry.width}px`,
              maxHeight: `${geometry.maxHeight}px`,
            }}
          >
            <div className="project-switcher-grid">
              {PROJECT_GROUPS.map((group) => (
                <div key={group.id} className="project-switcher-group">
                  <div className="project-switcher-group-label mono">{group.label}</div>
                  <div className="project-switcher-items">
                    {group.items.map((item) => {
                      const isCurrent = item.id === currentId;
                      return (
                        <a
                          key={item.id}
                          href={item.url}
                          role="menuitem"
                          aria-current={isCurrent ? 'page' : undefined}
                          className={`project-switcher-item${isCurrent ? ' is-current' : ''}`}
                          onClick={() => setOpen(false)}
                        >
                          <span className="project-switcher-item-top">
                            <span className="project-switcher-item-title">{item.title}</span>
                            {isCurrent && (
                              <span className="project-switcher-current-badge mono">Current</span>
                            )}
                          </span>
                          <span className="project-switcher-item-sub">{item.subtitle}</span>
                        </a>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>,
          document.body,
        )}
    </>
  );
}

interface FooterSuiteNavProps {
  currentId: ExplorerId;
}

export function FooterSuiteNav({ currentId }: FooterSuiteNavProps) {
  const { prev, next } = getAdjacentProjects(currentId);

  return (
    <nav className="footer-suite-nav" aria-label="Research project navigation">
      <a href={prev.url} className="footer-suite-link footer-suite-prev">
        <span className="footer-suite-kicker mono">← Prev</span>
        <span className="footer-suite-title">{prev.title}</span>
      </a>

      <a href={RESEARCH_HUB_URL} className="footer-suite-hub">
        All Research Hub
      </a>

      <a href={next.url} className="footer-suite-link footer-suite-next">
        <span className="footer-suite-kicker mono">Next →</span>
        <span className="footer-suite-title">{next.title}</span>
      </a>
    </nav>
  );
}
