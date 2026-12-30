export function KernelBrandEmblem() {
  return (
    <svg
      className="brand-emblem"
      width="25"
      height="25"
      viewBox="0 0 44 44"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <rect x="1" y="1" width="42" height="42" rx="3" fill="#FAF9F6" stroke="#14181F" strokeWidth="1.6" />
      <line x1="8" y1="34" x2="36" y2="34" stroke="#C7C4B8" strokeWidth="1" />
      <line x1="8" y1="10" x2="8" y2="34" stroke="#C7C4B8" strokeWidth="1" />
      {/* Roofline ceiling */}
      <path d="M8 31L22 13H36" stroke="#14181F" strokeWidth="1.8" strokeLinecap="square" />
      {/* STREAM empirical line */}
      <path d="M8 34L24 16H36" stroke="#16735B" strokeWidth="1.7" strokeDasharray="3 2" />
      {/* Fused kernel point vs eager point */}
      <rect x="20.2" y="14.2" width="4.4" height="4.4" fill="#16735B" />
      <circle cx="22.4" cy="28" r="2.4" fill="#FAF9F6" stroke="#C84B31" strokeWidth="1.6" />
      <line x1="22.4" y1="19" x2="22.4" y2="25.2" stroke="#2457C5" strokeWidth="1.4" />
    </svg>
  );
}

export function GitHubIcon() {
  return (
    <svg width="14.5" height="14.5" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 1.5C6.2 1.5 1.5 6.2 1.5 12c0 4.64 3.01 8.57 7.18 9.96.52.1.72-.23.72-.5 0-.25-.01-1.08-.01-1.96-2.92.64-3.54-1.24-3.54-1.24-.48-1.21-1.17-1.53-1.17-1.53-.96-.65.07-.64.07-.64 1.06.08 1.62 1.09 1.62 1.09.94 1.61 2.47 1.15 3.07.88.09-.68.37-1.15.67-1.41-2.33-.27-4.78-1.17-4.78-5.19 0-1.15.41-2.08 1.08-2.82-.11-.26-.47-1.34.1-2.79 0 0 .88-.28 2.89 1.08a10.05 10.05 0 0 1 5.26 0c2-1.36 2.88-1.08 2.88-1.08.58 1.45.22 2.53.11 2.79.67.74 1.08 1.67 1.08 2.82 0 4.03-2.46 4.92-4.8 5.18.38.33.72.97.72 1.96 0 1.42-.01 2.56-.01 2.91 0 .28.19.61.73.5A10.51 10.51 0 0 0 22.5 12c0-5.8-4.7-10.5-10.5-10.5Z" />
    </svg>
  );
}

export function InfoIcon() {
  return (
    <svg className="info-svg" width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" stroke="currentColor" strokeWidth="1.35" />
      <path
        d="M6.15 6.1C6.15 5.05 6.98 4.35 8.05 4.35C9.12 4.35 9.85 5 9.85 5.95C9.85 6.8 9.28 7.22 8.58 7.64C8.16 7.9 8 8.22 8 8.75V9.1"
        stroke="currentColor"
        strokeWidth="1.3"
        strokeLinecap="round"
      />
      <circle cx="8" cy="11.35" r="0.78" fill="currentColor" />
    </svg>
  );
}

export function ClipboardIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="5.2" y="5.2" width="8.3" height="8.3" rx="1.2" stroke="currentColor" strokeWidth="1.3" />
      <path
        d="M10.8 5.2V3.6C10.8 2.94 10.26 2.4 9.6 2.4H3.6C2.94 2.4 2.4 2.94 2.4 3.6V9.6C2.4 10.26 2.94 10.8 3.6 10.8H5.2"
        stroke="currentColor"
        strokeWidth="1.3"
      />
    </svg>
  );
}

export function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M3.2 8.4L6.4 11.6L12.8 4.8" stroke="#81C9A8" strokeWidth="1.6" strokeLinecap="square" />
    </svg>
  );
}

export function GridIcon({ color = 'currentColor' }: { color?: string }) {
  return (
    <svg width="13.5" height="13.5" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="2" y="2" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="9" y="2" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="2" y="9" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="9" y="9" width="5" height="5" stroke={color} strokeWidth="1.2" />
    </svg>
  );
}

export function OrcidIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="8" cy="8" r="6.6" stroke="currentColor" strokeWidth="1.25" />
      <circle cx="5.4" cy="5.2" r="0.7" fill="currentColor" />
      <line x1="5.4" y1="6.8" x2="5.4" y2="10.8" stroke="currentColor" strokeWidth="1.25" strokeLinecap="square" />
      <path
        d="M7.6 10.8V6.8H9.2C10.5 6.8 11.3 7.55 11.3 8.8C11.3 10.05 10.5 10.8 9.2 10.8H7.6Z"
        stroke="currentColor"
        strokeWidth="1.2"
        strokeLinejoin="miter"
      />
    </svg>
  );
}
