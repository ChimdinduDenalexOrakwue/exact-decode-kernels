export interface ParsedWebVttCue {
  start: number;
  end: number;
  text: string;
}

export interface VideoErrorDiagnostics {
  code: number | null;
  networkState: number;
  readyState: number;
  message: string;
  tracks: number;
}

export interface SafeWebVttController {
  onLoadedMetadata: () => void;
  cleanup: () => void;
}

interface AttachedTrackState {
  url: string;
  status: 'loading' | 'loaded';
}

const attachedByElement = new WeakMap<HTMLVideoElement, AttachedTrackState>();

export function withRetryParam(url: string, attempt: number): string {
  if (attempt <= 0) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}retry=${attempt}`;
}

export function readVideoErrorDiagnostics(el: HTMLVideoElement): VideoErrorDiagnostics {
  const rawMessage = el.error?.message?.trim() ?? '';
  return {
    code: el.error?.code ?? null,
    networkState: el.networkState,
    readyState: el.readyState,
    message: rawMessage.length > 64 ? `${rawMessage.slice(0, 61)}...` : rawMessage,
    tracks: el.textTracks?.length ?? 0,
  };
}

export function formatVideoErrorTelemetry(diag: VideoErrorDiagnostics): string {
  const codeText = diag.code === null ? '—' : String(diag.code);
  const msgText = diag.message || 'none';
  return `code ${codeText} · ns ${diag.networkState} / rs ${diag.readyState} · msg ${msgText} · tracks ${diag.tracks}`;
}

export function configureInlineMobileVideo(el: HTMLVideoElement | null): void {
  if (!el) return;
  el.playsInline = true;
  el.setAttribute('playsinline', '');
  el.setAttribute('webkit-playsinline', 'true');
}

function parseVttTimestamp(raw: string): number | null {
  const cleaned = raw.trim().replace(',', '.');
  const parts = cleaned.split(':');
  if (parts.length !== 2 && parts.length !== 3) return null;
  const nums = parts.map((part) => Number(part));
  if (nums.some((num) => !Number.isFinite(num) || num < 0)) return null;
  if (nums.length === 3) {
    return nums[0] * 3600 + nums[1] * 60 + nums[2];
  }
  return nums[0] * 60 + nums[1];
}

function decodeVttEntities(text: string): string {
  return text
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&nbsp;/g, ' ')
    .replace(/&lrm;/g, '\u200e')
    .replace(/&rlm;/g, '\u200f');
}

export function parseWebVtt(raw: string): ParsedWebVttCue[] {
  const normalized = raw.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
  const blocks = normalized.split(/\n{2,}/);
  const cues: ParsedWebVttCue[] = [];

  for (const block of blocks) {
    const lines = block
      .split('\n')
      .map((line) => line.trimEnd())
      .filter((line) => line.length > 0);
    if (lines.length === 0) continue;

    const first = lines[0].trim();
    if (
      first.startsWith('WEBVTT') ||
      first.startsWith('NOTE') ||
      first.startsWith('STYLE') ||
      first.startsWith('REGION')
    ) {
      continue;
    }

    const timingIdx = lines.findIndex((line) => line.includes('-->'));
    if (timingIdx < 0) continue;

    const timingLine = lines[timingIdx];
    const arrowIdx = timingLine.indexOf('-->');
    const startRaw = timingLine.slice(0, arrowIdx).trim();
    const endRaw = timingLine.slice(arrowIdx + 3).trim().split(/\s+/)[0] ?? '';

    const start = parseVttTimestamp(startRaw);
    const end = parseVttTimestamp(endRaw);
    if (start === null || end === null || end <= start) continue;

    const text = decodeVttEntities(lines.slice(timingIdx + 1).join('\n').trim());
    if (!text) continue;

    cues.push({ start, end, text });
  }

  return cues;
}

function hasEnglishCaptionsTrack(el: HTMLVideoElement): boolean {
  if (!el.textTracks) return false;
  for (let i = 0; i < el.textTracks.length; i += 1) {
    const track = el.textTracks[i];
    if (track && track.kind === 'captions' && track.language === 'en' && track.label === 'English') {
      return true;
    }
  }
  return false;
}

export function prepareSafeWebVttCaptions(
  el: HTMLVideoElement | null,
  vttUrl: string,
): SafeWebVttController {
  if (!el || !vttUrl) {
    return {
      onLoadedMetadata: () => {},
      cleanup: () => {},
    };
  }

  configureInlineMobileVideo(el);

  let cancelled = false;
  let userEnabledCaptions = false;
  let suppressingChange = false;
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;

  const disableTrackSafely = (track: TextTrack | null | undefined) => {
    if (!track || userEnabledCaptions) return;
    suppressingChange = true;
    try {
      if (track.mode !== 'disabled') {
        track.mode = 'disabled';
      }
    } catch {
      // Ignore browsers that block mode mutations before media init.
    } finally {
      suppressingChange = false;
    }
  };

  const disableAllTracks = () => {
    if (userEnabledCaptions || !el.textTracks) return;
    for (let i = 0; i < el.textTracks.length; i += 1) {
      disableTrackSafely(el.textTracks[i]);
    }
  };

  const onAddTrack = (event: Event) => {
    const track = (event as TrackEvent).track;
    disableTrackSafely(track);
  };

  const onTrackChange = () => {
    if (suppressingChange || !el.textTracks) return;
    for (let i = 0; i < el.textTracks.length; i += 1) {
      if (el.textTracks[i]?.mode === 'showing') {
        userEnabledCaptions = true;
        break;
      }
    }
  };

  disableAllTracks();
  el.textTracks?.addEventListener?.('addtrack', onAddTrack);
  el.textTracks?.addEventListener?.('change', onTrackChange);

  const loadAfterMetadata = () => {
    if (cancelled || el.readyState < 1) return;
    disableAllTracks();

    const existing = attachedByElement.get(el);
    if (existing && existing.url === vttUrl) {
      return;
    }
    if (hasEnglishCaptionsTrack(el)) {
      attachedByElement.set(el, { url: vttUrl, status: 'loaded' });
      return;
    }

    attachedByElement.set(el, { url: vttUrl, status: 'loading' });

    fetch(vttUrl, controller ? { signal: controller.signal } : undefined)
      .then((res) => (res.ok ? res.text() : ''))
      .then((vttText) => {
        if (cancelled || !el.isConnected || el.readyState < 1 || !vttText) {
          const cur = attachedByElement.get(el);
          if (cur && cur.url === vttUrl && cur.status === 'loading') {
            attachedByElement.delete(el);
          }
          return;
        }
        if (hasEnglishCaptionsTrack(el)) {
          attachedByElement.set(el, { url: vttUrl, status: 'loaded' });
          return;
        }

        const cues = parseWebVtt(vttText);
        if (cues.length === 0) {
          attachedByElement.delete(el);
          return;
        }

        suppressingChange = true;
        try {
          const track = el.addTextTrack('captions', 'English', 'en');
          track.mode = 'disabled';
          const CueCtor = typeof window !== 'undefined' ? window.VTTCue : undefined;
          if (typeof CueCtor === 'function') {
            for (const cue of cues) {
              try {
                track.addCue(new CueCtor(cue.start, cue.end, cue.text));
              } catch {
                // Ignore individual malformed cues on strict engines.
              }
            }
          }
          track.mode = 'disabled';
          attachedByElement.set(el, { url: vttUrl, status: 'loaded' });
        } finally {
          suppressingChange = false;
        }
      })
      .catch(() => {
        const cur = attachedByElement.get(el);
        if (cur && cur.url === vttUrl && cur.status === 'loading') {
          attachedByElement.delete(el);
        }
      });
  };

  if (el.readyState >= 1) {
    loadAfterMetadata();
  }

  return {
    onLoadedMetadata: loadAfterMetadata,
    cleanup: () => {
      cancelled = true;
      controller?.abort();
      const cur = attachedByElement.get(el);
      if (cur && cur.url === vttUrl && cur.status === 'loading') {
        attachedByElement.delete(el);
      }
      el.textTracks?.removeEventListener?.('addtrack', onAddTrack);
      el.textTracks?.removeEventListener?.('change', onTrackChange);
    },
  };
}
