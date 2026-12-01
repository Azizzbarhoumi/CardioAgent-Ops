import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { playableUrl } from '../lib/playable';

export type Player = {
  ref: RefObject<HTMLAudioElement | null>;
  url: string; time: number; duration: number; playing: boolean;
  toggle(): void; seek(seconds: number): void;
};

/** One audio element for the selected recording. The rail shows the transport, the trace deck shows the playhead.
 *  Listening only: the file sent to the API is always the original (see lib/playable.ts). */
export function usePlayer(file: File | null): Player {
  const ref = useRef<HTMLAudioElement>(null);
  const [url, setUrl] = useState('');
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    setTime(0); setDuration(0); setPlaying(false);
    if (!file || typeof URL.createObjectURL !== 'function') { setUrl(''); return; }
    let next = '', alive = true;
    void playableUrl(file).then(u => { if (alive) { next = u; setUrl(u); } else if (u) URL.revokeObjectURL(u); });
    return () => { alive = false; setUrl(''); if (next && typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(next); };
  }, [file]);

  // rAF loop while playing, so the playhead moves smoothly (timeupdate alone fires about 4 times per second)
  useEffect(() => {
    const el = ref.current; if (!el) return;
    let frame = 0;
    const tick = () => { setTime(el.currentTime); if (!el.paused && !el.ended) frame = requestAnimationFrame(tick); };
    const start = () => { setPlaying(true); cancelAnimationFrame(frame); frame = requestAnimationFrame(tick); };
    const stop = () => setPlaying(false);
    const sync = () => setTime(el.currentTime);
    const meta = () => { if (Number.isFinite(el.duration)) setDuration(el.duration); };
    const events: [string, () => void][] = [['play', start], ['pause', stop], ['ended', stop], ['ended', sync], ['seeked', sync], ['timeupdate', sync], ['loadedmetadata', meta], ['durationchange', meta]];
    events.forEach(([e, f]) => el.addEventListener(e, f));
    meta();
    return () => { cancelAnimationFrame(frame); events.forEach(([e, f]) => el.removeEventListener(e, f)); };
  }, [url]);

  const toggle = useCallback(() => {
    const el = ref.current; if (!el) return;
    if (el.paused) void el.play().catch(() => undefined); else el.pause();
  }, []);
  const seek = useCallback((seconds: number) => {
    const el = ref.current; if (!el || !Number.isFinite(seconds)) return;
    el.currentTime = Math.max(0, seconds); setTime(el.currentTime);
  }, []);

  return { ref, url, time, duration, playing, toggle, seek };
}
