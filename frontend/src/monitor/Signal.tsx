import { useEffect, useMemo, useRef, useState, type CSSProperties, type MouseEvent, type RefObject } from 'react';
import type { Analysis } from '../types';
import { useI18n } from '../i18n';
import { timeStep } from '../lib/display';
import { IconImage, IconWave } from '../ui/icons';

// The deck is as wide as the API spectrogram figure. Its plot column sits exactly on the figure's plot box
// (mel_spectrogram_axes, whose x-limits are 0 to duration), so the waveform, the seconds grid and the single
// playhead share one time axis with the spectrogram. The figure's own Hz labels and dB colour bar fall in the
// deck gutters. Display only: no value is changed.
const VB_W = 1000, VB_H = 100, MID = 50, AMP = 44;
// share of the figure height kept above / below the plot box: enough for the end Hz labels, not the figure title
const PAD_T = 0.011, PAD_B = 0.012; // measured on the API figure: title descenders end 5.5 px above the box, the top Hz label starts 3 px above
const FALLBACK_BOX = { left: 0.07, right: 0.97 };

function useWidth(ref: RefObject<HTMLElement | null>) {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current; if (!el) return;
    setWidth(el.clientWidth);
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return width;
}

/** Seconds grid: major lines at the axis ticks, minor lines at a fifth of a tick when they are not too dense. */
function Grid({ majors, minors }: { majors: number[]; minors: number[] }) {
  return <svg className="grid" viewBox={`0 0 ${VB_W} ${VB_H}`} preserveAspectRatio="none" aria-hidden="true" focusable="false">
    {minors.map(x => <line key={`v${x}`} className="minor" x1={x} x2={x} y1={0} y2={VB_H} />)}
    {[-3, -2, -1, 1, 2, 3].map(k => <line key={`h${k}`} className="minor" x1={0} x2={VB_W} y1={MID + k * AMP / 3} y2={MID + k * AMP / 3} />)}
    {[MID - AMP, MID + AMP].map(y => <line key={`p${y}`} className="major" x1={0} x2={VB_W} y1={y} y2={y} />)}
    {majors.map(x => <line key={`m${x}`} className="major" x1={x} x2={x} y1={0} y2={VB_H} />)}
    <line className="zero" x1={0} x2={VB_W} y1={MID} y2={MID} />
  </svg>;
}

function ticksFor(duration: number, width: number) {
  const max = width > 0 && width < 560 ? 4 : width > 0 && width < 900 ? 8 : 14;
  const step = timeStep(duration, max);
  const list: number[] = [];
  for (let s = 0; s <= duration + 1e-9; s += step) list.push(Number(s.toFixed(3)));
  const minorStep = step / 5;
  const minors: number[] = [];
  if (width === 0 || (width * 0.75 * minorStep) / duration >= 7) for (let s = minorStep; s < duration; s += minorStep) minors.push(Number(s.toFixed(4)));
  return { step, list, minors };
}

function nearestValue(points: [number, number][], seconds: number) {
  let lo = 0, hi = points.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (points[mid][0] < seconds) lo = mid; else hi = mid; }
  if (!points.length) return null;
  return Math.abs(points[lo][0] - seconds) <= Math.abs(points[hi][0] - seconds) ? points[lo] : points[hi];
}

type DeckProps = { analysis: Analysis; time: number; onSeek?(seconds: number): void };

/** Waveform + Mel spectrogram on one time axis, with one playhead driven by the audio element. */
export function TraceDeck({ analysis, time, onSeek }: DeckProps) {
  const { t, lang } = useI18n();
  const loc = lang === 'fr' ? 'fr-FR' : 'en-US';
  const deck = useRef<HTMLDivElement>(null);
  const width = useWidth(deck);
  const [natural, setNatural] = useState<[number, number]>([1040, 416]);
  const [original, setOriginal] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const duration = Math.max(analysis.duration_s, 0.001);
  const box = analysis.mel_spectrogram_axes ?? null;
  const L = box ? box.left : FALLBACK_BOX.left, R = box ? box.right : FALLBACK_BOX.right;
  const cropped = !!box && !original;
  const x = (s: number) => (s / duration) * VB_W;

  const { path, peak } = useMemo(() => {
    const pts = analysis.waveform_points;
    const pk = Math.max(...pts.map(p => Math.abs(p[1])), 1e-6);
    return { peak: pk, path: pts.map(([s, v], i) => `${i ? 'L' : 'M'}${((s / duration) * VB_W).toFixed(2)} ${(MID - (v / pk) * AMP).toFixed(2)}`).join(' ') };
  }, [analysis.waveform_points, duration]);
  const { list, minors } = ticksFor(duration, width);
  const frac = Math.min(1, Math.max(0, time / duration));
  const peakText = peak >= 0.1 ? peak.toFixed(2) : peak.toPrecision(2);
  const hv = hover == null ? null : nearestValue(analysis.waveform_points, hover);

  const secondsAt = (e: MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return Math.min(1, Math.max(0, (e.clientX - r.left) / Math.max(r.width, 1))) * duration;
  };
  const vars = { '--L': `${L * 100}%`, '--R': `${(1 - R) * 100}%` } as CSSProperties;
  const melSpan = (box ? box.bottom - box.top : 1) + PAD_T + PAD_B;
  const melStyle = box ? { aspectRatio: `${natural[0]} / ${natural[1] * melSpan}` } : undefined;
  const melImg = { top: box ? `${(-(box.top - PAD_T) / melSpan) * 100}%` : '0' };
  const src = `data:image/png;base64,${analysis.mel_spectrogram_png_base64}`;

  return <section className="deck" aria-labelledby="signal-title" ref={deck} style={vars}>
    <header className="deck-head">
      <h2 className="eyebrow" id="signal-title"><IconWave />{t('signal.title')}</h2>
      <span className="deck-sub">{t('signal.waveform', { rs: analysis.sample_rate_after_resampling.toLocaleString(loc) })}</span>
      <span className="readout mono" aria-hidden="true">{hv ? t('deck.hover', { t: hover!.toFixed(2), a: `${hv[1] >= 0 ? '+' : '−'}${Math.abs(hv[1]).toFixed(4)}` }) : t('deck.hint')}</span>
      {box && <button type="button" className="btn sm ghost no-print" aria-pressed={original} onClick={() => setOriginal(o => !o)}>
        <IconImage />{t(original ? 'deck.cropped' : 'deck.original')}</button>}
    </header>
    <div className="traces">
      <div className="row row-wave">
        <div className="gut gut-l mono" aria-hidden="true"><span>+{peakText}</span><span>0</span><span>−{peakText}</span></div>
        <div className="plot">
          <Grid majors={list.map(x)} minors={minors.map(x)} />
          <svg key={`${analysis.filename}-${analysis.total_processing_ms}`} className="trace" viewBox={`0 0 ${VB_W} ${VB_H}`} preserveAspectRatio="none"
            role="img" aria-label={t('signal.waveformAria')}><path d={path} /></svg>
        </div>
        <div className="gut gut-r"><span className="gut-title">{t('signal.amplitude')}</span><span className="mono">{t('deck.peak', { v: peakText })}</span></div>
      </div>
      {cropped && <>
        <div className="row-label"><span>{t('signal.spectrogram')}</span></div>
        <div className="row-mel" style={melStyle}>
          <img className="mel-image" src={src} alt={t('signal.spectrogramAlt')} style={melImg}
            onLoad={e => { const i = e.currentTarget; if (i.naturalWidth && i.naturalHeight) setNatural([i.naturalWidth, i.naturalHeight]); }} />
          <div className="mel-grid" aria-hidden="true">{list.map(s => <i key={s} style={{ left: `${(s / duration) * 100}%` }} />)}</div>
        </div>
      </>}
      <div className="overlay" aria-hidden="true"
        onPointerMove={e => setHover(secondsAt(e))} onPointerLeave={() => setHover(null)} onClick={e => onSeek?.(secondsAt(e))}>
        {hover != null && <span className="hoverline" style={{ left: `${(hover / duration) * 100}%` }} />}
        <span className={`playhead ${frac > 0.85 ? 'flip' : ''}`} data-testid="playhead" data-left={(frac * 100).toFixed(3)} data-t={time.toFixed(3)}
          style={{ left: `${frac * 100}%` }}><span className="ph-flag mono">{time.toFixed(1)} s</span></span>
      </div>
    </div>
    <div className="row row-axis" aria-hidden="true">
      <div className="gut" />
      <div className="plot">{list.map(s => <span key={s} className="tick mono" style={{ left: `${(s / duration) * 100}%` }}>{Number(s.toFixed(2)).toLocaleString(loc)}</span>)}</div>
      <div className="gut gut-r"><span className="gut-title">{t('signal.time')}</span></div>
    </div>
    {!cropped && <figure className="mel-original">
      <img className="mel-image" src={src} alt={t('signal.spectrogramAlt')} />
      <figcaption className="caption">{t('signal.spectrogramAxes')}</figcaption>
    </figure>}
  </section>;
}

/** Before a result: the same instrument with a neutral dashed baseline (never a flat green trace). While the
 *  API works, a hairline sweeps the time axis. */
export function IdleDeck({ busy }: { busy: boolean }) {
  const majors = Array.from({ length: 11 }, (_, i) => i * 100);
  const minors = Array.from({ length: 50 }, (_, i) => i * 20).filter(v => v % 100);
  return <div className={`deck idle ${busy ? 'busy' : ''}`} aria-hidden="true" style={{ '--L': '5%', '--R': '3%' } as CSSProperties}>
    <div className="traces"><div className="row row-wave">
      <div className="gut" />
      <div className="plot"><Grid majors={majors} minors={minors} />
        <svg className="baseline" viewBox={`0 0 ${VB_W} ${VB_H}`} preserveAspectRatio="none"><line x1={0} x2={VB_W} y1={MID} y2={MID} /></svg></div>
      <div className="gut" />
    </div></div>
    <div className="row row-axis"><div className="gut" /><div className="plot">{busy && <span className="sweep" />}</div><div className="gut" /></div>
  </div>;
}
