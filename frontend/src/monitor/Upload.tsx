import { useRef, useState, type CSSProperties } from 'react';
import type { Sample } from '../types';
import { useI18n } from '../i18n';
import { IconClose, IconPause, IconPlay, IconUpload, IconWave } from '../ui/icons';
import type { Player } from './usePlayer';

type Props = {
  file: File | null; busy: boolean; samples: Sample[]; samplesWarning?: string | null; player: Player;
  onFile(file: File | null): void; onAnalyze(): void; onSample(sample: Sample): void;
};

function Transport({ player, name }: { player: Player; name: string }) {
  const { t } = useI18n();
  const d = player.duration || 0;
  const pos = d ? Math.min(player.time, d) : 0;
  return <div className="transport">
    <audio ref={player.ref} src={player.url} preload="metadata" data-testid="audio" aria-label={t('signal.playerLabel', { name })} />
    <button type="button" className="play" data-testid="play" aria-pressed={player.playing} aria-label={t(player.playing ? 'signal.pause' : 'signal.play')} onClick={player.toggle}>
      {player.playing ? <IconPause /> : <IconPlay />}</button>
    <input type="range" className="scrub" min={0} max={d || 1} step={0.01} value={pos} disabled={!d} aria-label={t('player.seek')}
      aria-valuetext={`${pos.toFixed(1)} s`} onChange={e => player.seek(Number(e.target.value))} style={{ '--p': `${d ? (pos / d) * 100 : 0}%` } as CSSProperties} />
    <span className="timecode mono" data-testid="timecode">{player.time.toFixed(1)} / {d.toFixed(2)} s</span>
  </div>;
}

/** The rail: one drop zone, the selected file with its transport, the one primary action, the samples. */
export function Rail({ file, busy, samples, samplesWarning, player, onFile, onAnalyze, onSample }: Props) {
  const { t } = useI18n();
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');
  function accept(candidate?: File) {
    if (!candidate) return;
    if (!candidate.name.toLowerCase().endsWith('.wav')) { setError(t('upload.errType')); onFile(null); return; }
    if (candidate.size === 0) { setError(t('upload.errEmpty')); onFile(null); return; }
    if (candidate.size > 20 * 1024 * 1024) { setError(t('upload.errSize')); onFile(null); return; }
    setError(''); onFile(candidate);
  }
  const clear = () => { onFile(null); if (input.current) input.current.value = ''; };
  const byId = (id: string) => samples.find(s => s.id === id);
  return <aside className="rail" aria-labelledby="upload-title">
    <h2 className="eyebrow" id="upload-title">{t('upload.title')}</h2>
    <div className={`drop ${dragging ? 'dragging' : ''}`} data-testid="drop-zone"
      onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
      onDrop={e => { e.preventDefault(); setDragging(false); accept(e.dataTransfer.files[0]); }}>
      <input ref={input} type="file" aria-label={t('upload.inputLabel')} accept=".wav,audio/wav" hidden onChange={e => accept(e.target.files?.[0])} />
      <span className="drop-icon" aria-hidden="true"><IconUpload size={18} /></span>
      <strong className="drop-title">{t('upload.drop')}</strong>
      <span className="drop-sub">{t('upload.browse')}</span>
      <button type="button" className="btn sm" onClick={() => input.current?.click()}>{t('upload.browseButton')}</button>
    </div>
    {error && <p className="inline-error" role="alert">{error}</p>}
    {file && <div className="file-card">
      <div className="file-row"><IconWave /><span className="mono file-name" title={file.name}>{file.name}</span><span className="mono file-size">{(file.size / 1024).toFixed(1)} KB</span>
        <button type="button" className="icon-btn" aria-label={t('upload.remove')} title={t('upload.remove')} onClick={clear}><IconClose /></button></div>
      {player.url && <Transport player={player} name={file.name} />}
    </div>}
    <button type="button" className="btn p block" disabled={!file || busy} onClick={onAnalyze}>{busy ? t('upload.analyzing') : t('upload.analyze')}</button>
    <div className="samples"><span className="samples-label">{t('upload.try')}</span>
      {(['normal', 'abnormal'] as const).map(id => { const s = byId(id); return <button key={id} type="button" className="btn sm ghost" disabled={!s || busy} data-testid={`sample-${id}`} onClick={() => s && onSample(s)}>{t(`upload.sample.${id}`)}</button>; })}
      {samples.length === 0 && samplesWarning && <span className="muted">{t('upload.samplesMissing')}</span>}
    </div>
  </aside>;
}
