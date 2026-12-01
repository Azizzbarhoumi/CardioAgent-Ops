// Small presentational parts of the monitor UI. They only display API values.
import type { CSSProperties } from 'react';
import type { ModelResult } from '../types';
import { labelText, useI18n } from '../i18n';
import { axisPosition, axisTicks, distanceToThreshold, fmtPct, fmtScore, fmtThreshold, metricPosition, scoreKind } from '../lib/display';
import { IconAbnormal, IconNormal } from '../ui/icons';

/** Same silhouette for both outcomes, different glyph + word: meaning never relies on colour. */
export function PredictionBadge({ result, className = 'prediction' }: { result: Pick<ModelResult, 'prediction' | 'prediction_label'>; className?: string }) {
  const { t, lang } = useI18n();
  const abnormal = result.prediction === 1;
  return <span className={`${className} badge ${abnormal ? 'abn' : 'nor'}`} data-label={abnormal ? 'abnormal' : 'normal'}>
    {abnormal ? <IconAbnormal /> : <IconNormal />}
    {labelText(t, result.prediction, result.prediction_label, lang)}
  </span>;
}

const css = (v: Record<string, string | number>) => v as CSSProperties;

/** Score marker and a fixed threshold line on the model's own axis. `compact` is the one-row lane version
 *  (decorative there: the score and threshold are printed next to it). */
export function ScoreScale({ score, threshold, type, compact = false }: { score: number; threshold: number; type?: string | null; compact?: boolean }) {
  const { t } = useI18n();
  const kind = scoreKind(type);
  const s = axisPosition(score, kind), th = axisPosition(threshold, kind);
  const track = <div className="scale-track" {...(compact ? {} : { role: 'img', 'aria-label': t('axis.aria', { type: t(`axis.${kind}`), score: fmtScore(score), thr: fmtThreshold(threshold) }) })}>
    <span className="scale-normal" style={{ width: `${th.pct}%` }} />
    <span className="scale-abnormal" style={{ left: `${th.pct}%` }} />
    <span className="scale-threshold" data-testid="threshold-line" style={{ left: `${th.pct}%` }} />
    <span className={`scale-marker ${s.clamped ? `clamped ${s.clamped}` : ''}`} data-testid="score-marker" data-pos={s.pct.toFixed(3)}
      style={css({ left: `${s.pct}%`, '--from': `${th.pct}%` })} />
  </div>;
  if (compact) return <div className="scale mini" aria-hidden="true">{track}</div>;
  return <div className="scale">
    <div className="scale-thr-label mono" aria-hidden="true"
      style={{ left: `${th.pct}%`, transform: th.pct > 80 ? 'translateX(-100%)' : th.pct < 20 ? 'none' : 'translateX(-50%)' }}>{t('card.threshold')} {fmtThreshold(threshold)}</div>
    {track}
    <div className="scale-ticks mono" aria-hidden="true">{axisTicks(kind).map(v => <span key={v} style={{ left: `${axisPosition(v, kind).pct}%` }}>{kind === 'decision_score' && v > 0 ? `+${v}` : v}</span>)}</div>
    <div className="scale-sides"><span>{t('axis.normalSide')}</span>{s.clamped && <span className="offscale">{t('axis.offscale')}</span>}<span>{t('axis.abnormalSide')}</span></div>
  </div>;
}

export function DistanceTag({ score, threshold, type }: { score: number; threshold: number; type?: string | null }) {
  const { t } = useI18n();
  const d = distanceToThreshold(score, threshold, type);
  const rule = `${t(`dist.rule.${d.kind}`, { cut: d.cutoff, d: d.distance.toFixed(4) })} ${t('dist.disclaimer')}`;
  return <span className={`dist ${d.far ? 'far' : 'close'}`} title={rule} data-testid="distance-tag" tabIndex={0} aria-label={`${t(d.far ? 'dist.far' : 'dist.close')}. ${rule}`}>
    {t(d.far ? 'dist.far' : 'dist.close')}
  </span>;
}

/** Axis break mark drawn at the 0.5 end of every metric axis. */
export const AxisBreak = () => <svg className="axis-break" viewBox="0 0 8 12" aria-hidden="true" focusable="false"><path d="M1 8.5 4 3.5M4 8.5l3-5" /></svg>;

function RelRow({ label, mean, std }: { label: string; mean?: number | null; std?: number | null }) {
  const { t } = useI18n();
  if (mean == null) return <div className="rel-row"><span>{label}</span><span className="rel-axis empty" /><b>{t('rel.unavailable')}</b></div>;
  const sd = std ?? 0;
  const m = metricPosition(mean), lo = metricPosition(mean - sd), hi = metricPosition(mean + sd);
  return <div className="rel-row"><span>{label}</span>
    <span className="rel-axis" aria-hidden="true"><AxisBreak /><i className="rel-sd" style={{ left: `${lo.pct}%`, width: `${hi.pct - lo.pct}%` }} /><i className={`rel-pt ${m.clamped ? 'clamped' : ''}`} style={{ left: `${m.pct}%` }} /></span>
    <b className="mono">{fmtPct(mean)} ± {fmtPct(sd)}%</b></div>;
}

export function Reliability({ result }: { result: ModelResult }) {
  const { t } = useI18n();
  const s = result.benchmark_summary;
  return <div className="rel" data-testid="reliability">
    <div className="rel-title">{t('rel.title')} <span>({t('rel.note')})</span></div>
    <RelRow label={t('rel.recall')} mean={s?.mean_test_recall} std={s?.std_test_recall} />
    <RelRow label={t('rel.specificity')} mean={s?.mean_test_specificity} std={s?.std_test_specificity} />
    <RelRow label={t('rel.balanced')} mean={s?.mean_test_balanced_accuracy} std={s?.std_test_balanced_accuracy} />
    <div className="rel-row rel-scale" aria-hidden="true"><span /><span className="rel-ticks mono"><span>50</span><span>75</span><span>100 %</span></span><b /></div>
  </div>;
}
