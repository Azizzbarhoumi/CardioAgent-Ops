import { useState, type CSSProperties, type MouseEvent } from 'react';
import type { ModelResult } from '../types';
import { modelName, useI18n } from '../i18n';
import { fmtMs, fmtScore, fmtThreshold, foldFromVersion, scoreKind, sortResults } from '../lib/display';
import { IconChevron, IconCollapse, IconExpand } from '../ui/icons';
import { DistanceTag, PredictionBadge, Reliability, ScoreScale } from './parts';

type LaneProps = { result: ModelResult; index: number; open: boolean; onToggle(): void; analysisUrl?: string | null };

/** One model = one lane. Collapsed, the lane is the one-row summary (label, score, threshold, time).
 *  Expanded, it adds the full axis, the distance tag, the cross-validated metrics, the MLflow links and details. */
function Lane({ result, index, open, onToggle, analysisUrl }: LaneProps) {
  const { t } = useI18n();
  const kind = scoreKind(result.score_type);
  const fold = foldFromVersion(result);
  const name = modelName(t, result.model_key, result.model_name);
  const rule = result.label_rule ?? (kind === 'decision_score' ? 'decision_score > 0' : 'P(abnormal) >= threshold');
  const id = `lane-${result.model_key}`;
  const rowClick = (e: MouseEvent<HTMLDivElement>) => { if (e.target instanceof Element && e.target.closest('a, button, input, [tabindex]')) return; onToggle(); };
  return <article className={`lane ch model-card ${open ? 'open' : ''}`} data-model-key={result.model_key} aria-labelledby={`${id}-name`}
    style={{ '--i': index } as CSSProperties}>
    <div className="lane-row" onClick={rowClick}>
      <span className="lane-no mono" aria-hidden="true">{String(index + 1).padStart(2, '0')}</span>
      <h3 className="lane-name" id={`${id}-name`}><span className="sr-only">{t('channel', { n: index + 1 })} · </span>{name}</h3>
      <span className="lane-badge"><PredictionBadge result={result} /></span>
      <div className="lane-read"><span className="read-v mono" data-testid="score">{fmtScore(result.score)}</span><span className="read-u">{t(`scoreType.${kind}`)}</span></div>
      <div className="lane-thr"><b className="mono" data-testid="threshold">{fmtThreshold(result.threshold)}</b><span className="read-u">{t('card.threshold')}</span></div>
      <div className="lane-scale"><ScoreScale score={result.score} threshold={result.threshold} type={kind} compact /></div>
      <span className="lane-ms mono">{fmtMs(result.latency_ms)}</span>
      <button type="button" className="lane-toggle" aria-expanded={open} aria-controls={`${id}-panel`}
        aria-label={t(open ? 'lanes.hide' : 'lanes.show', { name })} onClick={onToggle}><IconChevron /></button>
    </div>
    <div className="lane-panel" id={`${id}-panel`} hidden={!open}>
      <div className="panel-axis">
        <div className="panel-label">{t(`axis.${kind}`)}</div>
        <ScoreScale score={result.score} threshold={result.threshold} type={kind} />
        <div className="panel-row"><span>{t('card.inference')} <b className="mono">{fmtMs(result.latency_ms)}</b></span><DistanceTag score={result.score} threshold={result.threshold} type={kind} /></div>
      </div>
      <div className="panel-cv">
        <Reliability result={result} />
        <div className="lk">
          {result.benchmark_run_url
            ? <a className="cv-link" href={result.benchmark_run_url} target="_blank" rel="noreferrer">{t('link.cv')}</a>
            : <span className="muted">{result.benchmark_warning ?? t('link.cvUnavailable')}</span>}
          {result.benchmark_train_vs_test_url && <a href={result.benchmark_train_vs_test_url} target="_blank" rel="noreferrer">{t('link.tvt')}</a>}
          {analysisUrl && <a href={analysisUrl} target="_blank" rel="noreferrer">{t('link.analysis')}</a>}
        </div>
      </div>
      <dl className="lane-details" data-testid="model-details">
        <div><dt>{t('col.model')}</dt><dd>{fold != null ? t('card.modelLabel', { fold }) : t('card.modelUnknown')}</dd></div>
        <div><dt>{t('card.rawVersion')}</dt><dd className="mono">{result.model_version}</dd></div>
        <div><dt>{t('card.labelRule')}</dt><dd className="mono">{rule}</dd></div>
        <div><dt>{t('card.labelMapping')}</dt><dd>{t('card.labelMappingValue')}</dd></div>
        {result.model_run_id && <div><dt>{t('card.trainingRun')}</dt><dd className="mono">{result.model_run_id}</dd></div>}
        {(result.benchmark_folds_urls ?? []).length > 0 && <div><dt>{t('card.foldRuns')}</dt><dd className="fold-links">{(result.benchmark_folds_urls ?? []).map((url, i) =>
          <a key={url} href={url} target="_blank" rel="noreferrer">{t('card.fold', { n: i + 1 })}</a>)}</dd></div>}
      </dl>
    </div>
  </article>;
}

/** 5 independent lanes, like leads on a monitor. The SVM pair is held by a bracket only: there is no shared
 *  or combined result. */
export function ModelLanes({ results, analysisUrl }: { results: ModelResult[]; analysisUrl?: string | null }) {
  const { t } = useI18n();
  const sorted = sortResults(results);
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const all = sorted.length > 0 && sorted.every(r => open[r.model_key]);
  const toggleAll = () => setOpen(all ? {} : Object.fromEntries(sorted.map(r => [r.model_key, true])));
  const lane = (r: ModelResult) => <Lane key={r.model_key} result={r} index={sorted.indexOf(r)} open={!!open[r.model_key]} analysisUrl={analysisUrl}
    onToggle={() => setOpen(o => ({ ...o, [r.model_key]: !o[r.model_key] }))} />;
  const svm = sorted.filter(r => r.model_key.startsWith('svm_'));
  return <section className="lanes-sec" aria-labelledby="channels-title">
    <div className="sec-head">
      <h2 className="eyebrow" id="channels-title">{t('channels.title')}</h2>
      <p className="sec-note">{t('channels.note')}</p>
      <button type="button" className="btn sm ghost no-print" data-testid="expand-all" onClick={toggleAll}>
        {all ? <IconCollapse /> : <IconExpand />}{t(all ? 'lanes.collapseAll' : 'lanes.expandAll')}</button>
    </div>
    <div className="lanes" data-testid="model-lanes">
      {svm.length > 0 && <div className="svm-group" data-testid="svm-group" role="group" aria-labelledby="svm-group-title">
        <h3 className="bracket" id="svm-group-title"><span>{t('group.svm')}</span></h3>
        {svm.map(lane)}
      </div>}
      {sorted.filter(r => !r.model_key.startsWith('svm_')).map(lane)}
    </div>
  </section>;
}

/** Shown while the API works: same lane geometry, no values. */
export function SkeletonLanes() {
  return <div className="lanes skeleton" aria-hidden="true">{[0, 1, 2, 3, 4].map(i =>
    <div key={i} className="lane" style={{ '--i': i } as CSSProperties}><div className="lane-row"><span className="lane-no mono">{String(i + 1).padStart(2, '0')}</span><span className="sk w1" /><span className="sk w2" /><span className="sk w3" /></div></div>)}</div>;
}
