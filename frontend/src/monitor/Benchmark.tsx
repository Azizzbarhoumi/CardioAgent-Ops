import { useId, useMemo, useState, type CSSProperties } from 'react';
import type { BenchmarkModel, ConfusionMatrix } from '../types';
import { modelName, useI18n, type Key } from '../i18n';
import { metricPosition } from '../lib/display';
import { AxisBreak } from './parts';
import { PageHead } from './Pages';

// Every number on this page is read from GET /benchmark (MLflow). Nothing is recomputed: the charts only
// position the logged fold values, means and stds on a fixed 0.5 to 1.0 axis.
export const fmt = (m?: number | null, s?: number | null) => (m == null ? '–' : `${m.toFixed(3)} ± ${(s ?? 0).toFixed(3)}`);
const f3 = (v?: number | null) => (v == null ? '–' : v.toFixed(3));
const TABLE = ['recall', 'specificity', 'balanced_accuracy', 'f1', 'accuracy', 'roc_auc'] as const;
const SHEET = ['recall', 'specificity', 'balanced_accuracy'] as const;
type SheetMetric = (typeof SHEET)[number];
const pct = (v: number) => `${metricPosition(v).pct}%`;

function AxisHead() {
  return <span className="axis-head mono" aria-hidden="true"><span style={{ left: '0%' }}>0.5</span><span style={{ left: '50%' }}>0.75</span><span style={{ left: '100%' }}>1.0</span></span>;
}

function DotPlot({ model, metric }: { model: BenchmarkModel; metric: SheetMetric }) {
  const { t } = useI18n();
  const mean = model.mean.test[metric], sd = model.std.test[metric] ?? 0;
  const folds = model.folds.map(f => ({ fold: f.fold, v: f.test[metric] })).filter((f): f is { fold: number; v: number } => f.v != null);
  if (mean == null) return <span className="dots empty mono">–</span>;
  const label = t('bench.dotAria', { model: modelName(t, model.model_key, model.display_name), metric: t(`metric.${metric}`), folds: folds.map(f => f3(f.v)).join(', '), mean: f3(mean), sd: f3(sd) });
  const lo = metricPosition(mean - sd).pct, hi = metricPosition(mean + sd).pct;
  return <span className="dots" role="img" aria-label={label} title={label}>
    <AxisBreak />
    <i className="whisker" style={{ left: `${lo}%`, width: `${hi - lo}%` }} />
    <i className="mean" style={{ left: pct(mean) }} />
    {folds.map(f => <i key={f.fold} className={`fold ${metricPosition(f.v).clamped ? 'clamped' : ''}`} data-fold={f.fold} data-v={f.v} style={{ left: pct(f.v) }} />)}
  </span>;
}

function Dumbbell({ model }: { model: BenchmarkModel }) {
  const { t } = useI18n();
  const tr = model.mean.train.balanced_accuracy, te = model.mean.test.balanced_accuracy;
  if (tr == null || te == null) return <span className="dots empty mono">–</span>;
  const a = metricPosition(tr).pct, b = metricPosition(te).pct;
  const label = t('bench.dumbbellAria', { model: modelName(t, model.model_key, model.display_name), tr: fmt(tr, model.std.train.balanced_accuracy), te: fmt(te, model.std.test.balanced_accuracy) });
  return <span className="dots dumbbell" role="img" aria-label={label} title={label}>
    <AxisBreak />
    <i className="bar" style={{ left: `${Math.min(a, b)}%`, width: `${Math.abs(a - b)}%` }} />
    <i className="train" style={{ left: `${a}%` }} />
    <i className="test" style={{ left: `${b}%` }} />
  </span>;
}

function LabSheet({ models }: { models: BenchmarkModel[] }) {
  const { t } = useI18n();
  const id = useId();
  const [table, setTable] = useState(false);
  const ranked = models.filter(m => m.mean.test.recall != null);
  const by = (pick: (a: number, b: number) => boolean) => ranked.reduce((acc, m) => (pick(m.mean.test.recall!, acc.mean.test.recall!) ? m : acc), ranked[0]);
  const hi = ranked.length ? by((a, b) => a > b) : null, lo = ranked.length ? by((a, b) => a < b) : null;
  const name = (m: BenchmarkModel) => modelName(t, m.model_key, m.display_name, true);
  const folds = [...new Set(models.flatMap(m => m.folds.map(f => f.fold)))].sort((a, b) => a - b);
  return <figure className="sheet-card" aria-labelledby={`${id}-t`} data-testid="lab-sheet">
    <figcaption className="card-head">
      <p className="eyebrow">{t('bench.sheet')}</p>
      <h2 className="takeaway" id={`${id}-t`}>{hi && lo ? t('bench.sheetTakeaway', { lo: f3(lo.mean.test.recall), loName: name(lo), hi: f3(hi.mean.test.recall), hiName: name(hi) }) : t('bench.sheet')}</h2>
      <p className="caption">{t('bench.sheetNote')}</p>
    </figcaption>
    <div className="sheet" role="table" aria-labelledby={`${id}-t`}>
      <div className="sheet-row head" role="row">
        <span className="sh-model" role="columnheader">{t('col.model')}</span>
        {SHEET.map(k => <span key={k} role="columnheader"><b>{t(`metric.${k}`)}</b><AxisHead /></span>)}
        <span role="columnheader"><b>{t('bench.dumbbellCol')}</b><AxisHead /></span>
      </div>
      {models.map(m => <div className="sheet-row" role="row" key={m.model_key} data-sheet-key={m.model_key}>
        <span className="sh-model" role="rowheader">{modelName(t, m.model_key, m.display_name)}</span>
        {SHEET.map(k => <span key={k} className="sh-cell" role="cell"><span className="cell-label">{t(`metric.${k}`)}</span>
          <DotPlot model={m} metric={k} /><span className="cell-axis"><AxisHead /></span><span className="cell-val mono">{fmt(m.mean.test[k], m.std.test[k])}</span></span>)}
        <span className="sh-cell" role="cell"><span className="cell-label">{t('bench.dumbbellCol')}</span>
          <Dumbbell model={m} /><span className="cell-axis"><AxisHead /></span><span className="cell-val mono">{f3(m.mean.train.balanced_accuracy)} → {f3(m.mean.test.balanced_accuracy)}</span></span>
      </div>)}
    </div>
    <div className="legend" aria-hidden="true">
      <span><i className="lg fold" />{t('bench.lgFold')}</span><span><i className="lg mean" />{t('bench.lgMean')}</span><span><i className="lg whisker" />{t('bench.lgStd')}</span>
      <span><i className="lg train" />{t('split.train')}</span><span><i className="lg test" />{t('split.test')}</span>
    </div>
    <button type="button" className="btn sm ghost no-print" aria-expanded={table} aria-controls={`${id}-data`} onClick={() => setTable(v => !v)}>{t(table ? 'bench.hideTable' : 'bench.showTable')}</button>
    <div className="ts" id={`${id}-data`} hidden={!table} tabIndex={0} role="region" aria-label={t('bench.sheet')}><table className="data">
      <thead><tr><th rowSpan={2}>{t('col.model')}</th>{SHEET.map(k => <th key={k} colSpan={folds.length} className="c">{t(`metric.${k}`)}</th>)}<th colSpan={2} className="c">{t('metric.balanced_accuracy')}</th></tr>
        <tr>{SHEET.map(k => folds.map(f => <th key={`${k}${f}`} className="r">{t('bench.cmFold')} {f}</th>))}<th className="r">{t('split.train')}</th><th className="r">{t('split.test')}</th></tr></thead>
      <tbody>{models.map(m => <tr key={m.model_key}><th scope="row">{modelName(t, m.model_key, m.display_name, true)}</th>
        {SHEET.map(k => folds.map(f => <td key={`${k}${f}`} className="n">{f3(m.folds.find(x => x.fold === f)?.test[k])}</td>))}
        <td className="n">{fmt(m.mean.train.balanced_accuracy, m.std.train.balanced_accuracy)}</td><td className="n">{fmt(m.mean.test.balanced_accuracy, m.std.test.balanced_accuracy)}</td></tr>)}</tbody>
    </table></div>
  </figure>;
}

function Segmented({ legend, value, options, onChange }: { legend: string; value: string; options: [string, string][]; onChange(v: string): void }) {
  const name = useId();
  return <fieldset className="seg"><legend>{legend}</legend><span className="seg-opts">{options.map(([v, l]) =>
    <label key={v} className={v === value ? 'on' : ''}><input type="radio" name={name} value={v} checked={v === value} onChange={() => onChange(v)} /><span>{l}</span></label>)}</span></fieldset>;
}

function CmCard({ model, fold, split }: { model: BenchmarkModel; fold: 'sum' | number; split: 'test' | 'train' }) {
  const { t } = useI18n();
  const cm: ConfusionMatrix | null = useMemo(() => {
    const list = model.folds.filter(f => fold === 'sum' || f.fold === fold).map(f => f.confusion_matrices?.[split]).filter(Boolean) as ConfusionMatrix[];
    if (!list.length) return null;
    // summing counts over folds is a display of the logged counts, not a new metric
    const s = list.reduce((a, m) => ({ tn: a.tn + m.tn, fp: a.fp + m.fp, fn: a.fn + m.fn, tp: a.tp + m.tp }), { tn: 0, fp: 0, fn: 0, tp: 0 });
    return { labels: ['normal', 'abnormal'], matrix: [[s.tn, s.fp], [s.fn, s.tp]], ...s, total: s.tn + s.fp + s.fn + s.tp };
  }, [model, fold, split]);
  const name = modelName(t, model.model_key, model.display_name), short = modelName(t, model.model_key, model.display_name, true);
  const cell = (v: number, code: Key, ok: boolean) => <td className={ok ? 'ok' : ''}><b className="mono">{v}</b><small>{t(code)}</small></td>;
  return <figure className="cm-card" data-cm-key={model.model_key}>
    <figcaption>{short}</figcaption>
    {cm ? <table className="cm-table" data-testid="confusion-matrix" aria-label={t('bench.cmAria', { model: name })}>
      <thead><tr><td aria-hidden="true" /><th scope="col"><abbr title={t('bench.cmPredNormal')}>N</abbr></th><th scope="col"><abbr title={t('bench.cmPredAbnormal')}>A</abbr></th></tr></thead>
      <tbody><tr><th scope="row"><abbr title={t('bench.cmTrueNormal')}>N</abbr></th>{cell(cm.tn, 'bench.tn', true)}{cell(cm.fp, 'bench.fp', false)}</tr>
        <tr><th scope="row"><abbr title={t('bench.cmTrueAbnormal')}>A</abbr></th>{cell(cm.fn, 'bench.fn', false)}{cell(cm.tp, 'bench.tp', true)}</tr></tbody>
    </table> : <p className="muted">{model.confusion_matrix_warning ?? t('bench.cmMissing')}</p>}
    {cm && <p className="cm-n mono">n = {cm.total}</p>}
  </figure>;
}

function ConfusionGrid({ models }: { models: BenchmarkModel[] }) {
  const { t } = useI18n();
  const id = useId();
  const [fold, setFold] = useState<'sum' | number>('sum');
  const [split, setSplit] = useState<'test' | 'train'>('test');
  const folds = [...new Set(models.flatMap(m => m.folds.map(f => f.fold)))].sort((a, b) => a - b);
  return <section className="sheet-card" aria-labelledby={`${id}-t`}>
    <div className="card-head"><p className="eyebrow">{t('bench.cm')}</p><h2 className="takeaway" id={`${id}-t`}>{t('bench.cmTakeaway')}</h2></div>
    <div className="controls no-print">
      <Segmented legend={t('bench.cmFold')} value={String(fold)} options={[...folds.map(f => [String(f), String(f)] as [string, string]), ['sum', t('bench.cmSumShort')]]}
        onChange={v => setFold(v === 'sum' ? 'sum' : Number(v))} />
      <Segmented legend={t('bench.cmSplit')} value={split} options={[['test', t('split.test')], ['train', t('split.train')]]} onChange={v => setSplit(v as 'test' | 'train')} />
    </div>
    <div className="cm-grid">{models.map(m => <CmCard key={m.model_key} model={m} fold={fold} split={split} />)}</div>
    <p className="caption">{t('bench.cmLegend')} {t('bench.cmNote')}</p>
  </section>;
}

function Heatmap({ models }: { models: BenchmarkModel[] }) {
  const { t } = useI18n();
  const id = useId();
  const folds = [...new Set(models.flatMap(m => m.folds.map(f => f.fold)))].sort((a, b) => a - b);
  const vals = models.flatMap(m => m.folds.map(f => f.test.recall)).filter((v): v is number => v != null);
  const lo = Math.min(...vals, 1), hi = Math.max(...vals, 0);
  return <section className="sheet-card" aria-labelledby={`${id}-t`}>
    <div className="card-head"><p className="eyebrow">{t('bench.heatmap')}</p><h2 className="takeaway" id={`${id}-t`}>{t('bench.heatTakeaway')}</h2></div>
    <div className="ts" tabIndex={0} role="region" aria-label={t('bench.heatmap')}><table className="data heat" data-testid="recall-heatmap"><thead><tr><th>{t('col.model')}</th>{folds.map(f => <th key={f} className="r">{t('bench.cmFold')} {f}</th>)}</tr></thead>
      <tbody>{models.map(m => <tr key={m.model_key}><th scope="row">{modelName(t, m.model_key, m.display_name, true)}</th>{folds.map(f => { const v = m.folds.find(x => x.fold === f)?.test.recall;
        return <td key={f} className="n" style={{ '--v': v == null ? 0 : ((v - lo) / Math.max(hi - lo, 1e-9)).toFixed(3) } as CSSProperties}>{f3(v)}</td>; })}</tr>)}</tbody></table></div>
    <p className="caption">{t('bench.heatmapNote')}</p>
  </section>;
}

export function BenchmarkView({ models, warning, loading }: { models: BenchmarkModel[]; warning?: string; loading?: boolean }) {
  const { t } = useI18n();
  return <div className="page bench">
    <PageHead eyebrow={t('bench.eyebrow')} title={t('bench.title')} desc={t('bench.desc')} />
    {warning && <div className="alert warning" role="alert">{warning}</div>}
    {loading && !models.length && <div className="loading" role="status"><span className="sweep-line" aria-hidden="true" />{t('bench.loading')}</div>}
    {models.length > 0 && <div className="bench-grid">
      <aside className="notes" aria-labelledby="notes-title">
        <h2 className="eyebrow" id="notes-title">{t('bench.notes')}</h2>
        {(['bench.note1', 'bench.note2', 'bench.note3', 'bench.note4'] as const).map(k => <p key={k}>{t(k)}</p>)}
      </aside>
      <div className="bench-main">
        <LabSheet models={models} />
        <ConfusionGrid models={models} />
        <Heatmap models={models} />
        <section className="sheet-card" aria-labelledby="bench-table-t">
          <div className="card-head"><p className="eyebrow">{t('bench.tableEyebrow')}</p><h2 className="takeaway" id="bench-table-t">{t('bench.table')}</h2></div>
          <div className="ts" tabIndex={0} role="region" aria-label={t('bench.table')}><table className="data" data-testid="benchmark-table">
            <thead><tr><th>{t('col.model')}</th>{TABLE.map(k => <th key={k} className="r">{t('metric.testPrefix', { m: t(`metric.${k}` as Key) })}</th>)}<th className="r">{t('metric.trainPrefix', { m: t('metric.balanced_accuracy') })}</th></tr></thead>
            <tbody>{models.map(m => <tr key={m.model_key} data-model-key={m.model_key}><th scope="row">{modelName(t, m.model_key, m.display_name)}</th>{TABLE.map(k => <td key={k} className="n">{fmt(m.mean.test[k], m.std.test[k])}</td>)}<td className="n">{fmt(m.mean.train.balanced_accuracy, m.std.train.balanced_accuracy)}</td></tr>)}</tbody></table></div>
        </section>
        <section className="sheet-card" aria-labelledby="bench-links-t">
          <div className="card-head"><p className="eyebrow">MLflow</p><h2 className="takeaway" id="bench-links-t">{t('bench.links')}</h2></div>
          <div className="link-rows">{models.map(m => <div className="link-row" key={m.model_key} data-chart-key={m.model_key}>
            <b>{modelName(t, m.model_key, m.display_name)}</b>
            <a className="btn sm cv-button" href={m.benchmark_run_url} target="_blank" rel="noreferrer">{t('bench.cvButton')}</a>
            <a className="tvt" href={m.train_vs_test_url} target="_blank" rel="noreferrer">{t('bench.tvtFigure')}</a></div>)}</div>
        </section>
      </div>
    </div>}
  </div>;
}
