import { useEffect, useRef, type CSSProperties, type KeyboardEvent, type MouseEvent, type ReactNode } from 'react';
import type { Analysis, Health, HistoryItem, ModelInfo } from '../types';
import { labelText, modelName, useI18n, type Lang } from '../i18n';
import { fmtThreshold, metricPosition, scoreKind, sortResults } from '../lib/display';
import { IconAbnormal, IconNormal, IconRetry, LubDub } from '../ui/icons';
import { useTheme } from '../ui/theme';
import { AxisBreak } from './parts';

const mlflowUrl = (window.__APP_CONFIG__?.mlflowPublicUrl || import.meta.env.VITE_MLFLOW_PUBLIC_URL || 'http://localhost:5000').replace(/\/$/, '');
export type Tab = 'Analyze' | 'Benchmark' | 'History' | 'Models';
const TAB_KEYS = { Analyze: 'tabs.analyze', Benchmark: 'tabs.benchmark', History: 'tabs.history', Models: 'tabs.models' } as const;

export function Header({ health, tab, onTab }: { health: Health | null; tab: Tab; onTab(t: Tab): void }) {
  const { t, lang, setLang } = useI18n();
  const { theme, toggle } = useTheme();
  const plate = useRef<HTMLDivElement>(null);
  // the rail sticks just under the plate; the plate can wrap on narrow screens, so its height is measured
  useEffect(() => {
    const el = plate.current; if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => document.documentElement.style.setProperty('--plate-h', `${el.offsetHeight}px`));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return <>
    <header className="top">
      <div className="brand"><LubDub size={30} /><div><h1>{t('app.title')}</h1><span className="brand-sub">{t('app.subtitle')}</span></div></div>
      <div className="st">
        <span className={health?.models_loaded ? 'on' : 'off'}><i className="led" aria-hidden="true" />{t(health?.models_loaded ? 'status.ready' : 'status.apiDown')}</span>
        <span className={health?.mlflow_reachable ? 'on' : 'off'}><i className="led" aria-hidden="true" />{t(health?.mlflow_reachable ? 'status.mlflowUp' : 'status.mlflowDown')}</span>
        <a href={mlflowUrl} target="_blank" rel="noreferrer">{t('status.openMlflow')}</a>
      </div>
      <nav aria-label={t('tabs.label')}>{(Object.keys(TAB_KEYS) as Tab[]).map(name =>
        <button key={name} type="button" data-tab={name} aria-current={tab === name ? 'page' : undefined} className={tab === name ? 'on' : ''} onClick={() => onTab(name)}>{t(TAB_KEYS[name])}</button>)}</nav>
      <button type="button" className="theme-btn" data-testid="theme-toggle" aria-pressed={theme === 'dark'}
        aria-label={t(theme === 'dark' ? 'theme.toLight' : 'theme.toDark')} title={t(theme === 'dark' ? 'theme.toLight' : 'theme.toDark')} onClick={toggle}>
        {theme === 'dark'
          ? <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="4.2" fill="none" stroke="currentColor" strokeWidth="1.8" /><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
          : <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" /></svg>}
        <span>{t(theme === 'dark' ? 'theme.light' : 'theme.dark')}</span>
      </button>
      <div className="lang" role="group" aria-label={t('lang.label')}>
        {(['en', 'fr'] as Lang[]).map(l => <button key={l} type="button" aria-pressed={lang === l} className={lang === l ? 'on' : ''} onClick={() => setLang(l)}>{l.toUpperCase()}</button>)}
      </div>
    </header>
    <div className="plate" role="note" ref={plate}>
      <span className="plate-tag"><i className="screw" aria-hidden="true" />{t('disclaimer.tag')} · {t('disclaimer.plate')}<i className="screw" aria-hidden="true" /></span>
      <span className="plate-text">{t('disclaimer.full')}</span>
    </div>
  </>;
}

/** Page title block shared by Benchmark, History and Models. */
export function PageHead({ eyebrow, title, desc, action }: { eyebrow: string; title: string; desc?: string; action?: ReactNode }) {
  return <div className="page-head"><div><p className="eyebrow">{eyebrow}</p><h1 className="page-title">{title}</h1>{desc && <p className="desc">{desc}</p>}</div>{action}</div>;
}

const HIST = [['svm_linear.prediction', 'svm_linear'], ['svm_rbf.prediction', 'svm_rbf'], ['decision_tree.prediction', 'decision_tree'], ['cnn_custom.prediction', 'cnn_custom'], ['vgg16_transfer.prediction', 'vgg16_transfer']] as const;
export function HistoryView({ items, warning, onRefresh }: { items: HistoryItem[]; warning?: string; onRefresh(): void }) {
  const { t, lang } = useI18n();
  const open = (url: string) => window.open(url, '_blank', 'noopener,noreferrer');
  const click = (e: MouseEvent<HTMLTableRowElement>, url: string) => { if (e.target instanceof Element && e.target.closest('a')) return; open(url); };
  const key = (e: KeyboardEvent<HTMLTableRowElement>, url: string) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(url); } };
  return <div className="page">
    <PageHead eyebrow={t('history.eyebrow')} title={t('history.title')} desc={t('history.desc')}
      action={<button type="button" className="btn sm" onClick={onRefresh}><IconRetry />{t('history.refresh')}</button>} />
    {warning && <div className="alert warning" role="alert">{warning}</div>}
    {!items.length ? <div className="empty"><p className="empty-line">{t('history.empty')}</p></div> :
      <section className="sheet-card ts" tabIndex={0} aria-label={t('history.title')}><table className="data history"><thead><tr><th>{t('history.date')}</th><th>{t('history.recording')}</th>{HIST.map(([, k]) => <th key={k}>{modelName(t, k, k, true)}</th>)}<th>MLflow</th></tr></thead>
        <tbody>{items.map(item => { const name = item.filename || item.run_name || t('history.recording');
          return <tr key={item.run_id} tabIndex={0} aria-label={t('history.openAria', { name })} onClick={e => click(e, item.run_url)} onKeyDown={e => key(e, item.run_url)}>
            <td className="mono nowrap">{new Date(item.start_time).toLocaleString(lang === 'fr' ? 'fr-FR' : 'en-GB')}</td><td className="mono">{name}</td>
            {HIST.map(([m, k]) => { const v = item.metrics[m];
              return <td key={k}>{v == null ? '—' : <span className={`tag ${Number(v) === 1 ? 'abn' : 'nor'}`}>{Number(v) === 1 ? <IconAbnormal size={14} /> : <IconNormal size={14} />}{t(Number(v) === 1 ? 'label.abnormal' : 'label.normal')}</span>}</td>; })}
            <td><a href={item.run_url} target="_blank" rel="noreferrer">{t('history.open')}</a></td></tr>; })}</tbody></table></section>}
  </div>;
}

const MODEL_METRICS = [['rel.recall', 'mean_test_recall', 'std_test_recall'], ['rel.specificity', 'mean_test_specificity', 'std_test_specificity'], ['rel.balanced', 'mean_test_balanced_accuracy', 'std_test_balanced_accuracy'], ['metric.f1', 'mean_test_f1', 'std_test_f1']] as const;
export function ModelsView({ models, warning }: { models: ModelInfo[]; warning?: string }) {
  const { t } = useI18n();
  return <div className="page">
    <PageHead eyebrow={t('models.eyebrow')} title={t('models.title')} desc={t('models.desc')} />
    {warning && <div className="alert warning" role="alert">{warning}</div>}
    <div className="info-lanes">{models.map((m, i) => <article className="ch info" key={m.key} data-info-key={m.key} style={{ '--i': i } as CSSProperties}>
      <div className="info-id">
        <span className="lane-no mono" aria-hidden="true">{String(i + 1).padStart(2, '0')}</span>
        <div><h2 className="lane-name">{modelName(t, m.key, m.name)}</h2><span className="faint">{m.framework}</span></div>
        <span className={`dot ${m.loaded ? 'on' : 'off'}`}><i className="led" aria-hidden="true" />{t(m.loaded ? 'models.loaded' : 'models.notLoaded')}</span>
      </div>
      <dl className="info-dl"><div><dt>{t('models.input')}</dt><dd>{m.input}</dd></div>
        <div><dt>{t('models.output')}</dt><dd>{t(`axis.${scoreKind(m.score_type)}`)} · {t('card.threshold')} <span className="mono">{fmtThreshold(m.threshold)}</span></dd></div>
        <div><dt>{t('models.labelRule')}</dt><dd className="mono">{m.label_rule}</dd></div><div><dt>{t('models.labels')}</dt><dd>{t('card.labelMappingValue')}</dd></div>
        {m.app_fold != null && <div><dt>{t('models.appModel')}</dt><dd>{t('models.appModelValue', { n: m.app_fold })}</dd></div>}</dl>
      {Object.keys(m.metrics ?? {}).length > 0 && <div className="rel"><div className="rel-title">{t('models.metricsTitle')}</div>{MODEL_METRICS.map(([label, mean, std]) => m.metrics[mean] != null &&
        <div className="rel-row" key={mean}><span>{t(label)}</span>
          <span className="rel-axis" aria-hidden="true"><AxisBreak /><i className="rel-pt" style={{ left: `${metricPosition(m.metrics[mean]).pct}%` }} /></span>
          <b className="mono">{(m.metrics[mean] * 100).toFixed(1)} ± {((m.metrics[std] ?? 0) * 100).toFixed(1)}%</b></div>)}</div>}
    </article>)}</div>
  </div>;
}

/** Shown only when printing (print stylesheet). One page: file, 5 results, figures, disclaimer, MLflow links. */
export function PrintHeader({ analysis }: { analysis: Analysis }) {
  const { t, lang } = useI18n();
  return <div className="print-only print-head">
    <h1>{t('app.title')} · {t('print.title')}</h1>
    <p className="mono">{analysis.filename}</p>
    <p>{t('print.generated', { date: new Date().toLocaleString(lang === 'fr' ? 'fr-FR' : 'en-GB') })}</p>
  </div>;
}
export function PrintLinks({ analysis }: { analysis: Analysis }) {
  const { t, lang } = useI18n();
  return <section className="print-only print-links"><h2>MLflow</h2><ul>
    {analysis.mlflow_run_url && <li>{t('link.analysis').replace(' ↗', '')}: {analysis.mlflow_run_url}</li>}
    {sortResults(analysis.results).map(r => <li key={r.model_key}>{modelName(t, r.model_key, r.model_name)} ({labelText(t, r.prediction, r.prediction_label, lang)}): {r.benchmark_run_url ?? '–'}</li>)}
  </ul><p className="print-disc">{t('disclaimer.full')}</p></section>;
}

