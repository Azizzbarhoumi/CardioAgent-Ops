import { useEffect, useRef, useState } from 'react';
import { explainFile, GATEWAY_URL, isLlmFallback, type Explanation } from '../api';
import { downloadReportPdf } from '../lib/reportPdf';
import { useI18n } from '../i18n';

type State =
  | { kind: 'idle' }
  | { kind: 'loading'; started: number }
  | { kind: 'done'; data: Explanation; ms: number }
  | { kind: 'error'; message: string };

// PDF-to-markdown leftovers: <sup>refs</sup> (sometimes without the closing ">"), markdown emphasis, table pipes.
const pct = (v?: number) => (v == null ? 'n/a' : `${(v * 100).toFixed(1)} %`);

/** Plain-text report with everything shown in the panel (for the project report or a teacher). */
export function reportMarkdown(file: string, question: string, r: Explanation): string {
  const b = r.best_model;
  const c = r.clinical_reasoning ?? {};
  const out = [`# Heart sound report: ${file}`, '', `Question: ${question}`, ''];
  if (b) {
    out.push('## Best model (ONNX)', '', `- Model: ${b.model_name} (${b.runtime})`, `- Prediction: **${b.prediction_label}**`,
      `- Decision score: ${b.score.toFixed(4)} (threshold ${b.threshold}, rule ${b.label_rule ?? ''})`);
    const m = b.cv_test_metrics ?? {};
    if (Object.keys(m).length) out.push(`- Cross-validated test metrics: recall ${pct(m.recall)}, specificity ${pct(m.specificity)}, balanced accuracy ${pct(m.balanced_accuracy)}, ROC AUC ${m.roc_auc?.toFixed(3) ?? 'n/a'}`);
    if (b.selection) out.push(`- Why this model: ${b.selection}`);
    out.push('');
  }
  if (r.all_models?.length) {
    out.push('## All 5 models', '', '| Model | Prediction | Score | Threshold |', '|---|---|---|---|',
      ...r.all_models.map(m => `| ${m.model_name} | ${m.prediction_label} | ${m.score?.toFixed(4) ?? ''} | ${m.threshold ?? ''} |`), '');
  }
  out.push('## LLM explanation', '', isLlmFallback(r) ? '_The LLM did not answer: built-in template text._' : '', c.clinical_summary ?? '', '');
  if (c.recommendations?.length) out.push('### Suggested next steps', '', ...c.recommendations.map(x => `- ${x}`), '');
  const src = r.rag_output?.sources ?? [];
  if (src.length) out.push('## ESC guideline passages', '', ...src.map((s, i) => `${i + 1}. ${s.source} (similarity ${Number(s.score).toFixed(3)}): ${clean(s.text).slice(0, 600)}`), '');
  if (r.errors?.length) out.push('## Warnings', '', ...r.errors.map(e => `- ${e}`), '');
  out.push('---', 'Educational project only. Not a medical device; not for diagnosis.');
  return out.filter((l, i, a) => !(l === '' && a[i - 1] === '')).join('\n');
}

const clean = (text: string) => text.replace(/<sup>?[^<]*<\/sup>?/gi, '').replace(/<\/?[a-z]+>?/gi, '')
  .replace(/[*_#>|]+/g, '').replace(/\s+/g, ' ').trim();

/** Optional LLM + RAG explanation (agents profile, through the api-gateway). The five model results above stay
 *  the reference: this panel only adds guideline context and a generated summary. */
export function ExplainPanel({ file }: { file: File }) {
  const { t, lang } = useI18n();
  const [question, setQuestion] = useState('');
  const [state, setState] = useState<State>({ kind: 'idle' });
  const [elapsed, setElapsed] = useState(0);
  const [pdfBusy, setPdfBusy] = useState(false);
  const ctrl = useRef<AbortController | null>(null);

  useEffect(() => { ctrl.current?.abort(); setState({ kind: 'idle' }); }, [file]);
  useEffect(() => () => ctrl.current?.abort(), []);
  useEffect(() => {
    if (state.kind !== 'loading') return;
    const id = window.setInterval(() => setElapsed(Math.round((Date.now() - state.started) / 1000)), 1000);
    return () => window.clearInterval(id);
  }, [state]);

  async function run() {
    ctrl.current?.abort();
    const c = new AbortController();
    ctrl.current = c;
    const started = Date.now();
    setElapsed(0);
    setState({ kind: 'loading', started });
    try {
      const data = await explainFile(file, question.trim() || t('explain.defaultQuestion'), c.signal);
      if (!c.signal.aborted) setState({ kind: 'done', data, ms: Date.now() - started });
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (msg === 'timeout') setState({ kind: 'error', message: t('explain.timeout') });
      else if (c.signal.aborted) setState({ kind: 'idle' });
      else if (msg === 'unreachable') setState({ kind: 'error', message: t('explain.unreachable', { url: GATEWAY_URL }) });
      else setState({ kind: 'error', message: msg });
    }
  }

  const busy = state.kind === 'loading';
  const r = state.kind === 'done' ? state.data : null;
  const fallback = r ? isLlmFallback(r) : false;
  const sources = r?.rag_output?.sources ?? [];
  const recs = r?.clinical_reasoning?.recommendations ?? [];

  return <section className="explain no-print" aria-labelledby="explain-title" data-testid="explain-panel">
    <div className="sec-head">
      <h2 className="eyebrow" id="explain-title">{t('explain.title')}</h2>
      <p className="sec-note">{t('explain.note')}</p>
    </div>
    <div className="explain-ask">
      <label className="sr-only" htmlFor="explain-q">{t('explain.questionLabel')}</label>
      <input id="explain-q" className="explain-input" type="text" value={question} disabled={busy} maxLength={500}
        placeholder={t('explain.defaultQuestion')} onChange={e => setQuestion(e.target.value)}
        onKeyDown={e => { if (e.key === 'Enter' && !busy) void run(); }} />
      {busy
        ? <button type="button" className="btn sm" onClick={() => ctrl.current?.abort()}>{t('explain.cancel')}</button>
        : <button type="button" className="btn sm p" data-testid="explain-run" onClick={() => void run()}>{t(r ? 'explain.again' : 'explain.run')}</button>}
    </div>
    {busy && <p className="explain-status" role="status">{t('explain.loading', { s: elapsed })}</p>}
    {state.kind === 'error' && <div className="alert error" role="alert" data-testid="explain-error">{state.message}</div>}
    {r && state.kind === 'done' && <div className="explain-out" data-testid="explain-result" lang={lang}>
      {fallback
        ? <div className="alert warning" role="status" data-testid="explain-fallback">{t('explain.fallback')}</div>
        : <p className="explain-meta mono">{t('explain.meta', { s: (state.ms / 1000).toFixed(0), n: sources.length })}</p>}
      {r.best_model && <div className="explain-block best" data-testid="explain-best">
        <h3>{t('explain.best')}</h3>
        <div className="best-row">
          <span className={`badge ${r.best_model.prediction === 1 ? 'abn' : 'nor'}`} data-testid="explain-best-label">{r.best_model.prediction_label}</span>
          <b>{r.best_model.model_name}</b>
          <span className="mono muted">ONNX · {t('explain.scoreThr', { s: r.best_model.score.toFixed(4), t: String(r.best_model.threshold) })}</span>
        </div>
        {r.best_model.cv_test_metrics && <p className="mono muted best-cv">{t('explain.cv', {
          r: pct(r.best_model.cv_test_metrics.recall), sp: pct(r.best_model.cv_test_metrics.specificity),
          ba: pct(r.best_model.cv_test_metrics.balanced_accuracy), auc: (r.best_model.cv_test_metrics.roc_auc ?? 0).toFixed(3) })}</p>}
        {(r.all_models ?? []).length > 0 && <p className="muted best-votes" data-testid="explain-votes">{t('explain.votes', {
          n: (r.all_models ?? []).filter(m => m.prediction_label === 'Abnormal').length, total: (r.all_models ?? []).length })}</p>}
      </div>}
      <div className="explain-block">
        <h3>{t('explain.summary')}</h3>
        <p data-testid="explain-summary">{r.clinical_reasoning?.clinical_summary}</p>
        {recs.length > 0 && <>
          <h3>{t('explain.recommendations')}</h3>
          <ul>{recs.map((x, i) => <li key={i}>{x}</li>)}</ul>
        </>}
      </div>
      {sources.length > 0 && <div className="explain-block">
        <h3>{t('explain.sources')}</h3>
        <ol className="explain-sources" data-testid="explain-sources">{sources.map((s, i) => {
          const text = clean(s.text);
          return <li key={i}>
            <div className="src-head mono"><span>{s.source}{s.page != null ? ` · p. ${s.page}` : ''}</span><span>{t('explain.score')} {Number(s.score).toFixed(3)}</span></div>
            <p>{text.slice(0, 420)}{text.length > 420 ? '…' : ''}</p>
          </li>;
        })}</ol>
      </div>}
      <div className="explain-foot">
        <button type="button" className="btn sm ghost" data-testid="explain-download" disabled={pdfBusy}
          onClick={() => { setPdfBusy(true); void downloadReportPdf(file.name, question.trim() || t('explain.defaultQuestion'), r, {
            title: t('pdf.title'), question: t('pdf.question'), best: t('explain.best'), all: t('pdf.all'), explanation: t('pdf.explanation'),
            steps: t('explain.recommendations'), sources: t('explain.sources'), warnings: t('pdf.warnings'), fallback: t('explain.fallback'),
            disclaimer: t('disclaimer.full'), generated: t('pdf.generated') }).finally(() => setPdfBusy(false)); }}>
          {t('explain.download')}</button>
        <p className="muted explain-disc">{t('disclaimer.full')}</p>
      </div>
    </div>}
  </section>;
}
