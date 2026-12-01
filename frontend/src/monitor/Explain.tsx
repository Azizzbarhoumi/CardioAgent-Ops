import { useEffect, useRef, useState } from 'react';
import { explainFile, GATEWAY_URL, type Explanation } from '../api';
import { downloadReportPdf } from '../lib/reportPdf';
import { useI18n } from '../i18n';
import type { Analysis } from '../types';

type State =
  | { kind: 'idle' }
  | { kind: 'loading'; started: number }
  | { kind: 'done'; data: Explanation; ms: number }
  | { kind: 'error'; message: string };

// PDF-to-markdown leftovers: <sup>refs</sup> (sometimes without the closing ">"), markdown emphasis, table pipes.
const clean = (text: string) => text.replace(/<sup>?[^<]*<\/sup>?/gi, '').replace(/<\/?[a-z]+>?/gi, '')
  .replace(/[*_#>|]+/g, '').replace(/\s+/g, ' ').trim();

/** Optional LLM + RAG explanation (agents profile, through the api-gateway). It lists the five model results
 *  separately (the benchmark-selected one is only marked), the report state, and the retrieved passages. */
export function ExplainPanel({ file, analysis }: { file: File; analysis?: Analysis | null }) {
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
  const audio = r?.audio_result;
  const rep = r?.clinical_reasoning;
  const sources = r?.rag_output?.sources ?? [];
  const recs = rep?.recommendations ?? [];
  const pdfLabels = () => ({
    title: t('pdf.title'), question: t('pdf.question'), models: t('explain.models'), selected: t('explain.selected'),
    explanation: t('pdf.explanation'), steps: t('explain.recommendations'), sources: t('explain.sources'), warnings: t('pdf.warnings'),
    noLlm: t('explain.noLlm'), unavailable: t('explain.reportUnavailable'), simulated: t('explain.simulated'),
    disclaimer: t('disclaimer.full'), generated: t('pdf.generated'),
    signal: t('pdf.signal'), pcgAxis: t('pdf.pcgAxis'), pcgAmplitude: t('pdf.pcgAmplitude'), spectrogram: t('pdf.spectrogram'),
    normalSide: t('axis.normalSide'), abnormalSide: t('axis.abnormalSide'), threshold: t('card.threshold'), score: t('pdf.score'),
    reliability: t('pdf.reliability'), reliabilityNote: t('pdf.reliabilityNote'), recall: t('pdf.recall'), specificity: t('pdf.specificity'), na: t('pdf.na') });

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
      {r.simulated && <div className="alert error" role="alert" data-testid="explain-simulated">{t('explain.simulated')}</div>}
      {audio?.status === 'unavailable' && <div className="alert error" role="alert" data-testid="explain-audio-unavailable">
        {t('explain.audioUnavailable')}{audio.unavailable_reason ? ` (${audio.unavailable_reason})` : ''}</div>}
      {(audio?.models ?? []).length > 0 && <div className="explain-block" data-testid="explain-models">
        <h3>{t('explain.models')}</h3>
        <table className="explain-table"><tbody>{audio!.models.map(m => <tr key={m.model_key} data-model-key={m.model_key}>
          <td>{m.model_name}{m.selected_by_benchmark && <span className="sel-tag" data-testid="explain-selected">{t('explain.selected')}</span>}</td>
          <td><span className={`badge ${m.prediction_label === 'Abnormal' ? 'abn' : 'nor'}`}>{m.prediction_label}</span></td>
          <td className="mono">{t('explain.scoreThr', { s: m.score.toFixed(4), t: Number.isInteger(m.threshold) ? String(m.threshold) : m.threshold.toFixed(4) })}</td>
        </tr>)}</tbody></table>
      </div>}
      {rep?.report_status === 'unavailable' && <div className="alert warning" role="status" data-testid="explain-report-unavailable">
        {t('explain.reportUnavailable')}{rep.unavailable_reason ? ` (${rep.unavailable_reason})` : ''}</div>}
      {rep?.report_status === 'no_llm' && <div className="alert warning" role="status" data-testid="explain-no-llm">{t('explain.noLlm')}</div>}
      {rep?.report_status === 'ok' && <p className="explain-meta mono">{t('explain.meta', { s: (state.ms / 1000).toFixed(0), n: sources.length })}{r.llm_model ? ` · ${r.llm_model}` : ''}{r.llm_model_note ? ` (${r.llm_model_note})` : ''}</p>}
      {rep && rep.report_status !== 'unavailable' && rep.clinical_summary && <div className="explain-block">
        <h3>{t('explain.summary')}</h3>
        <p data-testid="explain-summary" style={{ whiteSpace: 'pre-line' }}>{rep.clinical_summary}</p>
        {recs.length > 0 && <>
          <h3>{t('explain.recommendations')}</h3>
          <ul>{recs.map((x, i) => <li key={i}>{x}</li>)}</ul>
        </>}
      </div>}
      {sources.length > 0 && <div className="explain-block">
        <h3>{t('explain.sources')}</h3>
        <ol className="explain-sources" data-testid="explain-sources">{sources.map((s, i) => {
          const text = clean(s.text);
          return <li key={i}>
            <div className="src-head mono"><span>[{i + 1}] {s.source}{s.page != null ? ` · p. ${s.page}` : ''}</span><span>{t('explain.score')} {Number(s.score).toFixed(3)}</span></div>
            <p>{text.slice(0, 420)}{text.length > 420 ? '…' : ''}</p>
          </li>;
        })}</ol>
      </div>}
      <div className="explain-foot">
        <button type="button" className="btn sm ghost" data-testid="explain-download" disabled={pdfBusy}
          onClick={() => { setPdfBusy(true); void downloadReportPdf(file.name, question.trim() || t('explain.defaultQuestion'), r, pdfLabels(), analysis).finally(() => setPdfBusy(false)); }}>
          {t('explain.download')}</button>
        <p className="muted explain-disc">{rep?.disclaimer || t('disclaimer.full')}</p>
      </div>
    </div>}
  </section>;
}
