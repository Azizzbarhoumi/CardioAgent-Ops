import { useEffect, useRef, useState } from 'react';
import { explainFile, GATEWAY_URL, isLlmFallback, type Explanation } from '../api';
import { useI18n } from '../i18n';

type State =
  | { kind: 'idle' }
  | { kind: 'loading'; started: number }
  | { kind: 'done'; data: Explanation; ms: number }
  | { kind: 'error'; message: string };

// PDF-to-markdown leftovers: <sup>refs</sup> (sometimes without the closing ">"), markdown emphasis, table pipes.
const clean = (text: string) => text.replace(/<sup>?[^<]*<\/sup>?/gi, '').replace(/<\/?[a-z]+>?/gi, '')
  .replace(/[*_#>|]+/g, '').replace(/\s+/g, ' ').trim();

/** Optional LLM + RAG explanation (agents profile, through the api-gateway). The five model results above stay
 *  the reference: this panel only adds guideline context and a generated summary. */
export function ExplainPanel({ file }: { file: File }) {
  const { t, lang } = useI18n();
  const [question, setQuestion] = useState('');
  const [state, setState] = useState<State>({ kind: 'idle' });
  const [elapsed, setElapsed] = useState(0);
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
      <p className="muted explain-disc">{t('disclaimer.full')}</p>
    </div>}
  </section>;
}
