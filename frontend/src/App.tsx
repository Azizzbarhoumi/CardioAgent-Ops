import { useCallback, useEffect, useState } from 'react';
import { analyzeFile, fetchSample, getBenchmark, getHealth, getHistory, getModels, getSamples } from './api';
import type { Analysis, BenchmarkModel, Health, HistoryItem, ModelInfo, Sample } from './types';
import { I18nProvider, useI18n } from './i18n';
import { baseName, download, toCsv, toJson } from './lib/export';
import { Rail } from './monitor/Upload';
import { ModelLanes, SkeletonLanes } from './monitor/Results';
import { ExplainPanel } from './monitor/Explain';
import { IdleDeck, TraceDeck } from './monitor/Signal';
import { BenchmarkView } from './monitor/Benchmark';
import { Header, HistoryView, ModelsView, PrintHeader, PrintLinks, type Tab } from './monitor/Pages';
import { usePlayer } from './monitor/usePlayer';
import { IconDownload, IconExternal, IconNormal, IconPrint } from './ui/icons';
import './ui/fonts.css';
import './ui/tokens.css';
import './monitor/monitor.css';

function Lab() {
  const { t, lang } = useI18n();
  const loc = lang === 'fr' ? 'fr-FR' : 'en-US';
  const [health, setHealth] = useState<Health | null>(null);
  const [tab, setTab] = useState<Tab>('Analyze');
  const [file, setFile] = useState<File | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [samples, setSamples] = useState<Sample[]>([]);
  const [samplesWarning, setSamplesWarning] = useState<string | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]), [modelsWarning, setModelsWarning] = useState('');
  const [bench, setBench] = useState<BenchmarkModel[]>([]), [benchWarning, setBenchWarning] = useState(''), [benchLoading, setBenchLoading] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>([]), [historyWarning, setHistoryWarning] = useState('');
  const player = usePlayer(file);

  const refresh = useCallback(async () => { try { setHealth(await getHealth()); } catch { setHealth(null); } }, []);
  useEffect(() => {
    void refresh();
    void getModels().then(r => { setModels(r.models); setModelsWarning(r.warning || ''); }).catch(e => setModelsWarning(e.message));
    void getSamples().then(r => { setSamples(r.samples); setSamplesWarning(r.warning ?? null); }).catch(e => setSamplesWarning(e.message));
    const timer = window.setInterval(() => void refresh(), 15000);
    return () => window.clearInterval(timer);
  }, [refresh]);
  const loadHistory = useCallback(() => void getHistory().then(r => { setHistory(r.analyses); setHistoryWarning(r.warning || ''); }).catch(e => setHistoryWarning(e.message)), []);
  useEffect(() => {
    if (tab === 'Benchmark') { setBenchLoading(true); void getBenchmark().then(r => { setBench(r.models); setBenchWarning(''); }).catch(e => setBenchWarning(e.message)).finally(() => setBenchLoading(false)); }
    if (tab === 'History') loadHistory();
  }, [tab, loadHistory]);

  async function analyze(target: File | null = file) {
    if (!target) return;
    setBusy(true); setError('');
    try { setAnalysis(await analyzeFile(target)); void refresh(); }
    catch (e) { setError(e instanceof Error ? e.message : t('error.analysis')); }
    finally { setBusy(false); }
  }
  async function trySample(sample: Sample) {
    setError('');
    try { const f = await fetchSample(sample); setFile(f); setAnalysis(null); await analyze(f); }
    catch (e) { setError(e instanceof Error ? e.message : t('error.analysis')); }
  }

  return <div className="lab">
    <Header health={health} tab={tab} onTab={setTab} />
    {tab === 'Analyze' ? <div className="analyze">
      <Rail file={file} busy={busy} samples={samples} samplesWarning={samplesWarning} player={player}
        onFile={f => { setFile(f); setAnalysis(null); setError(''); }} onAnalyze={() => void analyze()} onSample={s => void trySample(s)} />
      <main className="stage">
        {error && <div className="alert error" role="alert">{error}</div>}
        {busy ? <div className="state">
          <p className="loading-line" role="status">{t('loading')}</p>
          <IdleDeck busy />
          <SkeletonLanes />
        </div> : analysis ? <>
          <PrintHeader analysis={analysis} />
          <section className="run-head" aria-labelledby="run-file">
            <div className="run-id">
              <p className="run-status"><IconNormal size={14} /><span>{t('result.complete')}</span></p>
              <h2 className="run-file mono" id="run-file">{analysis.filename}</h2>
              <p className="run-meta mono">{t('result.meta', { dur: analysis.duration_s.toFixed(2), src: analysis.source_sample_rate.toLocaleString(loc), rs: analysis.sample_rate_after_resampling.toLocaleString(loc), ms: analysis.total_processing_ms.toFixed(0) })}</p>
            </div>
            <div className="actions no-print">
              {analysis.mlflow_run_url ? <a className="btn sm mlflow-link" href={analysis.mlflow_run_url} target="_blank" rel="noreferrer"><IconExternal />{t('result.openRun')}</a> : <span className="muted">{t('result.noRun')}</span>}
              <button type="button" className="btn sm ghost" onClick={() => download(`${baseName(analysis.filename)}_analysis.json`, toJson(analysis), 'application/json')}><IconDownload />{t('export.json')}</button>
              <button type="button" className="btn sm ghost" onClick={() => download(`${baseName(analysis.filename)}_analysis.csv`, toCsv(analysis), 'text/csv')}><IconDownload />{t('export.csv')}</button>
              <button type="button" className="btn sm ghost" onClick={() => window.print()}><IconPrint />{t('export.print')}</button>
            </div>
          </section>
          {analysis.warning && <div className="alert warning">{analysis.warning}</div>}
          <TraceDeck analysis={analysis} time={player.time} onSeek={player.url ? player.seek : undefined} />
          <ModelLanes results={analysis.results} analysisUrl={analysis.mlflow_run_url} />
          {file && <ExplainPanel file={file} analysis={analysis} />}
          <PrintLinks analysis={analysis} />
        </> : <div className="state">
          <p className="empty-line">{t('empty')}</p>
          <p className="empty-sub">{t('empty.sub')}</p>
          <IdleDeck busy={false} />
        </div>}
      </main>
    </div> : <main className="wrap">
      {tab === 'Benchmark' && <BenchmarkView models={bench} warning={benchWarning} loading={benchLoading} />}
      {tab === 'History' && <HistoryView items={history} warning={historyWarning} onRefresh={loadHistory} />}
      {tab === 'Models' && <ModelsView models={models} warning={modelsWarning} />}
    </main>}
    <footer className="foot">{t('app.footer')}</footer>
  </div>;
}

export default function App() { return <I18nProvider><Lab /></I18nProvider>; }
