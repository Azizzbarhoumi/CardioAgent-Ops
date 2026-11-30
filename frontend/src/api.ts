import type { Analysis, BenchmarkModel, Health, HistoryItem, ModelInfo, Sample } from './types';

export const API_URL = (window.__APP_CONFIG__?.apiUrl || import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '');

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try { response = await fetch(`${API_URL}${path}`, init); }
  catch { throw new Error(`Could not reach the API at ${API_URL}. Start the API and try again.`); }
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { const body = await response.json(); message = body.detail || message; } catch { /* response may not be JSON */ }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const getHealth = () => request<Health>('/health');
export const getModels = () => request<{ models: ModelInfo[]; warning?: string }>('/models');
export const getBenchmark = () => request<{ models: BenchmarkModel[]; evaluation: string }>('/benchmark');
export const getHistory = (limit = 20) => request<{ analyses: HistoryItem[]; warning?: string }>(`/history?limit=${limit}`);
export const analyzeFile = (file: File) => {
  const body = new FormData(); body.append('file', file);
  return request<Analysis>('/analyze_pcg', { method: 'POST', body });
};
export const getSamples = () => request<{ samples: Sample[]; warning?: string | null }>('/samples');
export async function fetchSample(sample: Sample): Promise<File> {
  let response: Response;
  try { response = await fetch(`${API_URL}/samples/${encodeURIComponent(sample.id)}`); }
  catch { throw new Error(`Could not reach the API at ${API_URL}. Start the API and try again.`); }
  if (!response.ok) throw new Error(`Sample unavailable (${response.status})`);
  return new File([await response.blob()], sample.file, { type: 'audio/wav' });
}

// --- Optional LLM + RAG explanation through the api-gateway (docker compose --profile agents) ---
export const GATEWAY_URL = (window.__APP_CONFIG__?.gatewayUrl || import.meta.env.VITE_GATEWAY_URL || 'http://localhost:8080').replace(/\/$/, '');
export const EXPLAIN_TIMEOUT_MS = 300_000;
export type RagSource = { text: string; source: string; score: number; page?: number | null };
/** One of the five audio models, exactly as the audio-engine reported it. */
export type AgentModel = { model_key: string; model_name: string; prediction_label: 'Normal' | 'Abnormal'; score: number;
  score_type?: string | null; threshold: number; label_rule?: string | null; selected_by_benchmark?: boolean };
export type Explanation = {
  audio_result?: { status: 'ok' | 'unavailable'; simulated?: boolean; models: AgentModel[]; selected_model_key?: string | null;
    selection_rule?: string | null; unavailable_reason?: string | null; duration_s?: number | null } | null;
  rag_output?: { sources?: RagSource[]; num_sources?: number } | null;
  /** report_status: ok = real LLM answer that passed the guardrails; no_llm = MOCK_LLM (results + passages only);
   *  unavailable = no report (nothing is invented). */
  clinical_reasoning?: { report_status: 'ok' | 'no_llm' | 'unavailable'; llm_used: boolean; unavailable_reason?: string | null;
    clinical_summary?: string; recommendations?: string[]; guideline_references?: string[]; disclaimer?: string;
    guardrail_notes?: string[] } | null;
  simulated?: boolean;
  banner?: string | null;
  llm_model?: string | null;
  llm_model_note?: string | null;
  errors?: string[];
};
export async function explainFile(file: File, question: string, signal?: AbortSignal): Promise<Explanation> {
  const body = new FormData(); body.append('file', file); body.append('user_prompt', question);
  const ctrl = new AbortController();
  let timedOut = false;
  const timer = window.setTimeout(() => { timedOut = true; ctrl.abort(); }, EXPLAIN_TIMEOUT_MS);
  signal?.addEventListener('abort', () => ctrl.abort());
  let response: Response;
  try { response = await fetch(`${GATEWAY_URL}/explain`, { method: 'POST', body, signal: ctrl.signal }); }
  catch (e) {
    if (timedOut) throw new Error('timeout');
    if (signal?.aborted) throw e;
    throw new Error('unreachable');
  } finally { window.clearTimeout(timer); }
  if (!response.ok) {
    let message = `Explain failed (${response.status})`;
    try { const b = await response.json(); if (typeof b.detail === 'string') message = b.detail; } catch { /* not JSON */ }
    throw new Error(message);
  }
  return response.json() as Promise<Explanation>;
}
