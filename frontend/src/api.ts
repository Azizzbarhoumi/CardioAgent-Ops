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
export type Explanation = {
  audio_result?: { prediction_label?: string; confidence?: number; model_name?: string } | null;
  rag_output?: { sources?: RagSource[]; num_sources?: number } | null;
  clinical_reasoning?: { clinical_summary?: string; reasoning?: string; recommendations?: string[]; confidence_assessment?: string; disclaimer?: string } | null;
  best_model?: BestModel | null;
  all_models?: { model_key?: string; model_name?: string; prediction_label?: string; score?: number; threshold?: number }[];
  errors?: string[];
};
export type BestModel = { model_key?: string; model_name?: string; runtime?: string; score: number; threshold: number;
  label_rule?: string; prediction: number; prediction_label: string; selection?: string; onnx_sha256?: string;
  cv_test_metrics?: Record<string, number> | null };
/** True when the reasoning agent got no LLM answer and returned its built-in template instead. */
export const isLlmFallback = (e: Explanation) => (e.errors ?? []).some(x => x.startsWith('reasoning_llm_fallback'));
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
