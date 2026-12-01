import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { I18nProvider } from '../i18n';
import { pdfText } from '../lib/reportPdf';
import { ExplainPanel } from './Explain';

const file = new File([new Uint8Array([1, 2, 3])], 'a.wav', { type: 'audio/wav' });
const ok = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } }));
const five = [
  { model_key: 'svm_linear', model_name: 'SVM (linear)', prediction_label: 'Abnormal', score: 0.41, threshold: 0 },
  { model_key: 'svm_rbf', model_name: 'SVM (RBF)', prediction_label: 'Normal', score: -0.6, threshold: 0, selected_by_benchmark: true },
  { model_key: 'decision_tree', model_name: 'Decision Tree', prediction_label: 'Abnormal', score: 0.7, threshold: 0.2982 },
  { model_key: 'cnn_custom', model_name: 'CNN', prediction_label: 'Normal', score: 0.21, threshold: 0.2874 },
  { model_key: 'vgg16_transfer', model_name: 'VGG16', prediction_label: 'Normal', score: 0.3, threshold: 0.4965 },
];
const base = {
  audio_result: { status: 'ok', simulated: false, models: five, selected_model_key: 'svm_rbf' },
  rag_output: { num_sources: 1, sources: [{ text: '**Echocardiography** is recommended', source: 'ESC 2025.pdf', score: 0.654 }] },
  clinical_reasoning: { report_status: 'ok', llm_used: true, clinical_summary: 'SVM (RBF) reports Normal; SVM (linear) reports Abnormal.',
    recommendations: ['Confirm with a clinician'], guideline_references: ['[1] ESC 2025.pdf'], disclaimer: 'Educational use only.' },
  simulated: false, banner: null, llm_model: 'qwen2.5-7b-instruct-gguf-colleague', errors: [],
};
const renderPanel = () => render(<I18nProvider><ExplainPanel file={file} /></I18nProvider>);
const runWith = async (body: unknown) => {
  vi.spyOn(globalThis, 'fetch').mockImplementation(() => ok(body));
  renderPanel();
  fireEvent.click(screen.getByTestId('explain-run'));
  return screen.findByTestId('explain-result');
};

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe('ExplainPanel', () => {
  it('lists the five model results separately, marks the benchmark-selected one, no verdict', async () => {
    await runWith(base);
    const rows = screen.getByTestId('explain-models').querySelectorAll('tr');
    expect(rows).toHaveLength(5);
    expect(rows[0]).toHaveTextContent('SVM (linear)'); expect(rows[0]).toHaveTextContent('Abnormal');
    expect(rows[1]).toHaveTextContent('SVM (RBF)'); expect(rows[1]).toHaveTextContent('Normal');
    expect(screen.getAllByTestId('explain-selected')).toHaveLength(1);
    expect(screen.getByTestId('explain-selected')).toHaveTextContent('not a verdict');
    expect(screen.getByTestId('explain-summary')).toHaveTextContent('SVM (RBF) reports Normal');
    expect(screen.getByTestId('explain-sources')).toHaveTextContent('[1] ESC 2025.pdf');
    expect(screen.getByTestId('explain-sources')).not.toHaveTextContent('**');
    expect(screen.queryByTestId('explain-simulated')).toBeNull();
  });

  it('shows "report unavailable" and no summary when the LLM failed', async () => {
    await runWith({ ...base, clinical_reasoning: { report_status: 'unavailable', llm_used: false, unavailable_reason: 'report unavailable: timeout',
      clinical_summary: '', recommendations: [], disclaimer: 'Educational use only.' } });
    expect(screen.getByTestId('explain-report-unavailable')).toHaveTextContent('timeout');
    expect(screen.queryByTestId('explain-summary')).toBeNull();
  });

  it('labels explicit simulation and no-LLM output', async () => {
    await runWith({ ...base, simulated: true, banner: 'Simulated, not a real analysis.',
      clinical_reasoning: { report_status: 'no_llm', llm_used: false, clinical_summary: 'No LLM used.', disclaimer: 'x' } });
    expect(screen.getByTestId('explain-simulated')).toHaveTextContent('Simulated, not a real analysis.');
    expect(screen.getByTestId('explain-no-llm')).toBeInTheDocument();
  });

  it('shows "audio analysis unavailable" when the engine was down', async () => {
    await runWith({ ...base, audio_result: { status: 'unavailable', models: [], unavailable_reason: 'audio-engine error' },
      clinical_reasoning: { report_status: 'unavailable', llm_used: false, disclaimer: 'x' } });
    expect(screen.getByTestId('explain-audio-unavailable')).toHaveTextContent('audio-engine error');
    expect(screen.queryByTestId('explain-models')).toBeNull();
  });

  it('says how to start the agents profile when the gateway is not running', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => Promise.reject(new TypeError('Failed to fetch')));
    renderPanel();
    fireEvent.click(screen.getByTestId('explain-run'));
    await waitFor(() => expect(screen.getByTestId('explain-error')).toHaveTextContent('--profile agents'));
  });
});

describe('pdfText', () => {
  it('keeps accents and underscores, replaces symbols the PDF font cannot draw', () => {
    expect(pdfText('échocardiographie · decision_score ≥ 0 — ok')).toBe('échocardiographie - decision_score >= 0 - ok');
  });
});
