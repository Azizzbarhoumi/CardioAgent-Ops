import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { I18nProvider } from '../i18n';
import { ExplainPanel, reportMarkdown } from './Explain';

const file = new File([new Uint8Array([1, 2, 3])], 'a.wav', { type: 'audio/wav' });
const ok = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } }));
const base = {
  rag_output: { num_sources: 1, sources: [{ text: '**Echocardiography** is recommended', source: 'ESC 2025.pdf', score: 0.654 }] },
  clinical_reasoning: { clinical_summary: 'Abnormal systolic murmur.', recommendations: ['Order TTE'] },
};
const renderPanel = () => render(<I18nProvider><ExplainPanel file={file} /></I18nProvider>);

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe('ExplainPanel', () => {
  it('shows the LLM summary, recommendations and the guideline sources with their score', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(() => ok({ ...base, errors: [] }));
    renderPanel();
    fireEvent.click(screen.getByTestId('explain-run'));
    expect(await screen.findByTestId('explain-summary')).toHaveTextContent('Abnormal systolic murmur.');
    expect(screen.getByText('Order TTE')).toBeInTheDocument();
    expect(screen.getByTestId('explain-sources')).toHaveTextContent('ESC 2025.pdf');
    expect(screen.getByTestId('explain-sources')).toHaveTextContent('0.654');
    expect(screen.getByTestId('explain-sources')).not.toHaveTextContent('**');
    expect(screen.queryByTestId('explain-fallback')).toBeNull();
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/explain$/);
    expect((init?.body as FormData).get('user_prompt')).toBeTruthy();
  });

  it('flags the template answer when the LLM fell back', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => ok({ ...base, errors: ['reasoning_llm_fallback: timed out'] }));
    renderPanel();
    fireEvent.click(screen.getByTestId('explain-run'));
    expect(await screen.findByTestId('explain-fallback')).toBeInTheDocument();
  });

  it('says how to start the agents profile when the gateway is not running', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => Promise.reject(new TypeError('Failed to fetch')));
    renderPanel();
    fireEvent.click(screen.getByTestId('explain-run'));
    await waitFor(() => expect(screen.getByTestId('explain-error')).toHaveTextContent('--profile agents'));
  });

  it('shows the ONNX best model as the prediction, with CV metrics and the 5-model context', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => ok({ ...base, errors: [], best_model: best, all_models: five }));
    renderPanel();
    fireEvent.click(screen.getByTestId('explain-run'));
    expect(await screen.findByTestId('explain-best-label')).toHaveTextContent('Normal');
    expect(screen.getByTestId('explain-best')).toHaveTextContent('SVM (RBF)');
    expect(screen.getByTestId('explain-best')).toHaveTextContent('81.2 %');
    expect(screen.getByTestId('explain-votes')).toHaveTextContent('2 of 5');
    expect(screen.getByTestId('explain-download')).toBeInTheDocument();
  });
});

const best = { model_name: 'SVM (RBF)', runtime: 'onnxruntime', score: -0.6, threshold: 0, label_rule: 'decision_score > 0', prediction: 0,
  prediction_label: 'Normal', cv_test_metrics: { recall: 0.839, specificity: 0.784, balanced_accuracy: 0.812, roc_auc: 0.895 } };
const five = ['Abnormal', 'Normal', 'Abnormal', 'Normal', 'Normal'].map((p, i) => ({ model_name: `M${i}`, prediction_label: p, score: 0.1, threshold: 0 }));

describe('reportMarkdown', () => {
  it('contains the best model, all models, the explanation and the sources', () => {
    const md = reportMarkdown('a.wav', 'Q?', { ...base, errors: [], best_model: best, all_models: five });
    for (const s of ['# Heart sound report: a.wav', 'Best model (ONNX)', '**Normal**', 'balanced accuracy 81.2 %', '| M0 | Abnormal |', 'Abnormal systolic murmur.', '- Order TTE', 'ESC 2025.pdf (similarity 0.654)'])
      expect(md).toContain(s);
    expect(md).not.toContain('**Echocardiography**');
  });
});