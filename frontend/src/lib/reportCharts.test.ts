import { describe, expect, it } from 'vitest';
import type { Explanation } from '../api';
import type { Analysis } from '../types';
import { buildReportPdf, type PdfLabels } from './reportPdf';
import { envelope } from './reportCharts';

const PNG_1x1 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';

const L: PdfLabels = { title: 'Heart sound report', question: 'Question', models: 'The five independent model results',
  selected: 'selected by the benchmark (not a verdict)', explanation: 'LLM explanation', steps: 'Next steps', sources: 'Passages',
  warnings: 'Warnings', noLlm: 'No LLM', unavailable: 'Unavailable', simulated: 'Simulated', disclaimer: 'Educational use only.',
  generated: 'Generated', signal: 'The recording', pcgAxis: 'time (s)', pcgAmplitude: 'Phonocardiogram (normalised amplitude)',
  spectrogram: 'Mel spectrogram', normalSide: 'normal side', abnormalSide: 'abnormal side', threshold: 'threshold', score: 'score',
  reliability: 'How reliable each model is', reliabilityNote: 'Mean +/- std over 3 folds', recall: 'Sensitivity (recall), %',
  specificity: 'Specificity, %', na: 'n/a' };

const summary = (r: number, s: number) => ({ n_folds: 3, mean_test_recall: r, std_test_recall: 0.04, mean_test_accuracy: 0.8,
  std_test_accuracy: 0.02, parent_run_id: 'p', mean_test_specificity: s, std_test_specificity: 0.03 });
const result = (key: string, name: string, label: 'Normal' | 'Abnormal', score: number, thr: number, type: string) => ({
  model_name: name, model_key: key, model_version: 'v3', prediction: (label === 'Abnormal' ? 1 : 0) as 0 | 1, prediction_label: label,
  confidence_or_score: score, confidence_type: type, score, score_type: type, threshold: thr, latency_ms: 5,
  benchmark_summary: summary(0.84, 0.78) });

const analysis = {
  filename: 'a.wav', duration_s: 4, source_sample_rate: 4000, sample_rate_after_resampling: 2000, model_groups: [],
  waveform_points: Array.from({ length: 8000 }, (_, i) => [i / 2000, Math.sin(i / 20) * (i % 2000 < 60 ? 1 : 0.1)] as [number, number]),
  mel_spectrogram_png_base64: PNG_1x1, waveform_png_base64: PNG_1x1, total_processing_ms: 10,
  results: [
    result('svm_linear', 'SVM (linear)', 'Abnormal', 1.1, 0, 'decision_score'),
    result('svm_rbf', 'SVM (RBF)', 'Normal', -4.2, 0, 'decision_score'),
    result('decision_tree', 'Decision Tree', 'Abnormal', 1, 0.2982, 'probability'),
    result('cnn_custom', 'CNN', 'Normal', 0.2, 0.2874, 'probability'),
    result('vgg16_transfer', 'Transfer Learning (VGG16)', 'Normal', 0.3, 0.4965, 'probability'),
  ],
} as unknown as Analysis;

const explanation = {
  audio_result: { status: 'ok', models: analysis.results.map(m => ({ model_key: m.model_key, model_name: m.model_name,
    prediction_label: m.prediction_label, score: m.score, threshold: m.threshold, score_type: m.score_type,
    selected_by_benchmark: m.model_key === 'vgg16_transfer' })) },
  rag_output: { sources: [{ text: 'Echocardiography confirms valve disease.', source: 'ESC 2025.pdf', score: 0.65 }] },
  clinical_reasoning: { report_status: 'ok', llm_used: true, clinical_summary: 'Each model reads the recording on its own.', disclaimer: 'Educational use only.' },
  errors: [],
} as unknown as Explanation;

describe('envelope', () => {
  it('keeps the extreme values of every column (short peaks survive)', () => {
    const pts = Array.from({ length: 10000 }, (_, i) => [i, i === 5003 ? 9 : 0] as [number, number]);
    const out = envelope(pts, 100);
    expect(out.length).toBeLessThanOrEqual(200);
    expect(Math.max(...out.map(p => p[1]))).toBe(9);
  });
});

describe('buildReportPdf with the analysis', () => {
  it('draws the recording, the five gauges and the reliability chart', async () => {
    const doc = await buildReportPdf('a.wav', 'What does it mean?', explanation, L, analysis);
    // PDF strings escape '(' and ')': undo that before searching
    const out: string = doc.output().replace(/\\([()])/g, '$1');
    for (const s of ['The recording', 'Phonocardiogram (normalised amplitude)', 'Mel spectrogram', 'The five independent model results',
      'How reliable each model is', 'Sensitivity (recall), %', 'Specificity, %', 'Transfer Learning (VGG16)', 'selected by the benchmark',
      '84.0 ', ' 4.0', 'score -4.2000'])
      expect(out).toContain(s);
    expect(out).toContain('/Subtype /Image');
    expect(out.split('selected by the benchmark').length - 1).toBe(1);  // only VGG16 is marked
  });

  it('still works without the analysis (charts are skipped, the table is kept)', async () => {
    const doc = await buildReportPdf('a.wav', 'Q', explanation, L, null);
    const out: string = doc.output().replace(/\\([()])/g, '$1');
    expect(out).not.toContain('Phonocardiogram (normalised amplitude)');
    expect(out).toContain('The five independent model results');
  });
});

describe('PDF text safety', () => {
  it('prints the gauge side labels without arrow glyphs the PDF font cannot draw', async () => {
    const doc = await buildReportPdf('a.wav', 'Q', explanation, { ...L, normalSide: '← normal side', abnormalSide: 'abnormal side →' }, analysis);
    const out: string = doc.output();
    expect(out).toContain('< normal side');
    expect(out).toContain('abnormal side >');
    expect(out).not.toMatch(/[←→]/);
  });
});
