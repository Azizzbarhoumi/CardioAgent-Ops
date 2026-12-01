import type { Explanation } from '../api';
import type { Analysis } from '../types';
import { drawGauges, drawImage, drawPcgStrip, drawReliability, type GaugeModel, type ReliabilityModel } from './reportCharts';

// PDF version of the agent report: the five separate model results, the report state, the LLM explanation
// (only when one was produced) and the retrieved ESC passages.
// jsPDF is loaded only when the user clicks Download, so it does not weigh on the first page load.

// Standard PDF fonts are Latin-1: keep accents (French), replace the few symbols they cannot draw.
export const pdfText = (s: string) => s
  .replace(/[‘’]/g, "'").replace(/[“”]/g, '"').replace(/[–—]/g, '-').replace(/…/g, '...')
  .replace(/≥/g, '>=').replace(/≤/g, '<=').replace(/·/g, '-').replace(/[^\x09\x0A\x0D\x20-\xFF]/g, '')
  .replace(/\s+/g, ' ').trim();

/** RAG chunks come from PDF-to-markdown: drop <sup> refs, emphasis and table pipes before printing. */
const ragText = (s: string) => pdfText(s.replace(/<sup>?[^<]*<\/sup>?/gi, '').replace(/<\/?[a-z]+>?/gi, '').replace(/[*_#|]+/g, ''));
const num = (v?: number | null) => (v == null ? '' : Number.isInteger(v) ? String(v) : v.toFixed(4));

const pct = (v?: number) => (v == null ? 'n/a' : `${(v * 100).toFixed(1)} %`);

export type PdfLabels = { title: string; question: string; models: string; selected: string; explanation: string;
  steps: string; sources: string; warnings: string; noLlm: string; unavailable: string; simulated: string;
  disclaimer: string; generated: string;
  signal: string; pcgAxis: string; pcgAmplitude: string; spectrogram: string; normalSide: string; abnormalSide: string;
  threshold: string; score: string; reliability: string; reliabilityNote: string; recall: string; specificity: string; na: string };

export async function buildReportPdf(file: string, question: string, r: Explanation, L: PdfLabels, analysis?: Analysis | null) {
  const { jsPDF } = await import('jspdf');
  const doc = new jsPDF({ unit: 'mm', format: 'a4' });
  const W = 210, M = 16, maxW = W - 2 * M, bottom = 297 - 16;
  let y = M;

  const ensure = (h: number) => { if (y + h > bottom) { doc.addPage(); y = M; } };
  const para = (text: string, size = 10, style: 'normal' | 'bold' = 'normal', color: [number, number, number] = [30, 38, 56], gap = 1.5) => {
    doc.setFont('helvetica', style); doc.setFontSize(size); doc.setTextColor(...color);
    const lines = doc.splitTextToSize(pdfText(text), maxW) as string[];
    const lh = size * 0.42;
    for (const line of lines) { ensure(lh); doc.text(line, M, y + lh * 0.8); y += lh; }
    y += gap;
  };
  const heading = (text: string) => { y += 3; ensure(12); para(text, 12.5, 'bold', [21, 64, 166], 1); doc.setDrawColor(210, 218, 232); doc.line(M, y, W - M, y); y += 3; };

  // Header
  doc.setFillColor(21, 64, 166); doc.rect(0, 0, W, 4, 'F');
  y = 12;
  para(`${L.title}: ${file}`, 16, 'bold', [10, 17, 34], 1);
  para(`${L.generated} ${new Date().toLocaleString()}`, 8.5, 'normal', [90, 100, 120], 1);
  para(`${L.question}: ${question}`, 10, 'normal', [30, 38, 56], 2);

  const red: [number, number, number] = [176, 42, 24];
  if (r.simulated) { ensure(10); para(L.simulated, 12, 'bold', red, 2); }
  const audio = r.audio_result;
  if (audio?.status === 'unavailable') para(`${L.unavailable} ${audio.unavailable_reason ?? ''}`, 10, 'bold', red, 2);

  const models = audio?.models ?? [];
  const selectedKeys = new Set(models.filter(m => m.selected_by_benchmark).map(m => m.model_key));

  // 1-2. The recording: phonocardiogram printout and the Mel spectrogram the image models read.
  if (analysis && analysis.waveform_points?.length) {
    heading(L.signal);
    para(`${analysis.duration_s.toFixed(2)} s - ${analysis.source_sample_rate.toLocaleString()} Hz -> ${analysis.sample_rate_after_resampling.toLocaleString()} Hz`, 8.5, 'normal', [90, 100, 120], 2);
    ensure(48); y += 2;
    drawPcgStrip(doc, M, y, maxW, 35, analysis.waveform_points, analysis.duration_s, { axis: L.pcgAxis, amplitude: L.pcgAmplitude });
    y += 35 + 9;
    if (analysis.mel_spectrogram_png_base64) {
      para(L.spectrogram, 9, 'bold', [10, 17, 34], 1);
      ensure(60);
      y += drawImage(doc, M, y, maxW, analysis.mel_spectrogram_png_base64) + 3;
    }
  }

  // 3. One gauge per model, each on its own axis (no combined result).
  const gauges: GaugeModel[] = analysis?.results?.length
    ? analysis.results.map(m => ({ model_name: m.model_name, prediction_label: m.prediction_label, score: m.score, threshold: m.threshold,
        score_type: m.score_type, selected_by_benchmark: selectedKeys.has(m.model_key) }))
    : models.map(m => ({ ...m }));
  if (gauges.length) {
    ensure(gauges.length * 13 + 22);
    heading(L.models);
    y += drawGauges(doc, M, y, maxW, gauges, { selected: pdfText(L.selected), normal: `< ${pdfText(L.normalSide.replace(/[←→]/g, ''))}`,
      abnormal: `${pdfText(L.abnormalSide.replace(/[←→]/g, ''))} >`, threshold: pdfText(L.threshold), score: pdfText(L.score) }) + 1;
    if (audio?.selection_rule) para(audio.selection_rule, 8, 'normal', [90, 100, 120]);
  }

  // 4. How far each label can be trusted: cross-validated sensitivity and specificity, mean ± std.
  const rel: ReliabilityModel[] = (analysis?.results ?? []).map(m => ({ model_name: m.model_name,
    recall: m.benchmark_summary?.mean_test_recall, recall_std: m.benchmark_summary?.std_test_recall,
    specificity: m.benchmark_summary?.mean_test_specificity, specificity_std: m.benchmark_summary?.std_test_specificity }));
  if (rel.some(m => m.recall != null)) {
    ensure(rel.length * 8 + 34);
    heading(L.reliability);
    para(L.reliabilityNote, 8, 'normal', [90, 100, 120], 1);
    y += drawReliability(doc, M, y, maxW, rel, { recall: L.recall, specificity: L.specificity, na: L.na }) + 2;
  }

  if (models.length && !gauges.length) {
    heading(L.models);
    const cols = [M, M + 92, M + 120, M + 148];
    const row = (cells: string[], bold = false) => {
      ensure(6); doc.setFont('helvetica', bold ? 'bold' : 'normal'); doc.setFontSize(9.5); doc.setTextColor(30, 38, 56);
      cells.forEach((c, i) => doc.text(pdfText(c), cols[i], y + 4)); y += 6;
    };
    row(['Model', 'Prediction', 'Score', 'Threshold'], true);
    doc.setDrawColor(210, 218, 232); doc.line(M, y - 1, W - M, y - 1);
    for (const m of models) row([`${m.model_name}${m.selected_by_benchmark ? ` (${L.selected})` : ''}`, m.prediction_label, m.score.toFixed(4), num(m.threshold)]);
    if (audio?.selection_rule) para(audio.selection_rule, 8.5, 'normal', [90, 100, 120]);
  }

  const c = r.clinical_reasoning;
  heading(L.explanation);
  if (!c || c.report_status === 'unavailable') para(`${L.unavailable} ${c?.unavailable_reason ?? ''}`, 10, 'bold', red);
  else {
    if (c.report_status === 'no_llm') para(L.noLlm, 9.5, 'bold', red);
    if (r.llm_model && c.llm_used) para(`LLM: ${r.llm_model}${r.llm_model_note ? ` (${r.llm_model_note})` : ''}`, 8.5, 'normal', [90, 100, 120], 1);
    para(c.clinical_summary ?? '', 10.5);
    if (c.recommendations?.length) {
      para(L.steps, 10.5, 'bold', [10, 17, 34], 1);
      for (const x of c.recommendations) para(`-  ${x}`, 10, 'normal', [30, 38, 56], 0.8);
    }
  }

  const src = r.rag_output?.sources ?? [];
  if (src.length) {
    heading(L.sources);
    src.forEach((s, i) => {
      para(`[${i + 1}] ${s.source}${s.page != null ? `, p. ${s.page}` : ''} (similarity ${Number(s.score).toFixed(3)})`, 9.5, 'bold', [10, 17, 34], 0.5);
      const t = ragText(s.text);
      para(t.length > 700 ? `${t.slice(0, 700)}...` : t, 9, 'normal', [70, 83, 110], 2);
    });
  }

  if (r.errors?.length) { heading(L.warnings); for (const e of r.errors) para(`-  ${e}`, 9, 'normal', [176, 42, 24], 0.5); }

  y += 4; ensure(10);
  doc.setDrawColor(210, 218, 232); doc.line(M, y, W - M, y); y += 3;
  para(r.clinical_reasoning?.disclaimer || L.disclaimer, 8.5, 'normal', [90, 100, 120]);

  const pages = doc.getNumberOfPages();
  for (let p = 1; p <= pages; p++) {
    doc.setPage(p); doc.setFont('helvetica', 'normal'); doc.setFontSize(8); doc.setTextColor(140, 150, 170);
    doc.text(`Heart Sound Model Lab - ${p}/${pages}`, W - M, 297 - 8, { align: 'right' });
  }
  return doc;
}

export async function downloadReportPdf(file: string, question: string, r: Explanation, L: PdfLabels, analysis?: Analysis | null) {
  const doc = await buildReportPdf(file, question, r, L, analysis);
  doc.save(`${file.replace(/\.wav$/i, '')}_report.pdf`);
}
