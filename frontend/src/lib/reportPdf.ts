import type { Explanation } from '../api';
import { isLlmFallback } from '../api';

// PDF version of the agent report (best model ONNX + 5 models + LLM explanation + ESC passages).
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

export type PdfLabels = { title: string; question: string; best: string; all: string; explanation: string; steps: string;
  sources: string; warnings: string; fallback: string; disclaimer: string; generated: string };

export async function buildReportPdf(file: string, question: string, r: Explanation, L: PdfLabels) {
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

  const b = r.best_model;
  if (b) {
    heading(L.best);
    const abn = b.prediction === 1;
    ensure(10);
    doc.setFillColor(...(abn ? [253, 226, 222] as [number, number, number] : [218, 243, 228] as [number, number, number]));
    doc.roundedRect(M, y, 30, 7, 2, 2, 'F');
    doc.setFont('helvetica', 'bold'); doc.setFontSize(10); doc.setTextColor(...(abn ? [176, 42, 24] as [number, number, number] : [18, 110, 60] as [number, number, number]));
    doc.text(pdfText(b.prediction_label), M + 15, y + 4.9, { align: 'center' });
    doc.setTextColor(10, 17, 34); doc.text(pdfText(`${b.model_name} (ONNX Runtime)`), M + 34, y + 4.9);
    y += 10;
    para(`Decision score ${b.score.toFixed(4)} - threshold ${num(b.threshold)} - rule ${b.label_rule ?? ''}`, 9.5);
    const m = b.cv_test_metrics ?? {};
    if (Object.keys(m).length) para(`Cross-validated test: recall ${pct(m.recall)} - specificity ${pct(m.specificity)} - balanced accuracy ${pct(m.balanced_accuracy)} - ROC AUC ${m.roc_auc?.toFixed(3) ?? 'n/a'}`, 9.5);
    if (b.selection) para(b.selection, 8.5, 'normal', [90, 100, 120]);
  }

  const all = r.all_models ?? [];
  if (all.length) {
    heading(L.all);
    const cols = [M, M + 70, M + 110, M + 145];
    const row = (cells: string[], bold = false) => {
      ensure(6); doc.setFont('helvetica', bold ? 'bold' : 'normal'); doc.setFontSize(9.5); doc.setTextColor(30, 38, 56);
      cells.forEach((c, i) => doc.text(pdfText(c), cols[i], y + 4)); y += 6;
    };
    row(['Model', 'Prediction', 'Score', 'Threshold'], true);
    doc.setDrawColor(210, 218, 232); doc.line(M, y - 1, W - M, y - 1);
    for (const m of all) row([m.model_name ?? '', m.prediction_label ?? '', m.score != null ? m.score.toFixed(4) : '', num(m.threshold)]);
  }

  const c = r.clinical_reasoning ?? {};
  heading(L.explanation);
  if (isLlmFallback(r)) para(L.fallback, 9.5, 'bold', [176, 42, 24]);
  para(c.clinical_summary ?? '', 10.5);
  if (c.recommendations?.length) {
    para(L.steps, 10.5, 'bold', [10, 17, 34], 1);
    for (const x of c.recommendations) para(`-  ${x}`, 10, 'normal', [30, 38, 56], 0.8);
  }

  const src = r.rag_output?.sources ?? [];
  if (src.length) {
    heading(L.sources);
    src.forEach((s, i) => {
      para(`${i + 1}. ${s.source}${s.page != null ? `, p. ${s.page}` : ''} (similarity ${Number(s.score).toFixed(3)})`, 9.5, 'bold', [10, 17, 34], 0.5);
      const t = ragText(s.text);
      para(t.length > 700 ? `${t.slice(0, 700)}...` : t, 9, 'normal', [70, 83, 110], 2);
    });
  }

  if (r.errors?.length) { heading(L.warnings); for (const e of r.errors) para(`-  ${e}`, 9, 'normal', [176, 42, 24], 0.5); }

  y += 4; ensure(10);
  doc.setDrawColor(210, 218, 232); doc.line(M, y, W - M, y); y += 3;
  para(L.disclaimer, 8.5, 'normal', [90, 100, 120]);

  const pages = doc.getNumberOfPages();
  for (let p = 1; p <= pages; p++) {
    doc.setPage(p); doc.setFont('helvetica', 'normal'); doc.setFontSize(8); doc.setTextColor(140, 150, 170);
    doc.text(`Heart Sound Model Lab - ${p}/${pages}`, W - M, 297 - 8, { align: 'right' });
  }
  return doc;
}

export async function downloadReportPdf(file: string, question: string, r: Explanation, L: PdfLabels) {
  const doc = await buildReportPdf(file, question, r, L);
  doc.save(`${file.replace(/\.wav$/i, '')}_report.pdf`);
}
