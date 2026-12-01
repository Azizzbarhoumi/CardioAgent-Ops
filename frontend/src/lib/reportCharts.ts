// Vector charts for the PDF report (jsPDF). They only redraw values the app already shows: the waveform and
// Mel spectrogram from /analyze_pcg, each model's own score against its own threshold, and the cross-validated
// sensitivity / specificity from the benchmark. Nothing is combined across models.
import { axisPosition, axisTicks, metricPosition, scoreKind, timeStep } from './display';

type RGB = [number, number, number];
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Doc = any;

const INK: RGB = [30, 38, 56];
const SOFT: RGB = [90, 100, 120];
const BLUE: RGB = [21, 64, 166];
const GREEN_TINT: RGB = [218, 243, 228];
const GREEN_INK: RGB = [18, 110, 60];
const CORAL_TINT: RGB = [253, 226, 222];
const CORAL_INK: RGB = [176, 42, 24];

export type GaugeModel = { model_name: string; prediction_label: string; score: number; threshold: number;
  score_type?: string | null; selected_by_benchmark?: boolean };
export type ReliabilityModel = { model_name: string; recall?: number | null; recall_std?: number | null;
  specificity?: number | null; specificity_std?: number | null };

/** Keep the min and max of each column so short S1/S2 peaks survive the downsampling. */
export function envelope(points: [number, number][], columns: number): [number, number][] {
  if (points.length <= columns * 2) return points;
  const t0 = points[0][0], t1 = points[points.length - 1][0];
  const out: [number, number][] = [];
  let i = 0;
  for (let c = 0; c < columns; c++) {
    const end = t0 + ((c + 1) / columns) * (t1 - t0);
    let lo: [number, number] | null = null, hi: [number, number] | null = null;
    for (; i < points.length && points[i][0] <= end; i++) {
      const p = points[i];
      if (!lo || p[1] < lo[1]) lo = p;
      if (!hi || p[1] > hi[1]) hi = p;
    }
    if (lo && hi) out.push(...(lo[0] <= hi[0] ? [lo, hi] : [hi, lo]));
  }
  return out;
}

/** Phonocardiogram printout: pink ECG-style grid (1 mm minor, 5 mm major), time axis in seconds. */
export function drawPcgStrip(doc: Doc, x: number, y: number, w: number, h: number, points: [number, number][],
                             duration: number, labels: { axis: string; amplitude: string }) {
  doc.setFillColor(255, 243, 245); doc.rect(x, y, w, h, 'F');
  doc.setLineWidth(0.05); doc.setDrawColor(247, 205, 213);
  for (let gx = 0; gx <= w + 1e-6; gx += 1) doc.line(x + gx, y, x + gx, y + h);
  for (let gy = 0; gy <= h + 1e-6; gy += 1) doc.line(x, y + gy, x + w, y + gy);
  doc.setLineWidth(0.15); doc.setDrawColor(236, 150, 168);
  for (let gx = 0; gx <= w + 1e-6; gx += 5) doc.line(x + gx, y, x + gx, y + h);
  for (let gy = 0; gy <= h + 1e-6; gy += 5) doc.line(x, y + gy, x + w, y + gy);

  const pts = envelope(points, Math.round(w * 4));
  const amp = Math.max(1e-9, ...pts.map(p => Math.abs(p[1])));
  const tx = (t: number) => x + (Math.min(Math.max(t, 0), duration) / duration) * w;
  const ty = (v: number) => y + h / 2 - (v / amp) * (h / 2 - 1.5);
  doc.setLineWidth(0.18); doc.setDrawColor(20, 30, 55);
  for (let k = 1; k < pts.length; k++) doc.line(tx(pts[k - 1][0]), ty(pts[k - 1][1]), tx(pts[k][0]), ty(pts[k][1]));

  doc.setLineWidth(0.2); doc.setDrawColor(...SOFT); doc.rect(x, y, w, h);
  doc.setFont('helvetica', 'normal'); doc.setFontSize(7); doc.setTextColor(...SOFT);
  const step = timeStep(duration, 12);
  for (let t = 0; t <= duration + 1e-9; t += step) {
    doc.text(`${Number(t.toFixed(2))}`, tx(t), y + h + 3, { align: 'center' });
  }
  doc.text(labels.axis, x + w, y + h + 6.5, { align: 'right' });
  doc.text(labels.amplitude, x, y - 1.2);
}

/** The API's Mel spectrogram figure (already carries its Hz axis and dB colour bar), scaled to the width. */
export function drawImage(doc: Doc, x: number, y: number, w: number, pngBase64: string): number {
  const data = `data:image/png;base64,${pngBase64}`;
  const props = doc.getImageProperties(data);
  const h = (props.height / props.width) * w;
  doc.addImage(data, 'PNG', x, y, w, h);
  return h;
}

/** One gauge per model, on that model's own axis: normal zone, abnormal zone, threshold line, score marker. */
export function drawGauges(doc: Doc, x: number, y: number, w: number, models: GaugeModel[],
                           labels: { selected: string; normal: string; abnormal: string; threshold: string; score: string }): number {
  const nameW = 52, badgeW = 20, valueW = 34;
  const trackX = x + nameW + badgeW + 3, trackW = w - nameW - badgeW - valueW - 6;
  const rowH = 13;
  models.forEach((m, i) => {
    const ry = y + i * rowH;
    const kind = scoreKind(m.score_type);
    const thr = axisPosition(m.threshold, kind).pct, s = axisPosition(m.score, kind);
    const abn = m.prediction_label === 'Abnormal';
    doc.setFont('helvetica', 'bold'); doc.setFontSize(8.5); doc.setTextColor(...INK);
    doc.text(m.model_name, x, ry + 4.5, { maxWidth: nameW - 2 });
    if (m.selected_by_benchmark) {
      doc.setFont('helvetica', 'normal'); doc.setFontSize(6.5); doc.setTextColor(...BLUE);
      doc.text(labels.selected, x, ry + 8.2, { maxWidth: nameW - 2 });
    }
    doc.setFillColor(...(abn ? CORAL_TINT : GREEN_TINT)); doc.roundedRect(x + nameW, ry + 1.2, badgeW, 5.6, 1.6, 1.6, 'F');
    doc.setFont('helvetica', 'bold'); doc.setFontSize(7.5); doc.setTextColor(...(abn ? CORAL_INK : GREEN_INK));
    doc.text(m.prediction_label, x + nameW + badgeW / 2, ry + 5, { align: 'center' });

    const ty = ry + 3;
    doc.setFillColor(...GREEN_TINT); doc.rect(trackX, ty, (thr / 100) * trackW, 2.4, 'F');
    doc.setFillColor(...CORAL_TINT); doc.rect(trackX + (thr / 100) * trackW, ty, ((100 - thr) / 100) * trackW, 2.4, 'F');
    doc.setDrawColor(...INK); doc.setLineWidth(0.35);
    const thrX = trackX + (thr / 100) * trackW;
    doc.line(thrX, ty - 1.2, thrX, ty + 3.6);
    const sx = trackX + (s.pct / 100) * trackW;
    doc.setFillColor(...(abn ? CORAL_INK : GREEN_INK));
    if (s.clamped) doc.triangle(sx, ty + 1.2, sx + (s.clamped === 'high' ? -2.4 : 2.4), ty - 0.4, sx + (s.clamped === 'high' ? -2.4 : 2.4), ty + 2.8, 'F');
    else doc.circle(sx, ty + 1.2, 1.3, 'F');
    doc.setFont('helvetica', 'normal'); doc.setFontSize(6); doc.setTextColor(...SOFT);
    for (const v of axisTicks(kind)) doc.text(kind === 'decision_score' && v > 0 ? `+${v}` : String(v), trackX + (axisPosition(v, kind).pct / 100) * trackW, ty + 6.2, { align: 'center' });
    doc.text(labels.normal, trackX, ty + 9);
    doc.text(labels.abnormal, trackX + trackW, ty + 9, { align: 'right' });

    doc.setFontSize(7.5); doc.setTextColor(...INK);
    const thrTxt = Number.isInteger(m.threshold) ? String(m.threshold) : m.threshold.toFixed(4);
    doc.text(`${labels.score} ${m.score.toFixed(4)}`, x + w, ry + 3.6, { align: 'right' });
    doc.setTextColor(...SOFT);
    doc.text(`${labels.threshold} ${thrTxt}`, x + w, ry + 7.2, { align: 'right' });
  });
  return models.length * rowH;
}

/** Cross-validated sensitivity and specificity per model: mean point with a ±std bar on a 50 to 100 % axis. */
export function drawReliability(doc: Doc, x: number, y: number, w: number, models: ReliabilityModel[],
                                labels: { recall: string; specificity: string; na: string }): number {
  const nameW = 52, gap = 6, panelW = (w - nameW - gap) / 2, rowH = 8;
  const panels = [{ key: 'recall' as const, label: labels.recall, x: x + nameW }, { key: 'specificity' as const, label: labels.specificity, x: x + nameW + panelW + gap }];
  doc.setFont('helvetica', 'bold'); doc.setFontSize(7.5); doc.setTextColor(...SOFT);
  for (const p of panels) doc.text(p.label, p.x, y + 2.5);
  const top = y + 5;
  const axisW = panelW - 24;
  models.forEach((m, i) => {
    const ry = top + i * rowH;
    doc.setFont('helvetica', 'normal'); doc.setFontSize(8); doc.setTextColor(...INK);
    doc.text(m.model_name, x, ry + 4, { maxWidth: nameW - 2 });
    for (const p of panels) {
      const mean = p.key === 'recall' ? m.recall : m.specificity;
      const sd = (p.key === 'recall' ? m.recall_std : m.specificity_std) ?? 0;
      doc.setDrawColor(215, 222, 235); doc.setLineWidth(0.25); doc.line(p.x, ry + 3, p.x + axisW, ry + 3);
      if (mean == null) { doc.setTextColor(...SOFT); doc.text(labels.na, p.x + axisW + 2, ry + 4); continue; }
      const px = (v: number) => p.x + (metricPosition(v).pct / 100) * axisW;
      doc.setDrawColor(...BLUE); doc.setLineWidth(0.5);
      doc.line(px(mean - sd), ry + 3, px(mean + sd), ry + 3);
      doc.line(px(mean - sd), ry + 1.8, px(mean - sd), ry + 4.2); doc.line(px(mean + sd), ry + 1.8, px(mean + sd), ry + 4.2);
      doc.setFillColor(...BLUE); doc.circle(px(mean), ry + 3, 1.1, 'F');
      doc.setFontSize(7); doc.setTextColor(...INK);
      doc.text(`${(mean * 100).toFixed(1)} ± ${(sd * 100).toFixed(1)}`, p.x + axisW + 2, ry + 4);
    }
  });
  const ay = top + models.length * rowH;
  doc.setFont('helvetica', 'normal'); doc.setFontSize(6.5); doc.setTextColor(...SOFT);
  for (const p of panels) for (const v of [0.5, 0.75, 1]) doc.text(`${v * 100}%`, p.x + (metricPosition(v).pct / 100) * axisW, ay + 1, { align: 'center' });
  return ay + 3 - y;
}
