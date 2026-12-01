import { expect, test } from '@playwright/test';
import { mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

// "Explain this result" against the RUNNING stack with the agents profile (app :3000, gateway :8080).
//   docker compose --profile agents up -d   then   npx playwright test -c playwright.monitor.config.ts e2e/explain.spec.ts
const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../..');
const wav = resolve(root, 'tests/fixtures/golden_v2/wavs/pascal_murmur_197_1308141235553_D.wav');
const figDir = resolve(root, 'docs/report/figures/ui');
mkdirSync(figDir, { recursive: true });

test('explain panel: five separate results, real LLM report or explicit unavailable state, ESC sources', async ({ page }) => {
  test.setTimeout(600_000);
  await page.goto('/');
  await expect(page.getByText('API and models ready')).toBeVisible({ timeout: 300_000 });
  await page.locator('input[type=file]').setInputFiles(wav);
  await page.getByRole('button', { name: /Analyze recording/i }).click();
  await expect(page.getByTestId('model-lanes')).toBeVisible({ timeout: 300_000 });
  const panel = page.getByTestId('explain-panel');
  await panel.scrollIntoViewIfNeeded();
  const resp = page.waitForResponse(r => r.url().endsWith('/explain') && r.request().method() === 'POST', { timeout: 320_000 });
  await panel.getByTestId('explain-run').click();
  await expect(panel.getByRole('status')).toBeVisible();
  const response = await resp;
  expect(response.status()).toBe(200);
  // Record which LLM produced this run, so no result is attributed to the wrong model.
  const body = await response.json();
  test.info().annotations.push({ type: 'llm_model', description: String(body.llm_model ?? 'none (report not generated)') });
  console.log(`[explain e2e] llm_model=${body.llm_model ?? 'none'} report_status=${body.clinical_reasoning?.report_status}`);
  await expect(panel.getByTestId('explain-result')).toBeVisible({ timeout: 30_000 });
  // Five separate results, exactly one marked as selected by the benchmark, never a verdict.
  const rows = panel.getByTestId('explain-models').locator('tr');
  await expect(rows).toHaveCount(5);
  await expect(panel.getByTestId('explain-selected')).toHaveCount(1);
  await expect(panel.getByTestId('explain-simulated')).toHaveCount(0);
  // Either a real LLM report, or an explicit "report unavailable" (never a template that looks real).
  const unavailable = await panel.getByTestId('explain-report-unavailable').count();
  if (unavailable === 0) await expect(panel.getByTestId('explain-summary')).not.toBeEmpty();
  else await expect(panel.getByTestId('explain-summary')).toHaveCount(0);
  const sources = panel.getByTestId('explain-sources').locator('li');
  expect(await sources.count()).toBeGreaterThan(0);
  for (const text of await sources.allInnerTexts()) expect(text).not.toMatch(/doi\.org/i);
  const dl = page.waitForEvent('download');
  await panel.getByTestId('explain-download').click();
  const download = await dl;
  expect(download.suggestedFilename()).toMatch(/_report\.pdf$/);
  const pdfPath = resolve(root, 'docs/report/figures/ui/explain_report_sample.pdf');
  await download.saveAs(pdfPath);
  const pdf = (await import('node:fs')).readFileSync(pdfPath);
  expect(pdf.subarray(0, 5).toString()).toBe('%PDF-');
  expect(pdf.length).toBeGreaterThan(3000);
  await panel.screenshot({ path: resolve(figDir, 'explain_panel_light_desktop.png') });
});
