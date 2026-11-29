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

test('explain panel: real LLM answer with ESC sources, no template fallback', async ({ page }) => {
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
  expect((await resp).status()).toBe(200);
  await expect(panel.getByTestId('explain-result')).toBeVisible({ timeout: 30_000 });
  await expect(panel.getByTestId('explain-fallback')).toHaveCount(0);
  await expect(panel.getByTestId('explain-summary')).not.toBeEmpty();
  const sources = panel.getByTestId('explain-sources').locator('li');
  expect(await sources.count()).toBeGreaterThan(0);
  for (const text of await sources.allInnerTexts()) expect(text).not.toMatch(/doi\.org/i);
  // The report is built on the ONNX best model and keeps the 5 models as context.
  await expect(panel.getByTestId('explain-best')).toContainText('SVM (RBF)');
  await expect(panel.getByTestId('explain-best')).toContainText('ONNX');
  await expect(panel.getByTestId('explain-votes')).toContainText('of 5');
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
