import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { I18nProvider } from '../i18n';
import { ExplainPanel } from './Explain';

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
});
