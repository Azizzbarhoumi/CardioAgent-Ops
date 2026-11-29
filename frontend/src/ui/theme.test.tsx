import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { I18nProvider } from '../i18n';
import { Header } from '../monitor/Pages';
import { THEME_STORAGE_KEY } from './theme';

afterEach(() => { cleanup(); localStorage.clear(); delete document.documentElement.dataset.theme; });

describe('theme toggle', () => {
  it('switches light/dark on <html> and remembers the choice', () => {
    localStorage.setItem(THEME_STORAGE_KEY, 'dark');
    render(<I18nProvider><Header health={null} tab="Analyze" onTab={() => {}} /></I18nProvider>);
    expect(document.documentElement.dataset.theme).toBe('dark');
    const btn = screen.getByTestId('theme-toggle');
    expect(btn).toHaveTextContent('Light');
    act(() => { fireEvent.click(btn); });
    expect(document.documentElement.dataset.theme).toBe('light');
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe('light');
    expect(btn).toHaveTextContent('Dark');
  });
});
