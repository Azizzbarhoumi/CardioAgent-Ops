// One icon family: 16 px grid, 1.5 px stroke, round caps and joins, currentColor. Icons carry meaning only
// (status, action); they are never decorative, and every one sits next to a text label or has an aria-label.
import type { SVGProps } from 'react';

type P = SVGProps<SVGSVGElement> & { size?: number };
function Svg({ size = 16, children, ...rest }: P) {
  return <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.5}
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false" {...rest}>{children}</svg>;
}

/** Normal: same circle as Abnormal, different glyph (shape + word, never colour alone). */
export const IconNormal = (p: P) => <Svg data-icon="check" {...p}><circle cx="8" cy="8" r="6.25" /><path d="m5.3 8.2 1.9 1.9 3.6-3.8" /></Svg>;
export const IconAbnormal = (p: P) => <Svg data-icon="warning" {...p}><circle cx="8" cy="8" r="6.25" /><path d="M8 4.6v4.1" /><path d="M8 11.2v.2" strokeWidth={2} /></Svg>;
export const IconUpload = (p: P) => <Svg {...p}><path d="M8 10.5V2.75M5 5.5l3-2.75 3 2.75" /><path d="M2.75 9.5v2.75c0 .55.45 1 1 1h8.5c.55 0 1-.45 1-1V9.5" /></Svg>;
export const IconWave = (p: P) => <Svg {...p}><path d="M1.5 8h2.2l1.3-4.5 2 9 1.6-6.2 1.1 3.2.9-1.5h3.9" /></Svg>;
export const IconPlay = (p: P) => <Svg {...p}><path d="M5 3.4v9.2a.5.5 0 0 0 .76.43l7.3-4.6a.5.5 0 0 0 0-.86l-7.3-4.6A.5.5 0 0 0 5 3.4Z" fill="currentColor" strokeWidth={1} /></Svg>;
export const IconPause = (p: P) => <Svg {...p}><path d="M5.5 3.5v9M10.5 3.5v9" strokeWidth={2.25} /></Svg>;
export const IconExternal = (p: P) => <Svg {...p}><path d="M6.5 3.25H4.25c-.55 0-1 .45-1 1v7.5c0 .55.45 1 1 1h7.5c.55 0 1-.45 1-1V9.5" /><path d="M9 2.75h4.25V7M13 3 7.5 8.5" /></Svg>;
export const IconDownload = (p: P) => <Svg {...p}><path d="M8 2.75v7.5M5 7.5l3 2.75 3-2.75" /><path d="M3 13.25h10" /></Svg>;
export const IconPrint = (p: P) => <Svg {...p}><path d="M4.5 6V2.75h7V6" /><path d="M4.5 11.5h-1.25a.75.75 0 0 1-.75-.75V6.75c0-.41.34-.75.75-.75h9.5c.41 0 .75.34.75.75v4c0 .41-.34.75-.75.75H11.5" /><path d="M4.5 9.5h7v3.75h-7z" /></Svg>;
export const IconChevron = (p: P) => <Svg {...p}><path d="m4 6.25 4 3.5 4-3.5" /></Svg>;
export const IconClose = (p: P) => <Svg {...p}><path d="m4.25 4.25 7.5 7.5M11.75 4.25l-7.5 7.5" /></Svg>;
export const IconRetry = (p: P) => <Svg {...p}><path d="M13 8a5 5 0 1 1-1.46-3.54" /><path d="M13 2.75V5h-2.25" /></Svg>;
export const IconExpand = (p: P) => <Svg {...p}><path d="m4.5 3.75 3.5 3 3.5-3M4.5 9.25l3.5 3 3.5-3" /></Svg>;
export const IconCollapse = (p: P) => <Svg {...p}><path d="m4.5 6.75 3.5-3 3.5 3M4.5 12.25l3.5-3 3.5 3" /></Svg>;
export const IconImage = (p: P) => <Svg {...p}><rect x="2.75" y="3.25" width="10.5" height="9.5" rx="1" /><path d="m2.75 10.5 3-3 2.5 2.5 1.5-1.5 3.5 3" /></Svg>;

/** Brand mark: "lub-dub". S1 tall, S2 short, on a baseline. Drawn, not an emoji. */
export function LubDub({ size = 28 }: { size?: number }) {
  return <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden="true" focusable="false" className="lubdub">
    <rect x="0.75" y="0.75" width="26.5" height="26.5" rx="6" fill="none" stroke="currentColor" strokeOpacity=".28" strokeWidth="1.5" />
    <path d="M3.5 15h4.3l1.7-7.5 2.2 13 1.6-5.5h2.2l1.1-3.6 1.6 6.1 1-2.5h5.3" fill="none" stroke="var(--green)" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
  </svg>;
}
