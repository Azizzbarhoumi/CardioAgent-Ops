# CardioAgent-Ops · Visual identity brief (draft for approval, 2026-11-26)

Direction: E3-blue (approved 2026-11-21). This brief changes how values look, never what they are.

## 1. Concept: "the instrument printed on notebook paper"
Two materials, one surface.
- **Lab notebook (the paper):** white page, blue engineering-notebook grid, hairline rules, margin notes in a quieter voice.
- **Bedside monitor (the instrument):** the trace deck, five numbered channels (01 to 05), mono read-outs, calibrated rails, one playhead.

The recording is the hero because it is the only real data on screen. The models are read against it, never instead of it.

Signature moments:
1. **Functional grid.** The ECG grid's major lines are the seconds of the shared time axis. They run through the waveform and on into the spectrogram, so the grid measures something.
2. **One playhead** (deep blue, with a small time flag) crosses both traces.
3. **Five lanes, like leads on a monitor.** The SVM pair is held by a hairline bracket in the left gutter.
4. **Rating plate.** The disclaimer is styled like the engraved label on a lab instrument, not like a yellow alert, and it is always in view.
5. **Lub-dub mark.** Two pulses (S1 tall, S2 short) on a baseline replace the ♥ glyph.

## 2. Palette (CSS variables, both themes; contrast checked)
| role | light | dark | check |
|---|---|---|---|
| paper / sunk / surface | #FFFFFF / #F5F7FB / #FBFCFE (scope) | #0A1122 / #0E1730 / #111B34 | — |
| ink / soft / faint | #0E1A33 / #46536E / #5E6B85 | #E7EDFA / #A9B6D0 / #8E9BB8 | faint on sunk 5.0:1 · 6.1:1 |
| **signal blue** (primary, playhead, focus) | #1D44C2 | #8FAEFF | 7.9:1 · 8.7:1 |
| **trace green** (normal, trace) | stroke #24845A · tint #D3F1DF · text #17603D | stroke #7FE3AA (soft glow) · tint #123526 · text #9AEBBE | trace 4.5:1 · text on tint 6.3:1 / 9.6:1 |
| **flag coral** (abnormal and warnings only) | text #A83A27 · tint #FCE4DD | text #FFA48F · tint #3C1C18 | 5.2:1 · 8.0:1 |
| grid minor / major | blue at 5% / 11% | #8FAEFF at 6% / 12% | decorative |

- Coral is the only warm colour. It never decorates.
- The disclaimer uses ink, not coral.
- Every badge has an icon and a word: ◯✓ Normal / ◯! Abnormal, same silhouette, different glyph. This stays calm and does not rely on colour.
- The Mel spectrogram keeps its magma colours because it is the model's input image. It sits as a dark "specimen plate" in both themes.

## 3. Type (self-hosted, OFL, works offline)
- **Bricolage Grotesque** (display): page titles, empty-state lines, lane model names. Its optical-size axis lets one face be expressive at 40 px and still disciplined at 16 px. Its slightly hand-cut ink traps give the "notebook" warmth that a pure grotesk lacks.
- **Instrument Sans** (UI): body, labels, buttons. It is humanist and compact, and its width axis lets labels condense in phone lanes without switching face.
- **JetBrains Mono** (every number): tabular figures with a high x-height, so read-outs stay legible at 11 px axis labels. It also keeps continuity with E3.
- Scale (px): 11 · 12 · 13 · 14 · 16 · 18 · 22 · 28 · 40. Metrics are always mono and right-aligned, with units (ms, %, s, Hz) one step smaller in the faint ink.
- Spacing is on a 4/8 scale (4 … 64). Radii are 2 / 4 / 8. Elevation is a hairline plus one soft shadow in light mode, and border plus surface step in dark mode (no shadows).

## 4. Layout
```
┌ [lub-dub] Heart Sound Model Lab   ● API ready  ● MLflow ↗        Analyze  Benchmark  History  Models   EN|FR ┐
├ EDU · NOT A MEDICAL DEVICE │ Educational project only. This is not a medical device and …   (sticky plate) ┤
│ RAIL 304px (sticky)       │ STAGE                                                                          │
│ Recording                 │ ANALYSIS COMPLETE · a0238.wav · 9.27 s · 2,000→2,000 Hz · 556 ms  MLflow↗ JSON CSV Print│
│ ┌ drop zone ───────────┐  │ ┌ TRACE DECK (notebook grid, seconds = major lines) ───────────────┐            │
│ └──────────────────────┘  │ │ amp ╱╲_╱╲___╱╲_╱╲___   waveform        │ ← one playhead       │            │
│ a0238.wav · 36.2 KB  ✕    │ │ Hz  ▓▓▓▓▓ Mel spectrogram (API image) ▓│▓▓▓▓▓▓▓▓▓▓▓▓▓▓    dB   │            │
│ ▶ ━━━━●───── 2.4/9.27 s   │ │     0 s    1 s    2 s   …   time (s)   hover: t · amplitude      │            │
│ [   Analyze recording   ] │ └─────────────────────────────────────────────────────────────────┘            │
│ Try: Normal · Abnormal    │ MODEL CHANNELS · each reads the recording on its own · nothing is combined     │
│                           │ ┌01 SVM linear   ◯✓ Normal   -0.2970 decision  [──●──┃──────] 2.96 ms  ⌄      │
│                           │ └02 SVM RBF      ◯! Abnormal  0.5537 decision  [─────┃─●────] 0.91 ms  ⌄      │
│                           │  03 Decision tree … 04 CNN … 05 VGG16 …          (all lanes equal height)      │
```
- **Collapsed lanes are the one-row-per-model summary.** The first view after analysis is the whole picture.
- **Expanding a lane** (click, Enter or Space; "Expand all" control) adds:
  - the full rail with ticks, threshold value and "normal side / abnormal side" labels
  - the distance tag
  - the cross-validated reliability line (recall, specificity, balanced accuracy, mean ± std, labelled "3-fold cross-validated test metrics, not the confidence of this prediction")
  - the three MLflow links
  - model details
- **Print** expands everything.
- **Spectrogram on the shared axis.** It is cropped to its plot box using `mel_spectrogram_axes`, whose xlim is 0 to duration, so it lines up exactly with the waveform. Its own Hz labels and dB colour bar stay visible in the deck gutters. The uncropped original is one click away.
- **Benchmark "lab sheet".** One row per model, with shared x-axes (fixed 0.5 to 1.0, axis break marked):
  - Columns: Recall (abnormal) · Specificity · Balanced accuracy, each a dot plot (3 fold dots, a mean tick and a ±sd whisker), plus a Train ○──● Test dumbbell.
  - Below: 5 confusion-matrix small multiples sharing one fold selector (1 / 2 / 3 / sum) and a test/train switch, and the model × fold recall heatmap.
  - At the bottom: the full metrics table and the MLflow buttons.
  - Methodology (patient-grouped 3-fold CV, and PhysioNet grouped by recording) is set as **margin notes**.
  - Every chart has a takeaway title, an aria-label and a "Show data table" toggle.
- **Phone (360 px):** the rail stacks above the stage, lanes become 3-line stacks, and the deck keeps 4 time ticks.

## 5. Motion (tokens: 150 / 200 / 250 ms UI; 900 ms draw; ease-out `cubic-bezier(.2,.7,.2,1)`)
- **Loading:** a neutral dashed baseline (not a green trace, so it never reads as "asystole"), skeleton lanes, and a hairline progress sweep on the time axis.
- **On result:**
  1. The waveform draws left to right (900 ms).
  2. Lanes resolve with a 70 ms stagger.
  3. Each marker slides from the threshold line to its value.
  4. One soft pulse ring appears on each badge.
  5. Then everything is still, with nothing looping.
- Hover, tabs and expanders take 150 to 250 ms.
- `prefers-reduced-motion`: everything is instant and there is no pulse.

## 6. Deliberately NOT
- No combined or majority verdict.
- No hero model and no ranking colour.
- The word "confidence" is never used for an output.
- No purple gradients, glassmorphism, gradient-blob hero, equal rounded-card grid, emoji, or decorative stock icons. One custom 16 px, 1.5-stroke icon set is used for meaning only.
- No warm colour except for abnormal results and warnings.
- No recolouring of the spectrogram.
- No looping "live" animation.
- No CDN fonts. The current Google Fonts `@import` goes.
- No change to any API value, rounding or link. No new metric computed in the frontend.
- No chart or animation library: hand-built SVG, CSS and the Web Animations API.
