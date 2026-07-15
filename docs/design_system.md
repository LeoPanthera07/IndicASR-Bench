# IndicASR-Bench Design System

**Status: DRAFT — awaiting approval.** No dashboard or PDF code is written
until this document is approved. Once approved, these tokens are the single
source of truth for the React dashboard, the PDF report, README visuals,
and CLI output styling.

---

## 1. Principles

1. **Evidence over decoration.** Every pixel either presents a measurement
   or gets out of the way. No gradients, no glassmorphism, no chart junk.
2. **Calm surface, loud data.** Neutrals are near-monochrome and low-chroma;
   saturated color is reserved exclusively for data marks and status. If
   something is colorful, it *means* something.
3. **One language everywhere.** The same tokens render the dashboard (CSS
   variables), the PDF (ReportLab color/style constants generated from the
   same values), and the CLI (rich theme). A screenshot of any surface
   should be recognizably the same product.
4. **Both themes are first-class.** Dark is not an inverted afterthought:
   data colors are re-stepped for the dark surface and re-validated
   (see §4) — never auto-flipped.

## 2. Typography

| Role | Face | Why |
|---|---|---|
| UI & prose | **Inter** (free, SIL OFL) | The best free UI sans: tall x-height, open apertures, designed for screens; also renders Devanagari-adjacent Latin diacritics cleanly. Ships as variable font → one file. |
| Data, numbers, code | **JetBrains Mono** (free, SIL OFL) | Disambiguated digits (0/O, 1/l), true tabular figures, and it makes WER tables and transcripts scannable. |
| Indic text (dashboard + PDF) | **Noto Sans Devanagari / Gujarati / Kannada** (free, SIL OFL) | The only free family with consistent weight/metrics across all three scripts; harmonizes with Inter. PDF embeds subsets. |

Type scale (px, 1.25 ratio, 4px-grid line heights):

| Token | Size / line | Use |
|---|---|---|
| `text-xs` | 11/16 | axis ticks, footnotes |
| `text-sm` | 13/20 | table body, captions, CLI detail |
| `text-base` | 15/24 | prose, controls |
| `text-lg` | 19/28 | section headings |
| `text-xl` | 24/32 | page/card titles |
| `text-2xl` | 30/36 | report title |
| `text-hero` | 44/48, mono, weight 640 | hero metrics (headline WER) |

Numbers inside tables and axes always use `font-variant-numeric:
tabular-nums`. WER/CER always shown with exactly 1 decimal (`23.4%`) —
2+ decimals implies precision the sample sizes don't support.

## 3. Neutrals, spacing, shape, elevation, motion

Warm-gray neutral ramp (pure gray reads clinical; warm reads like paper):

| Token | Light | Dark | Role |
|---|---|---|---|
| `bg-page` | `#f9f9f7` | `#0d0d0d` | page plane |
| `bg-surface` | `#fcfcfb` | `#1a1a19` | cards, chart surface |
| `ink-primary` | `#0b0b0b` | `#ffffff` | headings, values |
| `ink-secondary` | `#52514e` | `#c3c2b7` | body, descriptions |
| `ink-muted` | `#898781` | `#898781` | axis labels, hints |
| `line-grid` | `#e1e0d9` | `#2c2c2a` | hairline gridlines |
| `line-border` | `rgba(11,11,11,.10)` | `rgba(255,255,255,.10)` | card rings |

- **Spacing:** 4px base — allowed steps `4 8 12 16 24 32 48 64`. Cards pad
  24; page gutters 32; related controls gap 8, unrelated 24.
- **Radii:** `r-sm 6` (inputs, chips), `r-md 10` (cards), `r-lg 16` (modals).
  Data marks: 4px rounded ends on bars only (baseline end square).
- **Elevation:** borders-first. Level 0 = hairline ring only (default
  cards). Level 1 = ring + `0 1px 3px rgba(0,0,0,.06)` (popovers). Nothing
  floats higher; benchmark data has no reason to cast dramatic shadows.
- **Motion:** 160ms `cubic-bezier(.2,.8,.2,1)`, only on state the user
  caused (hover, filter swap, tab change); charts animate once on load
  (300ms draw-in) and never loop. `prefers-reduced-motion` disables all of
  it. Motion never carries meaning — it only smooths a transition that
  already happened logically.

## 4. Data color (the load-bearing decision)

**Model → color is a fixed, global mapping.** The same model is the same
color in every chart, every table accent, the PDF, and the README — color
follows the entity, never its rank or position. Filtering never repaints
survivors.

The Whisper family is an *ordered* family (tiny → large-v3), so it gets an
**ordinal blue ramp** (size ⇒ depth — the visual metaphor is free and
accurate). Independent model families get their own hues:

| Entity | Light | Dark |
|---|---|---|
| whisper-tiny | `#86b6ef` (blue-250) | `#6da7ec` |
| whisper-base | `#5598e7` (blue-350) | `#5598e7` |
| whisper-small | `#2a78d6` (blue-450) | `#3987e5` |
| whisper-medium | `#1c5cab` (blue-550) | `#256abf` |
| whisper-large-v3 | `#104281` (blue-650) | `#1c5cab` |
| mms-1b-all | `#1baf7a` (aqua) | `#199e70` |
| indicwhisper | `#eb6834` (orange) | `#d95926` |

Validated with the palette validator (six checks, both modes): family-anchor
set blue/aqua/orange passes — worst adjacent CVD ΔE **25.0 light / 27.6
dark** (target ≥12). Aqua sits at 2.74:1 contrast on the light surface →
the **relief rule** applies: MMS marks always carry a direct label (which
our charts do anyway, see §5). New models take the next unused categorical
slot from the reference palette (yellow `#eda100`, violet `#4a3aa7`, …) —
assigned in `config.yaml` order, never cycled, never generated.

**Other color jobs:**
- *Sequential* (heatmap of WER by language×model): one-hue blue ramp,
  light = low WER... **no — light = good is wrong for error rates.** WER
  heatmaps use the *reversed* framing explicitly labeled ("darker = more
  errors"), keeping light→dark = small→large magnitude. Never a rainbow.
- *Diverging* (Δ WER vs a baseline model): blue ↔ red with warm-gray
  midpoint `#f0efec`/`#383835`. Blue = better than baseline, red = worse.
- *Status* (CLI + dashboard states): good `#0ca30c`, warning `#fab219`,
  serious `#ec835a`, critical `#d03b3b` — reserved; never used as series
  colors; always paired with icon or label.
- Languages are **not color-coded** — they are structural (rows, columns,
  small-multiple panels). Two competing categorical mappings in one chart
  guarantees a rainbow; models own color, languages own space.

## 5. Chart forms (what data gets what chart)

| Data | Form | Why |
|---|---|---|
| Model ranking (per language/dataset) | Horizontal bars, sorted ascending WER, direct value labels at bar ends | Ranked magnitude with long model names → horizontal; sorted = the ranking *is* the geometry |
| WER across languages per model | Grouped horizontal bars per language panel (small multiples), models in fixed color | Comparison within language first (the product question), model identity via global colors |
| Strata breakdown (clean/moderate/noisy etc.) | Dot plot: one row per model, one dot per stratum bucket connected by a hairline | Shows the *spread* (robustness) at a glance; bars would bury the deltas |
| Error category distribution | Horizontal stacked bar per model (100%), ≤6 visible categories + "other" rollup, 2px surface gaps between segments | Composition question; categories ranked by global frequency, stable order across models |
| Latency (p50/p95) & RTF | Dot-and-interval plot (p50 dot, whisker to p95), log x when spread >10× | Two related quantiles ≠ two bars; interval reads as "tail risk" |
| Headline (best model per language) | Stat tile: hero number (WER), model name, delta vs runner-up | The single most-asked question deserves a non-chart |

Universal mark rules: one axis only (never dual-scale); y-axis starts at 0
for bars; hairline grid behind marks; legends present for ≥2 series plus
selective direct labels; every chart has an accessible table view toggle;
tooltips on hover with full-precision values.

## 6. Surface mapping

- **Dashboard (Phase 3):** tokens as CSS custom properties, `data-theme`
  attribute switch, Tailwind config generated from this file's values.
- **PDF report:** same tokens as ReportLab constants (module
  `report/styles.py`, generated values commented with token names). Layout:
  A4, 48pt margins, cover block (title, run id, date, seed), then sections
  mirroring dashboard order: rankings → per-language → strata → errors →
  appendix (worst samples). Charts drawn with the same forms/colors as §5
  (matplotlib with token styles, embedded as vector PDF).
- **CLI (rich):** cyan→`blue-450`, table headers `ink-primary` bold, dims
  `ink-muted`, success/warn/error = status palette. Already close; will be
  formalized as a rich `Theme` when the PDF lands.
- **README:** badges + one hero screenshot per theme; tables use the same
  1-decimal WER convention.

## 7. Explicitly rejected

- **Rainbow/auto-cycled chart colors** (chart-library defaults): breaks
  entity permanence and CVD safety.
- **Dual-axis charts** for WER+latency: the #1 misleading-chart pattern;
  we use two aligned panels instead.
- **Dark-mode by CSS `filter: invert()`** or automatic flips: data colors
  must be re-stepped and re-validated per surface.
- **A serif or display face:** this is an instrument, not a magazine.
- **Radar charts** for model comparison (tempting for multi-language
  scores): area distorts perception, axis order is arbitrary.
