# DESIGN.md — Ensemble UI

The visual source of truth for the UI overhaul (Sessions 3 and 4). Read it before touching any frontend file.

Mockups: https://claude.ai/artifact/QUSDSEGGZcLJfSPbtVZt2R. Build these artboards; ignore the four exploration boards in the top two rows.

| Artboard | Screen |
| --- | --- |
| Chosen | Step 2b · Reduce dimensions |
| Explore (hard screen) | Step 2 · EDA |
| Results · classifier (hard screen) | Step 5 · Results |
| Compare (hard screen) | Step 7 · Compare |
| Home · chosen (title page) | Start screen |
| Credits (linked from Home) | New Credits page |

Upload, Model selection, Training and Predict have no mockup. Build them from the frame, components and rules below, so they look like siblings of the mocked screens.

## 1. Principles

1. **The TV is the target.** Design for a fixed 1920×1080 CSS viewport, viewed from 2–4 m on a 55-inch TV. Every screen fits with no page scroll.
2. **Every fact appears once.** Never repeat the step, the dataset name, a count or a number in a second place on the same screen. Removing a repeat must never make the remaining copy smaller or harder to read.
3. **Essential numbers are big.** Show the screen's key numbers (components, variance kept, the four scores) large, in the serif, with lining tabular figures. Size alone makes them stand out. Use no highlighter bands and no coloured backgrounds behind numbers.
4. **The look is a lab notebook.** Warm paper, near-black ink, serif headings, "Fig. n — takeaway" figure titles, hairline rules, and a margin column of notes.
5. **Show, never recommend.** Use no "recommended", "best", "winner" or star wording, and never sort by score. Compare keeps the user's selection order.

## 2. Fonts

Install them locally, because the demo may run without Wi-Fi. Use @fontsource packages, never the Google Fonts CDN.

```
npm i @fontsource/newsreader @fontsource/ibm-plex-sans @fontsource/ibm-plex-mono
npm rm @fontsource/inter @fontsource/jetbrains-mono
```

| Role | Font | Weights |
| --- | --- | --- |
| `--font-serif`: brand, h1, figure titles, big numbers, selected tab | Newsreader | 500, 600 |
| `--font-sans`: UI and body text | IBM Plex Sans | 400, 500, 600, 400 italic |
| `--font-mono`: data values, column names, small labels, axis ticks | IBM Plex Mono | 400, 500 |

Give every number set in the serif `font-variant-numeric: lining-nums tabular-nums`. Newsreader's default old-style figures look small at a distance.

In inline styles, write font names without quotes (`font-family: IBM Plex Mono, monospace`), or use the CSS variables. Quotes inside a single-quoted style attribute break it silently.

## 3. Colour tokens

Replace the current `@theme` values in `src/index.css`. Keep the existing token names wherever they exist, so components don't need renaming.

| Token | Value | Use |
| --- | --- | --- |
| `--color-ground` | `#FAF7F2` | Page background (paper) |
| `--color-surface` | `#FAF7F2` | Same as ground. There are no card surfaces. |
| `--color-surface-alt` | `#F1EADC` | Selected row, drop zone |
| `--color-ink` | `#1F1D1A` | Text, primary button, current step |
| `--color-muted` | `#5F594F` | Secondary text, axis ticks (passes 4.5:1 on paper) |
| `--color-rule` | `#D9D2C5` | Hairlines, gridlines |
| `--color-accent` (new) | `#8A5A12` | Ochre: step numeral, chart line, button underline, target tag |
| `--color-accent-soft` (new) | `#E2CDA8` | Default bars in single-series charts |
| `--color-signal` | `#8A5A12` | Was blue; now the accent |
| `--color-type-classifier` | `#2F5D50` | Deep green |
| `--color-type-cluster` | `#8C3B2E` | Brick |
| `--color-type-regress` | `#5E6A1F` | Olive |
| `--color-type-reduce` | `#8A5A12` | Ochre (the PCA step) |
| `--color-data-1` … `-6` | `#1F1D1A`, `#8A5A12`, `#4F6F52`, `#9C9184`, `#8C3B2E`, `#5E6A1F` | Categorical, in selection order. Always pair each with a marker shape. |
| Confusion-matrix ramp | `#F3EADA` → `#B98A44` → `#8A5A12` | Low to high. Text is ink on light cells and paper on dark ones. |

Delete the `--color-navy-*` and `--color-orange-*` scales and `--color-data-7` … `-10`, once nothing references them.

The PDF report draws from the same tokens, so it inherits the no-blue rule automatically.

## 4. Banned

Each item is something you can check:

- No purple, violet or indigo anywhere: no hue between 250° and 320°.
- No blue anywhere (the PDF report reuses these colours). The one exception is the PES University logo, shown exactly as supplied (§6).
- No gradients: no `bg-gradient-*`, no `linear-gradient`/`radial-gradient`, no gradient text.
- No `shadow-*` and no `backdrop-blur`. The only shadow allowed is the primary button's inset underline.
- No border radius above 2px. Use `rounded-none` everywhere; buttons are square.
- No Inter, Roboto or `system-ui` as a visible font.
- No sparkle or magic-wand icons, and no emoji.
- No text below 24px at 1920×1080, and no font weight below 400.
- No small orange "eyebrow" line above titles that restates the step or dataset.
- No highlighter bands behind text or numbers.
- No ranking, sorting by score, or winner styling.

## 5. Type scale (px at 1920×1080)

| Element | Size | Font |
| --- | --- | --- |
| Brand "Ensemble" | 32, weight 600 | Serif |
| Dataset name next to the brand | 24 | Mono, muted |
| Step counter numeral | 72, weight 600 | Serif, accent |
| Step counter words ("Step", "of 7") | 28 | Sans |
| Step bar labels | 26 (the 2b cell is 24, italic) | Sans |
| h1 | 56–68, weight 600 | Serif |
| Figure title ("Fig. 2 — …") | 30, weight 500 | Serif |
| Body and margin notes | 28 | Sans |
| Captions, metadata, axis ticks | 24 | Sans or mono, muted |
| Hero numbers (Reduce: 30 → 10, 95.2%) | 104–128, weight 500 | Serif, no wrap |
| Metric values (Results) | 96, weight 500 | Serif |
| Stat values (EDA) | 40, weight 500 | Mono |
| Buttons | 28 (primary weight 600) | Sans |

## 6. The screen frame (every step screen)

```
┌ padding 48 72 52 ───────────────────────────────────────────────┐
│ Ensemble · breast_cancer.csv                   Step 5 of 7      │  header
│ [1 · Upload][2 · Explore][2b · Reduce][3 · Model]…[7 · Compare] │  step bar
│                                                                 │
│  main content (flex: 1)                 │ margin column         │  main
│                                         │ 380–480 px            │
│─────────────────────────────────────────────────────────────────│
│ ← Back to Training                [Secondary] [Primary →]       │  action bar
└─────────────────────────────────────────────────────────────────┘
```

- **Root:** `h-dvh` flex column, `gap: 28px`, paper background, and no page scroll ever.
- **Header:** on the left, the PES logo, then a 1px × 48px rule, then the brand and the dataset file name (the only place the dataset name appears). The step counter on the right reads "Step N of 7"; on 2b it reads "Step 2b · optional".
- **Step bar:** an 8-cell grid, `1fr 1fr 0.8fr 1fr 1fr 1fr 1fr 1fr`, with a 1px rule on top and a 3px ink rule below. The current cell has an ink fill with paper text, weight 600. Done steps are ink and future steps are muted. The 2b cell is italic and only appears in the bar when the profile's `pca_offered` is true; otherwise the grid has 7 cells.
- **Main:** content on the left. The margin column on the right has a 1px rule on its left edge and 40px left padding, and its blocks are separated by hairlines with 22px between them.
- **Action bar:** a 1px rule on top. The Back link sits on the left (28px, ink, no underline). Buttons sit on the right: secondary first, primary last.
- **Scrolling:** a screen has at most one scroll region, inside a panel. Explore's column list is the only one in the mockups.

### The PES logo

- **File:** `frontend/public/assets/pes-logo-horizontal.jpg`. It's the horizontal lockup: the compass plus "PES UNIVERSITY", on a white background.
- **Never recolour, crop or redraw it.** Show it with `mix-blend-mode: multiply` so its white background disappears into the paper colour. This only drops the white; the logo's own colours are untouched.
- **Sizes:**
  - Step-screen header: 76px tall (152px wide box, `object-fit: contain`).
  - Start screen: 150px tall, above the course line.
  - Credits: 100px tall, top right.
- **Old logo:** the current `logo.png` (stacked, with the "Celebrating 50 Years" banner) stays in the repo but is no longer used. Remove `rounded-panel` from `Logo.tsx`.

## 7. Components

- **Primary button:** ink background, paper text, 600 weight, 28px, padding 18/32, radius 0, `box-shadow: inset 0 -5px 0 var(--color-accent)`.
- **Secondary button:** transparent, with a 2px ink border and the same size.
- **Tabs (Results model switcher):** the selected tab is the screen's title, in the serif at 40/600 with a 4px ink underline. Other tabs are sans 30/400 and muted. The row has a 1px rule underneath. There is no separate h1 on Results.
- **Figure:** a `ChartFrame` containing the figure title "Fig. n — one-sentence takeaway", the chart, and an optional caption at 24px muted. Number figures in step order.
- **Margin note:** a block of 28px sans text with italics for the lead phrase. Use a `<dl>` (label muted, value mono) for key facts.
- **Column list item (EDA):** a button with the name at 24px and a sparkline on the right. The selected item has the `surface-alt` fill and a 4px ink left border. The target column gets a mono "target" tag in the accent colour.

## 8. Charts (`chartTheme.ts` + `ChartFrame`)

Route every Recharts chart through one theme object.

- **Gridlines:** horizontal only, 1px `rule`. Draw no axis lines and no tick marks.
- **Ticks:** 24px, mono, muted, tabular numerals.
- **Bars:** square ends (no `radius`), single series in `accent-soft`, with the emphasised bars in `accent` or ink.
- **Lines:** 4px `accent`, with dots of radius 7 filled with paper and outlined in `accent`.
- **Reference lines:** dashed `10 8`, 2px ink, labelled at the right end (for example "95%").
- **Confusion matrix:** cells use the ramp in §3, with counts in the serif at 76px. Label the axes "Actual …" and "Predicted …".
- **Compare:** a dot plot, not bars. Rows are metrics, there is one marker per model, and each model has its own colour and shape (circle, square, triangle, diamond). The x-axis may start above zero (0.92 in the mockup), and the margin says so. Show the legend above the plot, with models in selection order.
- **Clusters:** use marker shapes plus `--color-data-*` in order. Never use the model-type colours inside a chart.
- **Animation:** set `isAnimationActive={false}` on every chart, so the live demo is predictable.
- **Legends:** label lines and points directly wherever there's room.

## 9. Screen notes

- **Start (Home):** the title-page layout, with no step bar.
  - The PES logo at 150px tall, then the course line in mono: "Machine Learning (UM25MB653CA2) · Group 16".
  - "Ensemble" in the serif at 168px, the pitch line in the serif at 48px, and one sentence of description.
  - One primary "Start →" button, with a "Credits" text link next to it.
  - On the right, a "Contents" list of the steps.
- **Credits:** a new view, reached only from Home, with a Back link to Home.
  - 16 cards in a 4-column grid: twelve model groups, testing groups 10, 12 and 14, and Group 16 for integration.
  - Each card shows its group number, what the group built, and the member names (comma-separated).
  - Under the h1, one 36px serif line: "Ensemble was built with guidance from **Dr. Gopal Krishna Sharma**, by:" (name semibold ink, rest muted). Never dropped.
  - Layout at 1920×1080 with no scroll: the Back link sits in the header row (no footer); h1 72px.
- **Explore:**
  - The column list (the screen's one scroll region) heads with "31 columns".
  - The centre shows the selected column's name as h1, its histogram as Fig. 2 (bins in `accent-soft`, the middle mass in `accent`), and six stats below it.
  - The margin shows Rows and Type, plus a target-classes split bar.
  - The current app's 9–10px labels must go.
- **Reduce (2b):**
  - The h1 is "Reduce dimensions?" and Fig. 1 shows explained variance with the 95% line.
  - The margin shows "30 → 10" on one line, "features → components", "95.2%" and "of the variance kept", one line on what PCA does, and a small note: "Fitted on all 569 rows; reused for predictions. Method: Group 15's PCA."
  - The buttons are "Keep all features" and "Reduce".
- **Results:**
  - Model tabs instead of stacked panels, one model at a time, with no page scroll.
  - Four metrics in a row, then Fig. 3 (the confusion matrix, or the type-specific chart) and Fig. 4 (feature importance) side by side.
  - The margin shows model type, test split and rows, the PCA note when PCA was applied, and "weighted by class".
  - The buttons are "Download report (PDF)" and "Predict on new data →".
- **Compare:**
  - The h1 states the shared basis ("Same 114 test rows, four models"), then the full-width dot plot, Fig. 5.
  - The margin covers the selection order, the PCA note, "0.01 ≈ one test row", and the axis note.
  - Exact values appear on hover and in the PDF.

## 10. Help ("?")

The mockups for this are the artboards "Results · classifier" and "Results · help open (Recall)". The texts are in `HELP_TEXT.md`.

- **The button:** quiet until used. It's a bare "?" in the serif at 26px, colour `#8E857A` (3.4:1 on paper), with no border, set 6px after the label it explains, and a 32×32 hit area. Its hover and active state is a solid ink square with the "?" in paper colour. Use a real `<button>` with `aria-label="What is this?"`. It must never compete with the numbers.
- **Where it goes:** on Results, next to metric labels, figure titles and "Test split". On Model selection, one per model card, opening that model's explainer (title, built by, text, and the reason when the model is unavailable).
- **The panel:** it opens over the margin column, never as a small hover tooltip (unreadable on the TV). Style: `surface-alt` background, a 3px ink left border, and padding 28/36. It shows the title in the serif at 44, a "Close · Esc" button, the text at 28px, an *In this run* line with this run's numbers after a hairline, and an optional 24px muted footnote. Only one panel is open at a time.
- **Keys:** Esc closes the panel. Pressing "?" opens help for the whole screen (`screen_results`), so you can show it during the demo without hunting for a button.
- **Scope for the demo:** Results (every metric and chart key) and Model selection (every model key), as listed in HELP_TEXT.md. Other screens can follow later.

## 11. Present mode

- Run the demo in browser fullscreen (F11) at a 1920×1080 CSS viewport. A 4K screen at 200% scaling gives the same viewport.
- Optional: scale the root font with `html { font-size: calc(100vh / 67.5) }`, so 1rem = 16px at 1080p and the layout scales on other screens.
- Check every screen from the back of the room on the real TV, during Tuesday's rehearsal.
