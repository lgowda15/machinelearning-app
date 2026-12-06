/**
 * The one chart theme (DESIGN.md SS8). Every Recharts chart takes its ticks,
 * grid, tooltip, bar/line/reference styling and animation setting from here,
 * so no chart restyles itself.
 */

/** Axis ticks: 24px mono, muted. Off-screen PDF captures (a few hundred px
 * wide) use a small size instead -- 24px would swamp them. */
export const AXIS_TICK = { fontSize: 24, fontFamily: "var(--font-mono)", fill: "var(--color-muted)" };
export const AXIS_TICK_COMPACT = { fontSize: 10, fontFamily: "var(--font-mono)", fill: "var(--color-muted)" };
export const axisTick = (compact: boolean) => (compact ? AXIS_TICK_COMPACT : AXIS_TICK);

/** No axis lines and no tick marks; gridlines carry the scale. */
export const AXIS_BARE = { axisLine: false, tickLine: false } as const;

/** Horizontal 1px `rule` gridlines only. */
export const GRID = { stroke: "var(--color-rule)", strokeWidth: 1, vertical: false } as const;
export const GRID_BOTH = { stroke: "var(--color-rule)", strokeWidth: 1 } as const;

/** Every chart is static, so the live demo is predictable. */
export const ANIMATION = false;

export const TOOLTIP_STYLE = {
  contentStyle: {
    background: "var(--color-ground)",
    border: "1px solid var(--color-ink)",
    borderRadius: 0,
    boxShadow: "none",
    fontFamily: "var(--font-mono)",
    fontSize: 24,
    color: "var(--color-ink)",
    padding: "10px 14px",
  },
  labelStyle: { color: "var(--color-muted)", fontSize: 24 },
  itemStyle: { color: "var(--color-ink)", fontSize: 24 },
};

export const CURSOR_BAND = { fill: "var(--color-surface-alt)", opacity: 0.8 };

/** Single-series bars use `accent-soft`; emphasised bars `accent` or ink. */
export const BAR = { fill: "var(--color-accent-soft)", emphasis: "var(--color-accent)", strong: "var(--color-ink)" };

/** Lines: 4px accent, dots r7 filled with paper and outlined in accent. */
export const LINE = {
  stroke: "var(--color-accent)",
  strokeWidth: 4,
  dot: { r: 7, fill: "var(--color-ground)", stroke: "var(--color-accent)", strokeWidth: 3 },
};

/** Reference lines: dashed 10 8, 2px ink, labelled at the right end. */
export const REFERENCE_LINE = { stroke: "var(--color-ink)", strokeWidth: 2, strokeDasharray: "10 8" };

/** Marker shapes for categorical series, in order. Always paired with the
 * `--color-data-*` colour of the same index (never model-type colours). */
export const MARKER_SHAPES = ["circle", "square", "triangle", "diamond", "cross", "star"] as const;
export type MarkerShape = (typeof MARKER_SHAPES)[number];

export function markerShapeForCluster(clusterId: number): MarkerShape {
  return MARKER_SHAPES[clusterId % MARKER_SHAPES.length];
}

/** --color-data-1 .. -6 (index.css), the ordered categorical scale. Assign by
 * selection order, never re-sorted by value. */
export const DATA_COLORS = [
  "var(--color-data-1)",
  "var(--color-data-2)",
  "var(--color-data-3)",
  "var(--color-data-4)",
  "var(--color-data-5)",
  "var(--color-data-6)",
] as const;

export function dataColorForIndex(index: number): string {
  return DATA_COLORS[index % DATA_COLORS.length];
}

/** Confusion-matrix ramp (DESIGN.md SS3): #F3EADA -> #B98A44 -> #8A5A12. */
const RAMP: [number, number, number][] = [
  [0xf3, 0xea, 0xda],
  [0xb9, 0x8a, 0x44],
  [0x8a, 0x5a, 0x12],
];

export function rampColor(t: number): string {
  const x = Math.min(1, Math.max(0, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  const f = x - i;
  const c = RAMP[i].map((v, k) => Math.round(v + (RAMP[i + 1][k] - v) * f));
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
}
