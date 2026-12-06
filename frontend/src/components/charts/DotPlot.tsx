import { useState } from "react";
import { MARKER_SHAPES, dataColorForIndex, type MarkerShape } from "./chartTheme";

export interface DotPlotModel {
  key: string;
  name: string;
}

export interface DotPlotRow {
  metric: string;
  /** One value per model, keyed by model key. */
  values: Record<string, number>;
}

interface DotPlotProps {
  models: DotPlotModel[];
  rows: DotPlotRow[];
  /** Accessible description of the whole plot. */
  label: string;
}

const WIDTH = 1332;
const LABEL_W = 190;
const PLOT_L = LABEL_W + 40;
const PLOT_R = WIDTH - 50;
const R = 13;

/** A marker of the given shape centred on (x, y). */
export function Marker({ shape, x, y, r = R, fill }: { shape: MarkerShape; x: number; y: number; r?: number; fill: string }) {
  switch (shape) {
    case "circle":
      return <circle cx={x} cy={y} r={r} fill={fill} />;
    case "square":
      return <rect x={x - r} y={y - r} width={2 * r} height={2 * r} fill={fill} />;
    case "triangle":
      return <polygon points={`${x},${y - r - 1} ${x + r + 1},${y + r} ${x - r - 1},${y + r}`} fill={fill} />;
    case "diamond":
      return <polygon points={`${x},${y - r - 2} ${x + r + 2},${y} ${x},${y + r + 2} ${x - r - 2},${y}`} fill={fill} />;
    case "cross":
      return (
        <path
          d={`M${x - r},${y} H${x + r} M${x},${y - r} V${y + r}`}
          stroke={fill}
          strokeWidth={6}
          fill="none"
        />
      );
    case "star":
      return <circle cx={x} cy={y} r={r - 3} fill="none" stroke={fill} strokeWidth={5} />;
  }
}

export const shapeForIndex = (i: number): MarkerShape => MARKER_SHAPES[i % MARKER_SHAPES.length];

/** A "nice" axis: a padded domain and 4-5 round ticks inside it. A metric
 * that lives in [0, 1] (every value within it) never gets an axis past 0 or 1. */
export function axisFor(values: number[]): { lo: number; hi: number; ticks: number[] } {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const bounded = min >= 0 && max <= 1;
  const span = max - min || Math.max(Math.abs(max) * 0.1, 0.01);
  const rough = (span * 1.5) / 4;
  const pow = Math.pow(10, Math.floor(Math.log10(rough)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * pow).find((s) => s >= rough) ?? 10 * pow;
  let lo = Math.floor((min - span * 0.2) / step) * step;
  let hi = Math.ceil((max + span * 0.2) / step) * step;
  if (bounded) {
    lo = Math.max(0, lo);
    hi = Math.min(1, hi);
  }
  if (hi - lo < step) hi = lo + step;
  const ticks: number[] = [];
  for (let t = lo; t <= hi + step / 1e6; t += step) ticks.push(Number(t.toPrecision(10)));
  return { lo, hi, ticks };
}

const fmtTick = (v: number) => Number(v.toPrecision(4)).toString();

/**
 * Compare's dot plot (DESIGN.md SS8): one row per metric, one marker per
 * model, each model its own colour and shape. Metrics that all live in [0, 1]
 * (accuracy, precision, ...) share one axis, as in the mockup; as soon as
 * metrics are on different scales (R-squared, MAE, RMSE) every row gets its
 * own axis. Axes need not start at zero. Models stay in the order given.
 * Exact values show on hover and focus.
 */
export function DotPlot({ models, rows, label }: DotPlotProps) {
  const [hover, setHover] = useState<{ model: DotPlotModel; metric: string; value: number; x: number; y: number } | null>(null);

  const allValues = rows.flatMap((r) => models.map((m) => r.values[m.key]));
  const shared = allValues.every((v) => v >= 0 && v <= 1);
  const sharedAxis = shared ? axisFor(allValues) : null;
  const footer = shared ? 46 : 0;
  const rowH = shared ? Math.min(104, Math.floor((470 - footer) / Math.max(rows.length, 1))) : Math.min(104, Math.floor(470 / Math.max(rows.length, 1)));
  const height = rowH * rows.length + footer;

  return (
    <div className="relative" style={{ height }}>
      <svg viewBox={`0 0 ${WIDTH} ${height}`} width="100%" height={height} role="img" aria-label={label} className="block">
        {sharedAxis && (
          <g>
            {sharedAxis.ticks.map((t) => {
              const x = PLOT_L + ((t - sharedAxis.lo) / (sharedAxis.hi - sharedAxis.lo)) * (PLOT_R - PLOT_L);
              return (
                <g key={t}>
                  <line x1={x} x2={x} y1={0} y2={rowH * rows.length} stroke="var(--color-rule)" strokeWidth={1} />
                  <text x={x} y={rowH * rows.length + 34} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={24} fill="var(--color-muted)">
                    {fmtTick(t)}
                  </text>
                </g>
              );
            })}
          </g>
        )}
        {rows.map((row, ri) => {
          const vals = models.map((m) => row.values[m.key]);
          const { lo, hi, ticks } = sharedAxis ?? axisFor(vals);
          const px = (v: number) => PLOT_L + ((v - lo) / (hi - lo)) * (PLOT_R - PLOT_L);
          const lineY = shared ? ri * rowH + rowH / 2 : ri * rowH + rowH * 0.36;
          const tickY = lineY + 30;
          return (
            <g key={row.metric}>
              <text x={0} y={lineY + 8} fontFamily="var(--font-sans)" fontSize={24} fill={shared ? "var(--color-muted)" : "var(--color-ink)"}>
                {row.metric}
              </text>
              <line
                x1={PLOT_L}
                x2={PLOT_R}
                y1={lineY}
                y2={lineY}
                stroke="var(--color-rule)"
                strokeWidth={1}
                strokeDasharray={shared ? "1 5" : undefined}
              />
              {!shared &&
                ticks.map((t) => (
                  <g key={t}>
                    <line x1={px(t)} x2={px(t)} y1={lineY - 8} y2={lineY + 8} stroke="var(--color-rule)" strokeWidth={1} />
                    <text x={px(t)} y={tickY + 8} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={24} fill="var(--color-muted)">
                      {fmtTick(t)}
                    </text>
                  </g>
                ))}
              {models.map((m, mi) => (
                <g
                  key={m.key}
                  tabIndex={0}
                  role="img"
                  aria-label={`${m.name}, ${row.metric} ${row.values[m.key].toFixed(4)}`}
                  onMouseEnter={() => setHover({ model: m, metric: row.metric, value: row.values[m.key], x: px(row.values[m.key]), y: lineY })}
                  onMouseLeave={() => setHover(null)}
                  onFocus={() => setHover({ model: m, metric: row.metric, value: row.values[m.key], x: px(row.values[m.key]), y: lineY })}
                  onBlur={() => setHover(null)}
                  className="outline-none"
                >
                  <Marker shape={shapeForIndex(mi)} x={px(row.values[m.key])} y={lineY} fill={dataColorForIndex(mi)} />
                </g>
              ))}
            </g>
          );
        })}
      </svg>
      {hover && (
        <div
          role="tooltip"
          className="pointer-events-none absolute z-10 border border-ink bg-ground px-3.5 py-2.5 font-mono text-[24px] whitespace-nowrap"
          style={{
            left: `${(hover.x / WIDTH) * 100}%`,
            top: Math.max(0, hover.y - 96),
            transform: hover.x > WIDTH * 0.7 ? "translateX(-100%)" : "translateX(-20%)",
          }}
        >
          <div className="text-muted">{hover.model.name}</div>
          <div>
            {hover.metric} {hover.value.toFixed(4)}
          </div>
        </div>
      )}
    </div>
  );
}
