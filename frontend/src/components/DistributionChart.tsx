import { Bar, BarChart, CartesianGrid, Cell, Tooltip, XAxis, YAxis } from "recharts";
import { ChartFrame } from "./charts/ChartFrame";
import { ANIMATION, AXIS_BARE, BAR, CURSOR_BAND, GRID, TOOLTIP_STYLE, axisTick } from "./charts/chartTheme";
import { bucketsForColumn, middleMass } from "../lib/distribution";
import type { components } from "../types/api";

type ColumnSummary = components["schemas"]["ColumnSummary"];

interface DistributionChartProps {
  column: ColumnSummary;
  // Kept for the PDF report's call signature; bars follow the chart theme.
  targetAccentVar?: string;
  className?: string;
  // Set together only for the PDF report's off-screen capture -- see ChartFrame.
  width?: number;
  height?: number;
  isAnimationActive?: boolean;
}

/** One column's distribution: bins in `accent-soft`, the middle mass in
 * `accent`. Numeric ticks are the lower bin edge. */
export function DistributionChart({ column, className = "h-[378px]", width, height }: DistributionChartProps) {
  const compact = width !== undefined;
  const buckets = bucketsForColumn(column);
  // A date column is a timeline, not a shape: nothing to highlight.
  const highlight = column.role === "date" ? null : middleMass(column);
  const isNumeric = column.distribution.kind === "numeric";
  const tick = axisTick(compact);

  if (buckets.length === 0) return <p className="text-[24px] text-muted">No values to chart.</p>;

  const data = buckets.map((b) => ({
    ...b,
    tick: isNumeric ? b.label.split("–")[0] : b.label,
  }));

  return (
    <ChartFrame
      className={className}
      width={width}
      height={height}
      label={`Histogram of ${column.name}${highlight ? `: ${highlight.title}` : ""}`}
    >
      <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barCategoryGap="6%">
        <CartesianGrid {...GRID} />
        <XAxis
          dataKey="tick"
          tick={tick}
          interval="preserveStartEnd"
          minTickGap={12}
          tickFormatter={(v: string) => (!isNumeric && !compact && v.length > 12 ? `${v.slice(0, 11)}…` : v)}
          {...AXIS_BARE}
        />
        <YAxis tick={tick} allowDecimals={false} width={compact ? 32 : 70} {...AXIS_BARE} />
        <Tooltip
          {...TOOLTIP_STYLE}
          cursor={CURSOR_BAND}
          labelFormatter={(_, payload) => String(payload?.[0]?.payload?.label ?? "")}
          formatter={(v) => [String(v), "count"]}
        />
        <Bar dataKey="count" isAnimationActive={ANIMATION}>
          {data.map((_, i) => (
            <Cell key={i} fill={highlight?.indices.has(i) ? BAR.emphasis : BAR.fill} />
          ))}
        </Bar>
      </BarChart>
    </ChartFrame>
  );
}
