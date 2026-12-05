import { Bar, CartesianGrid, ComposedChart, Line, ReferenceLine, Tooltip, XAxis, YAxis } from "recharts";
import { ChartFrame } from "./ChartFrame";
import { AXIS_TICK, TOOLTIP_STYLE } from "./chartTheme";

interface CumulativeVarianceChartProps {
  explainedVarianceRatio: number[];
  cumulativeExplainedVariance: number[];
}

const TARGET = 0.95;

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

/** Per-component explained variance (bars), cumulative total (line) and the
 * 95% target (dashed). Fills its parent's height. */
export function CumulativeVarianceChart({
  explainedVarianceRatio,
  cumulativeExplainedVariance,
}: CumulativeVarianceChartProps) {
  const data = explainedVarianceRatio.map((ratio, i) => ({
    label: `PC${i + 1}`,
    ratio,
    cumulative: cumulativeExplainedVariance[i],
  }));
  const total = cumulativeExplainedVariance[cumulativeExplainedVariance.length - 1];

  return (
    <figure className="flex h-full min-h-0 flex-col">
      <div className="min-h-0 flex-1">
        <ChartFrame className="h-full">
          <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="var(--color-rule)" vertical={false} />
            <XAxis dataKey="label" tick={AXIS_TICK} />
            <YAxis
              tick={AXIS_TICK}
              width={44}
              domain={[0, 1]}
              tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
            />
            <Tooltip {...TOOLTIP_STYLE} formatter={(v) => percent(Number(v))} />
            <ReferenceLine y={TARGET} stroke="var(--color-muted)" strokeDasharray="6 4" />
            <Bar dataKey="ratio" name="Per component" fill="var(--color-type-reduce)" radius={0} />
            <Line dataKey="cumulative" name="Cumulative" stroke="var(--color-ink)" strokeWidth={2} />
          </ComposedChart>
        </ChartFrame>
      </div>
      <figcaption className="mt-1 shrink-0 font-mono text-xs text-muted">
        Bars: variance per component · Line: cumulative ({percent(total)} at PC{data.length}) · Dashed: 95%
      </figcaption>
    </figure>
  );
}
