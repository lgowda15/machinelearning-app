import { Bar, CartesianGrid, ComposedChart, Line, ReferenceLine, Tooltip, XAxis, YAxis } from "recharts";
import { ChartFrame } from "./ChartFrame";
import { ANIMATION, AXIS_BARE, AXIS_TICK, BAR, CURSOR_BAND, GRID, LINE, REFERENCE_LINE, TOOLTIP_STYLE } from "./chartTheme";

interface CumulativeVarianceChartProps {
  explainedVarianceRatio: number[];
  cumulativeExplainedVariance: number[];
  className?: string;
}

const TARGET = 0.95;

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

/** Per-component explained variance (accent-soft bars), the running total
 * (accent line) and the 95% target (dashed, labelled at the right end). */
export function CumulativeVarianceChart({
  explainedVarianceRatio,
  cumulativeExplainedVariance,
  className = "h-full",
}: CumulativeVarianceChartProps) {
  const data = explainedVarianceRatio.map((ratio, i) => ({
    label: `PC${i + 1}`,
    ratio,
    cumulative: cumulativeExplainedVariance[i],
  }));
  const total = cumulativeExplainedVariance[cumulativeExplainedVariance.length - 1];

  return (
    <ChartFrame
      className={className}
      label={`Explained variance for ${data.length} principal components; cumulative reaches ${percent(total)}`}
    >
      <ComposedChart data={data} margin={{ top: 12, right: 90, left: 0, bottom: 0 }}>
        <CartesianGrid {...GRID} />
        <XAxis dataKey="label" tick={AXIS_TICK} {...AXIS_BARE} />
        <YAxis
          tick={AXIS_TICK}
          width={84}
          domain={[0, 1]}
          ticks={[0, 0.25, 0.5, 0.75, 1]}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
          {...AXIS_BARE}
        />
        <Tooltip {...TOOLTIP_STYLE} cursor={CURSOR_BAND} formatter={(v) => percent(Number(v))} />
        <Bar dataKey="ratio" name="Per component" fill={BAR.fill} barSize={60} isAnimationActive={ANIMATION} />
        <ReferenceLine
          y={TARGET}
          {...REFERENCE_LINE}
          label={{ value: "95%", position: "right", fill: "var(--color-muted)", fontSize: 24, fontFamily: "var(--font-mono)" }}
        />
        <Line
          dataKey="cumulative"
          name="Running total"
          stroke={LINE.stroke}
          strokeWidth={LINE.strokeWidth}
          dot={LINE.dot}
          activeDot={{ ...LINE.dot, r: 9 }}
          isAnimationActive={ANIMATION}
        />
      </ComposedChart>
    </ChartFrame>
  );
}
