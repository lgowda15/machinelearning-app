import { Bar, BarChart, Cell, LabelList, Tooltip, XAxis, YAxis } from "recharts";
import { ChartFrame } from "./ChartFrame";
import { ANIMATION, AXIS_BARE, BAR, CURSOR_BAND, TOOLTIP_STYLE, axisTick } from "./chartTheme";

interface FeatureImportanceChartProps {
  featureImportance: Record<string, number>;
  /** How many features to show (the largest). */
  limit?: number;
  /** How many of those get the emphasis colour (ink); the rest `accent-soft`. */
  emphasised?: number;
  className?: string;
  // Set together only for the PDF report's off-screen capture -- see ChartFrame.
  width?: number;
  height?: number;
  isAnimationActive?: boolean;
}

/** Feature importance as horizontal bars, largest first. Sorted within one
 * model's own output, so it is not a ranking of models. */
export function FeatureImportanceChart({
  featureImportance,
  limit = 10,
  emphasised = 3,
  className = "h-[400px]",
  width,
  height,
}: FeatureImportanceChartProps) {
  const compact = width !== undefined;
  const data = Object.entries(featureImportance)
    .sort(([, a], [, b]) => b - a)
    .slice(0, limit)
    .map(([feature, importance]) => ({ feature, importance }));
  const tick = axisTick(compact);

  return (
    <ChartFrame
      className={className}
      width={width}
      height={height}
      label={`Feature importance, largest first: ${data.map((d) => `${d.feature} ${d.importance.toFixed(2)}`).join(", ")}`}
    >
      <BarChart data={data} layout="vertical" margin={{ top: 0, right: compact ? 40 : 80, left: 0, bottom: 0 }}>
        <XAxis type="number" hide />
        <YAxis
          type="category"
          dataKey="feature"
          tick={tick}
          width={compact ? 90 : 160}
          interval={0}
          tickFormatter={(v: string) => (!compact && v.length > 10 ? `${v.slice(0, 9)}…` : v)}
          {...AXIS_BARE}
        />
        <Tooltip {...TOOLTIP_STYLE} cursor={CURSOR_BAND} formatter={(v) => Number(v).toFixed(3)} />
        <Bar dataKey="importance" barSize={compact ? 10 : 18} isAnimationActive={ANIMATION}>
          {data.map((d, i) => (
            <Cell key={d.feature} fill={i < emphasised ? BAR.strong : BAR.fill} />
          ))}
          <LabelList
            dataKey="importance"
            position="right"
            offset={10}
            formatter={(v) => Number(v).toFixed(2)}
            style={tick}
          />
        </Bar>
      </BarChart>
    </ChartFrame>
  );
}
