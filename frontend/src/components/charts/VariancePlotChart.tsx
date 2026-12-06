import { Bar, BarChart, CartesianGrid, Tooltip, XAxis, YAxis } from "recharts";
import { ChartFrame } from "./ChartFrame";
import { ANIMATION, AXIS_BARE, BAR, CURSOR_BAND, GRID, TOOLTIP_STYLE, axisTick } from "./chartTheme";

interface VariancePlotChartProps {
  explainedVarianceRatio: (number | null)[];
  className?: string;
  // Set together only for the PDF report's off-screen capture -- see ChartFrame.
  width?: number;
  height?: number;
  isAnimationActive?: boolean;
}

/** A dimensionality reducer's explained variance per component. */
export function VariancePlotChart({
  explainedVarianceRatio,
  className = "h-[400px]",
  width,
  height,
}: VariancePlotChartProps) {
  const tick = axisTick(width !== undefined);
  const data = explainedVarianceRatio.map((ratio, i) => ({ label: `PC${i + 1}`, ratio }));
  const definedTotal = explainedVarianceRatio
    .filter((r): r is number => r !== null)
    .reduce((sum, r) => sum + r, 0);

  return (
    <ChartFrame
      className={className}
      width={width}
      height={height}
      label={`Explained variance per component; ${definedTotal.toFixed(4)} in total`}
    >
      <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
        <CartesianGrid {...GRID} />
        <XAxis dataKey="label" tick={tick} {...AXIS_BARE} />
        <YAxis tick={tick} width={width !== undefined ? 40 : 84} {...AXIS_BARE} />
        <Tooltip {...TOOLTIP_STYLE} cursor={CURSOR_BAND} />
        <Bar dataKey="ratio" fill={BAR.fill} isAnimationActive={ANIMATION} />
      </BarChart>
    </ChartFrame>
  );
}

/** Text alternative for a reducer's variance plot. */
export function varianceCaption(ratios: (number | null)[]): string {
  const total = ratios.filter((r): r is number => r !== null).reduce((sum, r) => sum + r, 0);
  const undefinedNote = ratios.some((r) => r === null) ? " (some components undefined: zero-variance test split)" : "";
  return `${total.toFixed(4)} cumulative variance explained${undefinedNote}`;
}
