import { CartesianGrid, ReferenceLine, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { ChartFrame } from "./ChartFrame";
import { ANIMATION, AXIS_BARE, GRID_BOTH, REFERENCE_LINE, TOOLTIP_STYLE, axisTick } from "./chartTheme";

interface PredictedVsActualChartProps {
  yTrue: number[];
  yPred: number[];
  className?: string;
  // Set together only for the PDF report's off-screen capture -- see ChartFrame.
  width?: number;
  height?: number;
  isAnimationActive?: boolean;
}

/** A regressor's predicted-vs-actual scatter; the dashed line marks a
 * perfect prediction (predicted = actual). */
export function PredictedVsActualChart({
  yTrue,
  yPred,
  className = "h-[400px]",
  width,
  height,
}: PredictedVsActualChartProps) {
  const tick = axisTick(width !== undefined);
  const data = yTrue.map((actual, i) => ({ x: actual, y: yPred[i] }));
  const allValues = [...yTrue, ...yPred];
  const min = Math.min(...allValues);
  const max = Math.max(...allValues);

  return (
    <ChartFrame
      className={className}
      width={width}
      height={height}
      label={`Predicted against actual for ${data.length} test samples`}
    >
      <ScatterChart margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        <CartesianGrid {...GRID_BOTH} />
        <XAxis
          type="number"
          dataKey="x"
          name="Actual"
          tick={tick}
          domain={[min, max]}
          tickFormatter={(v: number) => Number(v.toPrecision(3)).toString()}
          {...AXIS_BARE}
        />
        <YAxis
          type="number"
          dataKey="y"
          name="Predicted"
          tick={tick}
          width={width !== undefined ? 40 : 96}
          domain={[min, max]}
          tickFormatter={(v: number) => Number(v.toPrecision(3)).toString()}
          {...AXIS_BARE}
        />
        <Tooltip {...TOOLTIP_STYLE} cursor={{ strokeDasharray: "3 3", stroke: "var(--color-rule)" }} />
        <ReferenceLine
          segment={[
            { x: min, y: min },
            { x: max, y: max },
          ]}
          {...REFERENCE_LINE}
        />
        <Scatter data={data} fill="var(--color-accent)" isAnimationActive={ANIMATION} />
      </ScatterChart>
    </ChartFrame>
  );
}
