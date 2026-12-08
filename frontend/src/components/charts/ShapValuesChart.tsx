import { Bar, BarChart, CartesianGrid, Legend, Tooltip, XAxis, YAxis } from "recharts";
import { ChartFrame } from "./ChartFrame";
import { ANIMATION, AXIS_BARE, CURSOR_BAND, GRID, TOOLTIP_STYLE, axisTick, dataColorForIndex } from "./chartTheme";
import type { ShapValues } from "../../types/visualizationData";

interface ShapValuesChartProps {
  shapValues: ShapValues;
  /** From the same result's `feature_importance` keys, or `metrics.labels`
   * for classes -- `shap_values` itself carries no names (see
   * types/visualizationData.ts), just the raw per-sample arrays. */
  featureNames: string[];
  classLabels: string[];
  /** How many features to show (the largest by mean |SHAP|). */
  limit?: number;
  // Set together only for the PDF report's off-screen capture -- see ChartFrame.
  width?: number;
  height?: number;
  isAnimationActive?: boolean;
  className?: string;
}

/** Screen 5's model-specific visual for group_02 (Random Forest, XGBoost)
 * (CLAUDE.md "Known gap", DATA_FLOW_GUIDE.md §5.3). A per-feature mean
 * absolute SHAP value, the standard SHAP "global importance" bar summary
 * -- distinct from `feature_importance` (impurity-based, one number per
 * feature) which already renders above this via FeatureImportanceChart;
 * this one is model-explanation-based and, for a multiclass model, shows
 * one bar per class per feature rather than collapsing classes away.
 * Classifier accent (--color-type-classifier) throughout, per frontend.md's
 * colour coding -- group_02 ships only classifiers -- with per-class bars distinguished
 * by opacity rather than a new hue, since frontend.md reserves colour
 * assignment for model type, not for series within one model's own chart.
 */
export function ShapValuesChart({
  shapValues,
  featureNames,
  classLabels,
  limit = 8,
  width,
  height,
  className = "min-h-0 flex-1",
}: ShapValuesChartProps) {
  const is3D = Array.isArray(shapValues[0]?.[0]);
  const nFeatures = is3D ? (shapValues as number[][][])[0].length : (shapValues as number[][])[0].length;
  const nClasses = is3D ? (shapValues as number[][][])[0][0].length : 1;
  const nSamples = shapValues.length;

  // Mean |SHAP value| per feature, per class, across every sample.
  const meanAbs: number[][] = Array.from({ length: nFeatures }, () => new Array(nClasses).fill(0));
  for (const sample of shapValues) {
    for (let f = 0; f < nFeatures; f++) {
      if (is3D) {
        const perClass = (sample as number[][])[f];
        for (let c = 0; c < nClasses; c++) meanAbs[f][c] += Math.abs(perClass[c]);
      } else {
        meanAbs[f][0] += Math.abs((sample as number[])[f]);
      }
    }
  }
  for (const row of meanAbs) {
    for (let c = 0; c < nClasses; c++) row[c] /= nSamples;
  }

  const rows = meanAbs
    .map((perClass, f) => {
      const row: Record<string, string | number> = { feature: featureNames[f] ?? `feature_${f}` };
      let total = 0;
      perClass.forEach((value, c) => {
        row[`class_${c}`] = value;
        total += value;
      });
      row.__total = total;
      return row;
    })
    .sort((a, b) => (b.__total as number) - (a.__total as number));

  const topFeature = rows[0];
  const shown = rows.slice(0, limit);
  const tick = axisTick(width !== undefined);

  return (
    <div className="flex h-full min-h-0 flex-col">
      <ChartFrame className={className} width={width} height={height}>
        <BarChart data={shown} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 4 }}>
          <CartesianGrid {...GRID} horizontal={false} vertical />
          <XAxis type="number" tick={tick} {...AXIS_BARE} />
          <YAxis type="category" dataKey="feature" tick={tick} interval={0} width={width !== undefined ? 90 : 160} {...AXIS_BARE} />
          <Tooltip {...TOOLTIP_STYLE} cursor={CURSOR_BAND} />
          {nClasses > 1 && <Legend wrapperStyle={{ fontSize: width !== undefined ? 10 : 24, fontFamily: "var(--font-mono)" }} />}
          {Array.from({ length: nClasses }, (_, c) => (
            <Bar
              key={c}
              dataKey={`class_${c}`}
              name={classLabels[c] ?? `class ${c}`}
              fill={nClasses > 1 ? dataColorForIndex(c) : "var(--color-ink)"}
              isAnimationActive={ANIMATION}
            />
          ))}
        </BarChart>
      </ChartFrame>
      <p className="mt-1 shrink-0 text-[24px] text-muted">
        Mean |SHAP value| across {nSamples} test samples
        {nClasses > 1 ? `, ${nClasses} classes` : ""}. Top feature: {topFeature?.feature as string}
        {rows.length > shown.length ? `; the top ${shown.length} of ${rows.length} are shown` : ""}.
      </p>
    </div>
  );
}
