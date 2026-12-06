import { CartesianGrid, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { ChartFrame } from "./ChartFrame";
import { ANIMATION, AXIS_BARE, GRID_BOTH, TOOLTIP_STYLE, axisTick, dataColorForIndex, markerShapeForCluster } from "./chartTheme";

interface ClusterScatterChartProps {
  points: number[][]; // [x, y] per test sample -- app.core.metrics._cluster_scatter_points
  labels: number[]; // predicted cluster id per sample; -1 is noise (never relabelled, CLAUDE.md)
  className?: string;
  // Set together only for the PDF report's off-screen capture -- see ChartFrame.
  width?: number;
  height?: number;
  isAnimationActive?: boolean;
}

const NOISE_LABEL = -1;

/** Clusters as marker shapes plus `--color-data-*` in order; noise (-1) is a
 * cross in the last data colour. Model-type colours are never used inside a
 * chart. A direct key sits above the plot. */
export function ClusterScatterChart({ points, labels, className = "h-[360px]", width, height }: ClusterScatterChartProps) {
  const tick = axisTick(width !== undefined);
  const byLabel = new Map<number, { x: number; y: number }[]>();
  points.forEach((point, i) => {
    const label = labels[i];
    const series = byLabel.get(label) ?? [];
    series.push({ x: point[0], y: point[1] });
    byLabel.set(label, series);
  });

  const clusterIds = [...byLabel.keys()].filter((id) => id !== NOISE_LABEL).sort((a, b) => a - b);
  const noisePoints = byLabel.get(NOISE_LABEL);

  return (
    <ChartFrame
      className={className}
      width={width}
      height={height}
      label={`${clusterIds.length} clusters and ${noisePoints?.length ?? 0} noise points`}
    >
      <ScatterChart margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        <CartesianGrid {...GRID_BOTH} />
        <XAxis type="number" dataKey="x" name="Component 1" tick={tick} {...AXIS_BARE} />
        <YAxis type="number" dataKey="y" name="Component 2" tick={tick} width={width !== undefined ? 40 : 84} {...AXIS_BARE} />
        <Tooltip {...TOOLTIP_STYLE} cursor={{ strokeDasharray: "3 3", stroke: "var(--color-rule)" }} />
        {clusterIds.map((clusterId, index) => (
          <Scatter
            key={clusterId}
            name={`cluster ${clusterId}`}
            data={byLabel.get(clusterId)}
            fill={dataColorForIndex(index)}
            shape={markerShapeForCluster(index)}
            isAnimationActive={ANIMATION}
          />
        ))}
        {noisePoints && (
          <Scatter
            name="noise"
            data={noisePoints}
            fill="var(--color-data-5)"
            shape="cross"
            isAnimationActive={ANIMATION}
          />
        )}
      </ScatterChart>
    </ChartFrame>
  );
}

/** A one-line text alternative / caption for the scatter. */
export function clusterCaption(labels: number[]): string {
  const ids = new Set(labels.filter((l) => l !== NOISE_LABEL));
  const noise = labels.filter((l) => l === NOISE_LABEL).length;
  return `${ids.size} cluster${ids.size === 1 ? "" : "s"} · ${noise} noise point${noise === 1 ? "" : "s"}`;
}
