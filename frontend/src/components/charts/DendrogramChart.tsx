import type { LinkageMatrix } from "../../types/visualizationData";
import { AXIS_TICK_COMPACT } from "./chartTheme";

interface DendrogramChartProps {
  linkageMatrix: LinkageMatrix;
  // Set together only for the PDF report's off-screen capture (see ChartFrame):
  // a fixed-size, self-contained <svg>. On screen the chart fills its figure.
  width?: number;
  height?: number;
}

/** Above this many leaves, per-leaf tick labels would overlap into
 * illegibility, so they're dropped in favour of the sample-count caption. */
const MAX_LABELLED_LEAVES = 20;
const Y_FRACTIONS = [0, 0.25, 0.5, 0.75, 1];

/** Screen 5's model-specific visual for group_09's Hierarchical Clustering
 * (CLAUDE.md "Known gap", DATA_FLOW_GUIDE.md §5.3). Not one of Recharts'
 * chart types, so this draws the classic elbow-connector dendrogram
 * directly in SVG from the raw linkage matrix -- SciPy's own output
 * contract (see types/visualizationData.ts), one row per merge:
 * `[idx1, idx2, distance, sample_count]`. Clusterer teal
 * (--type-cluster), per frontend.md's model-type colour coding.
 */
export function DendrogramChart({ linkageMatrix, width, height }: DendrogramChartProps) {
  const nLeaves = linkageMatrix.length + 1;
  const maxDistance = Math.max(...linkageMatrix.map((row) => row[2]), 0) || 1;
  const color = "var(--color-ink)";

  // Leaf x-order: recurse through the merge tree so sibling subtrees never
  // cross, the standard dendrogram leaf-ordering rule. Memoized since a
  // node deep in the tree is revisited once per ancestor merge otherwise.
  const orderCache = new Map<number, number[]>();
  function leafOrder(nodeId: number): number[] {
    if (nodeId < nLeaves) return [nodeId];
    const cached = orderCache.get(nodeId);
    if (cached) return cached;
    const row = linkageMatrix[nodeId - nLeaves];
    const order = [...leafOrder(row[0]), ...leafOrder(row[1])];
    orderCache.set(nodeId, order);
    return order;
  }
  const rootId = nLeaves + linkageMatrix.length - 1;
  const order = leafOrder(rootId);
  const leafX = new Map(order.map((leafId, slot) => [leafId, slot]));

  // x of every node (leaf or merge), bottom-up; height of every node,
  // leaves at 0, merges at their linkage distance.
  const x = new Map<number, number>(leafX);
  const height_ = new Map<number, number>(order.map((leafId) => [leafId, 0]));
  linkageMatrix.forEach((row, i) => {
    const nodeId = nLeaves + i;
    const [left, right, distance] = row;
    x.set(nodeId, (x.get(left)! + x.get(right)!) / 2);
    height_.set(nodeId, distance);
  });

  const showLeafTicks = nLeaves <= MAX_LABELLED_LEAVES;
  // Everything is laid out in the unit square: x spreads the leaves across the
  // plot, y is the linkage distance with the root at the top.
  const slots = Math.max(nLeaves - 1, 1);
  const nx = (nodeId: number) => x.get(nodeId)! / slots;
  const ny = (nodeId: number) => 1 - height_.get(nodeId)! / maxDistance;
  const label = `Dendrogram of ${nLeaves} samples`;
  const caption = (
    <p className="m-0 mt-2 shrink-0 text-[24px] leading-snug text-muted">
      {nLeaves} samples, {linkageMatrix.length} merges, max distance {maxDistance.toFixed(3)}
      {!showLeafTicks && " (leaf labels omitted above 20 samples)"}.
    </p>
  );

  // PDF capture: a fixed-size svg that carries its own labels.
  if (width !== undefined && height !== undefined) {
    const m = { top: 8, right: 8, bottom: showLeafTicks ? 22 : 8, left: 44 };
    const pw = width - m.left - m.right;
    const ph = height - m.top - m.bottom;
    return (
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
        {Y_FRACTIONS.map((f) => (
          <g key={f}>
            <line x1={m.left} x2={m.left + pw} y1={m.top + (1 - f) * ph} y2={m.top + (1 - f) * ph} stroke="var(--color-rule)" />
            <text
              x={m.left - 4}
              y={m.top + (1 - f) * ph}
              textAnchor="end"
              dominantBaseline="middle"
              fontFamily={AXIS_TICK_COMPACT.fontFamily}
              fontSize={AXIS_TICK_COMPACT.fontSize}
              fill={AXIS_TICK_COMPACT.fill}
            >
              {(f * maxDistance).toFixed(1)}
            </text>
          </g>
        ))}
        <g stroke={color} strokeWidth={1} fill="none">
          {linkageMatrix.map((row, i) => {
            const nodeId = nLeaves + i;
            const [left, right] = row;
            const px = (id: number) => m.left + nx(id) * pw;
            const py = (id: number) => m.top + ny(id) * ph;
            return (
              <path key={nodeId} d={`M${px(left)},${py(left)}V${py(nodeId)}H${px(right)}V${py(right)}`} />
            );
          })}
        </g>
        {showLeafTicks &&
          order.map((leafId) => (
            <text
              key={leafId}
              x={m.left + nx(leafId) * pw}
              y={height - 6}
              textAnchor="middle"
              fontFamily={AXIS_TICK_COMPACT.fontFamily}
              fontSize={AXIS_TICK_COMPACT.fontSize}
              fill={AXIS_TICK_COMPACT.fill}
            >
              {leafId}
            </text>
          ))}
      </svg>
    );
  }

  // On screen: the plot fills the figure; the y labels are HTML so they stay
  // 24px whatever the plot is stretched to, and leaf labels sit under it.
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex min-h-0 flex-1 border border-rule">
        <div className="relative my-4 w-[88px] shrink-0">
          {Y_FRACTIONS.map((f) => (
            <span
              key={f}
              className="absolute right-3 font-mono text-[24px] leading-none text-muted"
              style={{ top: `${(1 - f) * 100}%`, transform: "translateY(-50%)" }}
            >
              {(f * maxDistance).toFixed(1)}
            </span>
          ))}
        </div>
        <div className={`relative my-4 mr-4 min-w-0 flex-1 ${showLeafTicks ? "mb-11" : ""}`}>
          <svg
            className="absolute inset-0 h-full w-full overflow-visible"
            viewBox="0 0 1 1"
            preserveAspectRatio="none"
            role="img"
            aria-label={label}
          >
            {Y_FRACTIONS.map((f) => (
              <line key={f} x1={0} x2={1} y1={1 - f} y2={1 - f} stroke="var(--color-rule)" strokeWidth={1} vectorEffect="non-scaling-stroke" />
            ))}
            <g stroke={color} strokeWidth={2} fill="none">
              {linkageMatrix.map((row, i) => {
                const nodeId = nLeaves + i;
                const [left, right] = row;
                const top = ny(nodeId);
                return (
                  <path
                    key={nodeId}
                    vectorEffect="non-scaling-stroke"
                    d={`M${nx(left)},${ny(left)}V${top}H${nx(right)}V${ny(right)}`}
                  />
                );
              })}
            </g>
          </svg>
          {showLeafTicks &&
            order.map((leafId) => (
              <span
                key={leafId}
                className="absolute top-full mt-1.5 font-mono text-[24px] leading-none text-muted"
                style={{ left: `${nx(leafId) * 100}%`, transform: "translateX(-50%)" }}
              >
                {leafId}
              </span>
            ))}
        </div>
      </div>
      {caption}
    </div>
  );
}
