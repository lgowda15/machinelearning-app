import { bucketsForColumn } from "../lib/distribution";
import type { components } from "../types/api";

type ColumnSummary = components["schemas"]["ColumnSummary"];

interface SparklineProps {
  column: ColumnSummary;
  color?: string;
}

const HEIGHT = 30;
const BAR_WIDTH = 10;
const GAP = 2;

/** Tiny inline bar sparkline for the Explore column list: the same buckets
 * as the main chart, at a glance, with no axes (mockups/02-explore.html). */
export function Sparkline({ column, color = "var(--color-data-4)" }: SparklineProps) {
  const raw = bucketsForColumn(column);
  // More than eight bins are merged pairwise-ish into eight, so the whole
  // distribution is still shown.
  const buckets =
    raw.length <= 8
      ? raw
      : Array.from({ length: 8 }, (_, i) => ({
          label: "",
          count: raw
            .slice(Math.floor((i * raw.length) / 8), Math.floor(((i + 1) * raw.length) / 8))
            .reduce((a, b) => a + b.count, 0),
        }));
  const barWidth = buckets.length <= 3 ? 18 : BAR_WIDTH;
  const width = Math.max(1, buckets.length * (barWidth + GAP));

  if (buckets.length === 0) {
    return <svg width={width} height={HEIGHT} role="presentation" aria-hidden="true" />;
  }

  const max = Math.max(...buckets.map((b) => b.count), 1);

  return (
    <svg width={width} height={HEIGHT} role="presentation" aria-hidden="true">
      {buckets.map((bucket, i) => {
        const barHeight = Math.max(1, (bucket.count / max) * HEIGHT);
        return (
          <rect key={i} x={1 + i * (barWidth + GAP)} y={HEIGHT - barHeight} width={barWidth} height={barHeight} fill={color} />
        );
      })}
    </svg>
  );
}
