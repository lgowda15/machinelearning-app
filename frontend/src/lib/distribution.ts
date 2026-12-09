import type { components } from "../types/api";

type ColumnSummary = components["schemas"]["ColumnSummary"];

export interface DistributionBucket {
  label: string;
  count: number;
}

/** One decimal for ordinary ranges, more when the bins are narrower than 0.1,
 * so a column spanning 0.2 doesn't label every bin "0.0". */
function edgeDecimals(edges: number[]): number {
  const widths = edges.slice(1).map((e, i) => e - edges[i]).filter((w) => w > 0);
  if (widths.length === 0) return 1;
  const narrowest = Math.min(...widths);
  return Math.min(6, Math.max(1, Math.ceil(-Math.log10(narrowest))));
}

/**
 * Shapes a column's `distribution` (backend histogram/top-N payload,
 * CODING_STANDARDS.md SS7) into chart-ready buckets. Pure and separately
 * tested so the chart component itself stays a thin renderer.
 */
export function bucketsForColumn(column: ColumnSummary): DistributionBucket[] {
  const dist = column.distribution;
  if (dist.kind === "numeric") {
    const decimals = edgeDecimals(dist.bin_edges);
    return dist.counts.map((count, i) => ({
      label: `${dist.bin_edges[i].toFixed(decimals)}–${dist.bin_edges[i + 1].toFixed(decimals)}`,
      count,
    }));
  }
  const buckets = dist.categories.map((category, i) => ({
    label: category,
    count: dist.counts[i],
  }));
  if (dist.other_count > 0) {
    buckets.push({ label: "Other", count: dist.other_count });
  }
  return buckets;
}

/** A one-line text alternative for the chart's key number (quality floor, frontend.md). */
export function topBucketCaption(buckets: DistributionBucket[]): string | null {
  if (buckets.length === 0) return null;
  const top = buckets.reduce((a, b) => (b.count > a.count ? b : a));
  return `Most common: ${top.label} (n=${top.count})`;
}

export interface Highlight {
  /** Indices of the buckets that hold the middle mass of the values. */
  indices: Set<number>;
  /** The figure takeaway, e.g. "68% of values fall between 10.5 and 15.8". */
  title: string;
}

/**
 * The densest run of adjacent bins holding at least two thirds of the
 * values, grown outward from the tallest bin. Numeric columns only; a
 * categorical column highlights its most common value instead.
 */
export function middleMass(column: ColumnSummary): Highlight | null {
  const dist = column.distribution;
  if (dist.kind === "numeric") {
    const counts = dist.counts;
    const total = counts.reduce((a, b) => a + b, 0);
    if (total === 0) return null;
    let lo = counts.indexOf(Math.max(...counts));
    let hi = lo;
    let held = counts[lo];
    while (held / total < 2 / 3 && (lo > 0 || hi < counts.length - 1)) {
      const left = lo > 0 ? counts[lo - 1] : -1;
      const right = hi < counts.length - 1 ? counts[hi + 1] : -1;
      if (left >= right) held += counts[--lo];
      else held += counts[++hi];
    }
    const fmt = (v: number) => Number(v.toPrecision(3)).toString();
    const pct = Math.round((held / total) * 100);
    return {
      indices: new Set(Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)),
      title: `${pct}% of values fall between ${fmt(dist.bin_edges[lo])} and ${fmt(dist.bin_edges[hi + 1])}`,
    };
  }
  if (dist.categories.length === 0) return null;
  const top = dist.counts.indexOf(Math.max(...dist.counts));
  return {
    indices: new Set([top]),
    title: `${dist.categories[top]} is the most common value (${dist.counts[top]})`,
  };
}
