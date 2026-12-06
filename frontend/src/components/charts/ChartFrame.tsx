import { cloneElement, type ReactElement } from "react";
import { ResponsiveContainer } from "recharts";

interface ChartFrameProps {
  /** Height class for the on-screen frame (the width is its parent's). */
  className?: string;
  /** Both set together (docs/plans/pdf-report.md's `captureChartSvg`)
   * bypasses ResponsiveContainer entirely: it measures its parent via
   * ResizeObserver, whose callback fires asynchronously and never resolves
   * in time for a synchronous off-screen capture, even when the parent
   * already has explicit pixel dimensions. On-screen (the normal case,
   * both undefined) keeps the ResponsiveContainer behaviour. */
  width?: number;
  height?: number;
  /** A text alternative for the chart's key numbers (quality floor). */
  label?: string;
  children: ReactElement<{ width?: number; height?: number }>;
}

/** The one frame every Recharts chart renders in (chartTheme.ts is its
 * companion). The figure title and caption go around it with `Figure`. */
export function ChartFrame({ className, width, height, label, children }: ChartFrameProps) {
  if (width !== undefined && height !== undefined) {
    return (
      <div className={className} style={{ width, height }} role={label ? "img" : undefined} aria-label={label}>
        {cloneElement(children, { width, height })}
      </div>
    );
  }

  return (
    <div className={className} role={label ? "img" : undefined} aria-label={label}>
      <ResponsiveContainer width="100%" height="100%">
        {children}
      </ResponsiveContainer>
    </div>
  );
}
