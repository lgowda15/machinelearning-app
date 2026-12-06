import { Fragment } from "react";
import { formatMetricValue } from "../lib/format";

interface MetricsListProps {
  metrics: Record<string, unknown>;
  // Keys already rendered by the type-appropriate chart (e.g. a
  // classifier's confusion_matrix/labels) -- omitted here so the same
  // array isn't shown twice, once as a chart and once as raw JSON.
  omit?: string[];
}

/** Screen 5's metrics block (frontend.md): labelled, at the top of every
 * result panel. Labels are muted mono, values are serif with lining
 * tabular figures (DESIGN.md SS1/SS2). */
export function MetricsList({ metrics, omit = [] }: MetricsListProps) {
  const entries = Object.entries(metrics).filter(([key]) => !omit.includes(key));
  return (
    <dl className="grid grid-cols-[auto_1fr] items-baseline gap-x-6 gap-y-1">
      {entries.map(([key, value]) => (
        <Fragment key={key}>
          <dt className="font-mono text-[24px] text-muted">{key}</dt>
          <dd className="font-serif text-[40px] leading-tight font-medium text-ink">
            {formatMetricValue(value)}
          </dd>
        </Fragment>
      ))}
    </dl>
  );
}
