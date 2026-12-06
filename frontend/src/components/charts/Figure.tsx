import type { ReactNode } from "react";

interface FigureProps {
  n: number;
  /** The one-sentence takeaway: "Fig. n — <title>". */
  title: ReactNode;
  /** Optional 24px muted caption under the chart. */
  caption?: ReactNode;
  className?: string;
  children: ReactNode;
}

/** A figure: serif 30/500 title, the chart, an optional caption
 * (DESIGN.md SS7). Number figures in step order. */
export function Figure({ n, title, caption, className = "", children }: FigureProps) {
  return (
    <figure className={`m-0 flex min-h-0 min-w-0 flex-col ${className}`}>
      <figcaption className="mt-2.5 font-serif text-[30px] font-medium">
        Fig. {n} — {title}
      </figcaption>
      <div className="mt-3.5 min-h-0 flex-1">{children}</div>
      {caption && <div className="mt-2 text-[24px] text-muted">{caption}</div>}
    </figure>
  );
}
