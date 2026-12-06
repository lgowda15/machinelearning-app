import type { ReactNode } from "react";

interface ScreenPanelProps {
  children: ReactNode;
  // Optional margin column: notes and key facts, set off by a hairline on its
  // left edge. Its direct children are separated by hairlines automatically.
  margin?: ReactNode;
  // Margin column width in px (380-480, DESIGN.md SS6).
  marginWidth?: number;
  // Gap between content and margin in px.
  gap?: number;
}

/**
 * Content area of a step screen, inside the shell's `main`. No card surface,
 * border or shadow: the paper is the surface. Nothing scrolls here; a screen
 * that needs a scroll region makes one of its own, inside a bordered panel.
 */
export function ScreenPanel({ children, margin, marginWidth = 380, gap = 64 }: ScreenPanelProps) {
  return (
    <section
      className="grid h-full min-h-0 w-full text-ink"
      style={{ gap, gridTemplateColumns: margin ? `minmax(0, 1fr) ${marginWidth}px` : "minmax(0, 1fr)" }}
    >
      <div className="flex min-h-0 min-w-0 flex-col gap-[14px]">{children}</div>
      {margin && (
        <aside className="flex min-h-0 flex-col gap-[22px] border-l border-rule pl-10 text-[28px] leading-[1.4] [&>*+*]:border-t [&>*+*]:border-rule [&>*+*]:pt-[22px]">
          {margin}
        </aside>
      )}
    </section>
  );
}

/** A mono, muted caption above a margin block or fact list. */
export function MarginLabel({ children }: { children: ReactNode }) {
  return <div className="mb-1.5 font-mono text-[24px] text-muted">{children}</div>;
}

/** Key facts: muted label, mono value, right-aligned (DESIGN.md SS7). */
export function MarginFacts({ rows, stacked = false }: { rows: [ReactNode, ReactNode][]; stacked?: boolean }) {
  if (stacked) {
    return (
      <dl className="m-0 flex flex-col gap-2.5">
        {rows.map(([label, value], i) => (
          <div key={i}>
            <dt className="text-muted">{label}</dt>
            <dd className="m-0 font-mono">{value}</dd>
          </div>
        ))}
      </dl>
    );
  }
  return (
    <dl className="m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-5 gap-y-2">
      {rows.map(([label, value], i) => (
        <div key={i} className="contents">
          <dt className="flex items-center text-muted">{label}</dt>
          <dd className="m-0 break-words text-right font-mono">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Small muted note at the foot of a margin. */
export function MarginNote({ children }: { children: ReactNode }) {
  return <span className="text-[24px] text-muted">{children}</span>;
}
