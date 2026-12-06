import type { ReactNode } from "react";

interface ScreenPanelProps {
  children: ReactNode;
  // Optional margin column (380-480px): notes and key facts, set off by a
  // hairline on its left edge (DESIGN.md SS6).
  margin?: ReactNode;
}

/**
 * Content area of a step screen, inside the shell's `main`. No card
 * surface, border or shadow -- the paper is the surface.
 *
 * `overflow-y-auto` is a whole-area fallback for screens that haven't yet
 * been given their one bounded scroll region (CLAUDE.md's layout rule).
 */
export function ScreenPanel({ children, margin }: ScreenPanelProps) {
  return (
    <section className="flex h-full min-h-0 w-full text-ink">
      <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto">{children}</div>
      {margin && (
        <aside className="ml-10 flex min-h-0 w-[440px] shrink-0 flex-col gap-[22px] overflow-hidden border-l border-rule pl-10">
          {margin}
        </aside>
      )}
    </section>
  );
}
