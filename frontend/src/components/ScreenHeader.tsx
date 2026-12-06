interface ScreenHeaderProps {
  title: string;
  description?: string;
}

/**
 * A screen's own title (h1, serif) and an optional one-line lead. The step
 * and the dataset name live in the shell's header and step bar, so nothing
 * here restates them (DESIGN.md principle 2).
 */
export function ScreenHeader({ title, description }: ScreenHeaderProps) {
  return (
    <div className="mb-5 shrink-0">
      <h1 className="font-serif text-[56px] leading-[1.05] font-semibold text-ink">{title}</h1>
      {description && <p className="mt-2 text-[28px] text-muted">{description}</p>}
    </div>
  );
}
