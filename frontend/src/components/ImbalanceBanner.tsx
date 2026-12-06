import type { components } from "../types/api";

type ImbalanceInfo = components["schemas"]["ImbalanceInfo"];

interface ImbalanceBannerProps {
  info: ImbalanceInfo;
  onDismiss: () => void;
}

/** Full-width, dismissible, shown only on the EDA screen (ARCHITECTURE.md
 * SS8) -- informational, never a blocker, never shown again after dismissal. */
export function ImbalanceBanner({ info, onDismiss }: ImbalanceBannerProps) {
  if (!info.is_imbalanced || !info.message) return null;

  return (
    <div className="mb-4 flex items-center justify-between gap-6 border border-rule border-l-4 border-l-accent bg-surface-alt px-6 py-3 text-[28px] text-ink">
      <span>{info.message}</span>
      <button
        type="button"
        onClick={onDismiss}
        aria-label="Dismiss"
        className="h-12 w-12 shrink-0 text-[28px] text-muted hover:text-ink"
      >
        ✕
      </button>
    </div>
  );
}
