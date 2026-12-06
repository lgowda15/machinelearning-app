import { typeBorderClass, typeTextClass } from "../lib/modelType";
import type { components } from "../types/api";

type ModelSummary = components["schemas"]["ModelSummary"];

interface ModelCardProps {
  model: ModelSummary;
  selected: boolean;
  focused: boolean;
  onSelect: () => void;
}

/**
 * Model Selection's compact card -- name + type badge only (screen 3's
 * master-detail layout, frontend.md). Default parameters live in the
 * detail panel for whichever card is focused, not on the card itself.
 * Clicking a card both toggles its selection and focuses it.
 */
export function ModelCard({
  model,
  selected,
  focused,
  onSelect,
}: ModelCardProps) {
  const typeText = typeTextClass(model.model_type);

  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onSelect}
      className={`
        flex
        w-full
        cursor-pointer
        items-center
        justify-between
        gap-4
        rounded-none
        border
        border-l-4
        px-5
        py-3
        text-left
        ${
          selected
            ? `${typeBorderClass(model.model_type)} bg-surface-alt`
            : focused
              ? "border-ink bg-surface"
              : "border-rule bg-surface hover:border-ink"
        }
      `}
    >
      <h3 className="min-w-0 truncate text-[28px] font-medium text-ink">{model.model_name}</h3>

      <span className={`shrink-0 font-mono text-[24px] font-medium ${typeText}`}>
        {model.model_type}
      </span>
    </button>
  );
}
