import { nameStatesType, typeBorderClass, typeTextClass } from "../lib/modelType";
import type { components } from "../types/api";

type ModelSummary = components["schemas"]["ModelSummary"];

interface ModelCardProps {
  model: ModelSummary;
  selected: boolean;
  focused: boolean;
  onSelect: () => void;
}

/**
 * Model Selection's compact card -- one line: name + type badge (screen 3's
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
        px-4
        py-0.5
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
      <h3 className="m-0 min-w-0 text-[24px] leading-snug font-medium text-ink">{model.model_name}</h3>
      <span className={`flex shrink-0 items-baseline gap-2 font-mono text-[24px] ${typeText}`}>
        {!nameStatesType(model.model_name, model.model_type) && model.model_type}
        {selected && <span aria-hidden="true">✓</span>}
      </span>
    </button>
  );
}
