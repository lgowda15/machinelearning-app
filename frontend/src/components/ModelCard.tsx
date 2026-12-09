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
        py-2.5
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
      <div className="min-w-0">
        <h3 className="m-0 text-[28px] leading-tight font-medium text-ink">{model.model_name}</h3>
        {!nameStatesType(model.model_name, model.model_type) && (
          <span className={`font-mono text-[24px] ${typeText}`}>{model.model_type}</span>
        )}
      </div>
      {selected && <span aria-hidden="true" className={`shrink-0 text-[28px] ${typeText}`}>✓</span>}
    </button>
  );
}

interface DisabledModelCardProps {
  model: ModelSummary;
  /** Plain-English reason this model can't be used on this dataset. */
  reason: string;
}

/**
 * A model this dataset can't use. It is shown, not hidden, so the person sees
 * why: the reason sits on the card itself at 24px, readable from the back of
 * the room. Not a button -- it can't be selected.
 */
export function DisabledModelCard({ model, reason }: DisabledModelCardProps) {
  return (
    <div
      role="group"
      aria-disabled="true"
      aria-label={`${model.model_name}, not available`}
      className="flex w-full flex-col gap-0.5 rounded-none border border-l-4 border-dashed border-rule border-l-rule px-5 py-2.5 text-left"
    >
      <h3 className="m-0 text-[28px] leading-tight font-medium text-muted">{model.model_name}</h3>
      <p className="m-0 text-[24px] leading-snug text-muted">{reason}</p>
    </div>
  );
}
