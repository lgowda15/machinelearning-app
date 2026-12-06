import { STEPS, type StepId } from "../types/steps";

interface StepIndicatorProps {
  // null on the Start screen -- nothing is "current" before step 1 begins.
  currentStep: StepId | "reduce" | null;
  // Index of the furthest step ever reached (App.tsx). A step at or before
  // this index has been completed and is navigable; -1 means nothing has
  // been completed yet.
  maxStepIndexReached: number;
  onNavigate: (index: number) => void;
  // The optional step 2b after Explore. Omitted when PCA is not offered, so
  // the bar then has seven cells instead of eight.
  reduce?: { reachable: boolean; onNavigate: () => void };
}

/**
 * The step bar (DESIGN.md SS6, mockups): 1px rule above, 3px ink rule below,
 * hairline between cells. The current cell is an ink fill with paper text;
 * done steps are ink, future steps muted. Clicking a completed step jumps
 * there; the current and later steps are disabled.
 */
export function StepIndicator({ currentStep, maxStepIndexReached, onNavigate, reduce }: StepIndicatorProps) {
  const columns = reduce ? "1fr 1fr 0.8fr 1fr 1fr 1fr 1fr 1fr" : "repeat(7, 1fr)";

  return (
    <ol
      aria-label="Progress"
      style={{ gridTemplateColumns: columns }}
      className="m-0 grid list-none border-t border-t-rule border-b-[3px] border-b-ink p-0"
    >
      {STEPS.map((step, index) => {
        const isCurrent = step.id === currentStep;
        const isCompleted = !isCurrent && index <= maxStepIndexReached;

        return (
          <li key={step.id} className="contents">
            {cell({
              current: isCurrent,
              enabled: isCompleted,
              label: `${index + 1} · ${step.label}`,
              onClick: () => onNavigate(index),
            })}
            {step.id === "eda" && reduce &&
              cell({
                current: currentStep === "reduce",
                enabled: reduce.reachable && currentStep !== "reduce",
                label: "2b · Reduce",
                italic: true,
                onClick: reduce.onNavigate,
              })}
          </li>
        );
      })}
    </ol>
  );
}

function cell({
  current,
  enabled,
  label,
  italic = false,
  onClick,
}: {
  current: boolean;
  enabled: boolean;
  label: string;
  italic?: boolean;
  onClick: () => void;
}) {
  const tone = current
    ? "bg-ink font-semibold text-ground"
    : enabled
      ? "border-r border-r-rule font-normal text-ink hover:bg-surface-alt"
      : "border-r border-r-rule font-normal text-muted";

  return (
    <button
      type="button"
      aria-current={current ? "step" : undefined}
      disabled={!enabled}
      onClick={onClick}
      className={`px-5 py-4 text-left whitespace-nowrap ${italic ? "text-[24px] italic" : "text-[26px]"} ${tone} ${enabled ? "cursor-pointer" : "cursor-default"}`}
    >
      {label}
    </button>
  );
}
