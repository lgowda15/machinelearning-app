import type { ReactNode } from "react";
import { DownloadReportButton } from "./DownloadReportButton";
import { Logo } from "./Logo";
import { StepIndicator } from "./StepIndicator";
import type { CycleState } from "../lib/report/types";
import { STEPS, type View } from "../types/steps";

interface StepShellProps {
  view: View;
  maxStepIndexReached: number;
  onNavigateToStep: (index: number) => void;
  canGoBack: boolean;
  canGoForward: boolean;
  onBack: () => void;
  onForward: () => void;
  renderStart: () => ReactNode;
  renderStep: (step: Exclude<View, "start">) => ReactNode;
  reduceStep?: { reachable: boolean; onNavigate: () => void };
  cycle: CycleState;
}

/**
 * The screen frame (DESIGN.md SS6): a fixed `h-dvh` column -- header, step
 * bar, main, action bar. `main` never scrolls; each screen owns at most one
 * bounded scroll region of its own, so the page as a whole never scrolls.
 */
export function StepShell({
  view,
  maxStepIndexReached,
  onNavigateToStep,
  canGoBack,
  canGoForward,
  onBack,
  onForward,
  renderStart,
  renderStep,
  cycle,
  reduceStep,
}: StepShellProps) {
  const isStart = view === "start";
  const stepIndex = STEPS.findIndex((s) => s.id === view);

  const backLabel =
    view === "reduce"
      ? "Explore"
      : view === "model-selection" && reduceStep
        ? "Reduce"
        : stepIndex > 0
          ? STEPS[stepIndex - 1].label
          : null;

  return (
    <div className="flex h-dvh flex-col gap-7 overflow-hidden bg-ground px-[72px] pt-12 pb-[52px] text-ink">
      <header className="flex shrink-0 items-center justify-between">
        <div className="flex items-center gap-6">
          <Logo height={76} />
          <span aria-hidden="true" className="h-12 w-px bg-rule" />
          <span className="font-serif text-[32px] font-semibold">Ensemble</span>
          {cycle.profile?.source && (
            <span className="font-mono text-[24px] text-muted">· {cycle.profile.source.replace(/^sample:/, "")}</span>
          )}
        </div>

        {!isStart && (
          <p className="flex items-baseline gap-3 text-[28px]">
            <span>Step</span>
            <span className="font-serif text-[72px] leading-none font-semibold text-accent">
              {view === "reduce" ? "2b" : stepIndex + 1}
            </span>
            <span>{view === "reduce" ? "· optional" : `of ${STEPS.length}`}</span>
          </p>
        )}
      </header>

      {!isStart && (
        <StepIndicator
          currentStep={view}
          maxStepIndexReached={maxStepIndexReached}
          onNavigate={onNavigateToStep}
          reduce={reduceStep}
        />
      )}

      <main className="min-h-0 flex-1 overflow-hidden">
        {isStart ? renderStart() : renderStep(view)}
      </main>

      {!isStart && (
        <nav className="flex shrink-0 items-center justify-between border-t border-rule pt-6">
          <button
            type="button"
            aria-label="Back"
            onClick={onBack}
            disabled={!canGoBack}
            className="text-[28px] text-ink disabled:text-muted"
          >
            ← Back{backLabel ? ` to ${backLabel}` : ""}
          </button>

          <div className="flex items-center gap-5">
            <DownloadReportButton cycle={cycle} />
            <button type="button" onClick={onForward} disabled={!canGoForward} className="btn-primary">
              <span>Continue</span>
              <span aria-hidden="true">→</span>
            </button>
          </div>
        </nav>
      )}
    </div>
  );
}
