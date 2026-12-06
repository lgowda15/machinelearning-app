import type { ReactNode } from "react";
import { DownloadReportButton } from "./DownloadReportButton";
import { Logo } from "./Logo";
import { StepIndicator } from "./StepIndicator";
import type { CycleState } from "../lib/report/types";
import { STEPS, type View } from "../types/steps";

/** The dataset's file name for the header: samples are stored as CSV files. */
function fileLabel(source: string): string {
  const name = source.replace(/^sample:/, "");
  return /\.[A-Za-z0-9]+$/.test(name) ? name : `${name}.csv`;
}

export interface FrameAction {
  label: string;
  onClick: () => void;
  disabled?: boolean;
}

interface StepShellProps {
  view: View;
  maxStepIndexReached: number;
  onNavigateToStep: (index: number) => void;
  canGoBack: boolean;
  onBack: () => void;
  // The action bar's buttons: secondary first, primary last.
  secondary?: FrameAction | null;
  primary: FrameAction;
  // "Download report (PDF)" is shown on Results and Compare only.
  showReport: boolean;
  renderStep: (step: Exclude<View, "start" | "credits">) => ReactNode;
  reduceStep?: { reachable: boolean; onNavigate: () => void };
  cycle: CycleState;
}

/**
 * The screen frame (DESIGN.md SS6): a fixed 1920x1080 column -- header, step
 * bar, main, action bar -- that fills the scaled stage. `main` never
 * scrolls; each screen owns at most one bounded scroll region of its own.
 */
export function StepShell({
  view,
  maxStepIndexReached,
  onNavigateToStep,
  canGoBack,
  onBack,
  secondary,
  primary,
  showReport,
  renderStep,
  cycle,
  reduceStep,
}: StepShellProps) {
  if (view === "start" || view === "credits") throw new Error(`StepShell cannot render the "${view}" view`);
  const stepIndex = STEPS.findIndex((s) => s.id === view);

  const backLabel =
    view === "reduce"
      ? "Explore"
      : view === "model-selection" && reduceStep
        ? "Reduce"
        : stepIndex > 0
          ? STEPS[stepIndex - 1].name
          : null;

  return (
    <div className="flex h-[1080px] w-[1920px] flex-col gap-7 overflow-hidden bg-ground px-[72px] pt-12 pb-[52px] text-ink">
      <div className="flex shrink-0 flex-col gap-4">
        <header className="flex items-end justify-between">
          <div className="flex items-center gap-6">
            <Logo height={76} />
            <span aria-hidden="true" className="h-12 w-px bg-rule" />
            <span className="font-serif text-[32px] font-semibold">
              Ensemble
              {cycle.profile?.source && (
                <span className="ml-2 font-mono text-[24px] font-normal text-muted">
                  · {fileLabel(cycle.profile.source)}
                </span>
              )}
            </span>
          </div>

          <p className="flex items-baseline gap-[14px] text-[28px]">
            <span>Step</span>
            <span className="font-serif text-[72px] leading-none font-semibold text-accent">
              {view === "reduce" ? "2b" : stepIndex + 1}
            </span>
            <span>{view === "reduce" ? "· optional" : `of ${STEPS.length}`}</span>
          </p>
        </header>

        <StepIndicator
          currentStep={view}
          maxStepIndexReached={maxStepIndexReached}
          onNavigate={onNavigateToStep}
          reduce={reduceStep}
        />
      </div>

      <main className="min-h-0 flex-1 overflow-hidden">{renderStep(view)}</main>

      <nav className="flex shrink-0 items-center justify-between border-t border-rule pt-[22px]">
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
          {showReport && <DownloadReportButton cycle={cycle} />}
          {secondary && (
            <button type="button" onClick={secondary.onClick} disabled={secondary.disabled} className="btn-secondary">
              {secondary.label}
            </button>
          )}
          <button type="button" onClick={primary.onClick} disabled={primary.disabled} className="btn-primary">
            {primary.label}
          </button>
        </div>
      </nav>
    </div>
  );
}
