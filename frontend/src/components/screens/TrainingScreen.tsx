import { ScreenHeader } from "../ScreenHeader";
import { ScreenPanel } from "../ScreenPanel";
import { SplitSlider } from "../SplitSlider";
import { typeBorderClass, nameStatesType, typeTextClass } from "../../lib/modelType";
import type { useTraining } from "../../hooks/useTraining";
import type { components } from "../../types/api";

type ModelSummary = components["schemas"]["ModelSummary"];

interface TrainingScreenProps {
  dataId: string;
  models: ModelSummary[] | null;
  selectedModelKeys: string[];
  testSize: number;
  onTestSizeChange: (testSize: number) => void;
  trainingState: ReturnType<typeof useTraining>;
}

/**
 * Screen 4 -- two columns, no scroll (CLAUDE.md's layout rule): split
 * configuration on the left, selected models and training status/action on
 * the right. The footer's Continue already gates on `results !== null`
 * (App.tsx's isStepComplete), so this screen doesn't repeat that as a link.
 */
export function TrainingScreen({
  dataId,
  models,
  selectedModelKeys,
  testSize,
  onTestSizeChange,
  trainingState,
}: TrainingScreenProps) {
  const { results, loading, error, train } = trainingState;

  const selectedModels = (models ?? []).filter((model) =>
    selectedModelKeys.includes(model.key),
  );

  if (selectedModels.length === 0) {
    return (
      <ScreenPanel>
        <div className="flex flex-col items-center justify-center py-12 text-center">
          <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-none bg-ground text-muted">
            —
          </div>

          <h1 className="text-base font-semibold text-ink">
            No models selected
          </h1>

          <p className="mt-2 max-w-md text-sm text-muted">
            Select at least one compatible model before starting
            training.
          </p>
        </div>
      </ScreenPanel>
    );
  }

  const handleTrain = () => {
    train({
      dataId,
      models: selectedModelKeys.map((key) => ({
        model_key: key,
        hyperparameters: {},
      })),
      testSize,
    });
  };

  const trainingComplete = !!results;
  const failedCount = results?.results.filter((r) => r.error).length ?? 0;

  return (
    <ScreenPanel>
      <ScreenHeader title="Training" />

      <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)] gap-6">
        {/* Left: split configuration */}
        <div className="flex min-h-0 flex-col gap-4">
          <SplitSlider testSize={testSize} onChange={onTestSizeChange} disabled={loading} />

          {error && (
            <div className="shrink-0 rounded-none border border-rule bg-ground px-4 py-3">
              <p className="text-sm font-medium text-ink">
                Training failed
              </p>

              <p className="mt-1 text-xs leading-relaxed text-muted">
                {error.message}
              </p>
            </div>
          )}
        </div>

        {/* Right: selected models + training status/action */}
        <div className="flex min-h-0 flex-col gap-4">
          <section className="flex min-h-0 flex-1 flex-col">
            <h2 className="m-0 mb-3 shrink-0 text-sm font-semibold text-ink">
              {selectedModels.length} model{selectedModels.length === 1 ? "" : "s"} will be trained
            </h2>

            <div className="grid min-h-0 flex-1 auto-rows-min gap-3 overflow-y-auto sm:grid-cols-2">
              {selectedModels.map((model, index) => {
                const result = results?.results.find(
                  (r) => r.model_key === model.key,
                );

                const status = loading
                  ? "training"
                  : result?.error
                    ? "failed"
                    : result
                      ? "done"
                      : "pending";

                return (
                  <ModelTrainingCard
                    key={model.key}
                    model={model}
                    index={index}
                    status={status}
                  />
                );
              })}
            </div>
          </section>

          {/* Training action */}
          <section className="shrink-0 border-t border-rule pt-4">
            {!loading && !trainingComplete && (
              <>
                <div className="flex flex-col gap-1">
                  <h2 className="text-sm font-semibold text-ink">
                    Ready to train
                  </h2>

                  <p className="text-xs leading-relaxed text-muted">
                    Training will run for all selected models using the
                    configuration above.
                  </p>
                </div>

                <div className="mt-4 flex justify-end">
                  <button
                    type="button"
                    onClick={handleTrain}
                    className="btn-primary"
                  >
                    Train selected models
                  </button>
                </div>
              </>
            )}

            {loading && (
              <div className="flex items-center justify-between gap-4">
                <div>
                  <h2 className="text-sm font-semibold text-ink">
                    Training in progress
                  </h2>

                  <p className="mt-1 text-xs text-muted">
                    Please wait while the selected models are trained.
                  </p>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <span className="h-2 w-2 animate-pulse rounded-none bg-signal" />

                  <span className="font-mono text-xs text-signal">
                    TRAINING
                  </span>
                </div>
              </div>
            )}

            {trainingComplete && !loading && (
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-ink">
                    Training complete
                  </h2>

                  <p className="mt-1 text-xs text-muted">
                    {failedCount === 0
                      ? "All selected models finished successfully."
                      : `${failedCount} of ${results?.results.length} could not be trained; Results explains why. The others finished.`}
                  </p>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>
    </ScreenPanel>
  );
}

/* -------------------------------------------------------------------------- */
/* Model training card                                                        */
/* -------------------------------------------------------------------------- */

function ModelTrainingCard({
  model,
  index,
  status,
}: {
  model: ModelSummary;
  index: number;
  status: "pending" | "training" | "done" | "failed";
}) {
  const isDone = status === "done";
  const isFailed = status === "failed";
  const isTraining = status === "training";

  return (
    <div
      className={`
        rounded-none
        border
        bg-ground
        p-3
        transition-all
        duration-150
        ${
          isDone
            ? `${typeBorderClass(model.model_type)}`
            : isTraining
              ? "border-signal "
              : "border-rule"
        }
      `}
    >
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          {/* Number / status */}
          <div
            className={`
              flex
              h-8
              w-8
              shrink-0
              items-center
              justify-center
              rounded-none
              border
              font-mono
              text-xs
              ${
                isDone
                  ? `${typeBorderClass(model.model_type)} ${typeTextClass(model.model_type)}`
                  : isTraining
                    ? "border-signal text-signal"
                    : "border-rule text-muted"
              }
            `}
          >
            {isDone ? "✓" : isFailed ? "!" : index + 1}
          </div>

          <div className="min-w-0">
            <h3 className="truncate text-sm font-medium text-ink">
              {model.model_name}
            </h3>

            {!nameStatesType(model.model_name, model.model_type) && (
              <p className={`m-0 font-mono text-xs ${isDone ? typeTextClass(model.model_type) : "text-muted"}`}>
                {model.model_type}
              </p>
            )}
          </div>
        </div>

        {/* Status */}
        <span
          className={`
            shrink-0
            font-mono
            text-xs
            uppercase
            tracking-wide
            ${
              isDone
                ? typeTextClass(model.model_type)
                : isTraining
                  ? "text-signal"
                  : "text-muted"
            }
          `}
        >
          {isTraining
            ? "Training…"
            : isDone
              ? "Complete"
              : isFailed
                ? "Not trained"
                : "Pending"}
        </span>
      </div>
    </div>
  );
}
