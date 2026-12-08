import { useState } from "react";
import { Dropzone } from "../Dropzone";
import { ScreenHeader } from "../ScreenHeader";
import { ScreenPanel } from "../ScreenPanel";
import { apiClient } from "../../api/client";
import { describeApiError } from "../../api/errors";
import { nameWithType } from "../../lib/modelType";
import {
  buildSingleRowCsv,
  diffColumns,
  parseCsvHeader,
  type ColumnMismatch,
} from "../../lib/columns";
import { formatPredictionValue } from "../../lib/format";
import { canPredictNewRows, formatHeroValue, formatProbabilityLine } from "../../lib/predictionHero";
import type { usePrediction } from "../../hooks/usePrediction";
import type { DataProfileResponse } from "../../hooks/useDataset";
import type { components } from "../../types/api";

type TrainResponse = components["schemas"]["TrainResponse"];
type ColumnSummary = components["schemas"]["ColumnSummary"];

const MAX_ROWS_SHOWN = 25;
type PredictMode = "csv" | "manual";

interface PredictScreenProps {
  profile: DataProfileResponse;
  trainingResults: TrainResponse | null;
  predictionState: ReturnType<typeof usePrediction>;
  // Called right before each predict() so App can pair a description of how
  // the input was provided with the result for the PDF report -- the only
  // piece of the prediction cycle usePrediction's own state doesn't carry.
  onPredictionInput: (summary: string) => void;
}

/**
 * Screen 6 -- two columns, no scroll (CLAUDE.md's layout rule): model
 * picker + input form on the left, prediction results in place on the
 * right (not appended below the form). Manual mode's feature grid is this
 * screen's one scroll region -- the only part of the form whose length
 * depends on the dataset (wide datasets, many features).
 */
export function PredictScreen({
  profile,
  trainingResults,
  predictionState,
  onPredictionInput,
}: PredictScreenProps) {
  const { result, loading, error, predict, reset: resetPrediction } = predictionState;
  const reset = () => {
    resetPrediction();
    setResultActual(null);
  };

  const [modelKey, setModelKey] = useState(
    trainingResults?.results[0]?.model_key ?? "",
  );

  const [mode, setMode] = useState<PredictMode>("csv");

  const [file, setFile] = useState<File | null>(null);
  const [mismatch, setMismatch] = useState<ColumnMismatch | null>(null);

  const [manualValues, setManualValues] = useState<Record<string, string>>(
    {},
  );

  const [manualMissing, setManualMissing] = useState<string[]>([]);

  // "Fill with a test row": each click loads the next real row of the test split.
  const [testRowIndex, setTestRowIndex] = useState(0);
  const [fillLoading, setFillLoading] = useState(false);
  const [fillError, setFillError] = useState<string | null>(null);
  // The true target of the test row currently in the form; null once it is edited.
  const [filledActual, setFilledActual] = useState<unknown>(null);
  // The `filledActual` the shown prediction was made from.
  const [resultActual, setResultActual] = useState<unknown>(null);

  if (!trainingResults || trainingResults.results.length === 0) {
    return (
      <ScreenPanel>
        <div className="flex flex-col items-center justify-center py-12 text-center">
          <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-none bg-ground text-muted">
            —
          </div>

          <h1 className="text-base font-semibold text-ink">
            No trained model available
          </h1>

          <p className="mt-2 max-w-md text-sm text-muted">
            Train at least one model before predicting on new data.
          </p>
        </div>
      </ScreenPanel>
    );
  }

  const featureColumns: ColumnSummary[] = profile.columns.filter(
    (column) => column.name !== profile.target_column,
  );

  const expectedColumns = featureColumns.map((column) => column.name);

  const switchMode = (next: PredictMode) => {
    setMode(next);
    reset();
    setMismatch(null);
    setManualMissing([]);
  };

  const handleFile = async (nextFile: File) => {
    reset();
    setFile(nextFile);

    const header = parseCsvHeader(await nextFile.text());
    setMismatch(diffColumns(expectedColumns, header));
  };

  const handlePredictCsv = () => {
    if (!file || mismatch) return;

    onPredictionInput(`CSV upload: ${file.name}`);
    predict(trainingResults.training_id, modelKey, file);
  };

  const handleManualFieldChange = (
    name: string,
    value: string,
  ) => {
    setManualValues((prev) => ({
      ...prev,
      [name]: value,
    }));
    setFilledActual(null);

    setManualMissing((prev) =>
      prev.filter((n) => n !== name),
    );
  };

  const handleFillTestRow = async () => {
    if (!trainingResults) return;
    setFillLoading(true);
    setFillError(null);
    const { data, error: fetchError } = await apiClient.GET("/api/training/{training_id}/test-row", {
      params: { path: { training_id: trainingResults.training_id }, query: { index: testRowIndex } },
    });
    setFillLoading(false);
    if (fetchError || !data) {
      setFillError(fetchError ? describeApiError(fetchError) : "No test row came back.");
      return;
    }
    const filled: Record<string, string> = {};
    for (const [name, value] of Object.entries(data.values)) {
      filled[name] = value == null ? "" : String(value);
    }
    setManualValues(filled);
    setFilledActual(data.actual ?? null);
    setManualMissing([]);
    setTestRowIndex(data.index + 1);
    reset();
  };

  const handlePredictManual = () => {
    const missing = featureColumns
      .filter(
        (column) =>
          !(manualValues[column.name] ?? "").trim(),
      )
      .map((column) => column.name);

    if (missing.length > 0) {
      setManualMissing(missing);
      return;
    }

    setManualMissing([]);

    const csv = buildSingleRowCsv(
      expectedColumns,
      manualValues,
    );

    const manualFile = new File(
      [csv],
      "manual-entry.csv",
      { type: "text/csv" },
    );

    onPredictionInput("Manual entry");
    setResultActual(filledActual);
    predict(
      trainingResults.training_id,
      modelKey,
      manualFile,
    );
  };

  const canPredictCsv =
    !!file && !mismatch && !loading;

  const selectedModel = trainingResults.results.find((m) => m.model_key === modelKey);
  const cannotPredict = !canPredictNewRows(modelKey);

  return (
    <ScreenPanel>
      <ScreenHeader title="Predict on new data" />

      <div className="grid min-h-0 flex-1 grid-cols-2 gap-6">
        {/* Left: model picker + input form */}
        <div className="flex min-h-0 flex-col gap-4">
          {/* Model selection */}
          <section className="shrink-0 rounded-none border border-rule bg-ground p-4">
            <div className="mb-2 flex items-baseline justify-between gap-3">
              <h2 className="text-sm font-semibold text-ink">Model</h2>
              <span className="font-mono text-xs tracking-wide text-muted">
                {featureColumns.length} input columns
              </span>
            </div>

            <select
              id="predict-model"
              className="
                w-full
                cursor-pointer
                rounded-none
                border
                border-rule
                bg-surface
                px-3
                py-2
                text-sm
                text-ink
                transition-colors
                hover:border-ink/30
                focus:border-signal
              "
              value={modelKey}
              onChange={(e) => {
                setModelKey(e.target.value);
                reset();
              }}
            >
              {trainingResults.results.map((model) => (
                <option
                  key={model.model_key}
                  value={model.model_key}
                >
                  {nameWithType(model.model_name, model.model_type)}
                </option>
              ))}
            </select>
          </section>

          {cannotPredict && (
            <p className="m-0 text-[28px] leading-[1.4] text-ink">
              {selectedModel?.model_name ?? "This model"} can't predict new rows. It only labels the rows it was
              trained on, so there is nothing to score here. Pick another model above, or go back to Results to see
              its clusters.
            </p>
          )}

          {/* Input mode toggle */}
          {!cannotPredict && <div className="grid shrink-0 grid-cols-2 gap-2 rounded-none border border-rule bg-ground p-1.5">
            <button
              type="button"
              aria-pressed={mode === "csv"}
              onClick={() => switchMode("csv")}
              className={`
                cursor-pointer
                rounded-none
                px-4
                py-2
                text-sm
                font-medium
                transition-all
                duration-150
                ${
                  mode === "csv"
                    ? "bg-surface text-ink "
                    : "text-muted hover:text-ink"
                }
              `}
            >
              Upload CSV
            </button>

            <button
              type="button"
              aria-pressed={mode === "manual"}
              onClick={() => switchMode("manual")}
              className={`
                cursor-pointer
                rounded-none
                px-4
                py-2
                text-sm
                font-medium
                transition-all
                duration-150
                ${
                  mode === "manual"
                    ? "bg-surface text-ink "
                    : "text-muted hover:text-ink"
                }
              `}
            >
              Enter values
            </button>
          </div>}

          {/* CSV mode */}
          {cannotPredict ? null : mode === "csv" ? (
            <div className="flex min-h-0 flex-1 flex-col gap-3">
              <div className="min-h-0 flex-1">
                <Dropzone
                  onFile={handleFile}
                  loading={loading}
                  fileName={file?.name}
                  fill
                />
              </div>

              {/* Column mismatch */}
              {mismatch && (
                <div className="shrink-0 rounded-none border border-rule bg-ground px-4 py-3">
                  <p className="text-sm font-medium text-ink">
                    Column mismatch
                  </p>

                  <p className="mt-1 text-xs leading-relaxed text-muted">
                    This file's columns don't match the training
                    data.
                  </p>

                  {mismatch.missing.length > 0 && (
                    <p className="mt-2 text-xs text-muted">
                      Missing:{" "}
                      <span className="font-mono text-ink">
                        {mismatch.missing.join(", ")}
                      </span>
                    </p>
                  )}

                  {mismatch.unexpected.length > 0 && (
                    <p className="mt-1 text-xs text-muted">
                      Unexpected:{" "}
                      <span className="font-mono text-ink">
                        {mismatch.unexpected.join(", ")}
                      </span>
                    </p>
                  )}
                </div>
              )}

              <div className="flex shrink-0 justify-end">
                <button
                  type="button"
                  onClick={handlePredictCsv}
                  disabled={!canPredictCsv}
                  className="btn-primary"
                >
                  {loading ? "Predicting…" : "Predict"}
                </button>
              </div>
            </div>
          ) : (
            /* Manual mode */
            <div className="flex min-h-0 flex-1 flex-col gap-3">
              <div className="flex shrink-0 items-center justify-between gap-3">
                <p className="m-0 text-xs text-muted">
                  {fillError ?? "Provide one value for every column."}
                </p>
                <button
                  type="button"
                  onClick={handleFillTestRow}
                  disabled={fillLoading || loading}
                  className="btn-secondary shrink-0"
                >
                  {fillLoading ? "Loading…" : "Fill with a test row"}
                </button>
              </div>

              {/* Feature grid -- this screen's one scroll region */}
              <div className="grid min-h-0 flex-1 auto-rows-min gap-3 overflow-y-auto rounded-none border border-rule bg-surface p-3 sm:grid-cols-2">
                {featureColumns.map((column, index) => {
                  const isMissing = manualMissing.includes(
                    column.name,
                  );

                  return (
                    <div
                      key={column.name}
                      className={`
                        rounded-none
                        border
                        bg-ground
                        p-3
                        transition-colors
                        ${
                          isMissing
                            ? "border-signal"
                            : "border-rule"
                        }
                      `}
                    >
                      <div className="mb-2 flex items-start justify-between gap-2">
                        <label
                          htmlFor={`manual-${column.name}`}
                          className="min-w-0 text-xs font-medium text-ink"
                        >
                          <span className="mr-1 font-mono text-xs text-muted">
                            {String(index + 1).padStart(2, "0")}
                          </span>

                          {column.name}
                        </label>

                        <span className="shrink-0 font-mono text-xs lowercase text-muted">
                          {column.dtype}
                        </span>
                      </div>

                      <input
                        id={`manual-${column.name}`}
                        type={
                          column.dtype === "numeric"
                            ? "number"
                            : "text"
                        }
                        step={
                          column.dtype === "numeric"
                            ? "any"
                            : undefined
                        }
                        value={
                          manualValues[column.name] ?? ""
                        }
                        disabled={loading}
                        placeholder={
                          column.dtype === "numeric"
                            ? "Enter number"
                            : "Enter value"
                        }
                        onChange={(e) =>
                          handleManualFieldChange(
                            column.name,
                            e.target.value,
                          )
                        }
                        className={`
                          w-full
                          rounded-none
                          border
                          bg-surface
                          px-3
                          py-2
                          font-mono
                          text-sm
                          text-ink
                          placeholder:text-muted/50
                          transition-colors
                          focus:outline-none
                          ${
                            isMissing
                              ? "border-signal"
                              : "border-rule focus:border-signal"
                          }
                        `}
                      />
                    </div>
                  );
                })}
              </div>

              {/* Missing fields */}
              {manualMissing.length > 0 && (
                <div className="shrink-0 rounded-none border border-rule bg-ground px-4 py-3">
                  <p className="text-sm font-medium text-ink">
                    Complete the required fields
                  </p>

                  <p className="mt-1 text-xs leading-relaxed text-muted">
                    Enter a value for every feature before
                    predicting.
                  </p>

                  <p className="mt-2 text-xs text-muted">
                    Missing:{" "}
                    <span className="font-mono text-ink">
                      {manualMissing.join(", ")}
                    </span>
                  </p>
                </div>
              )}

              <div className="flex shrink-0 justify-end">
                <button
                  type="button"
                  onClick={handlePredictManual}
                  disabled={loading}
                  className="btn-primary"
                >
                  {loading ? "Predicting…" : "Predict"}
                </button>
              </div>
            </div>
          )}

          {/* Error */}
          {error && (
            <div className="shrink-0 rounded-none border border-rule bg-ground px-4 py-3">
              <p className="text-sm font-medium text-ink">
                Prediction failed
              </p>

              <p className="mt-1 text-xs leading-relaxed text-muted">
                {error.message}
              </p>
            </div>
          )}
        </div>

        {/* Right: results, in place */}
        <div className="flex min-h-0 flex-col">
          {cannotPredict ? null : result ? (
            result.n_samples === 1 ? (
              <PredictionHero result={result} actual={resultActual} />
            ) : (
              <PredictionTable result={result} />
            )
          ) : (
            <p className="m-0 text-[28px] text-muted">The prediction appears here.</p>
          )}
        </div>
      </div>
    </ScreenPanel>
  );
}

/* -------------------------------------------------------------------------- */
/* Prediction results                                                         */
/* -------------------------------------------------------------------------- */

function PredictionHero({
  result,
  actual,
}: {
  result: components["schemas"]["PredictionResponse"];
  actual: unknown;
}) {
  const headline = formatHeroValue(result.predictions[0], result.model_type);
  const probabilities = result.probabilities?.[0];
  const hasActual = actual !== null && actual !== undefined;
  // A long class name must not overflow the column or wrap mid-word.
  const size = headline.length > 14 ? 64 : headline.length > 9 ? 88 : 128;

  return (
    <section aria-label="Prediction" className="flex min-h-0 flex-1 flex-col justify-center gap-6 pl-6">
      <div className="flex flex-wrap items-baseline gap-x-8 gap-y-2">
        <div
          data-testid="prediction-headline"
          className="min-w-0 font-serif font-medium [font-variant-numeric:lining-nums_tabular-nums]"
          style={{ fontSize: size, lineHeight: 1.05, overflowWrap: "anywhere" }}
        >
          {headline}
        </div>
        {hasActual && (
          <div className="text-[28px] text-muted">
            Actual: <span className="font-mono text-ink">{formatHeroValue(actual, result.model_type)}</span>
          </div>
        )}
      </div>
      {probabilities && (
        <p className="m-0 font-mono text-[28px] leading-[1.4] text-ink">
          {formatProbabilityLine(probabilities, result.class_labels)}
        </p>
      )}
    </section>
  );
}

function PredictionTable({
  result,
}: {
  result: components["schemas"]["PredictionResponse"];
}) {
  const shown = result.predictions.slice(
    0,
    MAX_ROWS_SHOWN,
  );

  return (
    <section className="flex min-h-0 flex-1 flex-col rounded-none border border-rule bg-surface p-5">
      {/* Result header */}
      <h2 className="mb-4 mt-0 shrink-0 font-serif text-[40px] leading-none font-semibold text-ink">
        {result.n_samples} predictions
      </h2>

      {/* Table */}
      <div className="min-h-0 flex-1 overflow-y-auto rounded-none border border-rule">
        <table className="w-full min-w-[420px] text-left text-sm">
          <thead>
            <tr className="border-b border-rule bg-ground">
              <th className="px-4 py-3 text-xs font-medium uppercase tracking-wide text-muted">
                Row
              </th>

              <th className="px-4 py-3 text-xs font-medium uppercase tracking-wide text-muted">
                Prediction
              </th>

              {result.probabilities && (
                <th className="px-4 py-3 text-xs font-medium uppercase tracking-wide text-muted">
                  Probabilities
                </th>
              )}
            </tr>
          </thead>

          <tbody>
            {shown.map((prediction, i) => (
              <tr
                key={i}
                className="border-b border-rule last:border-b-0"
              >
                <td className="px-4 py-3 font-mono text-xs text-muted">
                  {String(i).padStart(2, "0")}
                </td>

                <td className="px-4 py-3 font-mono text-sm text-ink">
                  {formatPredictionValue(prediction)}
                </td>

                {result.probabilities && (
                  <td className="px-4 py-3 font-mono text-xs text-ink">
                    {formatProbabilityLine(result.probabilities[i], result.class_labels)}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {result.n_samples > MAX_ROWS_SHOWN && (
        <p className="mt-2 shrink-0 font-mono text-xs text-muted">
          Showing first {MAX_ROWS_SHOWN} of{" "}
          {result.n_samples}.
        </p>
      )}
    </section>
  );
}
