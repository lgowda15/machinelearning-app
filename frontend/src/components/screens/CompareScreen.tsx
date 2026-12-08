import { useEffect, useMemo, useState } from "react";
import { DotPlot, Marker, shapeForIndex, type DotPlotRow } from "../charts/DotPlot";
import { dataColorForIndex } from "../charts/chartTheme";
import { Figure } from "../charts/Figure";
import { MarginNote, ScreenPanel } from "../ScreenPanel";
import { axisFor } from "../charts/DotPlot";
import { metricLabel, sortMetrics } from "../../lib/metricLabels";
import { testRowCount } from "../../lib/testRows";
import type { useComparison } from "../../hooks/useComparison";
import type { components } from "../../types/api";

type TrainResponse = components["schemas"]["TrainResponse"];

interface CompareScreenProps {
  trainingResults: TrainResponse | null;
  comparisonState: ReturnType<typeof useComparison>;
}

const WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const word = (n: number) => WORDS[n] ?? String(n);

/**
 * Step 7 (mockups/07-compare.html): the trained models side by side on one
 * full-width dot plot, in the order they were picked, never sorted by score.
 * All trained models of the first model's type are compared; the legend
 * entries can be switched off. Models of a different type are shown but
 * disabled, since only models of one type share metrics.
 */
export function CompareScreen({ trainingResults, comparisonState }: CompareScreenProps) {
  const { result, loading, error, compare } = comparisonState;
  const trained = useMemo(() => trainingResults?.results ?? [], [trainingResults]);
  const baseType = trained[0]?.model_type;

  const [excluded, setExcluded] = useState<string[]>([]);
  const selected = trained.filter((m) => m.model_type === baseType && !excluded.includes(m.model_key));
  const selectionKey = selected.map((m) => m.model_key).join("|");
  const trainingId = trainingResults?.training_id;

  useEffect(() => {
    if (!trainingId || selected.length < 2) return;
    const wanted = selectionKey.split("|");
    if (result && result.models.map((m) => m.model_key).join("|") === selectionKey) return;
    void compare(wanted.map((model_key) => ({ training_id: trainingId, model_key })));
    // `result` is deliberately not a dependency: the effect must run when the selection changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectionKey, trainingId, compare]);

  if (trained.length < 2) {
    return (
      <ScreenPanel>
        <h1 className="m-0 font-serif text-[56px] leading-[1.1] font-semibold">Nothing to compare yet</h1>
        <p className="m-0 max-w-[900px] text-[28px] text-muted">
          Train at least two models of the same type before comparing their results.
        </p>
      </ScreenPanel>
    );
  }

  const nTest = testRowCount(selected[0] ?? trained[0]);
  const k = selected.length;
  const note = trained[0].note;

  const current =
    result && result.models.map((m) => m.model_key).join("|") === selectionKey ? result : null;
  const numericMetrics = current
    ? sortMetrics(current.common_metrics).filter((metric) => current.models.every((m) => typeof m.metrics[metric] === "number"))
    : [];
  const rows: DotPlotRow[] = numericMetrics.map((metric) => ({
    metric: metricLabel(metric),
    values: Object.fromEntries(current!.models.map((m) => [m.model_key, m.metrics[metric] as number])),
  }));

  const allBounded = rows.length > 0 && rows.every((r) => Object.values(r.values).every((v) => v >= 0 && v <= 1));
  const allValues = rows.flatMap((r) => Object.values(r.values));
  const title = allBounded
    ? `All ${word(k)} score between ${Math.min(...allValues).toFixed(2)} and ${Math.max(...allValues).toFixed(2)} on every metric`
    : "Each metric on its own axis, models in the order you picked them";

  const sharedAxisNote = (r: DotPlotRow[]) => {
    const vals = r.flatMap((row) => Object.values(row.values));
    if (vals.length > 0 && vals.every((v) => v >= 0 && v <= 1)) {
      const { lo } = axisFor(vals);
      return `The axis in Fig. 5 starts at ${Number(lo.toFixed(4))} to show the gaps; they are small.`;
    }
    const offZero = r.some((row) => axisFor(Object.values(row.values)).lo !== 0);
    return offZero
      ? "Each row has its own axis, and some do not start at zero, so gaps look larger than they are."
      : "Each row has its own axis.";
  };

  const rowsPerTest = nTest ? Math.round(0.01 * nTest) : null;

  return (
    <ScreenPanel
      margin={
        <>
          <div>
            <i>Order:</i> as you picked them, not by score.
          </div>
          {note && (
            <div>
              All {word(trained.length)} {note.charAt(0).toLowerCase() + note.slice(1)}.
            </div>
          )}
          <div>
            <MarginNote>
              {baseType === "classifier" && nTest
                ? `A difference of 0.01 here is about ${rowsPerTest && rowsPerTest > 1 ? `${rowsPerTest} test rows` : "one test row"}. `
                : ""}
              {sharedAxisNote(rows)}
            </MarginNote>
          </div>
        </>
      }
    >
      <h1 className="m-0 font-serif text-[56px] leading-[1.1] font-semibold">
        {nTest ? `Same ${nTest} test rows, ${word(k)} models` : `${word(k)[0].toUpperCase()}${word(k).slice(1)} models, side by side`}
      </h1>

      <Figure n={5} title={current ? title : "Comparing…"}>
        <div role="group" aria-label="Models" className="mb-1.5 mt-0 flex flex-wrap gap-x-9 gap-y-2.5 text-[26px]">
          {trained.map((m, i) => {
            const sameType = m.model_type === baseType;
            const on = sameType && !excluded.includes(m.model_key);
            const idx = selected.findIndex((s) => s.model_key === m.model_key);
            return (
              <button
                key={m.model_key}
                type="button"
                aria-pressed={on}
                disabled={!sameType}
                title={sameType ? undefined : "A different model type: its metrics are not comparable"}
                onClick={() =>
                  setExcluded((prev) =>
                    prev.includes(m.model_key) ? prev.filter((k2) => k2 !== m.model_key) : [...prev, m.model_key],
                  )
                }
                className={`inline-flex items-center gap-2 ${on ? "text-ink" : "text-muted line-through"}`}
              >
                <svg width={26} height={26} viewBox="0 0 26 26" aria-hidden="true">
                  <Marker
                    shape={shapeForIndex(on ? idx : i)}
                    x={13}
                    y={13}
                    r={9}
                    fill={on ? dataColorForIndex(idx) : "var(--color-data-4)"}
                  />
                </svg>
                {m.model_name}
              </button>
            );
          })}
        </div>

        {selected.length < 2 && <p className="m-0 text-[28px] text-muted">Select at least two models to compare.</p>}
        {loading && <p className="m-0 text-[28px] text-muted">Comparing…</p>}
        {error && (
          <p role="alert" className="m-0 text-[28px]">
            Comparison failed: {error.message}
          </p>
        )}
        {current && rows.length > 0 && (
          <DotPlot
            models={current.models.map((m) => ({ key: m.model_key, name: m.model_name }))}
            rows={rows}
            label={`Dot plot of ${rows.map((r) => r.metric).join(", ")} for ${k} models`}
          />
        )}
        {current && rows.length === 0 && (
          <p className="m-0 text-[28px] text-muted">These models do not share any numeric metrics that can be compared.</p>
        )}
      </Figure>
    </ScreenPanel>
  );
}
