import { Fragment, useState, type ReactNode } from "react";
import { ClusterScatterChart, clusterCaption } from "../charts/ClusterScatterChart";
import { ConfusionMatrixChart } from "../charts/ConfusionMatrixChart";
import { DendrogramChart } from "../charts/DendrogramChart";
import { FeatureImportanceChart } from "../charts/FeatureImportanceChart";
import { Figure } from "../charts/Figure";
import { PredictedVsActualChart } from "../charts/PredictedVsActualChart";
import { ShapValuesChart } from "../charts/ShapValuesChart";
import { TreeStructureChart } from "../charts/TreeStructureChart";
import { VariancePlotChart, varianceCaption } from "../charts/VariancePlotChart";
import { MarginFacts, MarginLabel, MarginNote, ScreenPanel } from "../ScreenPanel";
import { testRowCount } from "../../lib/testRows";
import type { components } from "../../types/api";
import type { LinkageMatrix, ShapValues, TreeStructurePayload } from "../../types/visualizationData";

type TrainedModelResponse = components["schemas"]["TrainedModelResponse"];
type TrainResponse = components["schemas"]["TrainResponse"];

interface ResultsScreenProps {
  results: TrainResponse | null;
  // Set when PCA was applied to this dataset: share of variance the kept
  // components hold (0-1).
  pcaVarianceKept?: number | null;
}

/**
 * Step 5 (mockups/05-results.html): model tabs (one model at a time, the
 * selected tab is the screen's title), four large metrics, then Fig. 3 (the
 * type's own chart) beside Fig. 4 (feature importance or a model-specific
 * figure), with margin notes. Tabs follow the user's selection order.
 */
export function ResultsScreen({ results, pcaVarianceKept }: ResultsScreenProps) {
  const [selected, setSelected] = useState(0);

  if (!results || results.results.length === 0) {
    return (
      <ScreenPanel>
        <h1 className="m-0 font-serif text-[56px] leading-[1.1] font-semibold">No results yet</h1>
        <p className="m-0 max-w-[900px] text-[28px] text-muted">
          Train at least one model to see its metrics and charts here.
        </p>
      </ScreenPanel>
    );
  }

  const index = Math.min(selected, results.results.length - 1);
  const result = results.results[index];
  const nTest = testRowCount(result);
  const testPct = Math.round(results.test_size * 100);

  return (
    <ScreenPanel
      margin={
        <>
          <div>
            <MarginLabel>This run</MarginLabel>
            <MarginFacts
              stacked
              rows={[
                ["Model type", result.model_type],
                ["Test split", nTest != null ? `${testPct}% · ${nTest} rows` : `${testPct}%`],
              ]}
            />
          </div>
          {result.note && (
            <div>
              <i>{result.note}</i>
              {pcaVarianceKept != null ? ` (PCA, ${(pcaVarianceKept * 100).toFixed(1)}% of variance).` : "."}
            </div>
          )}
          {result.model_type === "classifier" && (
            <div>
              <MarginNote>Precision, recall and F1 are weighted by class.</MarginNote>
            </div>
          )}
        </>
      }
    >
      <div role="tablist" aria-label="Trained models" className="flex shrink-0 items-end gap-10 border-b border-rule">
        {results.results.map((r, i) => (
          <button
            key={r.model_key}
            type="button"
            role="tab"
            aria-selected={i === index}
            onClick={() => setSelected(i)}
            className={`border-b-4 px-1 py-2.5 ${
              i === index
                ? "border-b-ink font-serif text-[40px] leading-[1.15] font-semibold text-ink"
                : "border-b-transparent text-[30px] font-normal text-muted"
            }`}
          >
            {r.model_name}
            {r.error && <span className="ml-3 font-mono text-[24px] font-normal text-accent">not trained</span>}
          </button>
        ))}
      </div>

      {result.error ? (
        <FailedModel result={result} />
      ) : (
        <>
          <MetricTiles result={result} />

          <Figures key={result.model_key} result={result} />
        </>
      )}
    </ScreenPanel>
  );
}

/** A model that could not be trained: its tab stays, with the reason in plain words. */
function FailedModel({ result }: { result: TrainedModelResponse }) {
  return (
    <div role="alert" className="flex max-w-[1100px] flex-col gap-3 border border-rule border-l-4 border-l-accent bg-surface-alt px-8 py-6">
      <h2 className="m-0 font-serif text-[40px] leading-[1.15] font-semibold">
        {result.model_name} could not be trained
      </h2>
      <p className="m-0 text-[28px]">{result.error}</p>
      <p className="m-0 text-[24px] text-muted">The other models in this run trained normally.</p>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Metrics                                                                    */
/* -------------------------------------------------------------------------- */

function formatTile(value: unknown): string {
  if (typeof value !== "number") return "—";
  if (Number.isInteger(value)) return String(value);
  return Math.abs(value) >= 1000 ? String(Math.round(value)) : value.toFixed(3);
}

function metricTiles(result: TrainedModelResponse): [string, unknown][] {
  const m = result.metrics as Record<string, unknown>;
  switch (result.model_type) {
    case "classifier":
      return [
        ["Accuracy", m.accuracy],
        ["Precision", m.precision],
        ["Recall", m.recall],
        ["F1", m.f1],
      ];
    case "regressor":
      return [
        ["R²", m.r2],
        ["MAE", m.mae],
        ["RMSE", m.rmse],
        ["MSE", m.mse],
      ];
    case "clusterer": {
      const labels = (result.plot_data as { labels?: number[] } | null)?.labels;
      const clusters = labels ? new Set(labels.filter((l) => l !== -1)).size : null;
      return [
        ["Clusters", clusters],
        ["Silhouette", m.silhouette_score],
        ["Davies–Bouldin", m.davies_bouldin_score],
        ["Inertia", m.inertia],
      ];
    }
    case "dimensionality_reducer": {
      const ratios = (m.explained_variance_ratio as (number | null)[] | undefined) ?? [];
      const defined = ratios.filter((r): r is number => r !== null);
      return [
        ["Components", ratios.length],
        ["Variance kept", defined.reduce((a, b) => a + b, 0)],
        ["PC1 share", defined[0] ?? null],
      ];
    }
    default:
      throw new Error(`Unrecognised model type '${result.model_type}'.`);
  }
}

function MetricTiles({ result }: { result: TrainedModelResponse }) {
  const tiles = metricTiles(result);
  return (
    <dl className="m-0 grid shrink-0 grid-cols-4 gap-6">
      {tiles.map(([label, value]) => (
        <div key={label} className="min-w-0">
          <dt className="font-mono text-[24px] text-muted">{label}</dt>
          <dd className="m-0 font-serif text-[96px] leading-[1.1] font-medium">{formatTile(value)}</dd>
        </div>
      ))}
    </dl>
  );
}

/* -------------------------------------------------------------------------- */
/* Figures                                                                    */
/* -------------------------------------------------------------------------- */

type Fig4Option = { id: string; label: string; title: string; node: ReactNode; caption?: ReactNode; scroll?: boolean };

function Figures({ result }: { result: TrainedModelResponse }) {
  const fig3 = typeFigure(result);
  const options = fig4Options(result);
  const [pick, setPick] = useState(0);
  const active = options[Math.min(pick, options.length - 1)];

  return (
    <div className={`grid min-h-0 flex-1 gap-12 ${active ? "grid-cols-2" : "grid-cols-1"}`}>
      <Figure n={3} title={fig3.title} caption={fig3.caption}>
        {fig3.node}
      </Figure>
      {active && (
        <Figure n={4} title={active.title} caption={active.caption}>
         <div className="flex h-full min-h-0 flex-col">
          {options.length > 1 && (
            <div role="tablist" aria-label="Figure" className="mb-2 flex shrink-0 gap-8">
              {options.map((o, i) => (
                <button
                  key={o.id}
                  type="button"
                  role="tab"
                  aria-selected={o === active}
                  onClick={() => setPick(i)}
                  className={`border-b-4 py-1 text-[24px] ${
                    o === active ? "border-b-ink font-semibold text-ink" : "border-b-transparent text-muted"
                  }`}
                >
                  {o.label}
                </button>
              ))}
            </div>
          )}
          {active.scroll ? (
            <div className="min-h-0 flex-1 overflow-auto border border-rule">{active.node}</div>
          ) : (
            <div className="min-h-0 flex-1">{active.node}</div>
          )}
         </div>
        </Figure>
      )}
    </div>
  );
}

function typeFigure(result: TrainedModelResponse): { title: string; node: ReactNode; caption?: ReactNode } {
  const m = result.metrics as Record<string, unknown>;
  switch (result.model_type) {
    case "classifier": {
      const cm = m.confusion_matrix as number[][];
      const wrong = cm.reduce((sum, row, i) => sum + row.reduce((a, b, j) => a + (i === j ? 0 : b), 0), 0);
      return {
        title: wrong === 0 ? "No test rows misclassified" : `${wrong} test row${wrong === 1 ? "" : "s"} misclassified`,
        node: <ConfusionMatrixChart confusionMatrix={cm} labels={m.labels as string[]} />,
      };
    }
    case "clusterer": {
      const plot = result.plot_data as { points: number[][]; labels: number[] } | null;
      if (!plot) return { title: "Cluster scatter", node: <NoChart reason="No cluster scatter data returned for this run." /> };
      return {
        title: clusterCaption(plot.labels),
        node: <ClusterScatterChart points={plot.points} labels={plot.labels} className="h-full" />,
        caption: "Marker shapes distinguish clusters; a cross marks noise (-1).",
      };
    }
    case "regressor": {
      const plot = result.plot_data as { y_true: number[]; y_pred: number[] } | null;
      if (!plot) return { title: "Predicted against actual", node: <NoChart reason="No predicted-vs-actual data returned for this run." /> };
      return {
        title: `Predicted against actual on ${plot.y_true.length} test rows`,
        node: <PredictedVsActualChart yTrue={plot.y_true} yPred={plot.y_pred} className="h-full" />,
        caption: "The dashed line marks a perfect prediction.",
      };
    }
    case "dimensionality_reducer": {
      const ratios = m.explained_variance_ratio as (number | null)[];
      return {
        title: "Variance carried by each component",
        node: <VariancePlotChart explainedVarianceRatio={ratios} className="h-full" />,
        caption: varianceCaption(ratios),
      };
    }
    default:
      throw new Error(`Unrecognised model type '${result.model_type}'.`);
  }
}

/** Fig. 4's content: feature importance where the model reports it, plus its
 * own visualisation where it ships one. More than one becomes a switcher,
 * never a stack. */
function fig4Options(result: TrainedModelResponse): Fig4Option[] {
  const options: Fig4Option[] = [];

  // The server already names features by their real column ("colour = red",
  // "PC1" after Reduce dimensions); older results fall back to feature_N.
  if (result.feature_importance) {
    const named = result.feature_importance;
    const top = Object.entries(named).sort(([, a], [, b]) => b - a)[0];
    options.push({
      id: "importance",
      label: "Feature importance",
      title: top ? `${top[0]} carries the most weight` : "Feature importance",
      node: <FeatureImportanceChart featureImportance={named} className="h-full" />,
    });
  }

  const data = result.visualization_data;
  if (data) {
    if ("tree_structure" in data) {
      options.push({
        id: "tree",
        label: "Tree",
        title: "The fitted tree",
        node: <TreeStructureChart data={data.tree_structure as TreeStructurePayload} />,
        scroll: true,
      });
    } else if ("shap_values" in data) {
      const m = result.metrics as Record<string, unknown>;
      options.push({
        id: "shap",
        label: "SHAP values",
        title: "Mean absolute SHAP value per feature",
        node: (
          <ShapValuesChart
            shapValues={data.shap_values as ShapValues}
            featureNames={
              result.feature_names?.length
                ? result.feature_names
                : Array.from({ length: result.n_features }, (_, i) => `feature_${i}`)
            }
            classLabels={(m.labels as string[] | undefined) ?? []}
          />
        ),
      });
    } else if ("linkage_matrix" in data) {
      options.push({
        id: "dendrogram",
        label: "Dendrogram",
        title: "How the samples merge",
        node: <DendrogramChart linkageMatrix={data.linkage_matrix as LinkageMatrix} />,
      });
    } else {
      options.push({ id: "other", label: "Model output", title: "Model-specific output", node: <VisualizationDump data={data} /> });
    }
  }

  return options;
}

function NoChart({ reason }: { reason: string }) {
  return <p className="m-0 max-w-md text-[24px] text-muted">{reason}</p>;
}

function VisualizationDump({ data }: { data: Record<string, unknown> }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 font-mono text-[24px]">
      {Object.entries(data).map(([key, value]) => (
        <Fragment key={key}>
          <dt className="text-muted">{key}</dt>
          <dd className="break-all text-ink">
            {Array.isArray(value) ? `[${value.length} values]` : JSON.stringify(value)}
          </dd>
        </Fragment>
      ))}
    </dl>
  );
}
