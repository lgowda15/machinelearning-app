import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ChartSpec, ReportModel } from "./types";

/**
 * Regression for "the PDF has no charts": the report titled every chart but
 * left its area blank, because captureChartSvg tore the chart down before
 * svg2pdf drew it. svg2pdf needs a live, attached, non-empty <svg>, so these
 * tests wrap the real svg2pdf and check exactly that at the moment it is called.
 */
interface SeenSvg {
  attached: boolean;
  shapes: number;
  width: number;
  height: number;
  viewBox: string | null;
}
const seen: SeenSvg[] = [];

vi.mock("svg2pdf.js", async (importOriginal) => {
  const actual = await importOriginal<typeof import("svg2pdf.js")>();
  return {
    ...actual,
    svg2pdf: (element: SVGSVGElement, ...rest: unknown[]) => {
      seen.push({
        attached: element.isConnected,
        shapes: element.querySelectorAll("path, rect, circle, line, polygon, text").length,
        width: Number(element.getAttribute("width")),
        height: Number(element.getAttribute("height")),
        viewBox: element.getAttribute("viewBox"),
      });
      return (actual.svg2pdf as (...a: unknown[]) => Promise<unknown>)(element, ...rest);
    },
  };
});

const { renderReportPdf } = await import("./renderReportPdf");

const column = {
  name: "a",
  dtype: "numeric" as const,
  is_target: false,
  missing_count: 0,
  missing_pct: 0,
  unique_count: 5,
  distribution: { kind: "numeric" as const, bin_edges: [0, 1, 2, 3], counts: [2, 5, 3] },
};

// One spec per chart that is drawn as an <svg> (the confusion matrix and the
// tree summary are tables and text in the PDF, not svg2pdf charts).
const SVG_CHARTS: ChartSpec[] = [
  { kind: "distribution", title: "Distribution", column, targetAccentVar: "var(--color-accent)" },
  { kind: "feature-importance", title: "Feature importance", featureImportance: { a: 0.6, b: 0.4 } },
  {
    kind: "cluster-scatter",
    title: "Cluster scatter",
    points: [[0, 0], [1, 1], [5, 5], [6, 5]],
    labels: [0, 0, 1, 1],
  },
  { kind: "predicted-vs-actual", title: "Predicted vs actual", yTrue: [1, 2, 3, 4], yPred: [1.1, 1.9, 3.2, 3.8] },
  { kind: "variance-plot", title: "Variance", explainedVarianceRatio: [0.6, 0.3, 0.1] },
  {
    kind: "shap-values",
    title: "SHAP",
    shapValues: [[[0.2, -0.1], [0.1, 0.3]], [[-0.2, 0.1], [0.4, -0.3]]],
    featureNames: ["a", "b"],
    classLabels: ["x", "y"],
  } as ChartSpec,
  {
    kind: "dendrogram",
    title: "Dendrogram",
    linkageMatrix: [
      [0, 1, 0.5, 2],
      [3, 2, 1.0, 3],
    ],
  },
];

function modelWith(charts: ChartSpec[]): ReportModel {
  return {
    summary: {
      datasetName: "d.csv",
      nRows: 10,
      nCols: 3,
      target: "t",
      dataType: "classification",
      testSize: 0.2,
      modelDisplayNames: ["M"],
      generatedAt: "2026-01-01T00:00:00.000Z",
    },
    preprocessing: { pcaApplied: false, pcaSummary: "PCA: not applied." },
    dataset: { imbalance: undefined, columns: [], truncatedColumnsCount: 0, distributionCharts: [] },
    models: [
      { key: "m", displayName: "M", modelType: "classifier", hyperparameters: {}, metrics: {}, charts },
    ],
    comparison: null,
    prediction: null,
  };
}

describe("renderReportPdf charts", () => {
  beforeEach(() => {
    seen.length = 0;
    document.body.innerHTML = "";
  });

  it.each(SVG_CHARTS.map((c) => [c.kind, c] as const))(
    "%s reaches svg2pdf attached to the document and not empty",
    async (_kind, spec) => {
      await renderReportPdf(modelWith([spec]));

      expect(seen).toHaveLength(1);
      expect(seen[0].attached).toBe(true);
      expect(seen[0].shapes).toBeGreaterThan(0);
      expect(seen[0].width).toBeGreaterThan(0);
      expect(seen[0].height).toBeGreaterThan(0);
      // svg2pdf scales a chart to its slot by its viewBox; without one a chart
      // is drawn at 1:1 and runs off the page.
      expect(seen[0].viewBox).toBe(`0 0 ${seen[0].width} ${seen[0].height}`);
    },
  );

  it("removes every off-screen chart container once the PDF is built", async () => {
    await renderReportPdf(modelWith(SVG_CHARTS));
    expect(seen).toHaveLength(SVG_CHARTS.length);
    expect(document.body.querySelectorAll("svg")).toHaveLength(0);
    expect(document.body.children).toHaveLength(0);
  });

  it("fails loudly, instead of printing a blank figure, when a chart renders an empty svg", async () => {
    const empty: ChartSpec = { kind: "feature-importance", title: "Empty", featureImportance: {} };
    await expect(renderReportPdf(modelWith([empty]))).rejects.toThrow(/empty|did not render/);
    expect(document.body.children).toHaveLength(0);
  });
});
