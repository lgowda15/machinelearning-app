import type { components } from "../types/api";

type TrainedModelResponse = components["schemas"]["TrainedModelResponse"];

/** Number of rows in the test split, where the result carries enough to tell. */
export function testRowCount(result: TrainedModelResponse): number | null {
  const m = result.metrics as Record<string, unknown>;
  if (result.model_type === "classifier" && Array.isArray(m.confusion_matrix)) {
    return (m.confusion_matrix as number[][]).flat().reduce((a, b) => a + b, 0);
  }
  const plot = result.plot_data as { y_true?: number[]; points?: number[][] } | null;
  if (plot?.y_true) return plot.y_true.length;
  if (plot?.points) return plot.points.length;
  return null;
}
