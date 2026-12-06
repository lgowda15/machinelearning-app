/** Display names and a stable order for the metrics a comparison can share.
 * The order is a presentation convention, not a ranking of anything. */
const LABELS: Record<string, string> = {
  accuracy: "Accuracy",
  precision: "Precision",
  recall: "Recall",
  f1: "F1",
  r2: "R²",
  mae: "MAE",
  rmse: "RMSE",
  mse: "MSE",
  silhouette_score: "Silhouette",
  davies_bouldin_score: "Davies–Bouldin",
  inertia: "Inertia",
};

const ORDER = Object.keys(LABELS);

export const metricLabel = (key: string): string => LABELS[key] ?? key;

export function sortMetrics(keys: string[]): string[] {
  const rank = (k: string) => (ORDER.includes(k) ? ORDER.indexOf(k) : ORDER.length);
  return [...keys].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}
