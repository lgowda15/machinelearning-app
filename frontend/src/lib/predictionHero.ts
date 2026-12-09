/** The prediction as one short headline: a class name, a number, or a cluster. */
export function formatHeroValue(value: unknown, modelType: string): string {
  if (typeof value === "number") {
    if (modelType === "clusterer") return value === -1 ? "Noise" : `Cluster ${value}`;
    return Number.isInteger(value) ? String(value) : value.toFixed(2);
  }
  return String(value);
}

/** 0.996 reads as ">99%", not a rounded-up 100%, and 0.002 as "<1%", not 0%. */
export function formatPercent(p: number): string {
  const rounded = Math.round(p * 100);
  if (p > 0 && rounded === 0) return "<1%";
  if (p < 1 && rounded === 100) return ">99%";
  return `${rounded}%`;
}

/** "benign 100% · malignant 0%", in the model's probability-column order. */
export function formatProbabilityLine(probabilities: number[], classLabels?: string[] | null): string {
  return probabilities
    .map((p, i) => `${classLabels?.[i] ?? `class ${i}`} ${formatPercent(p)}`)
    .join(" · ");
}
