import { describe, expect, it } from "vitest";
import { canPredictNewRows, formatHeroValue, formatPercent, formatProbabilityLine } from "./predictionHero";

describe("predictionHero", () => {
  it("labels every class", () => {
    expect(formatProbabilityLine([1, 0], ["benign", "malignant"])).toBe("benign 100% · malignant 0%");
  });

  it("never rounds a near-certain or near-zero probability to a flat 100% or 0%", () => {
    expect(formatPercent(0.996)).toBe(">99%");
    expect(formatPercent(0.002)).toBe("<1%");
    expect(formatPercent(0.5)).toBe("50%");
  });

  it("falls back to class numbers when the backend sent no names", () => {
    expect(formatProbabilityLine([0.25, 0.75])).toBe("class 0 25% · class 1 75%");
  });

  it("formats classes, numbers and clusters", () => {
    expect(formatHeroValue("setosa", "classifier")).toBe("setosa");
    expect(formatHeroValue(151.2345, "regressor")).toBe("151.23");
    expect(formatHeroValue(2, "clusterer")).toBe("Cluster 2");
    expect(formatHeroValue(-1, "clusterer")).toBe("Noise");
  });

  it("knows which clusterers cannot score new rows", () => {
    expect(canPredictNewRows("dbscan")).toBe(false);
    expect(canPredictNewRows("hierarchical_clustering")).toBe(false);
    expect(canPredictNewRows("kmeans")).toBe(true);
  });
});
