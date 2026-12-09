import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { ModelSelectionScreen } from "./ModelSelectionScreen";
import type { Compatibility } from "../../hooks/useModels";

const model = (key: string, name: string, type = "classifier") => ({
  key,
  model_name: name,
  model_type: type,
  default_hyperparameters: {},
});

const compatibility: Compatibility = {
  dataType: "classification",
  compatible: [model("cart", "CART")],
  incompatible: [
    { ...model("cnn", "CNN"), reason: "Needs 28×28 images as 784 pixel columns; this data has 30 columns." },
    { ...model("rnn", "RNN", "regressor"), reason: "Needs exactly 6 columns (3 time steps × 2 values); this data has 30." },
  ],
};

function renderScreen() {
  render(
    <ModelSelectionScreen
      models={[]}
      compatibility={compatibility}
      loading={false}
      error={null}
      selected={[]}
      onToggle={() => {}}
    />,
  );
}

describe("ModelSelectionScreen unavailable models", () => {
  it("shows each reason once, with the models it rules out", () => {
    render(
      <ModelSelectionScreen
        models={[]}
        compatibility={{
          ...compatibility,
          incompatible: [
            { ...model("rnn", "RNN", "regressor"), reason: "Predicts a number; this target is a category." },
            { ...model("gru", "GRU", "regressor"), reason: "Predicts a number; this target is a category." },
            compatibility.incompatible[0],
          ],
        }}
        loading={false}
        error={null}
        selected={[]}
        onToggle={() => {}}
      />,
    );
    expect(screen.getAllByText(/Predicts a number; this target is a category/)).toHaveLength(1);
    expect(screen.getByText("RNN, GRU")).toBeInTheDocument();
    expect(screen.getByText(/Needs 28×28 images as 784 pixel columns; this data has 30 columns:/)).toBeInTheDocument();
  });

  it("can't be selected: only compatible models are buttons", () => {
    renderScreen();
    expect(screen.getAllByRole("button").map((b) => b.textContent)).toEqual([expect.stringContaining("CART")]);
  });
});
