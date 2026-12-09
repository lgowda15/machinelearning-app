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

describe("ModelSelectionScreen disabled cards", () => {
  it("shows each unavailable model with its own reason, in words a person can act on", () => {
    renderScreen();
    expect(screen.getByText(/Needs 28×28 images as 784 pixel columns; this data has 30 columns\./)).toBeInTheDocument();
    expect(screen.getByText(/Needs exactly 6 columns \(3 time steps × 2 values\); this data has 30\./)).toBeInTheDocument();
  });

  it("can't be selected: disabled cards are not buttons", () => {
    renderScreen();
    expect(screen.getAllByRole("button").map((b) => b.textContent)).toEqual([expect.stringContaining("CART")]);
    expect(screen.getByRole("group", { name: "CNN, not available" })).toHaveAttribute("aria-disabled", "true");
  });

  it("sets the reason at 24px or larger", () => {
    renderScreen();
    const reason = screen.getByText(/Needs 28×28 images/);
    expect(reason.className).toMatch(/text-\[(2[4-9]|[3-9]\d)px\]/);
  });
});
