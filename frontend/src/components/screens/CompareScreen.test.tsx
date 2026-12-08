import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { CompareScreen } from "./CompareScreen";
import { useComparison } from "../../hooks/useComparison";
import type { components } from "../../types/api";

type TrainResponse = components["schemas"]["TrainResponse"];

const { GET, POST } = vi.hoisted(() => ({ GET: vi.fn(), POST: vi.fn() }));

vi.mock("../../api/client", () => ({
  apiClient: { GET, POST },
}));

// App now instantiates useComparison() and passes it down (comparisonState
// is lifted so a report can be built regardless of which screen is
// mounted) -- mirror that wiring here instead of the screen owning the hook.
function Harness({ trainingResults }: { trainingResults: TrainResponse | null }) {
  const comparisonState = useComparison();
  return <CompareScreen trainingResults={trainingResults} comparisonState={comparisonState} />;
}

const trainingResults: TrainResponse = {
  training_id: "t1",
  data_id: "d1",
  test_size: 0.2,
  results: [
    {
      model_key: "logistic_regression",
      model_name: "Logistic Regression",
      model_type: "classifier",
      metrics: { accuracy: 0.9 },
      hyperparameters: {},
      training_time_seconds: 0.01,
      n_features: 4,
      feature_importance: null,
      visualization_data: null,
      plot_data: null,
    },
    {
      model_key: "other_classifier",
      model_name: "Other Classifier",
      model_type: "classifier",
      metrics: { accuracy: 0.8 },
      hyperparameters: {},
      training_time_seconds: 0.01,
      n_features: 4,
      feature_importance: null,
      visualization_data: null,
      plot_data: null,
    },
    {
      model_key: "kmeans",
      model_name: "K-Means",
      model_type: "clusterer",
      metrics: { silhouette_score: 0.5 },
      hyperparameters: {},
      training_time_seconds: 0.01,
      n_features: 4,
      feature_importance: null,
      visualization_data: null,
      plot_data: null,
    },
  ],
};

const comparison = (keys: [string, string, number][]) => ({
  data: {
    common_metrics: ["accuracy"],
    models: keys.map(([model_key, model_name, accuracy]) => ({
      training_id: "t1",
      model_key,
      model_name,
      model_type: "classifier",
      metrics: { accuracy },
    })),
  },
  error: undefined,
});

describe("CompareScreen", () => {
  beforeEach(() => {
    POST.mockReset();
  });

  it("shows a notice with fewer than two trained models", () => {
    render(<Harness trainingResults={null} />);
    expect(screen.getByText(/Train at least two models of the same type/)).toBeInTheDocument();
  });

  it("compares the same-type models in training order and plots one dot per model", async () => {
    POST.mockResolvedValueOnce(
      comparison([
        ["logistic_regression", "Logistic Regression", 0.9],
        ["other_classifier", "Other Classifier", 0.8],
      ]),
    );
    render(<Harness trainingResults={trainingResults} />);

    await waitFor(() => expect(POST).toHaveBeenCalledTimes(1));
    expect(POST).toHaveBeenCalledWith("/api/results/comparison", {
      body: {
        models: [
          { training_id: "t1", model_key: "logistic_regression" },
          { training_id: "t1", model_key: "other_classifier" },
        ],
      },
    });

    // Exact values are available on each marker (and on hover).
    expect(await screen.findByLabelText("Logistic Regression, Accuracy 0.9000")).toBeInTheDocument();
    expect(screen.getByLabelText("Other Classifier, Accuracy 0.8000")).toBeInTheDocument();
  });

  it("shows a model of a different type but disables it, and never sends it", async () => {
    POST.mockResolvedValueOnce(
      comparison([
        ["logistic_regression", "Logistic Regression", 0.9],
        ["other_classifier", "Other Classifier", 0.8],
      ]),
    );
    render(<Harness trainingResults={trainingResults} />);

    expect(screen.getByRole("button", { name: "K-Means" })).toBeDisabled();
    await waitFor(() => expect(POST).toHaveBeenCalledTimes(1));
    expect(JSON.stringify(POST.mock.calls[0][1])).not.toContain("kmeans");
  });

  it("re-compares when a model is switched off, and asks for two when fewer remain", async () => {
    const user = userEvent.setup();
    POST.mockResolvedValue(
      comparison([
        ["logistic_regression", "Logistic Regression", 0.9],
        ["other_classifier", "Other Classifier", 0.8],
      ]),
    );
    render(<Harness trainingResults={trainingResults} />);
    await waitFor(() => expect(POST).toHaveBeenCalledTimes(1));

    await user.click(screen.getByRole("button", { name: "Other Classifier" }));
    expect(await screen.findByText("Select at least two models to compare.")).toBeInTheDocument();
    expect(POST).toHaveBeenCalledTimes(1);
  });

  it("gives each regression metric its own axis and only says an axis is off zero when one is", async () => {
    const regressor = (key: string, name: string): TrainResponse["results"][number] => ({
      ...trainingResults.results[0],
      model_key: key,
      model_name: name,
      model_type: "regressor",
    });
    const regression: TrainResponse = { ...trainingResults, results: [regressor("a", "Model A"), regressor("b", "Model B")] };
    POST.mockResolvedValueOnce({
      data: {
        common_metrics: ["r2", "mae", "mse"],
        models: [
          ["a", "Model A", 0.4, 43, 3096],
          ["b", "Model B", 0.2, 60, 5000],
        ].map(([model_key, model_name, r2, mae, mse]) => ({
          training_id: "t1",
          model_key,
          model_name,
          model_type: "regressor",
          metrics: { r2, mae, mse },
        })),
      },
      error: undefined,
    });
    render(<Harness trainingResults={regression} />);

    expect(await screen.findByLabelText("Model A, MSE 3096.0000")).toBeInTheDocument();
    expect(screen.getByText(/Each metric on its own axis, models in the order you picked them/)).toBeInTheDocument();
    // R² starts at 0 here too, so the margin must not claim "none starts at zero".
    expect(screen.queryByText(/none starts at zero/)).not.toBeInTheDocument();
  });
});
