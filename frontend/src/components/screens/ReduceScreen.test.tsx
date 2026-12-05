import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../../App";
import type { DataProfileResponse } from "../../hooks/useDataset";

// Rendered through App so that offered/not-offered routing and Back are
// covered along with the screen itself.
const { GET, POST, server } = vi.hoisted(() => ({
  GET: vi.fn(),
  POST: vi.fn(),
  server: { offered: true, applied: false },
}));

vi.mock("../../api/client", () => ({ apiClient: { GET, POST } }));
vi.mock("./StartScreen", () => ({
  StartScreen: ({ onBegin }: { onBegin: () => void }) => <button onClick={onBegin}>Begin</button>,
}));
vi.mock("./UploadScreen", () => ({
  UploadScreen: ({ onProfile }: { onProfile: (p: DataProfileResponse) => void }) => (
    <button onClick={() => onProfile(profile())}>set-profile</button>
  ),
}));
vi.mock("./EdaScreen", () => ({ EdaScreen: () => <div>eda</div> }));
vi.mock("./ModelSelectionScreen", () => ({
  ModelSelectionScreen: ({ pcaComponents }: { pcaComponents: number | null }) => (
    <div>models, components: {pcaComponents ?? "none"}</div>
  ),
}));

function profile(): DataProfileResponse {
  return {
    data_id: "d1",
    source: "wide.csv",
    n_rows: 100,
    n_columns: 31,
    data_type: "classification",
    target_column: "target",
    columns: [],
    n_original_columns: 30,
    n_model_features: 30,
    pca_offered: server.offered,
    pca_applied: server.applied,
  };
}

const reduceCalls = () =>
  POST.mock.calls
    .filter(([url]) => url === "/api/data/{data_id}/reduce-dimensions")
    .map(([, options]) => options.body.apply);

beforeEach(() => {
  server.offered = true;
  server.applied = false;
  GET.mockReset().mockImplementation(async (url: string) =>
    url === "/api/data/{data_id}" ? { data: profile() } : { data: { models: [] } },
  );
  POST.mockReset().mockImplementation(async (url: string, options: { body: { apply: boolean } }) => {
    if (url === "/api/models/compatible") {
      return { data: { data_type: "classification", compatible: [], incompatible: [] } };
    }
    server.applied = options.body.apply;
    return {
      data: server.applied
        ? {
            reduction_applied: true,
            n_components: 2,
            explained_variance_ratio: [0.8, 0.16],
            cumulative_explained_variance: [0.8, 0.96],
            n_original_columns: 30,
            n_model_features: 30,
          }
        : { reduction_applied: false, n_original_columns: 30, n_model_features: 30 },
    };
  });
});

async function continueFromEda() {
  const user = userEvent.setup();
  render(<App />);
  await user.click(screen.getByText("Begin"));
  await user.click(screen.getByText("set-profile"));
  await user.click(screen.getByRole("button", { name: "Continue" })); // -> eda
  await user.click(screen.getByRole("button", { name: "Continue" }));
  return user;
}

const button = (name: string) => screen.findByRole("button", { name: new RegExp(name) });

describe("Reduce dimensions step", () => {
  it("is skipped, and absent from the indicator, when PCA is not offered", async () => {
    server.offered = false;
    await continueFromEda();

    expect(screen.getByText("models, components: none")).toBeInTheDocument();
    expect(screen.queryByText("Reduce (optional)")).not.toBeInTheDocument();
    expect(reduceCalls()).toEqual([]);
  });

  it("previews without leaving PCA applied, and preselects nothing", async () => {
    await continueFromEda();

    expect(await button("Reduce to 2 components")).toHaveAttribute("aria-pressed", "false");
    expect(await button("Keep all 30 features")).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText("Reduce (optional)")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue" })).toBeDisabled();
    expect(reduceCalls()).toEqual([true, false]);
    expect(server.applied).toBe(false);
  });

  it("applies PCA, moves on, and restores the choice on Back", async () => {
    const user = await continueFromEda();

    await user.click(await button("Reduce to 2 components"));
    expect(await screen.findByText("models, components: 2")).toBeInTheDocument();
    expect(server.applied).toBe(true);

    await user.click(screen.getByRole("button", { name: "Back" }));
    expect(await button("Reduce to 2 components")).toHaveAttribute("aria-pressed", "true");
    // The cached preview is reused: no further apply/undo.
    expect(reduceCalls()).toEqual([true, false, true]);
  });

  it("keeps all features, moves on, and restores the choice on Back", async () => {
    const user = await continueFromEda();

    await user.click(await button("Keep all 30 features"));
    expect(await screen.findByText("models, components: none")).toBeInTheDocument();
    expect(server.applied).toBe(false);

    await user.click(screen.getByRole("button", { name: "Back" }));
    expect(await button("Keep all 30 features")).toHaveAttribute("aria-pressed", "true");
    expect(reduceCalls()).toEqual([true, false, false]);
  });

  it("shows a failed request and offers a retry", async () => {
    GET.mockImplementation(async (url: string) =>
      url === "/api/data/{data_id}"
        ? { error: { message: "No dataset found." } }
        : { data: { models: [] } },
    );
    await continueFromEda();

    expect(await screen.findByRole("alert")).toHaveTextContent("No dataset found.");
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });
});
