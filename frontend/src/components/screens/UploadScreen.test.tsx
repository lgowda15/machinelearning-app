import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { UploadScreen } from "./UploadScreen";

const { GET } = vi.hoisted(() => ({ GET: vi.fn() }));
vi.mock("../../api/client", () => ({ apiClient: { GET, POST: vi.fn() } }));

const props = { profile: null, onProfile: () => {}, testSize: 0.2, onTestSizeChange: () => {} };

describe("UploadScreen", () => {
  it("lists the sample datasets", async () => {
    GET.mockResolvedValueOnce({
      data: { samples: [{ id: "iris", name: "Iris", description: "Flowers", data_type: "classification", n_rows: 150, n_columns: 5 }] },
    });
    render(<UploadScreen {...props} />);
    expect(await screen.findByText("Iris")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows one plain line, not an empty list, when the backend can't be reached", async () => {
    GET.mockResolvedValueOnce({
      error: { code: "server_unreachable", message: "Can't reach the server. Is the backend running?", details: null },
    });
    render(<UploadScreen {...props} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Can't reach the server. Is the backend running?");
    expect(screen.queryByText("Iris")).not.toBeInTheDocument();
  });
});
