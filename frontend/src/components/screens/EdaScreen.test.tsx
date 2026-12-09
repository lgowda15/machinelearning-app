import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { EdaScreen } from "./EdaScreen";
import type { DataProfileResponse } from "../../hooks/useDataset";
import type { components } from "../../types/api";

type ColumnSummary = components["schemas"]["ColumnSummary"];

const LONG = "worst concave points of the largest nucleus";

function column(name: string, isTarget = false): ColumnSummary {
  return {
    name,
    dtype: "numeric",
    role: isTarget ? "target" : "feature",
    is_target: isTarget,
    missing_count: 0,
    missing_pct: 0,
    unique_count: 5,
    mean: 1,
    std: 1,
    min: 0,
    max: 2,
    median: 1,
    distribution: { kind: "numeric", bin_edges: [0, 1, 2], counts: [3, 4] },
  };
}

const profile: DataProfileResponse = {
  data_id: "d1",
  source: "x.csv",
  n_rows: 10,
  n_columns: 3,
  data_type: "regression",
  target_column: "y",
  columns: [column("y", true), column("short"), column(LONG)],
  notes: [],
};

describe("EdaScreen", () => {
  it("shows a column's full name on hover in the list, where the row truncates it", () => {
    render(<EdaScreen profile={profile} />);
    const rows = screen.getAllByRole("option");
    expect(rows.map((r) => r.getAttribute("title"))).toEqual(["y", "short", LONG]);
  });

  it("shows the selected column's full name on hover in the heading", () => {
    render(<EdaScreen profile={profile} />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveAttribute("title", "short");
  });

  it("shows what was tidied at upload as one plain line each", () => {
    const notes = [
      "'when' holds dates; it is used as days since the first date (2024-03-01).",
      "'customer_id' is different in every row, so it is treated as an ID and not used for training.",
    ];
    render(<EdaScreen profile={{ ...profile, notes }} />);
    expect(screen.getByText("Tidied at upload")).toBeInTheDocument();
    for (const note of notes) expect(screen.getByText(note)).toBeInTheDocument();
  });

  it("tags ID and date columns in the list", () => {
    const columns = [column("y", true), { ...column("customer_id"), role: "id" as const }, { ...column("when"), role: "date" as const }];
    render(<EdaScreen profile={{ ...profile, columns }} />);
    expect(screen.getByText("ID · not used")).toBeInTheDocument();
    expect(screen.getByText("days")).toBeInTheDocument();
  });
});
