"""Render the dataset x model matrix (JSON written by test_dataset_matrix.py
when MATRIX_REPORT is set) as markdown: a trained / incompatible grid, then
the reason for every incompatible pair, grouped so repeats read once.

    MATRIX_REPORT=matrix.json python -m pytest tests/test_dataset_matrix.py
    python -m tests.matrix_table matrix.json > matrix.md
"""
import json
import sys
from collections import defaultdict

PREFIX = "incompatible: "


def render(report: dict[str, str]) -> str:
    datasets: list[str] = []
    models: list[str] = []
    cells: dict[tuple[str, str], str] = {}
    for key, outcome in report.items():
        dataset, model = key.rsplit("|", 1)
        if dataset not in datasets:
            datasets.append(dataset)
        if model not in models:
            models.append(model)
        cells[(dataset, model)] = outcome

    lines = ["| dataset | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for dataset in datasets:
        row = ["trained" if cells.get((dataset, m)) == "trained" else "no" for m in models]
        row = ["✓" if c == "trained" else "✗" for c in row]
        lines.append(f"| {dataset} | " + " | ".join(row) + " |")
    lines += ["", "✓ trained, shows results and predicts a new row. ✗ marked incompatible, "
              "with the reason below, before training.", ""]

    for dataset in datasets:
        trained = [m for m in models if cells.get((dataset, m)) == "trained"]
        by_reason: dict[str, list[str]] = defaultdict(list)
        for m in models:
            outcome = cells.get((dataset, m), "")
            if outcome.startswith(PREFIX):
                by_reason[outcome[len(PREFIX):]].append(m)
        lines.append(f"**{dataset}** — trained ({len(trained)}): {', '.join(trained) or 'none'}")
        for reason, names in by_reason.items():
            lines.append(f"- incompatible: {', '.join(names)} — {reason}")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    with open(sys.argv[1]) as fh:
        print(render(json.load(fh)))
