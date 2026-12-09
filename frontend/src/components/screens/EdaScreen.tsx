import { useEffect, useMemo, useState } from "react";
import { DistributionChart } from "../DistributionChart";
import { Figure } from "../charts/Figure";
import { ImbalanceBanner } from "../ImbalanceBanner";
import { MarginFacts, MarginLabel, ScreenPanel } from "../ScreenPanel";
import { Sparkline } from "../Sparkline";
import { middleMass } from "../../lib/distribution";
import { dataColorForIndex } from "../charts/chartTheme";
import type { DataProfileResponse } from "../../hooks/useDataset";
import type { components } from "../../types/api";

type ColumnSummary = components["schemas"]["ColumnSummary"];

interface EdaScreenProps {
  profile: DataProfileResponse;
}

/**
 * Step 2 (mockups/02-explore.html): the column list on the left is this
 * screen's only scroll region; the selected column's name is the h1, its
 * histogram is Fig. 2, six stats sit below, and the margin holds the dataset
 * facts and the target's class split. Arrow keys move the selection.
 */
export function EdaScreen({ profile }: EdaScreenProps) {
  const [imbalanceVisible, setImbalanceVisible] = useState(true);

  const orderedColumns = useMemo(() => {
    const target = profile.columns.filter((c) => c.is_target);
    const rest = profile.columns.filter((c) => !c.is_target);
    return [...target, ...rest];
  }, [profile.columns]);

  // The target is listed first; the centre opens on the first other column,
  // with the target's class split shown in the margin (mockups/02-explore.html).
  // An ID column is listed but never the opening view: its chart says nothing.
  const firstFeature = orderedColumns.findIndex((c) => !c.is_target && c.role !== "id");
  const [selectedIndex, setSelectedIndex] = useState(firstFeature >= 0 ? firstFeature : 0);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedIndex((i) => Math.min(orderedColumns.length - 1, i + 1));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedIndex((i) => Math.max(0, i - 1));
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [orderedColumns.length]);

  const selected = orderedColumns[selectedIndex] ?? orderedColumns[0] ?? null;
  const targetColumn = profile.columns.find((c) => c.is_target);

  return (
    <ScreenPanel
      gap={48}
      margin={
        <>
          <div>
            <MarginLabel>Dataset</MarginLabel>
            <MarginFacts rows={[["Rows", profile.n_rows.toLocaleString()], ["Type", profile.data_type]]} />
          </div>
          {targetColumn && targetColumn.distribution.kind === "categorical" && (
            <ClassSplit column={targetColumn} />
          )}
          {profile.notes && profile.notes.length > 0 && <Notes notes={profile.notes} />}
          {profile.class_imbalance && imbalanceVisible && (
            <ImbalanceBanner info={profile.class_imbalance} onDismiss={() => setImbalanceVisible(false)} />
          )}
        </>
      }
    >
      <div className="grid min-h-0 flex-1 grid-cols-[380px_minmax(0,1fr)] gap-12">
        <div
          role="listbox"
          aria-label="Columns"
          className="flex min-h-0 flex-col gap-1 overflow-y-auto border border-rule px-2 py-2.5"
        >
          <div className="flex justify-between px-2 pb-2.5 pt-1 font-mono text-[24px] text-muted">
            <span>{orderedColumns.length} columns</span>
            {orderedColumns.length > 10 && <span>scrolls ↓</span>}
          </div>
          {orderedColumns.map((column, index) => {
            const isSelected = index === selectedIndex;
            return (
              <button
                key={column.name}
                type="button"
                role="option"
                aria-selected={isSelected}
                onClick={() => setSelectedIndex(index)}
                // The row truncates long names; hovering shows the whole one.
                title={column.name}
                className={`flex w-full shrink-0 items-center justify-between border-l-4 py-3 pr-3.5 pl-3 text-left text-[24px] ${
                  isSelected ? "border-l-ink bg-surface-alt font-semibold" : "border-l-transparent font-normal"
                }`}
              >
                <span className="min-w-0 truncate">
                  {column.name}
                  {column.is_target && <span className="ml-2 font-mono text-[24px] text-accent">target</span>}
                  {column.role === "id" && <span title="Different in every row: not used for training" className="ml-2 font-mono text-[24px] text-muted">ID</span>}
                  {column.role === "date" && <span className="ml-2 font-mono text-[24px] text-muted">days</span>}
                </span>
                <Sparkline
                  column={column}
                  color={
                    column.is_target
                      ? "var(--color-accent)"
                      : isSelected
                        ? "var(--color-ink)"
                        : "var(--color-data-4)"
                  }
                />
              </button>
            );
          })}
        </div>

        {selected && <ColumnDetail column={selected} />}
      </div>
    </ScreenPanel>
  );
}

function ColumnDetail({ column }: { column: ColumnSummary }) {
  const highlight = middleMass(column);
  const f = (v: number | null | undefined) => (v != null ? v.toFixed(3) : "—");
  const missing = `${column.missing_count} (${(column.missing_pct * 100).toFixed(0)}%)`;

  const isDate = column.role === "date" && column.first_date != null;
  const stats: [string, string][] = isDate
    ? [
        ["First date", column.first_date ?? "—"],
        ["Last date", column.last_date ?? "—"],
        ["Missing", missing],
      ]
    : column.dtype === "numeric"
      ? [
          ["Mean", f(column.mean)],
          ["Std dev", f(column.std)],
          ["Min", f(column.min)],
          ["Max", f(column.max)],
          ["Median", f(column.median)],
          ["Missing", missing],
        ]
      : [
          [
            "Most common",
            column.top_value != null ? `${column.top_value} (${column.top_value_freq})` : "—",
          ],
          ["Unique", String(column.unique_count)],
          ["Missing", missing],
        ];

  return (
    <div className="flex min-h-0 min-w-0 flex-col gap-[14px]">
      <h1 title={column.name} className="m-0 truncate font-serif text-[56px] leading-[1.1] font-semibold">
        {column.name}
      </h1>
      <Figure
        n={2}
        title={isDate ? `${column.first_date} to ${column.last_date}, ${column.span_days} days` : (highlight?.title ?? "Distribution")}
        caption={isDate ? `Rows per ${column.period}.` : undefined}
        className="mt-0"
      >
        <DistributionChart column={column} className="h-[318px]" />
      </Figure>
      <dl className="m-0 mt-auto grid grid-cols-3 gap-x-6 gap-y-3 border-t border-rule pt-3.5">
        {stats.map(([label, value]) => (
          <div key={label} className="min-w-0">
            <dt className="font-mono text-[24px] text-muted">{label}</dt>
            <dd className="m-0 truncate font-mono text-[40px] font-medium">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

const MAX_NOTES = 3;

/** What was tidied or set aside at upload: one plain line each (dates turned
 * into days, ID columns left out, odd spellings merged, ...). */
function Notes({ notes }: { notes: string[] }) {
  const shown = notes.slice(0, MAX_NOTES);
  return (
    <div>
      <MarginLabel>Tidied at upload</MarginLabel>
      <ul className="m-0 flex list-none flex-col gap-2 p-0 text-[24px] leading-snug">
        {shown.map((note) => (
          <li key={note}>{note}</li>
        ))}
        {notes.length > shown.length && <li className="text-muted">and {notes.length - shown.length} more</li>}
      </ul>
    </div>
  );
}

/** The target's class split as one proportional bar with its counts. */
function ClassSplit({ column }: { column: ColumnSummary }) {
  const dist = column.distribution;
  if (dist.kind !== "categorical") return null;
  const total = dist.counts.reduce((a, b) => a + b, 0) + dist.other_count;
  if (total === 0) return null;
  const parts = dist.categories.map((name, i) => ({ name, count: dist.counts[i] }));
  if (dist.other_count > 0) parts.push({ name: "other", count: dist.other_count });
  const colour = (i: number) => (i === 1 ? "var(--color-accent)" : dataColorForIndex(i === 0 ? 0 : i));

  return (
    <div>
      <MarginLabel>Target classes</MarginLabel>
      <div className="my-2.5 flex h-[22px]" role="img" aria-label={parts.map((p) => `${p.name} ${p.count}`).join(", ")}>
        {parts.map((p, i) => (
          <div key={p.name} style={{ width: `${(p.count / total) * 100}%`, background: colour(i) }} />
        ))}
      </div>
      <div className="flex flex-wrap justify-between gap-x-4 text-[24px]">
        {parts.map((p, i) => (
          <span key={p.name} style={i === 1 ? { color: "var(--color-accent)" } : undefined}>
            {p.name} {p.count}
          </span>
        ))}
      </div>
    </div>
  );
}
