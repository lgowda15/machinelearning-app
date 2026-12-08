import { rampColor } from "./chartTheme";

interface ConfusionMatrixChartProps {
  confusionMatrix: number[][];
  labels: string[];
}

/** Screen 5's classifier chart. Rows are actual classes, columns predicted.
 * Cell colour is the confusion-matrix ramp (DESIGN.md SS3, low to high, by
 * count against the largest cell); counts are serif, ink on light cells and
 * paper on dark ones. Axes are labelled "Actual ..." and "Predicted ...". */
export function ConfusionMatrixChart({ confusionMatrix, labels }: ConfusionMatrixChartProps) {
  const n = confusionMatrix.length;
  const max = Math.max(...confusionMatrix.flat(), 1);

  // The table fills its figure and the rows share the height; 36px is the
  // least a row may shrink to for a many-class matrix.
  const minCellHeight = 36;
  const countSize = n <= 2 ? 76 : n <= 4 ? 52 : n <= 6 ? 36 : 24;

  return (
    <div className="h-full">
      <table
        className="w-full border-separate text-center text-[24px]"
        style={{ borderSpacing: 6, tableLayout: "fixed", height: "100%" }}
      >
        <colgroup>
          <col style={{ width: 190 }} />
          {labels.map((label) => (
            <col key={label} />
          ))}
        </colgroup>
        <thead>
          <tr>
            <td />
            {labels.map((label) => (
              <th key={label} scope="col" className="font-normal leading-tight text-muted">
                Predicted {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {confusionMatrix.map((row, i) => (
            <tr key={labels[i]}>
              <th scope="row" className="truncate text-left font-normal text-muted">
                Actual {labels[i]}
              </th>
              {row.map((count, j) => {
                const t = count / max;
                return (
                  <td
                    key={labels[j]}
                    className="p-0 text-center align-middle font-serif font-medium"
                    style={{
                      background: rampColor(t),
                      color: t >= 0.5 ? "var(--color-ground)" : "var(--color-ink)",
                      fontSize: countSize,
                      height: minCellHeight,
                    }}
                  >
                    {count}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
