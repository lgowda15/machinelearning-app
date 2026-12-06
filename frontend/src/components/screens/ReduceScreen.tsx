import { useEffect } from "react";
import { CumulativeVarianceChart } from "../charts/CumulativeVarianceChart";
import { Figure } from "../charts/Figure";
import { MarginLabel, MarginNote, ScreenPanel } from "../ScreenPanel";
import type { useDimensionReduction } from "../../hooks/useDimensionReduction";
import type { DataProfileResponse } from "../../hooks/useDataset";

interface ReduceScreenProps {
  profile: DataProfileResponse;
  reduction: ReturnType<typeof useDimensionReduction>;
}

/** Step 2b (mockups/02b-reduce.html), optional. The choice itself is made
 * with the action bar's two buttons, which carry identical weight in meaning:
 * neither is suggested. The big numbers live in the margin. */
export function ReduceScreen({ profile, reduction }: ReduceScreenProps) {
  const { dataId, preview, error, load } = reduction;

  useEffect(() => {
    load(profile.data_id);
  }, [profile.data_id, load]);

  const current = dataId === profile.data_id ? preview : null;
  const nFeatures = profile.n_model_features;
  const kept = current ? current.cumulativeExplainedVariance[current.nComponents - 1] : null;

  return (
    <ScreenPanel
      marginWidth={480}
      margin={
        <>
          <div>
            <MarginLabel>Before → after</MarginLabel>
            <div className="font-serif text-[104px] leading-[1.1] font-medium whitespace-nowrap">
              {nFeatures} → {current?.nComponents ?? "…"}
            </div>
            <div>features → components</div>
          </div>
          <div>
            <div className="font-serif text-[128px] leading-[1.1] font-medium whitespace-nowrap">
              {kept != null ? `${(kept * 100).toFixed(1)}%` : "…"}
            </div>
            <div>of the variance kept</div>
          </div>
          <div>
            <i>What PCA does:</i> merges correlated features into fewer axes.
          </div>
          <div>
            <MarginNote>
              Fitted on all {profile.n_rows.toLocaleString()} rows; reused for predictions. Method: Group 15's PCA.
            </MarginNote>
          </div>
        </>
      }
    >
      <h1 className="m-0 font-serif text-[68px] leading-[1.1] font-semibold">Reduce dimensions?</h1>

      {current ? (
        <Figure
          n={1}
          title="Explained variance by component"
          className="flex-1"
          caption="Bars: variance per component. Line: running total. Dashed: the 95% target."
        >
          <CumulativeVarianceChart
            className="h-[440px]"
            explainedVarianceRatio={current.explainedVarianceRatio}
            cumulativeExplainedVariance={current.cumulativeExplainedVariance}
          />
        </Figure>
      ) : (
        !error && <p className="text-[28px] text-muted">Calculating explained variance…</p>
      )}

      {error && (
        <div role="alert" className="flex items-center justify-between gap-4 border border-rule border-l-4 border-l-accent bg-surface-alt px-6 py-3">
          <p className="m-0 text-[28px]">Dimension reduction request failed: {error.message}</p>
          <button type="button" onClick={() => load(profile.data_id)} className="btn-secondary !px-6 !py-2">
            Retry
          </button>
        </div>
      )}
    </ScreenPanel>
  );
}
