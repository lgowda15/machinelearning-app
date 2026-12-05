import { useEffect, type ReactNode } from "react";
import { CumulativeVarianceChart } from "../charts/CumulativeVarianceChart";
import { ScreenHeader } from "../ScreenHeader";
import { ScreenPanel } from "../ScreenPanel";
import type { useDimensionReduction } from "../../hooks/useDimensionReduction";
import type { DataProfileResponse } from "../../hooks/useDataset";

interface ReduceScreenProps {
  profile: DataProfileResponse;
  reduction: ReturnType<typeof useDimensionReduction>;
  onChoose: (apply: boolean) => void;
}

/** Optional step between EDA and Model selection, no scroll. Both choices
 * carry identical visual weight -- neither is suggested. */
export function ReduceScreen({ profile, reduction, onChoose }: ReduceScreenProps) {
  const { dataId, preview, choice, loading, error, load } = reduction;

  useEffect(() => {
    load(profile.data_id);
  }, [profile.data_id, load]);

  const current = dataId === profile.data_id ? preview : null;
  const nFeatures = profile.n_model_features;

  return (
    <ScreenPanel>
      <ScreenHeader
        title="Reduce dimensions?"
        description="Optional. Principal component analysis (PCA) replaces the features with components."
      />

      <dl className="mb-3 grid shrink-0 grid-cols-3 gap-3">
        <Stat label="Original columns (excl. target)" value={profile.n_original_columns} />
        <Stat label="Model features (after encoding)" value={nFeatures} />
        <Stat label="Components for 95% variance" value={current?.nComponents} />
      </dl>

      <div className="min-h-0 flex-1 rounded-panel border border-rule bg-surface p-3">
        {current ? (
          <CumulativeVarianceChart
            explainedVarianceRatio={current.explainedVarianceRatio}
            cumulativeExplainedVariance={current.cumulativeExplainedVariance}
          />
        ) : (
          !error && <p className="text-sm text-muted">Calculating explained variance…</p>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="mt-3 flex shrink-0 items-center justify-between gap-3 rounded-panel border border-rule bg-ground px-4 py-2"
        >
          <p className="text-sm text-ink">Dimension reduction request failed: {error.message}</p>
          <button
            type="button"
            onClick={() => load(profile.data_id)}
            className="cursor-pointer rounded-panel border border-rule px-3 py-1 text-sm text-ink"
          >
            Retry
          </button>
        </div>
      )}

      {current && (
        <div className="mt-3 flex shrink-0 justify-center gap-4">
          <ChoiceButton selected={choice === true} disabled={loading} onClick={() => onChoose(true)}>
            Reduce to {current.nComponents} components
          </ChoiceButton>
          <ChoiceButton selected={choice === false} disabled={loading} onClick={() => onChoose(false)}>
            Keep all {nFeatures} features
          </ChoiceButton>
        </div>
      )}
    </ScreenPanel>
  );
}

function Stat({ label, value }: { label: string; value: number | null | undefined }) {
  return (
    <div className="rounded-panel border border-rule bg-ground px-3 py-2">
      <dt className="text-xs uppercase tracking-wide text-muted">{label}</dt>
      <dd className="font-mono text-2xl text-ink">{value ?? "—"}</dd>
    </div>
  );
}

function ChoiceButton({
  selected,
  disabled,
  onClick,
  children,
}: {
  selected: boolean;
  disabled: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      disabled={disabled}
      onClick={onClick}
      className={`min-w-64 cursor-pointer rounded-panel border border-orange-700 bg-orange-700 px-5 py-2.5 text-sm font-medium text-white hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60 ${selected ? "ring-2 ring-signal ring-offset-2" : ""}`}
    >
      {selected && <span aria-hidden="true">✓ </span>}
      {children}
    </button>
  );
}
