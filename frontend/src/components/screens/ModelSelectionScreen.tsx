import { useState } from "react";
import { ModelCard } from "../ModelCard";
import { ScreenHeader } from "../ScreenHeader";
import { MarginLabel, ScreenPanel } from "../ScreenPanel";
import { nameStatesType, typeTextClass } from "../../lib/modelType";
import type { Compatibility } from "../../hooks/useModels";
import type { components } from "../../types/api";

type ModelSummary = components["schemas"]["ModelSummary"];

interface ModelSelectionScreenProps {
  models: ModelSummary[] | null;
  compatibility: Compatibility | null;
  loading: boolean;
  error: Error | null;
  selected: string[];
  onToggle: (key: string) => void;
  // Set only when PCA is applied to this dataset.
  pcaComponents?: number | null;
}

/** Models that can't be used, one line per distinct reason, in registry order. */
function groupByReason(models: { model_name: string; reason: string }[]): [string, string[]][] {
  const groups = new Map<string, string[]>();
  for (const { model_name, reason } of models) {
    const text = reason.replace(/\.$/, "");
    groups.set(text, [...(groups.get(text) ?? []), model_name]);
  }
  return [...groups];
}

/**
 * Step 3: the compatible models as cards in one bordered, scrolling list (the
 * screen's only scroll region); the models this data can't use sit at its foot
 * as one block: each reason once, then the models it rules out. The margin shows the focused model's default parameters.
 * Compatibility is a filter, never a recommendation (CLAUDE.md).
 */
export function ModelSelectionScreen({
  models,
  compatibility,
  loading,
  error,
  selected,
  onToggle,
  pcaComponents,
}: ModelSelectionScreenProps) {
  const [focusedKey, setFocusedKey] = useState<string | null>(null);

  if (loading || !models) {
    return (
      <ScreenPanel>
        <p className="m-0 text-[28px] text-muted">Loading model registry…</p>
      </ScreenPanel>
    );
  }
  if (error) {
    return (
      <ScreenPanel>
        <p className="m-0 text-[28px]">Model registry request failed: {error.message}</p>
      </ScreenPanel>
    );
  }
  if (!compatibility) {
    return (
      <ScreenPanel>
        <p className="m-0 text-[28px] text-muted">Checking compatibility with this dataset…</p>
      </ScreenPanel>
    );
  }

  const { compatible, incompatible, dataType } = compatibility;
  const focusedModel = compatible.find((m) => m.key === focusedKey) ?? compatible[0] ?? null;

  return (
    <ScreenPanel
      marginWidth={440}
      margin={
        <>
          <div>
            <MarginLabel>Detected data type</MarginLabel>
            <div className="font-mono">{dataType}</div>
          </div>
          {pcaComponents != null && (
            <div>
              <i>Models will train on {pcaComponents} principal components.</i>
            </div>
          )}
          {focusedModel ? <ModelDetail model={focusedModel} selected={selected.includes(focusedModel.key)} /> : (
            <p className="m-0 text-muted">No compatible models for this dataset.</p>
          )}
        </>
      }
    >
      <ScreenHeader title="Model selection" />

      <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto border border-rule p-2">
        <div className="grid shrink-0 grid-cols-2 gap-1">
          {compatible.map((model) => (
            <ModelCard
              key={model.key}
              model={model}
              selected={selected.includes(model.key)}
              focused={focusedModel?.key === model.key}
              onSelect={() => {
                setFocusedKey(model.key);
                onToggle(model.key);
              }}
            />
          ))}
        </div>

        {incompatible.length > 0 && (
          <div className="shrink-0 border-t border-rule pt-2">
            <div className="font-mono text-[24px] text-muted">Not available for this data</div>
            <ul className="m-0 list-none p-0 text-[24px] leading-snug text-muted">
              {groupByReason(incompatible).map(([reason, names]) => (
                <li key={reason}>
                  {reason}: <span className="text-ink">{names.join(", ")}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </ScreenPanel>
  );
}

function ModelDetail({ model, selected }: { model: ModelSummary; selected: boolean }) {
  const params = Object.entries(model.default_hyperparameters);
  const typeText = typeTextClass(model.model_type);

  return (
    <div>
      <div className="font-serif text-[30px] leading-[1.15] font-medium">{model.model_name}</div>
      <div className="mt-1 flex items-baseline justify-between font-mono text-[24px]">
        <span className={typeText}>{nameStatesType(model.model_name, model.model_type) ? "" : model.model_type}</span>
        <span className={selected ? "text-ink" : "text-muted"}>{selected ? "✓ selected" : "not selected"}</span>
      </div>

      <div className="mt-4">
        <MarginLabel>Default parameters</MarginLabel>
        {params.length > 0 ? (
          <dl className="m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-5 gap-y-1 font-mono text-[24px]">
            {params.map(([key, value]) => (
              <div key={key} className="contents">
                <dt className="truncate text-muted">{key}</dt>
                <dd className="m-0 truncate text-right">{String(value)}</dd>
              </div>
            ))}
          </dl>
        ) : (
          <p className="m-0 text-[24px] text-muted">No configurable parameters.</p>
        )}
      </div>
    </div>
  );
}
