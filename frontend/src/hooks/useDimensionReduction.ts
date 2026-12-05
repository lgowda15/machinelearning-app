import { useCallback, useRef, useState } from "react";
import { apiClient } from "../api/client";
import { describeApiError } from "../api/errors";
import type { components } from "../types/api";

type ReduceResponse = components["schemas"]["DimensionalityReduceResponse"];

export interface VariancePreview {
  nComponents: number;
  explainedVarianceRatio: number[];
  cumulativeExplainedVariance: number[];
}

interface ReductionState {
  dataId: string | null;
  preview: VariancePreview | null;
  // true = reduced, false = kept all features, null = not chosen yet.
  choice: boolean | null;
}

const EMPTY: ReductionState = { dataId: null, preview: null, choice: null };

async function postReduce(dataId: string, apply: boolean): Promise<ReduceResponse> {
  const { data, error } = await apiClient.POST("/api/data/{data_id}/reduce-dimensions", {
    params: { path: { data_id: dataId } },
    body: { apply },
  });
  if (error) throw new Error(describeApiError(error));
  return data;
}

function toPreview(response: ReduceResponse): VariancePreview {
  const { n_components, explained_variance_ratio, cumulative_explained_variance } = response;
  if (n_components == null || !explained_variance_ratio || !cumulative_explained_variance) {
    throw new Error("The reduction response is missing its explained-variance figures.");
  }
  return {
    nComponents: n_components,
    explainedVarianceRatio: explained_variance_ratio,
    cumulativeExplainedVariance: cumulative_explained_variance,
  };
}

/**
 * State for the optional "Reduce dimensions?" step, owned by App so it
 * outlives the screen.
 *
 * The backend only reports explained variance in the apply=true response, so
 * the first visit applies, keeps the figures here, and undoes it with
 * apply=false (unless the dataset already had PCA applied). The real state is
 * only set by `choose`.
 */
export function useDimensionReduction() {
  const [state, setState] = useState<ReductionState>(EMPTY);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<Error | null>(null);

  const previews = useRef(new Map<string, VariancePreview>());
  const chosen = useRef(new Set<string>());
  // Datasets whose preview was applied but not yet successfully undone.
  const pendingUndo = useRef(new Set<string>());
  const inFlight = useRef(new Map<string, Promise<void>>());

  const load = useCallback((dataId: string): Promise<void> => {
    const running = inFlight.current.get(dataId);
    if (running) return running;

    async function run() {
      setLoading(true);
      setError(null);
      try {
        const { data: profile, error: fetchError } = await apiClient.GET("/api/data/{data_id}", {
          params: { path: { data_id: dataId } },
        });
        if (fetchError) throw new Error(describeApiError(fetchError));
        const needsUndo = pendingUndo.current.has(dataId);
        const applied = !needsUndo && profile.pca_applied === true;

        let preview = previews.current.get(dataId);
        if (!preview || needsUndo) {
          if (!applied) pendingUndo.current.add(dataId);
          preview = toPreview(await postReduce(dataId, true));
          if (!applied) {
            await postReduce(dataId, false);
            pendingUndo.current.delete(dataId);
          }
          previews.current.set(dataId, preview);
        }

        setState({
          dataId,
          preview,
          choice: applied ? true : chosen.current.has(dataId) ? false : null,
        });
      } catch (err) {
        setError(err instanceof Error ? err : new Error(String(err)));
      } finally {
        setLoading(false);
        inFlight.current.delete(dataId);
      }
    }

    const promise = run();
    inFlight.current.set(dataId, promise);
    return promise;
  }, []);

  /** Resolves true once the server has the choice, false on failure. */
  const choose = useCallback(async (dataId: string, apply: boolean) => {
    setLoading(true);
    setError(null);
    try {
      await postReduce(dataId, apply);
      chosen.current.add(dataId);
      setState((s) => ({ ...s, choice: apply }));
      return true;
    } catch (err) {
      setError(err instanceof Error ? err : new Error(String(err)));
      return false;
    } finally {
      setLoading(false);
    }
  }, []);

  const reset = useCallback(() => {
    setState(EMPTY);
    setError(null);
  }, []);

  return { ...state, loading, error, load, choose, reset };
}
