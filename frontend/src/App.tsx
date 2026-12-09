import { useCallback, useEffect, useRef, useState } from "react";
import { ScreenPanel } from "./components/ScreenPanel";
import { StepShell } from "./components/StepShell";
import { CompareScreen } from "./components/screens/CompareScreen";
import { EdaScreen } from "./components/screens/EdaScreen";
import { ModelSelectionScreen } from "./components/screens/ModelSelectionScreen";
import { PredictScreen } from "./components/screens/PredictScreen";
import { ReduceScreen } from "./components/screens/ReduceScreen";
import { ResultsScreen } from "./components/screens/ResultsScreen";
import { CreditsScreen } from "./components/screens/CreditsScreen";
import { StartScreen } from "./components/screens/StartScreen";
import { TrainingScreen } from "./components/screens/TrainingScreen";
import { UploadScreen } from "./components/screens/UploadScreen";
import { isUnreachable } from "./api/unreachable";
import { useComparison } from "./hooks/useComparison";
import { useDimensionReduction } from "./hooks/useDimensionReduction";
import { useModels } from "./hooks/useModels";
import { usePrediction } from "./hooks/usePrediction";
import { useTraining } from "./hooks/useTraining";
import type { DataProfileResponse } from "./hooks/useDataset";
import type { CycleState } from "./lib/report/types";
import type { FrameAction } from "./components/StepShell";
import { STEPS, type StepId, type View } from "./types/steps";

const DEFAULT_TEST_SIZE = 0.2;
const EDA_INDEX = STEPS.findIndex((s) => s.id === "eda");
const MODEL_SELECTION_INDEX = STEPS.findIndex((s) => s.id === "model-selection");

function NoDatasetNotice() {
  return (
    <ScreenPanel>
      <p className="text-[28px] text-muted">
        Upload a dataset or load a sample first.
      </p>
    </ScreenPanel>
  );
}

function App() {
  const [view, setView] = useState<View>("start");

  const [maxStepIndexReached, setMaxStepIndexReached] = useState(-1);

  const [profile, setProfile] = useState<DataProfileResponse | null>(null);
  const [testSize, setTestSize] = useState(DEFAULT_TEST_SIZE);
  const [selectedModelKeys, setSelectedModelKeys] = useState<string[]>([]);

  const modelsState = useModels();
  const trainingState = useTraining();
  const comparisonState = useComparison();
  const predictionState = usePrediction();
  const reduction = useDimensionReduction();
  // Paired with predictionState.result at click time (see onPredictionInput
  // below) to build CycleState.prediction.inputSummary for the PDF report --
  // the one piece of the prediction cycle usePrediction's own state doesn't
  // carry, since it describes how the input was provided, not the result.
  const [predictionInputSummary, setPredictionInputSummary] = useState<string | null>(null);

  const { checkCompatibility, reload: reloadModels } = modelsState;
  const { reset: resetTraining } = trainingState;
  const { reset: resetComparison } = comparisonState;
  const { reset: resetPrediction } = predictionState;
  const { reset: resetReduction, choose: chooseReduction } = reduction;

  // A comparison or prediction is always made against the current training
  // run. Whenever that run is invalidated (re-upload, re-profile, or a
  // change to which models are selected), any comparison/prediction made
  // against the previous run must be cleared too -- otherwise a stale
  // result could survive into the report for a run it was never part of.
  const resetCycle = useCallback(() => {
    resetTraining();
    resetComparison();
    resetPrediction();
  }, [resetTraining, resetComparison, resetPrediction]);

  // -1 for the views outside STEPS ("start", "credits" and "reduce").
  const currentStepIndex = STEPS.findIndex((s) => s.id === view);

  // Coming back to the Start screen re-checks the server, so a backend started
  // after the page loaded clears the "can't reach" line.
  const leftStart = useRef(false);
  useEffect(() => {
    if (view !== "start") leftStart.current = true;
    else if (leftStart.current) void reloadModels();
  }, [view, reloadModels]);

  const pcaOffered = profile?.pca_offered === true;
  const reductionChoice =
    profile && reduction.dataId === profile.data_id ? reduction.choice : null;
  const pcaComponents =
    reductionChoice === true ? (reduction.preview?.nComponents ?? null) : null;

  const goToStepIndex = useCallback((index: number) => {
    setView(STEPS[index].id);
    setMaxStepIndexReached((m) => Math.max(m, index));
  }, []);

  const handleProfile = useCallback(
    (next: DataProfileResponse) => {
      setProfile(next);
      setMaxStepIndexReached(0);
      resetReduction();
    },
    [resetReduction],
  );

  const handleChooseReduction = useCallback(
    async (apply: boolean) => {
      if (!profile) return;
      if (!(await chooseReduction(profile.data_id, apply))) return;

      // A different choice changes the training data, so earlier runs are stale.
      if (apply !== (reductionChoice === true)) {
        resetCycle();
        setMaxStepIndexReached((m) => Math.min(m, MODEL_SELECTION_INDEX));
      }
      goToStepIndex(MODEL_SELECTION_INDEX);
    },
    [profile, chooseReduction, reductionChoice, resetCycle, goToStepIndex],
  );

  useEffect(() => {
    if (!profile) return;

    setSelectedModelKeys([]);
    resetCycle();
    checkCompatibility(profile.data_id);
  }, [profile, checkCompatibility, resetCycle]);

  const toggleModel = useCallback(
    (key: string) => {
      setSelectedModelKeys((prev) =>
        prev.includes(key)
          ? prev.filter((k) => k !== key)
          : [...prev, key],
      );

      resetCycle();

      setMaxStepIndexReached((m) =>
        Math.min(
          m,
          STEPS.findIndex((s) => s.id === "model-selection"),
        ),
      );
    },
    [resetCycle],
  );

  const isStepComplete: Partial<Record<StepId, boolean>> = {
    upload: profile !== null,
    eda: profile !== null,
    "model-selection": selectedModelKeys.length > 0,
    training: trainingState.results !== null,
  };

  const currentStep = view === "start" || view === "credits" || view === "reduce" ? null : view;

  const currentComplete = currentStep
    ? (isStepComplete[currentStep] ?? true)
    : false;

  const canGoBack = view === "reduce" || currentStepIndex > 0;

  const canGoForward =
    view === "reduce"
      ? reductionChoice !== null && !reduction.loading
      : currentStepIndex >= 0 &&
        currentStepIndex < STEPS.length - 1 &&
        currentComplete;

  const goBack = () => {
    if (view === "reduce") setView("eda");
    else if (view === "model-selection" && pcaOffered) setView("reduce");
    else setView(STEPS[Math.max(0, currentStepIndex - 1)].id);
  };

  const goForward = () => {
    if (view === "reduce") goToStepIndex(MODEL_SELECTION_INDEX);
    else if (view === "eda" && pcaOffered) setView("reduce");
    else goToStepIndex(Math.min(STEPS.length - 1, currentStepIndex + 1));
  };

  const startNewRun = () => {
    resetCycle();
    resetReduction();
    setProfile(null);
    setSelectedModelKeys([]);
    setMaxStepIndexReached(-1);
    setView("upload");
  };

  // Assembled fresh each render from state already resident here -- no new
  // fetch layer needed (docs/plans/pdf-report.md's CycleState). Comparison's
  // selected keys and metrics table are derived later, inside
  // buildReportModel, straight from comparisonState.result and
  // trainingState.results -- not tracked separately here.
  // Models that failed keep their tab on Results (with the reason) but can't
  // be compared, used to predict, or put in the report.
  const trainedResults = trainingState.results && {
    ...trainingState.results,
    results: trainingState.results.results.filter((r) => !r.error),
  };

  const cycle: CycleState = {
    profile: profile && {
      ...profile,
      pca_applied: pcaComponents !== null,
      n_components: pcaComponents,
      retained_variance:
        pcaComponents !== null
          ? reduction.preview?.cumulativeExplainedVariance[pcaComponents - 1]
          : null,
    },
    testSize,
    trainingResults: trainedResults,
    comparisonResult: comparisonState.result,
    prediction:
      predictionState.result && predictionInputSummary
        ? { inputSummary: predictionInputSummary, result: predictionState.result }
        : null,
  };

  /* Start and Credits fill the stage on their own: no step bar, no action bar. */
  if (view === "start") {
    return (
      <StartScreen
        onBegin={() => goToStepIndex(0)}
        onCredits={() => setView("credits")}
        serverDown={isUnreachable(modelsState.error)}
      />
    );
  }

  if (view === "credits") {
    return <CreditsScreen onBack={() => setView("start")} />;
  }

  const nextName: Partial<Record<StepId, string>> = {
    upload: "Explore",
    eda: pcaOffered ? "Reduce dimensions" : "Model",
    "model-selection": "Train",
    training: "Results",
  };

  const primary: FrameAction =
    view === "reduce"
      ? {
          label: "Reduce",
          onClick: () => void handleChooseReduction(true),
          disabled: reduction.loading || !reduction.preview,
        }
      : view === "results"
        ? { label: "Predict on new data →", onClick: goForward, disabled: !canGoForward }
        : view === "compare"
          ? { label: "Start a new run", onClick: startNewRun }
          : {
              label: `Next: ${nextName[view as StepId] ?? STEPS[Math.min(STEPS.length - 1, currentStepIndex + 1)].label} →`,
              onClick: goForward,
              disabled: !canGoForward,
            };

  const secondary: FrameAction | null =
    view === "reduce"
      ? {
          label: "Keep all features",
          onClick: () => void handleChooseReduction(false),
          disabled: reduction.loading || !reduction.preview,
        }
      : null;

  return (
    <StepShell
      view={view}
      maxStepIndexReached={maxStepIndexReached}
      onNavigateToStep={goToStepIndex}
      canGoBack={canGoBack}
      onBack={goBack}
      primary={primary}
      secondary={secondary}
      showReport={view === "results" || view === "compare"}
      reduceStep={
        pcaOffered
          ? {
              reachable: reductionChoice !== null && maxStepIndexReached >= EDA_INDEX,
              onNavigate: () => setView("reduce"),
            }
          : undefined
      }
      cycle={cycle}
      renderStep={(step) => {
        switch (step) {
          case "upload":
            return (
              <UploadScreen
                profile={profile}
                onProfile={handleProfile}
                testSize={testSize}
                onTestSizeChange={setTestSize}
              />
            );

          case "eda":
            return profile ? (
              <EdaScreen profile={profile} />
            ) : (
              <NoDatasetNotice />
            );

          case "reduce":
            return profile ? (
              <ReduceScreen
                profile={profile}
                reduction={reduction}
              />
            ) : (
              <NoDatasetNotice />
            );

          case "model-selection":
            return profile ? (
              <ModelSelectionScreen
                models={modelsState.models}
                compatibility={modelsState.compatibility}
                loading={modelsState.loading}
                error={modelsState.error}
                selected={selectedModelKeys}
                onToggle={toggleModel}
                pcaComponents={pcaComponents}
              />
            ) : (
              <NoDatasetNotice />
            );

          case "training":
            return profile ? (
              <TrainingScreen
                dataId={profile.data_id}
                models={modelsState.models}
                selectedModelKeys={selectedModelKeys}
                testSize={testSize}
                onTestSizeChange={setTestSize}
                trainingState={trainingState}
              />
            ) : (
              <NoDatasetNotice />
            );

          case "results":
            return profile ? (
              <ResultsScreen
                results={trainingState.results}
                pcaVarianceKept={cycle.profile?.retained_variance ?? null}
              />
            ) : (
              <NoDatasetNotice />
            );

          case "predict":
            return profile ? (
              <PredictScreen
                profile={profile}
                trainingResults={trainedResults}
                predictionState={predictionState}
                onPredictionInput={setPredictionInputSummary}
              />
            ) : (
              <NoDatasetNotice />
            );

          case "compare":
            return profile ? (
              <CompareScreen
                trainingResults={trainedResults}
                comparisonState={comparisonState}
              />
            ) : (
              <NoDatasetNotice />
            );

          default:
            return <NoDatasetNotice />;
        }
      }}
    />
  );
}

export default App;