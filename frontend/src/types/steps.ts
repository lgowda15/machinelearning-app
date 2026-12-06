// The seven screens — frontend.md's layout contract.
export type StepId =
  | "upload"
  | "eda"
  | "model-selection"
  | "training"
  | "results"
  | "predict"
  | "compare";

export interface StepDefinition {
  id: StepId;
  // Short name in the step bar.
  label: string;
  // Name used in "Back to ..." links.
  name: string;
}

export const STEPS: StepDefinition[] = [
  { id: "upload", label: "Upload", name: "Upload" },
  { id: "eda", label: "Explore", name: "Explore" },
  { id: "model-selection", label: "Model", name: "Model selection" },
  { id: "training", label: "Train", name: "Training" },
  { id: "results", label: "Results", name: "Results" },
  { id: "predict", label: "Predict", name: "Predict" },
  { id: "compare", label: "Compare", name: "Compare" },
];

// The Start screen precedes step 1 and is deliberately outside the 1-7
// numbering (frontend.md) -- there's no run history to return to, so it
// isn't itself a "step" the indicator can land on.
// "reduce" is the optional dimension-reduction screen between EDA and Model
// selection. It is deliberately not in STEPS, so the seven keep their numbers.
// "credits" is reached only from Start and is not a step.
export type View = "start" | "credits" | "reduce" | StepId;
