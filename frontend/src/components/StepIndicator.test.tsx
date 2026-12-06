import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { StepIndicator } from "./StepIndicator";
import { STEPS } from "../types/steps";

describe("StepIndicator", () => {
  it("renders all seven steps", () => {
    render(<StepIndicator currentStep="upload" maxStepIndexReached={0} onNavigate={() => {}} />);
    expect(screen.getAllByRole("listitem")).toHaveLength(7);
    STEPS.forEach((step, index) => {
      expect(screen.getByText(`${index + 1} · ${step.label}`)).toBeInTheDocument();
    });
  });

  it("marks the current step and only the current step", () => {
    render(<StepIndicator currentStep="training" maxStepIndexReached={3} onNavigate={() => {}} />);
    const current = screen.getAllByRole("button", { current: "step" });
    expect(current).toHaveLength(1);
    // Training is the 4th step.
    expect(current[0]).toHaveTextContent("4 · Training");
  });

  it("marks nothing current when no step is null (the Start screen)", () => {
    const { container } = render(
      <StepIndicator currentStep={null} maxStepIndexReached={-1} onNavigate={() => {}} />,
    );
    expect(container.querySelectorAll('[aria-current="step"]')).toHaveLength(0);
  });

  it("jumps to a completed step on click, but not the current or a future one", async () => {
    const user = userEvent.setup();
    const onNavigate = vi.fn();
    // On "model-selection" (index 2), having reached index 3 ("training").
    render(
      <StepIndicator currentStep="model-selection" maxStepIndexReached={3} onNavigate={onNavigate} />,
    );

    await user.click(screen.getByRole("button", { name: "1 · Upload" })); // completed (Upload)
    expect(onNavigate).toHaveBeenCalledWith(0);

    await user.click(screen.getByRole("button", { name: "4 · Training" })); // completed (Training)
    expect(onNavigate).toHaveBeenCalledWith(3);

    onNavigate.mockClear();
    await user.click(screen.getByRole("button", { name: "3 · Model" })); // current -- disabled, no-op
    expect(onNavigate).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "5 · Results" })); // future -- disabled, no-op
    expect(onNavigate).not.toHaveBeenCalled();
  });

  it("disables every step when nothing has been completed yet", () => {
    render(<StepIndicator currentStep={null} maxStepIndexReached={-1} onNavigate={() => {}} />);
    for (const button of screen.getAllByRole("button")) {
      expect(button).toBeDisabled();
    }
  });
});

describe("StepIndicator step 2b", () => {
  it("adds an eighth cell only when PCA is offered", () => {
    const reduce = { reachable: true, onNavigate: () => {} };
    const { rerender } = render(
      <StepIndicator currentStep="eda" maxStepIndexReached={1} onNavigate={() => {}} />,
    );
    expect(screen.queryByText("2b · Reduce")).not.toBeInTheDocument();
    rerender(
      <StepIndicator currentStep="eda" maxStepIndexReached={1} onNavigate={() => {}} reduce={reduce} />,
    );
    expect(screen.getByText("2b · Reduce")).toBeInTheDocument();
    expect(screen.getAllByRole("button")).toHaveLength(8);
  });
});
