import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CreditsScreen } from "./CreditsScreen";

describe("CreditsScreen", () => {
  it("shows all 16 groups with real names and the faculty guide", () => {
    const { container } = render(<CreditsScreen onBack={() => {}} />);
    expect(screen.getAllByTestId("credit-card")).toHaveLength(16);
    expect(container.textContent).not.toContain("[Team member names]");
    expect(container.textContent).toContain("Likith S Gowda");
    expect(container.textContent).toContain("Amulya R Prasad");
    expect(screen.getByText("Dr. Gopal Krishna Sharma")).toBeInTheDocument();
  });

  it("goes back", () => {
    const onBack = vi.fn();
    render(<CreditsScreen onBack={onBack} />);
    fireEvent.click(screen.getByRole("button", { name: /Back to Ensemble/ }));
    expect(onBack).toHaveBeenCalled();
  });
});
