import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { keepInitialsTogether } from "../../data/credits";
import { CreditsScreen } from "./CreditsScreen";

describe("CreditsScreen", () => {
  it("shows all 16 groups with real names and the faculty guide", () => {
    const { container } = render(<CreditsScreen onBack={() => {}} />);
    const text = (container.textContent ?? "").replace(/\u00A0/g, " ");
    expect(screen.getAllByTestId("credit-card")).toHaveLength(16);
    expect(text).not.toContain("[Team member names]");
    expect(text).toContain("Likith S Gowda");
    expect(text).toContain("Amulya R Prasad");
    expect(screen.getByText("Dr. Gopal Krishna Sharma")).toBeInTheDocument();
  });

  it("keeps initials on the same line as the name next to them", () => {
    const nb = "\u00A0";
    expect(keepInitialsTogether("Lakshmidevi N G")).toBe(`Lakshmidevi${nb}N${nb}G`);
    expect(keepInitialsTogether("M S Khushi Parashar")).toBe(`M${nb}S${nb}Khushi Parashar`);
    expect(keepInitialsTogether("Md Adil Ahmed")).toBe("Md Adil Ahmed");
    expect(keepInitialsTogether("Asha")).toBe("Asha");
  });

  it("goes back", () => {
    const onBack = vi.fn();
    render(<CreditsScreen onBack={onBack} />);
    fireEvent.click(screen.getByRole("button", { name: /Back to Ensemble/ }));
    expect(onBack).toHaveBeenCalled();
  });
});
