import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { StartScreen } from "./StartScreen";

describe("StartScreen", () => {
  it("says nothing about the server while it is reachable", () => {
    render(<StartScreen onBegin={() => {}} onCredits={() => {}} />);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows one plain line when the backend can't be reached", () => {
    render(<StartScreen onBegin={() => {}} onCredits={() => {}} serverDown />);
    expect(screen.getByRole("alert")).toHaveTextContent("Can't reach the server. Is the backend running?");
    expect(screen.getByRole("button", { name: /Start/ })).toBeEnabled();
  });

  it("lists the last step as S7", () => {
    render(<StartScreen onBegin={() => {}} onCredits={() => {}} />);
    expect(screen.getByText("S7")).toBeInTheDocument();
  });
});
