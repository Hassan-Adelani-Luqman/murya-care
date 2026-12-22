import { render, screen } from "@testing-library/react";
import { expect, test } from "vitest";
import Home from "@/app/page";
import EvalsPage from "@/app/evals/page";

test("home page says it is decision support only and offers voice and text", async () => {
  render(<Home />);

  expect(
    screen.getByRole("heading", { level: 1, name: "Clinical guidance assistant" }),
  ).toBeInTheDocument();
  expect(screen.getByText(/does not diagnose or prescribe/i)).toBeInTheDocument();
  expect(screen.getByLabelText("Or type your question")).toBeInTheDocument();
  // The health check fails (no network in tests), and the page still works.
  expect(await screen.findByText(/Cannot reach the MuryaCare server/)).toBeInTheDocument();
});

test("benchmark page has a heading and loads the report", async () => {
  render(<EvalsPage />);
  expect(
    screen.getByRole("heading", { level: 1, name: "Evaluation and safety benchmark" }),
  ).toBeInTheDocument();
  expect(await screen.findByRole("alert")).toBeInTheDocument();
});
