import { render, screen } from "@testing-library/react";
import { expect, test } from "vitest";
import Home from "@/app/page";

test("home page names the app and says it is decision support only", () => {
  render(<Home />);

  expect(
    screen.getByRole("heading", { level: 1, name: "MuryaCare" }),
  ).toBeInTheDocument();
  expect(screen.getByText(/does not diagnose or prescribe/i)).toBeInTheDocument();
});
