// Bundle evals/reports/latest_report.json with the site, so /evals still works while the
// API is asleep. The copy is generated on every dev/build run and is not committed.
import { copyFileSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const source = resolve(here, "../../evals/reports/latest_report.json");
const target = resolve(here, "../public/fallback_report.json");

if (existsSync(source)) {
  mkdirSync(dirname(target), { recursive: true });
  copyFileSync(source, target);
  console.log("Bundled evals/reports/latest_report.json as the /evals fallback.");
} else {
  rmSync(target, { force: true });
  console.log("No evals/reports/latest_report.json yet: /evals will rely on the API.");
}
