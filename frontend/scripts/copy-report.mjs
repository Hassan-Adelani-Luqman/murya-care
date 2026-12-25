// Bundle the committed benchmark reports with the site, so /evals still works while the API is
// asleep. The copies are generated on every dev/build run and are not committed.
import { copyFileSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const reports = [
  ["latest_report.json", "fallback_report.json", "the /evals fallback"],
  ["comparison_report.json", "fallback_comparison.json", "the model comparison fallback"],
  ["agent_comparison_report.json", "fallback_agent_comparison.json", "the agent comparison fallback"],
];

for (const [name, copy, role] of reports) {
  const source = resolve(here, "../../evals/reports", name);
  const target = resolve(here, "../public", copy);
  if (existsSync(source)) {
    mkdirSync(dirname(target), { recursive: true });
    copyFileSync(source, target);
    console.log(`Bundled evals/reports/${name} as ${role}.`);
  } else {
    rmSync(target, { force: true });
    console.log(`No evals/reports/${name} yet: ${role} will rely on the API.`);
  }
}
