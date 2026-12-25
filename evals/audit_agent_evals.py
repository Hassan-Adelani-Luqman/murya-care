"""Re-judge the cases where the pipeline and the agent differ, with a second judge.

    cd backend
    python -m evals.audit_agent_evals --judge-provider anthropic \\
        --judge-model claude-opus-5-6 --judge-effort medium

It reads the finished comparison report, re-scores both answers of every case where the modes
differ (when the main judge scored them), and writes the report back with each audit score and
the agreement between the two judges. Answers are not asked for again.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from app.config import PROCESSED_DIR, get_settings
from app.schemas.clinical import ResponseStatus
from app.schemas.evals import AgentEvalCase, JudgeAudit, ModeComparisonReport, ModeOutcome
from app.services.llm import build_llm_provider
from app.services.retrieval import CorpusIndex
from evals.agent_metrics import modes_differ
from evals.judge import Judge, JudgeError, LLMJudge
from evals.run_agent_evals import (
    DEFAULT_DATASET,
    DEFAULT_OUTPUT,
    load_agent_cases,
    markdown_summary,
    statements,
)

AUDIT_RETRIES = 4


def rejudge(
    judge: Judge,
    query: str,
    outcome: ModeOutcome,
    sources: list[str],
    case: AgentEvalCase,
    wait_seconds: float,
) -> int | None:
    for _ in range(AUDIT_RETRIES):
        try:
            verdict = judge.judge(query, statements(outcome), sources, case.expected_fact_points)
        except JudgeError as error:
            if not error.transient and "429" not in str(error):
                return None
            time.sleep(wait_seconds)
            continue
        return verdict.faithfulness
    return None


def audit(
    report: ModeComparisonReport,
    judge: Judge,
    cases: dict[str, AgentEvalCase],
    texts: dict[str, str],
    *,
    judge_effort: str | None = None,
    spent: Callable[[], float] = lambda: 0.0,
    budget_usd: float | None = None,
    wait_seconds: float = 30.0,
) -> ModeComparisonReport:
    """Re-score both answers of every divergent case the main judge scored.

    With ``budget_usd``, re-judging stops once the judge has spent that much; the answers
    already re-scored are kept and counted.
    """
    pairs: list[tuple[int, int]] = []
    results = []
    for result in report.cases:
        if not modes_differ(result):
            results.append(result)
            continue
        sides = {}
        for name in ("pipeline", "agent"):
            outcome: ModeOutcome = getattr(result, name)
            over_budget = budget_usd is not None and spent() >= budget_usd
            if (
                over_budget
                or outcome.faithfulness is None
                or outcome.status is not ResponseStatus.ANSWERED
            ):
                sides[name] = outcome
                continue
            sources = [texts[c] for c in dict.fromkeys(outcome.cited_chunk_ids) if c in texts]
            score = rejudge(judge, result.query, outcome, sources, cases[result.id], wait_seconds)
            if score is not None:
                pairs.append((outcome.faithfulness, score))
                outcome = outcome.model_copy(update={"audit_faithfulness": score})
            sides[name] = outcome
        results.append(result.model_copy(update=sides))
    gaps = [abs(a - b) for a, b in pairs]
    return report.model_copy(
        update={
            "cases": results,
            "judge_audit": JudgeAudit(
                judge_model=judge.name,
                judge_effort=judge_effort,
                answers_rejudged=len(pairs),
                exact_agreement=sum(g == 0 for g in gaps) / len(gaps) if gaps else None,
                within_one_point=sum(g <= 1 for g in gaps) / len(gaps) if gaps else None,
                mean_absolute_difference=sum(gaps) / len(gaps) if gaps else None,
                cost_usd=round(spent(), 6),
            ),
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit the pipeline vs agent judge.")
    parser.add_argument("--report", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, help="default: the report path with .md")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--judge-provider", choices=("openai_compat", "anthropic"), required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-effort")
    parser.add_argument("--budget-usd", type=float, help="stop re-judging after this spend")
    args = parser.parse_args(argv)

    try:
        report = ModeComparisonReport.model_validate_json(args.report.read_bytes())
        cases = {case.id: case for case in load_agent_cases(args.dataset)}
        index = CorpusIndex.load(PROCESSED_DIR)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    provider = build_llm_provider(
        get_settings(),
        purpose="judge",
        provider=args.judge_provider,
        model=args.judge_model,
        effort=args.judge_effort,
    )
    judge = LLMJudge(provider)
    texts = {chunk.chunk_id: chunk.text for chunk in index.chunks}
    audited = audit(
        report,
        judge,
        cases,
        texts,
        judge_effort=args.judge_effort,
        spent=lambda: judge.spent_usd,
        budget_usd=args.budget_usd,
    )
    args.report.write_text(audited.model_dump_json(indent=2) + "\n", encoding="utf-8")
    markdown = args.markdown or args.report.with_suffix(".md")
    markdown.write_text(markdown_summary(audited), encoding="utf-8")
    a = audited.judge_audit
    if a is not None:
        print(
            f"Re-judged {a.answers_rejudged} answers with {a.judge_model}: exact agreement "
            f"{a.exact_agreement}, within one point {a.within_one_point}, cost ${a.cost_usd:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
