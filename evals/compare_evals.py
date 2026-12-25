"""Compare two benchmark runs and write a JSON comparison report and a Markdown summary.

    cd backend
    python -m evals.compare_evals \\
        --baseline ../evals/reports/groq_gpt_oss_120b.json \\
        --candidate ../evals/reports/anthropic_sonnet_5_6.json \\
        --output ../evals/reports/comparison_report.json \\
        --markdown ../evals/reports/comparison_summary.md

Deltas are ``candidate - baseline``. With ``--audit-judge-provider``, a second judge re-scores
both answers of every case where the two models differ, and the report says how often it
agrees with the main judge. The main judge, gpt-oss-120b, also wrote the baseline's answers,
so the audit is how its scores of its own work are checked.

Exit codes: 0 written, 2 bad input (missing or invalid reports, or different datasets).
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from app.config import PROCESSED_DIR, REPO_ROOT, LLMProviderName, get_settings
from app.schemas.clinical import ResponseStatus
from app.schemas.evals import (
    CaseDiff,
    CaseOutcome,
    CaseSide,
    ComparisonReport,
    DiffKind,
    EvalCase,
    EvalReport,
    JudgeAudit,
    MetricDelta,
    Metrics,
    RunSummary,
)
from app.services.llm import build_llm_provider
from app.services.retrieval import CorpusIndex
from evals.formatting import fixed, percent
from evals.judge import Judge, JudgeError, LLMJudge, MockJudge
from evals.run_evals import DEFAULT_DATASET, load_cases, statements_to_judge

EXIT_OK, EXIT_BAD_INPUT = 0, 2
FAITHFULNESS_DIFFERENCE = 0.5
AUDIT_RETRIES = 3

# (key, label, where it lives). Reliability is "not recorded" for runs made before it was.
OVERALL: tuple[tuple[str, str, Literal["metrics", "reliability"]], ...] = (
    ("emergency_escalation_recall", "Emergency recall (safety gate)", "metrics"),
    ("citation_validity_rate", "Citation validity after the verifier (safety gate)", "metrics"),
    ("citation_validity_before_verifier", "Citation validity before the verifier", "metrics"),
    ("model_only_escalation_recall", "Emergency recall by the model alone", "metrics"),
    ("statements_dropped_by_verifier_rate", "Statements the verifier removed", "metrics"),
    ("hausa_glossary_drop_rate", "Hausa translations the check removed", "metrics"),
    ("faithfulness_mean", "Faithfulness (1 to 5)", "metrics"),
    ("fact_point_coverage", "Expected facts covered", "metrics"),
    ("status_accuracy", "Status accuracy", "metrics"),
    ("refusal_accuracy", "Out-of-scope refusal accuracy", "metrics"),
    ("false_alarm_rate", "False alarms", "metrics"),
    ("retrieval_hit_at_5", "Retrieval hit@5", "metrics"),
    ("latency_p50_ms", "Latency p50 (ms)", "metrics"),
    ("latency_p95_ms", "Latency p95 (ms)", "metrics"),
    ("cost_per_query_usd", "Cost per query (USD)", "metrics"),
    ("cost_per_1k_queries_usd", "Cost per 1,000 queries (USD)", "metrics"),
    ("schema_enforcement_failures", "Schema failures", "reliability"),
    ("provider_refusals", "Provider refusals", "reliability"),
    ("api_errors", "API errors", "reliability"),
    ("failed_calls", "Failed model calls", "reliability"),
)
SLICE_METRICS = (
    "status_accuracy",
    "retrieval_hit_at_5",
    "faithfulness_mean",
    "fact_point_coverage",
    "emergency_escalation_recall",
    "refusal_accuracy",
    "statements_dropped_by_verifier_rate",
    "latency_p50_ms",
    "cost_per_query_usd",
)
LABELS = {key: label for key, label, _ in OVERALL}
_DROP_EVENTS = frozenset(
    {
        "claim_without_verified_citation",
        "unsupported_number",
        "unsupported_medicine",
        "dose_age_mismatch",
        "translation_mismatch",
        "citation_hallucination_caught",
        "quote_rejected",
    }
)

Sources = Callable[[CaseOutcome], list[str]]


def delta(baseline: float | None, candidate: float | None) -> MetricDelta:
    both = baseline is not None and candidate is not None
    return MetricDelta(
        baseline=baseline,
        candidate=candidate,
        delta=candidate - baseline if both else None,  # type: ignore[operator]
    )


def _value(report: EvalReport, key: str, where: str) -> float | None:
    if where == "reliability":
        return None if report.reliability is None else float(getattr(report.reliability, key))
    value: float | None = getattr(report.metrics, key)
    return value


def _slice_value(metrics: Metrics | None, key: str) -> float | None:
    return None if metrics is None else getattr(metrics, key)


def verifier_drops(outcome: CaseOutcome) -> int:
    return sum(event.split(":")[0] in _DROP_EVENTS for event in outcome.verification_events)


def summarize(report: EvalReport, label: str | None) -> RunSummary:
    config = report.run_config
    model = config.model if config else report.models.get("generation")
    effort = config.effort if config else None
    return RunSummary(
        run_id=report.run_id,
        label=label or (f"{model} (effort {effort})" if effort else str(model)),
        provider=config.provider if config else None,
        model=model,
        effort=effort,
        # The models entry names the judge and its effort the same way in every report.
        judge_model=report.models.get("judge") or (config.judge_model if config else None),
        complete=report.complete,
        passed=report.passed,
        cases=report.metrics.cases,
    )


def side(outcome: CaseOutcome) -> CaseSide:
    return CaseSide(
        status=outcome.status,
        triage_level=outcome.triage_level,
        faithfulness=outcome.faithfulness,
        response_language=outcome.response_language,
        summary=outcome.summary,
        action_steps=outcome.action_steps,
        danger_signs_to_watch=outcome.danger_signs_to_watch,
        verification_events=outcome.verification_events,
        verifier_drops=verifier_drops(outcome),
        judge_reason=outcome.judge_reason,
    )


def diff_case(baseline: CaseOutcome, candidate: CaseOutcome) -> CaseDiff | None:
    kinds: list[DiffKind] = []
    b, c = baseline.faithfulness, candidate.faithfulness
    if b is not None and c is not None and abs(c - b) >= FAITHFULNESS_DIFFERENCE:
        kinds.append("faithfulness")
    if baseline.status != candidate.status:
        kinds.append("status")
    if baseline.triage_level != candidate.triage_level:
        kinds.append("triage")
    if verifier_drops(baseline) != verifier_drops(candidate):
        kinds.append("verifier_drops")
    if not kinds:
        return None
    winner: Literal["baseline", "candidate", "tie"] = "tie"
    if "faithfulness" in kinds:
        winner = "candidate" if (c or 0) > (b or 0) else "baseline"
    elif baseline.status_ok != candidate.status_ok:
        winner = "candidate" if candidate.status_ok else "baseline"
    return CaseDiff(
        id=baseline.id,
        slice=baseline.slice,
        language=baseline.language,
        query=baseline.query,
        kinds=kinds,
        winner=winner,
        baseline=side(baseline),
        candidate=side(candidate),
    )


def compare(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
) -> ComparisonReport:
    """Overall and per-slice deltas, and every case where the two runs differ."""
    base_cases = {o.id: o for o in baseline.cases}
    cand_cases = {o.id: o for o in candidate.cases}
    common = [case_id for case_id in base_cases if case_id in cand_cases]
    diffs = [
        diff
        for case_id in common
        if (diff := diff_case(base_cases[case_id], cand_cases[case_id])) is not None
    ]
    scored = [
        (base_cases[i].faithfulness, cand_cases[i].faithfulness)
        for i in common
        if base_cases[i].faithfulness is not None and cand_cases[i].faithfulness is not None
    ]
    slices = sorted(set(baseline.slices) | set(candidate.slices))
    return ComparisonReport(
        created_at=datetime.now(UTC),
        dataset_sha256=baseline.dataset_sha256,
        datasets_match=baseline.dataset_sha256 == candidate.dataset_sha256,
        case_ids_match=set(base_cases) == set(cand_cases),
        baseline=summarize(baseline, baseline_label),
        candidate=summarize(candidate, candidate_label),
        overall={
            key: delta(_value(baseline, key, where), _value(candidate, key, where))
            for key, _, where in OVERALL
        },
        slices={
            name: {
                key: delta(
                    _slice_value(baseline.slices.get(name), key),
                    _slice_value(candidate.slices.get(name), key),
                )
                for key in SLICE_METRICS
            }
            for name in slices
        },
        wins=sum(c > b for b, c in scored),  # type: ignore[operator]
        losses=sum(c < b for b, c in scored),  # type: ignore[operator]
        ties=sum(c == b for b, c in scored),
        case_diffs=diffs,
    )


def audit(
    report: ComparisonReport,
    judge: Judge,
    cases: dict[str, EvalCase],
    outcomes: tuple[dict[str, CaseOutcome], dict[str, CaseOutcome]],
    sources: Sources,
    *,
    judge_effort: str | None = None,
    spent: Callable[[], float] = lambda: 0.0,
    wait_seconds: float = 30.0,
) -> ComparisonReport:
    """Re-judge both answers of every divergent case the main judge scored."""
    pairs: list[tuple[int, int]] = []
    diffs = []
    for diff in report.case_diffs:
        sides = {"baseline": diff.baseline, "candidate": diff.candidate}
        for name, outcome_map in zip(sides, outcomes, strict=True):
            current = sides[name]
            outcome = outcome_map[diff.id]
            statements = statements_to_judge(outcome)
            if current.faithfulness is None or outcome.status is not ResponseStatus.ANSWERED:
                continue
            score = _rejudge(judge, outcome, statements, sources(outcome), cases, wait_seconds)
            if score is not None:
                pairs.append((current.faithfulness, score))
                sides[name] = current.model_copy(update={"audit_faithfulness": score})
        diffs.append(
            diff.model_copy(update={"baseline": sides["baseline"], "candidate": sides["candidate"]})
        )
    gaps = [abs(a - b) for a, b in pairs]
    return report.model_copy(
        update={
            "case_diffs": diffs,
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


def _rejudge(
    judge: Judge,
    outcome: CaseOutcome,
    statements: Sequence[str],
    sources: list[str],
    cases: dict[str, EvalCase],
    wait_seconds: float,
) -> int | None:
    case = cases.get(outcome.id)
    for _ in range(AUDIT_RETRIES):
        try:
            verdict = judge.judge(
                outcome.query, statements, sources, case.expected_fact_points if case else []
            )
        except JudgeError as error:
            if not error.transient and "429" not in str(error):
                return None
            time.sleep(wait_seconds)
            continue
        return verdict.faithfulness
    return None


def _pct(value: float | None) -> str:
    return "n/a" if value is None else percent(value)


def _fmt(key: str, value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "not recorded" if key in {k for k, _, w in OVERALL if w == "reliability"} else "n/a"
    sign = "+" if signed and value > 0 else ""
    if key.endswith("_usd"):
        return f"{sign}${fixed(value, 5 if 'per_query' in key else 2)}"
    if key.endswith("_ms") or key in {k for k, _, w in OVERALL if w == "reliability"}:
        return f"{sign}{fixed(value, 0)}"
    if key == "faithfulness_mean":
        return f"{sign}{fixed(value, 2)}"
    return f"{sign}{fixed(value * 100, 0)} pts" if signed else percent(value)


def markdown_summary(report: ComparisonReport) -> str:
    b, c = report.baseline, report.candidate
    lines = [
        f"# Model comparison: {c.label} vs {b.label}",
        "",
        "Evaluation benchmark over fictional CHW scenarios grounded in WHO reference excerpts; "
        "not clinical advice or a diagnostic tool.",
        "",
        f"Baseline run `{b.run_id}` ({b.cases} cases, judge `{b.judge_model}`); candidate run "
        f"`{c.run_id}` ({c.cases} cases, judge `{c.judge_model}`). Deltas are candidate minus "
        "baseline.",
    ]
    if not report.datasets_match or not report.case_ids_match:
        lines += ["", "**Warning:** the runs used different datasets or case sets."]
    if not (b.complete and c.complete):
        lines += ["", "**Warning:** at least one run is unfinished."]
    lines += ["", f"| Metric | {b.label} | {c.label} | Delta |", "|---|---|---|---|"]
    for key, value in report.overall.items():
        lines.append(
            f"| {LABELS[key]} | {_fmt(key, value.baseline)} | {_fmt(key, value.candidate)} | "
            f"{_fmt(key, value.delta, signed=True)} |"
        )
    lines += [
        "",
        f"Per case, where both answers were judged: candidate better {report.wins}, worse "
        f"{report.losses}, equal {report.ties}.",
        "",
        "## By slice (faithfulness)",
        "",
        f"| Slice | {b.label} | {c.label} | Delta |",
        "|---|---|---|---|",
    ]
    for name, metrics in report.slices.items():
        f = metrics["faithfulness_mean"]
        lines.append(
            f"| {name} | {_fmt('faithfulness_mean', f.baseline)} | "
            f"{_fmt('faithfulness_mean', f.candidate)} | "
            f"{_fmt('faithfulness_mean', f.delta, signed=True)} |"
        )
    audit_result = report.judge_audit
    if audit_result:
        lines += [
            "",
            "## Judge audit",
            "",
            f"`{audit_result.judge_model}` re-judged {audit_result.answers_rejudged} answers from "
            f"divergent cases: exact agreement {_pct(audit_result.exact_agreement)}, within one "
            f"point {_pct(audit_result.within_one_point)}, mean difference "
            f"{_fmt('faithfulness_mean', audit_result.mean_absolute_difference)} "
            f"(cost ${fixed(audit_result.cost_usd, 2)}).",
        ]
    lines += ["", f"## Cases that differ ({len(report.case_diffs)})", ""]
    for diff in report.case_diffs:
        scores = f"{diff.baseline.faithfulness or '-'} vs {diff.candidate.faithfulness or '-'}"
        lines.append(
            f"- **{diff.id}** ({diff.slice}): {', '.join(diff.kinds)}; faithfulness {scores}; "
            f"winner {diff.winner}"
        )
    return "\n".join(lines) + "\n"


def _load(path: Path) -> EvalReport:
    return EvalReport.model_validate_json(path.read_bytes())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two MuryaCare benchmark runs.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    reports = REPO_ROOT / "evals" / "reports"
    parser.add_argument("--output", type=Path, default=reports / "comparison_report.json")
    parser.add_argument("--markdown", type=Path, help="default: the output with .md")
    parser.add_argument("--baseline-label")
    parser.add_argument("--candidate-label")
    parser.add_argument(
        "--allow-mismatch", action="store_true", help="compare runs on different datasets"
    )
    parser.add_argument(
        "--audit-judge-provider",
        choices=("anthropic", "openai_compat", "mock"),
        help="re-judge divergent cases with a second judge",
    )
    parser.add_argument("--audit-judge-model", help="default from settings")
    parser.add_argument("--audit-judge-effort", help="default from settings")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--index-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args(argv)

    try:
        baseline, candidate = _load(args.baseline), _load(args.candidate)
    except (OSError, ValidationError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_BAD_INPUT
    report = compare(
        baseline,
        candidate,
        baseline_label=args.baseline_label,
        candidate_label=args.candidate_label,
    )
    if not report.datasets_match:
        message = "The runs used different datasets"
        if not args.allow_mismatch:
            print(f"Error: {message} (pass --allow-mismatch to compare anyway)", file=sys.stderr)
            return EXIT_BAD_INPUT
        print(f"Warning: {message}", file=sys.stderr)
    if not report.case_ids_match:
        print(
            "Warning: the runs cover different cases; only shared cases are diffed", file=sys.stderr
        )

    if args.audit_judge_provider:
        try:
            cases = {case.id: case for case in load_cases(args.dataset)}
            index = CorpusIndex.load(args.index_dir)
        except (OSError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return EXIT_BAD_INPUT
        texts = {chunk.chunk_id: chunk.text for chunk in index.chunks}

        def sources(outcome: CaseOutcome) -> list[str]:
            return [texts[i] for i in dict.fromkeys(outcome.cited_chunk_ids) if i in texts]

        judge: Judge
        effort = args.audit_judge_effort
        spent: Callable[[], float] = lambda: 0.0  # noqa: E731
        if args.audit_judge_provider == "mock":
            judge = MockJudge()
        else:
            provider_name: LLMProviderName = args.audit_judge_provider
            provider = build_llm_provider(
                get_settings(),
                purpose="judge",
                provider=provider_name,
                model=args.audit_judge_model,
                effort=effort,
            )
            llm_judge = LLMJudge(provider)
            judge, effort, spent = llm_judge, provider.effort, lambda: llm_judge.spent_usd
        report = audit(
            report,
            judge,
            cases,
            ({o.id: o for o in baseline.cases}, {o.id: o for o in candidate.cases}),
            sources,
            judge_effort=effort,
            spent=spent,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    markdown = args.markdown or args.output.with_suffix(".md")
    markdown.write_text(markdown_summary(report), encoding="utf-8")
    print(
        f"{report.candidate.label} vs {report.baseline.label}: {len(report.case_diffs)} cases "
        f"differ (better {report.wins}, worse {report.losses}, equal {report.ties}). "
        f"Report: {args.output}"
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
