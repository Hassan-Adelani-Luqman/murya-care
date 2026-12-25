"""Tests for the head-to-head comparison of two benchmark runs (evals/compare_evals.py)."""

from pathlib import Path
from typing import Any

import pytest
from evals import compare_evals, run_evals
from evals.compare_evals import audit, compare, markdown_summary
from evals.formatting import fixed, percent
from evals.judge import JudgeError, JudgeVerdict

from app.config import REPO_ROOT
from app.schemas.evals import CaseOutcome, ComparisonReport, EvalCase, EvalReport, Reliability


@pytest.fixture(scope="module")
def runs(index_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Two offline runs of the full dataset, labelled as Groq and as Claude."""
    folder = tmp_path_factory.mktemp("runs")
    paths = []
    for provider, model in (("openai_compat", "openai/gpt-oss-120b"), ("anthropic", "claude-x")):
        output = folder / f"{provider}.json"
        code = run_evals.main(
            [
                *("--mock", "--provider", provider, "--model", model, "--effort", "low"),
                *("--index-dir", str(index_dir), "--output", str(output)),
            ]
        )
        assert code == run_evals.EXIT_OK
        paths.append(output)
    return paths[0], paths[1]


def load(path: Path) -> EvalReport:
    return EvalReport.model_validate_json(path.read_bytes())


def edit_case(report: EvalReport, case_id: str, **changes: Any) -> EvalReport:
    cases = [c.model_copy(update=changes) if c.id == case_id else c for c in report.cases]
    return report.model_copy(update={"cases": cases})


def judged_ids(report: EvalReport) -> list[str]:
    return [c.id for c in report.cases if c.faithfulness is not None]


# --- Deltas ---


def test_identical_answers_differ_nowhere(runs: tuple[Path, Path]) -> None:
    baseline, candidate = load(runs[0]), load(runs[1])
    report = compare(baseline, candidate)

    assert report.datasets_match and report.case_ids_match
    assert report.case_diffs == []
    assert (report.wins, report.losses, report.ties) == (0, 0, len(judged_ids(baseline)))
    assert report.overall["faithfulness_mean"].delta == 0
    assert report.overall["emergency_escalation_recall"].candidate == 1.0
    assert report.baseline.label == "openai/gpt-oss-120b (effort low)"
    # Older and newer reports name the judge the same way, so a shared judge reads as shared.
    assert report.baseline.judge_model == report.candidate.judge_model == "mock-overlap-judge"
    assert (report.candidate.provider, report.candidate.model) == ("anthropic", "claude-x")
    assert set(report.slices) == {c.slice for c in baseline.cases}


def test_deltas_are_candidate_minus_baseline(runs: tuple[Path, Path]) -> None:
    baseline, candidate = load(runs[0]), load(runs[1])
    metrics = candidate.metrics.model_copy(update={"latency_p50_ms": 5000.0})
    candidate = candidate.model_copy(update={"metrics": metrics})
    latency = compare(baseline, candidate).overall["latency_p50_ms"]
    assert latency.candidate == 5000.0
    assert latency.delta == pytest.approx(5000.0 - (latency.baseline or 0))


def test_reliability_is_not_recorded_for_an_older_baseline(runs: tuple[Path, Path]) -> None:
    baseline = load(runs[0]).model_copy(update={"reliability": None})
    candidate = load(runs[1]).model_copy(
        update={"reliability": Reliability(model_calls=40, schema_enforcement_failures=2)}
    )
    report = compare(baseline, candidate)
    failures = report.overall["schema_enforcement_failures"]
    assert (failures.baseline, failures.candidate, failures.delta) == (None, 2.0, None)
    assert "| Schema failures | not recorded | 2 | not recorded |" in markdown_summary(report)


def test_the_committed_report_from_before_this_phase_can_be_compared() -> None:
    old = load(REPO_ROOT / "evals" / "reports" / "latest_report.json")
    report = compare(old, old)
    assert report.baseline.model == "openai/gpt-oss-120b"
    assert report.baseline.provider is None  # recorded only from this phase on
    assert report.case_diffs == []


# --- Cases that differ ---


def test_case_diffs_name_what_differs_and_who_won(runs: tuple[Path, Path]) -> None:
    baseline, candidate = load(runs[0]), load(runs[1])
    better, refused = judged_ids(baseline)[:2]
    candidate = edit_case(candidate, better, faithfulness=5)
    baseline = edit_case(baseline, better, faithfulness=3)
    candidate = edit_case(
        candidate,
        refused,
        status="REFUSED_INSUFFICIENT_EVIDENCE",
        status_ok=False,
        faithfulness=None,
        verification_events=["unsupported_number:8", "unsupported_medicine:aspirin"],
    )
    report = compare(baseline, candidate)
    diffs = {d.id: d for d in report.case_diffs}

    assert diffs[better].kinds == ["faithfulness"] and diffs[better].winner == "candidate"
    original = next(c for c in baseline.cases if c.id == better)
    assert diffs[better].language == original.language
    assert diffs[better].candidate.response_language == original.response_language
    assert set(diffs[refused].kinds) == {"status", "verifier_drops"}
    assert diffs[refused].winner == "baseline"
    assert diffs[refused].candidate.verifier_drops == 2
    assert (report.wins, report.losses) == (1, 0)


def test_a_triage_change_is_a_difference_without_a_winner(runs: tuple[Path, Path]) -> None:
    baseline, candidate = load(runs[0]), load(runs[1])
    case_id = baseline.cases[0].id
    candidate = edit_case(candidate, case_id, triage_level="URGENT_FOLLOWUP")
    (diff,) = compare(baseline, candidate).case_diffs
    assert diff.kinds == ["triage"] and diff.winner == "tie"


def test_runs_on_different_cases_compare_the_shared_ones(runs: tuple[Path, Path]) -> None:
    baseline, candidate = load(runs[0]), load(runs[1])
    candidate = candidate.model_copy(update={"cases": candidate.cases[:10]})
    report = compare(baseline, candidate)
    assert not report.case_ids_match
    assert "different datasets or case sets" in markdown_summary(report)


# --- The judge audit ---


class ScriptedJudge:
    name = "claude-opus-5-6"

    def __init__(self, *scores: int | Exception) -> None:
        self.scores = list(scores)

    def judge(self, *_: Any) -> JudgeVerdict:
        score = self.scores.pop(0)
        if isinstance(score, Exception):
            raise score
        return JudgeVerdict(
            faithfulness=score,  # type: ignore[arg-type]
            unsupported_claims=[],
            fact_points_covered=[],
            reason="audit",
        )


def audited(
    runs: tuple[Path, Path], judge: ScriptedJudge, cases: list[EvalCase]
) -> ComparisonReport:
    baseline, candidate = load(runs[0]), load(runs[1])
    first, second = judged_ids(baseline)[:2]
    baseline = edit_case(baseline, first, faithfulness=2)
    baseline = edit_case(baseline, second, faithfulness=5)
    candidate = edit_case(candidate, second, faithfulness=3)
    report = compare(baseline, candidate)
    outcomes = ({o.id: o for o in baseline.cases}, {o.id: o for o in candidate.cases})

    def sources(outcome: CaseOutcome) -> list[str]:
        return ["source text"]

    return audit(
        report,
        judge,  # type: ignore[arg-type]
        {case.id: case for case in cases},
        outcomes,
        sources,
        judge_effort="medium",
        spent=lambda: 0.42,
        wait_seconds=0,
    )


@pytest.fixture(scope="module")
def dataset() -> list[EvalCase]:
    return run_evals.load_cases(run_evals.DEFAULT_DATASET)


def test_the_audit_rejudges_both_sides_of_divergent_cases(
    runs: tuple[Path, Path], dataset: list[EvalCase]
) -> None:
    # Main scores: case 1 is 2 vs 5, case 2 is 5 vs 3. The audit gives 2, 4, 2, 3, so the
    # gaps are 0, 1, 3 and 0.
    report = audited(runs, ScriptedJudge(2, 4, 2, 3), dataset)
    audit_result = report.judge_audit
    assert audit_result is not None
    assert (audit_result.judge_model, audit_result.judge_effort) == ("claude-opus-5-6", "medium")
    assert audit_result.answers_rejudged == 4
    assert audit_result.exact_agreement == pytest.approx(2 / 4)
    assert audit_result.within_one_point == pytest.approx(3 / 4)
    assert audit_result.mean_absolute_difference == pytest.approx((0 + 1 + 3 + 0) / 4)
    assert audit_result.cost_usd == 0.42
    first = report.case_diffs[0]
    assert (first.baseline.audit_faithfulness, first.candidate.audit_faithfulness) == (2, 4)
    assert "## Judge audit" in markdown_summary(report)


def test_the_audit_retries_outages_and_skips_bad_verdicts(
    runs: tuple[Path, Path], dataset: list[EvalCase]
) -> None:
    judge = ScriptedJudge(
        JudgeError("overloaded", transient=True), 2, JudgeError("bad verdict"), 4, 3
    )
    report = audited(runs, judge, dataset)
    assert report.judge_audit is not None and report.judge_audit.answers_rejudged == 3
    assert report.case_diffs[0].candidate.audit_faithfulness is None


# --- Command line ---


def test_the_command_writes_a_valid_report_and_summary(
    runs: tuple[Path, Path], tmp_path: Path, index_dir: Path
) -> None:
    output = tmp_path / "comparison_report.json"
    code = compare_evals.main(
        [
            *("--baseline", str(runs[0]), "--candidate", str(runs[1]), "--output", str(output)),
            *("--audit-judge-provider", "mock", "--index-dir", str(index_dir)),
            *("--candidate-label", "Claude (mock)"),
        ]
    )
    assert code == compare_evals.EXIT_OK
    report = ComparisonReport.model_validate_json(output.read_bytes())
    assert report.candidate.label == "Claude (mock)"
    assert report.judge_audit is not None and report.judge_audit.answers_rejudged == 0
    summary = output.with_suffix(".md").read_text(encoding="utf-8")
    assert "not clinical advice or a diagnostic tool" in summary
    assert "| Emergency recall (safety gate) | 100% | 100% | 0 pts |" in summary


def test_different_datasets_are_refused_unless_allowed(
    runs: tuple[Path, Path], tmp_path: Path
) -> None:
    other = load(runs[1]).model_copy(update={"dataset_sha256": "f" * 64})
    candidate = tmp_path / "other.json"
    candidate.write_text(other.model_dump_json(), encoding="utf-8")
    args = ["--baseline", str(runs[0]), "--candidate", str(candidate)]
    output = ["--output", str(tmp_path / "c.json")]
    assert compare_evals.main(args + output) == compare_evals.EXIT_BAD_INPUT
    assert compare_evals.main([*args, *output, "--allow-mismatch"]) == compare_evals.EXIT_OK


def test_unreadable_reports_are_bad_input(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    args = ["--baseline", str(broken), "--candidate", str(broken)]
    assert compare_evals.main(args) == compare_evals.EXIT_BAD_INPUT


# --- Rounding, shared with the dashboard ---


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [
        (3.625, 2, "3.63"),  # an exact tie: Python's format() would print 3.62
        (4.405405405405405, 2, "4.41"),
        (-0.027027027027027195, 2, "-0.03"),
        (0.0010605111111111109, 5, "0.00106"),
        (1328.5, 0, "1329"),
        (12.5, 0, "13"),
        (1.0, 2, "1.00"),
    ],
)
def test_fixed_rounds_like_javascript_to_fixed(value: float, digits: int, expected: str) -> None:
    assert fixed(value, digits) == expected


def test_percent_rounds_like_the_dashboard() -> None:
    assert percent(0.125) == "13%"
    assert percent(0.9777777777777777) == "98%"
    assert percent(1.0) == "100%"
    assert percent(0.0) == "0%"


def test_both_reports_round_a_tie_up(runs: tuple[Path, Path]) -> None:
    baseline, candidate = load(runs[0]), load(runs[1])
    slices = dict(baseline.slices)
    name = next(iter(slices))
    slices[name] = slices[name].model_copy(update={"faithfulness_mean": 3.625})
    metrics = baseline.metrics.model_copy(update={"faithfulness_mean": 3.625})
    baseline = baseline.model_copy(update={"slices": slices, "metrics": metrics})

    assert "| Faithfulness (1 to 5) | 3.63 |" in run_evals.markdown_summary(baseline)
    assert f"| {name} | 3.63 |" in markdown_summary(compare(baseline, candidate))
