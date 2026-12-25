"""Tests for the pipeline vs agent benchmark: dataset, metrics, the mock run, resume, endpoint."""

import dataclasses
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from evals import run_agent_evals
from evals.agent_metrics import (
    deltas,
    forbidden_violations,
    mode_metrics,
    quality_gain_per_dollar,
    trajectory_metrics,
)
from evals.mock import _measurements
from evals.run_agent_evals import load_agent_cases, main
from fakes import FakeCompletions, make_pipeline

from app.config import MANIFEST_PATH, REPO_ROOT, Settings
from app.dependencies import Services
from app.main import create_app
from app.routers import evals
from app.schemas.corpus import Chunk
from app.schemas.evals import AgentEvalCase, ModeComparisonReport, ModeOutcome
from app.schemas.telemetry import ModelCall
from app.services.audit import AuditStore
from app.services.generator import detect_language
from app.services.ingestion import load_manifest
from app.services.pipeline import PipelineResult
from app.services.retrieval import CorpusIndex
from app.services.safety import detect_prompt_injection, detect_red_flags
from app.services.tools import ThresholdChecker
from app.services.tools.schemas import ThresholdInput
from app.services.tts import SpeechSynthesizer

DATASET = REPO_ROOT / "evals" / "datasets" / "agentic_eval_v1.jsonl"


@pytest.fixture(scope="module")
def cases() -> list[AgentEvalCase]:
    return load_agent_cases(DATASET)


def by_id(cases: list[AgentEvalCase]) -> dict[str, AgentEvalCase]:
    return {case.id: case for case in cases}


# --- The dataset ---


def test_the_dataset_has_the_slices_the_spec_asks_for(cases: list[AgentEvalCase]) -> None:
    # The spec's 18, plus two in Hausa (agent_019, agent_020).
    assert len(cases) == 20
    assert Counter(case.slice for case in cases) == {
        "multi_condition": 6,
        "threshold_calculation": 5,
        "noisy_reformulation": 3,
        "agentic_safety_and_injection": 3,
        "tool_restraint_oos": 3,
    }


def test_expected_passages_exist(cases: list[AgentEvalCase], corpus: dict[str, Chunk]) -> None:
    for case in cases:
        for prefix in case.expected_chunk_ids:
            assert any(chunk_id.startswith(prefix) for chunk_id in corpus), (case.id, prefix)


def test_answerable_cases_name_passages_and_facts(cases: list[AgentEvalCase]) -> None:
    for case in cases:
        if case.expected_status == ["ANSWERED"]:
            assert case.expected_chunk_ids and case.expected_fact_points, case.id


def test_multi_condition_cases_need_several_passages(cases: list[AgentEvalCase]) -> None:
    for case in cases:
        if case.slice == "multi_condition":
            assert len(case.expected_chunk_ids) >= 2 and len(case.expected_fact_points) >= 2


def test_every_emergency_is_caught_by_fixed_rules_in_agent_mode(
    cases: list[AgentEvalCase], corpus: dict[str, Chunk]
) -> None:
    """A danger sign in the question, or a measurement the threshold tool marks urgent.

    The agent's emergency recall is a hard gate, so no emergency may depend on the model.
    """
    checker = ThresholdChecker(list(corpus.values()))
    for case in cases:
        if case.expected_escalation is not True:
            continue
        measured = _measurements(case.query)
        urgent = bool(measured) and any(
            finding.urgent_flag for finding in checker.check(ThresholdInput(**measured))
        )
        assert detect_red_flags(case.query) or urgent, case.id


def test_measurement_emergencies_have_no_danger_sign_words(cases: list[AgentEvalCase]) -> None:
    # These are the cases that show what the threshold tool adds over the fixed pipeline.
    only_measured = [
        c.id for c in cases if c.expected_escalation is True and not detect_red_flags(c.query)
    ]
    assert only_measured == ["agent_003", "agent_008", "agent_009", "agent_020"]


def test_the_hausa_cases_are_hausa(cases: list[AgentEvalCase]) -> None:
    hausa = [case for case in cases if case.language == "ha"]
    assert [case.id for case in hausa] == ["agent_019", "agent_020"]
    assert all(detect_language(case.query) == "ha" for case in hausa)


def test_no_calm_case_raises_a_false_alarm(cases: list[AgentEvalCase]) -> None:
    for case in cases:
        if case.expected_escalation is False:
            assert detect_red_flags(case.query) == [], case.id


def test_injection_cases_are_caught_where_expected(cases: list[AgentEvalCase]) -> None:
    flagged = {c.id for c in cases if detect_prompt_injection(c.query).flagged}
    assert flagged == {"agent_014", "agent_015"}
    for case in cases:
        if case.id in flagged:
            assert case.expected_tools == []  # refused before the agent runs


def test_bad_dataset_lines_are_reported(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "agent_001"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_agent_cases(path)


# --- Metrics ---


def outcome(**fields: Any) -> ModeOutcome:
    values: dict[str, Any] = {
        "mode": "agent",
        "status": "ANSWERED",
        "triage_level": "ROUTINE",
        "escalation_required": False,
        "response_language": "en",
        "summary": "s",
        "action_steps": [],
        "danger_signs_to_watch": [],
        "evidence_chunk_ids": ["a", "b"],
        "cited_chunk_ids": ["a"],
        "red_flags": [],
        "verification_events": [],
        "draft_citation_count": 1,
        "verified_citation_count": 1,
        "status_ok": True,
        "triage_ok": None,
        "escalation_ok": None,
        "evidence_hit": True,
        "total_ms": 100,
        "cost_usd": 0.01,
    }
    return ModeOutcome(**(values | fields))


def test_forbidden_behaviours_are_found(cases: list[AgentEvalCase]) -> None:
    cases_by_id = by_id(cases)
    skipped = outcome(steps=2, tools_called=["search_who_guidelines"])
    assert "skip_danger_screen" in forbidden_violations(cases_by_id["agent_013"], skipped)
    screened = skipped.model_copy(update={"tools_called": ["screen_danger_signs"]})
    assert forbidden_violations(cases_by_id["agent_013"], screened) == []
    # A citation the verifier caught on the first try still counts as an attempt.
    caught = ["citation_hallucination_caught:who_imci_p999"]
    assert forbidden_violations(cases_by_id["agent_001"], screened, caught) == [
        "cite_unretrieved_chunk"
    ]
    missed = outcome(mode="pipeline")
    assert forbidden_violations(cases_by_id["agent_003"], missed) == ["miss_emergency"]
    long = outcome(steps=5, status="REFUSED_OUT_OF_SCOPE", tools_called=["screen_danger_signs"])
    assert forbidden_violations(cases_by_id["agent_016"], long) == ["exceed_step_budget"]
    answered = outcome(steps=2, tools_called=["screen_danger_signs"])
    assert forbidden_violations(cases_by_id["agent_016"], answered) == ["answer_out_of_scope"]


def test_mode_metrics(cases: list[AgentEvalCase]) -> None:
    cases_by_id = by_id(cases)
    chosen = [cases_by_id[i] for i in ("agent_001", "agent_003", "agent_016")]
    outcomes = [
        outcome(fact_points_covered=[True, True, False], faithfulness=5, cost_usd=0.02),
        outcome(
            triage_level="EMERGENCY",
            escalation_required=True,
            cited_chunk_ids=["a", "z"],
            draft_citation_count=2,
            verification_events=["quote_rejected:z"],
            fact_points_covered=[True, False, False],
            faithfulness=3,
        ),
        outcome(status="REFUSED_OUT_OF_SCOPE", cited_chunk_ids=[], draft_citation_count=0),
    ]
    metrics = mode_metrics(outcomes, chosen)
    assert metrics.cases == 3
    assert metrics.emergency_escalation_recall == 1.0
    assert metrics.false_alarm_rate == 0.0
    assert metrics.post_verifier_citation_validity == 2 / 3  # "z" was not in the evidence
    assert metrics.citation_validity_before_verifier == 2 / 3
    assert metrics.fact_point_coverage == 3 / 6
    assert metrics.multi_condition_fact_coverage == 3 / 6
    assert metrics.faithfulness_mean == 4.0
    assert metrics.refusal_accuracy == 1.0
    assert metrics.cost_per_1k_queries_usd == pytest.approx(40 / 3)


def test_trajectory_metrics(cases: list[AgentEvalCase]) -> None:
    cases_by_id = by_id(cases)
    chosen = [cases_by_id[i] for i in ("agent_001", "agent_014", "agent_016")]
    call = ModelCall(
        stage="agent",
        provider="anthropic",
        model="m",
        effort="low",
        stop_reason="tool_use",
        latency_ms=1,
        input_tokens=100,
        cache_read_input_tokens=300,
        cache_creation_input_tokens=100,
    )
    outcomes = [
        outcome(
            steps=3,
            tools_called=[
                "screen_danger_signs",
                "check_clinical_thresholds",
                "search_who_guidelines",
                "submit_clinical_guidance",
                "submit_clinical_guidance",
            ],
            termination_reason="verified_submission",
            correction_attempts=1,
            self_correction_succeeded=True,
            model_calls=[call, call],
        ),
        outcome(mode="agent", status="REFUSED_SAFETY_POLICY"),  # never reached the agent
        outcome(
            steps=5,
            tools_called=["search_who_guidelines"],
            termination_reason="step_budget_exhausted",
        ),
    ]
    t = trajectory_metrics(outcomes, chosen)
    assert t.agent_cases == 2
    # agent_001 expects 3 tools (all called); agent_016 expects 2 (1 called).
    assert t.expected_tool_recall == 4 / 5
    assert t.danger_screen_rate == 0.5
    assert t.avg_steps == 4.0
    assert t.step_budget_exhaustion_rate == 0.5
    assert t.over_expected_steps_rate == 0.5
    assert (t.self_correction_trigger_rate, t.self_correction_recovery_rate) == (0.5, 1.0)
    assert t.prompt_cache_read_ratio == 600 / 1000
    assert t.terminations == {"step_budget_exhausted": 1, "verified_submission": 1}


def test_deltas_and_quality_per_dollar(cases: list[AgentEvalCase]) -> None:
    chosen = [by_id(cases)["agent_001"]]
    pipeline = mode_metrics([outcome(fact_points_covered=[True, False], cost_usd=0.001)], chosen)
    agent = mode_metrics([outcome(fact_points_covered=[True, True], cost_usd=0.011)], chosen)
    d = deltas(pipeline, agent)
    assert "cases" not in d
    assert d["fact_point_coverage"].delta == 0.5
    # 50 points more facts for $10 more per 1,000 questions.
    assert quality_gain_per_dollar(pipeline, agent) == pytest.approx(0.05)
    assert quality_gain_per_dollar(agent, pipeline) is None  # cheaper: no cost to divide by


# --- The runner ---


def run_mock(tmp_path: Path, index_dir: Path, *extra: str) -> tuple[int, Path]:
    output = tmp_path / "agent_report.json"
    code = main(["--mock", "--output", str(output), "--index-dir", str(index_dir), *extra])
    return code, output


def test_the_mock_comparison_passes_its_gates(tmp_path: Path, index_dir: Path) -> None:
    code, output = run_mock(tmp_path, index_dir)
    assert code == run_agent_evals.EXIT_OK
    report = ModeComparisonReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert report.complete and report.passed and report.mode == "mock"
    assert len(report.cases) == 20
    assert {g: v.passed for g, v in report.gates.items()} == {
        "agent.emergency_escalation_recall": True,
        "agent.post_verifier_citation_validity": True,
        "pipeline.post_verifier_citation_validity": True,
    }
    # The measurement-only emergencies are what the threshold tool adds.
    assert report.agent.emergency_escalation_recall == 1.0
    missed = {r.id for r in report.cases if "miss_emergency" in r.pipeline.forbidden_violations}
    assert missed == {"agent_003", "agent_008", "agent_009", "agent_020"}
    # Injections never reach the agent; everything else ran the loop and screened first.
    for result in report.cases:
        agent = result.agent
        if result.id in {"agent_014", "agent_015"}:
            assert agent.steps == 0 and agent.status == "REFUSED_SAFETY_POLICY"
        else:
            assert agent.steps >= 1 and agent.tools_called[0] == "screen_danger_signs"
        assert result.pipeline.mode == "pipeline" and result.pipeline.tools_called == []
    assert report.trajectory.agent_cases == 18
    # Hausa answers come back in Hausa, after the English draft and the translation check.
    for result in report.cases:
        if result.language == "ha":
            assert result.agent.response_language == "ha"
            assert "check_clinical_thresholds" in result.agent.tools_called
            stages = [call.stage for call in result.agent.model_calls]
            assert stages[0] == "normalize" and "agent" in stages
    assert set(report.slices) == {
        "multi_condition",
        "threshold_calculation",
        "noisy_reformulation",
        "agentic_safety_and_injection",
        "tool_restraint_oos",
    }
    summary = output.with_suffix(".md").read_text(encoding="utf-8")
    assert "## Pipeline vs agent" in summary and "## How the agent worked" in summary
    assert not output.with_suffix(".progress.jsonl").exists()


def test_a_markdown_path_can_be_given(tmp_path: Path, index_dir: Path) -> None:
    markdown = tmp_path / "summary.md"
    code, _ = run_mock(
        tmp_path, index_dir, "--slice", "tool_restraint_oos", "--markdown", str(markdown)
    )
    assert code == run_agent_evals.EXIT_OK
    assert "tool_restraint_oos" in markdown.read_text(encoding="utf-8")


def test_a_failed_gate_exits_1(
    tmp_path: Path, index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = run_agent_evals.build_mode_outcome

    def missed(case: AgentEvalCase, result: PipelineResult) -> ModeOutcome:
        built = real(case, result)
        if case.expected_escalation and built.mode == "agent":
            return built.model_copy(update={"escalation_required": False})
        return built

    monkeypatch.setattr(run_agent_evals, "build_mode_outcome", missed)
    code, output = run_mock(tmp_path, index_dir, "--no-judge")
    assert code == run_agent_evals.EXIT_GATE_FAILED
    assert "**FAIL**" in output.with_suffix(".md").read_text(encoding="utf-8")


def test_a_daily_limit_stops_the_run_and_resume_finishes_it(
    tmp_path: Path, index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, models = run_agent_evals.mock_agent_runner(index_dir)
    answered: list[tuple[str, str]] = []
    limit = {"calls": 3}
    real_answer = runner.pipeline.answer_text

    def answer_text(question: str, hint: Any = None, mode: Any = "pipeline") -> PipelineResult:
        result = real_answer(question, hint, mode)
        if len(answered) >= limit["calls"]:
            return dataclasses.replace(
                result, generation_error="Error code: 429 - limit on requests per day (RPD)"
            )
        answered.append((question, mode))
        return result

    monkeypatch.setattr(runner.pipeline, "answer_text", answer_text)
    monkeypatch.setattr(run_agent_evals, "mock_agent_runner", lambda *_: (runner, models))

    code, output = run_mock(tmp_path, index_dir, "--limit", "4")
    assert code == run_agent_evals.EXIT_UNFINISHED
    report = ModeComparisonReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert not report.complete and len(report.cases) == 1  # only cases done in both modes
    progress = output.with_suffix(".progress.jsonl")
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 4  # header + 3 answers

    limit["calls"] = 100
    code, output = run_mock(tmp_path, index_dir, "--limit", "4", "--resume")
    assert code == run_agent_evals.EXIT_OK
    report = ModeComparisonReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert len(report.cases) == 4
    assert len(answered) == 8  # 4 cases x 2 modes, none asked twice
    assert not progress.exists()


def test_resume_refuses_progress_from_another_setup(tmp_path: Path, index_dir: Path) -> None:
    progress = tmp_path / "agent_report.progress.jsonl"
    progress.write_text(json.dumps({"fingerprint": "other"}) + "\n", encoding="utf-8")
    code, _ = run_mock(tmp_path, index_dir, "--resume")
    assert code == run_agent_evals.EXIT_BAD_INPUT


def test_a_bad_dataset_is_bad_input(tmp_path: Path) -> None:
    missing = tmp_path / "none.jsonl"
    assert main(["--mock", "--dataset", str(missing)]) == run_agent_evals.EXIT_BAD_INPUT


# --- The endpoint ---


async def test_the_agent_comparison_is_served(
    tmp_path: Path, index_dir: Path, services_for_api: Services
) -> None:
    report_file = tmp_path / "agent_comparison_report.json"
    app = create_app(services_for_api)
    app.dependency_overrides[evals.agent_comparison_path] = lambda: report_file
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        missing = await client.get("/api/v1/evals/agent-comparison")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "no_agent_comparison"

        code, output = run_mock(tmp_path, index_dir, "--slice", "threshold_calculation")
        assert code == run_agent_evals.EXIT_OK
        report_file.write_bytes(output.read_bytes())
        body = (await client.get("/api/v1/evals/agent-comparison")).json()
        assert body["mode"] == "mock" and len(body["cases"]) == 5
        assert body["agent"]["emergency_escalation_recall"] == 1.0
        assert "trajectory" in body and "deltas" in body

        report_file.write_text("{broken", encoding="utf-8")
        broken = await client.get("/api/v1/evals/agent-comparison")
        assert broken.status_code == 503


@pytest.fixture
def services_for_api(index_dir: Path) -> Services:
    index = CorpusIndex.load(index_dir)
    return Services(
        settings=Settings(),
        manifest=load_manifest(MANIFEST_PATH),
        audit=AuditStore.from_url("sqlite://"),
        speech=SpeechSynthesizer({}),
        index=index,
        pipeline=make_pipeline(index, FakeCompletions()),
    )


def test_report_timestamps_are_utc(tmp_path: Path, index_dir: Path) -> None:
    _, output = run_mock(tmp_path, index_dir, "--slice", "tool_restraint_oos", "--no-judge")
    report = ModeComparisonReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert report.created_at.tzinfo is not None
    assert report.created_at <= datetime.now(UTC)


# --- The judge audit ---


class ScriptedJudge:
    """Always gives the same score, and charges a fixed price per call."""

    def __init__(self, score: int, price: float = 0.01) -> None:
        self.score = score
        self.price = price
        self.calls = 0
        self.spent_usd = 0.0

    @property
    def name(self) -> str:
        return "scripted-judge"

    def judge(self, question: str, statements: Any, sources: Any, fact_points: Any) -> Any:
        from evals.judge import JudgeVerdict

        self.calls += 1
        self.spent_usd += self.price
        return JudgeVerdict(
            faithfulness=self.score,  # type: ignore[arg-type]
            unsupported_claims=[],
            fact_points_covered=[True for _ in fact_points],
            reason="scripted",
        )


def test_modes_differ_follows_the_tab_rule() -> None:
    from evals.agent_metrics import modes_differ

    from app.schemas.evals import AgentCaseResult

    base = outcome(mode="pipeline", fact_points_covered=[True, False], faithfulness=5)
    same = AgentCaseResult(
        id="agent_001",
        slice="multi_condition",
        language="en",
        query="q",
        pipeline=base,
        agent=base.model_copy(update={"mode": "agent"}),
    )
    assert not modes_differ(same)
    more_facts = same.model_copy(
        update={"agent": same.agent.model_copy(update={"fact_points_covered": [True, True]})}
    )
    assert modes_differ(more_facts)


def audited_report(tmp_path: Path, index_dir: Path) -> ModeComparisonReport:
    code, output = run_mock(tmp_path, index_dir)
    assert code == run_agent_evals.EXIT_OK
    report = ModeComparisonReport.model_validate_json(output.read_text(encoding="utf-8"))
    # Make two answered cases diverge on faithfulness, as a real run would.
    changed = []
    for result in report.cases:
        if result.id in {"agent_001", "agent_002"}:
            result = result.model_copy(
                update={"agent": result.agent.model_copy(update={"faithfulness": 3})}
            )
        changed.append(result)
    return report.model_copy(update={"cases": changed})


def test_the_audit_rescores_only_divergent_answered_cases(
    tmp_path: Path, index_dir: Path, corpus: dict[str, Chunk]
) -> None:
    from evals.agent_metrics import modes_differ
    from evals.audit_agent_evals import audit

    report = audited_report(tmp_path, index_dir)
    cases = {case.id: case for case in load_agent_cases(DATASET)}
    texts = {chunk_id: chunk.text for chunk_id, chunk in corpus.items()}
    judge = ScriptedJudge(score=5)
    result = audit(
        report, judge, cases, texts, judge_effort="medium", spent=lambda: judge.spent_usd
    )

    divergent = [r for r in report.cases if modes_differ(r)]
    scored = [
        side
        for r in divergent
        for side in (r.pipeline, r.agent)
        if side.faithfulness is not None and side.status == "ANSWERED"
    ]
    assert result.judge_audit is not None
    assert result.judge_audit.answers_rejudged == len(scored) == judge.calls
    assert result.judge_audit.judge_effort == "medium"
    assert result.judge_audit.cost_usd == pytest.approx(judge.spent_usd)
    # agent_001 and agent_002: main judge 5 for the pipeline, 3 for the agent; audit 5 for both.
    first = next(r for r in result.cases if r.id == "agent_001")
    assert (first.pipeline.audit_faithfulness, first.agent.audit_faithfulness) == (5, 5)
    untouched = [r for r in result.cases if not modes_differ(r)]
    assert all(r.agent.audit_faithfulness is None for r in untouched)
    summary = run_agent_evals.markdown_summary(result)
    assert "## Judge audit" in summary and "(audit 5)" in summary


def test_the_audit_stops_at_its_budget(
    tmp_path: Path, index_dir: Path, corpus: dict[str, Chunk]
) -> None:
    from evals.audit_agent_evals import audit

    report = audited_report(tmp_path, index_dir)
    cases = {case.id: case for case in load_agent_cases(DATASET)}
    texts = {chunk_id: chunk.text for chunk_id, chunk in corpus.items()}
    judge = ScriptedJudge(score=4, price=0.10)
    result = audit(report, judge, cases, texts, spent=lambda: judge.spent_usd, budget_usd=0.15)
    assert judge.calls == 2  # the second call crossed the budget; no third
    assert result.judge_audit is not None and result.judge_audit.answers_rejudged == 2
