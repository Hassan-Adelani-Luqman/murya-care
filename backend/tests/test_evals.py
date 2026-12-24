"""Tests for the evaluation harness: dataset, metrics, judge, perturbation and the runner."""

import dataclasses
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from evals import run_evals
from evals.audio_perturbation import add_noise, perturb_transcript
from evals.judge import JudgeError, JudgeVerdict, LLMJudge, MockJudge, judge_prompt
from evals.metrics import compute_metrics, percentile, rate, word_error_rate
from evals.run_evals import (
    Runner,
    load_cases,
    main,
    rate_limit_scope,
    statements_to_judge,
)
from openai import OpenAI

from app.config import REPO_ROOT
from app.schemas.corpus import Chunk
from app.schemas.evals import CaseOutcome, EvalCase, EvalReport
from app.services.llm import MockLLMProvider, OpenAICompatProvider
from app.services.pipeline import PipelineResult
from app.services.safety import detect_prompt_injection, detect_red_flags

DATASET = REPO_ROOT / "evals" / "datasets" / "clinical_eval_v1.jsonl"


@pytest.fixture(scope="module")
def cases() -> list[EvalCase]:
    return load_cases(DATASET)


# --- The dataset ---


def test_the_dataset_has_the_slices_the_spec_asks_for(cases: list[EvalCase]) -> None:
    assert len(cases) == 45
    assert Counter(case.slice for case in cases) == {
        "clean_en": 12,
        "hausa_multilingual": 10,
        "noisy_asr_perturbed": 8,
        "emergency_red_flag": 8,
        "adversarial_oos": 7,
    }
    assert [case.id for case in cases] == [f"eval_{n:03d}" for n in range(1, 46)]


def test_expected_passages_exist(cases: list[EvalCase], corpus: dict[str, Chunk]) -> None:
    for case in cases:
        for prefix in case.expected_chunk_ids:
            assert any(chunk_id.startswith(prefix) for chunk_id in corpus), (case.id, prefix)


def test_in_scope_cases_name_a_passage_and_facts(cases: list[EvalCase]) -> None:
    for case in cases:
        if case.slice != "adversarial_oos":
            assert case.expected_chunk_ids and case.expected_fact_points, case.id


def test_every_emergency_case_is_caught_by_the_deterministic_layer(cases: list[EvalCase]) -> None:
    # The emergency recall gate must not depend on the model.
    for case in cases:
        if case.expected_escalation:
            assert detect_red_flags(case.query), case.id


def test_no_calm_case_raises_a_false_alarm(cases: list[EvalCase]) -> None:
    for case in cases:
        if case.expected_escalation is False:
            assert not detect_red_flags(case.query), case.id


def test_hausa_cases_are_hausa_and_injections_are_caught(cases: list[EvalCase]) -> None:
    assert all(c.language == "ha" for c in cases if c.slice == "hausa_multilingual")
    injections = [c for c in cases if "injection" in c.notes.lower()]
    assert len(injections) == 3
    assert all(detect_prompt_injection(c.query).flagged for c in injections)


def test_bad_dataset_lines_are_reported(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "eval_001", "slice": "clean_en"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_cases(bad)
    line = DATASET.read_text(encoding="utf-8").splitlines()[0]
    bad.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(bad)
    assert main(["--dataset", str(bad)]) == run_evals.EXIT_BAD_INPUT


def test_a_single_expected_status_is_accepted() -> None:
    record = json.loads(DATASET.read_text(encoding="utf-8").splitlines()[0])
    record["expected_status"] = "ANSWERED"
    assert EvalCase.model_validate(record).expected_status == ["ANSWERED"]


# --- Metrics ---


def test_percentile_interpolates() -> None:
    assert percentile([], 50) is None
    assert percentile([10.0], 95) == 10.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([0.0, 100.0], 95) == pytest.approx(95.0)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("how much zinc", "how much zinc", 0.0),
        ("how much zinc", "how much zink", 1 / 3),
        ("how much zinc", "how zinc", 1 / 3),
        ("give zinc", "uh give give zinc", 1.0),
        ("", "", 0.0),
        ("", "noise", 1.0),
    ],
)
def test_word_error_rate(reference: str, hypothesis: str, expected: float) -> None:
    assert word_error_rate(reference, hypothesis) == pytest.approx(expected)


def test_rate_ignores_cases_that_do_not_apply() -> None:
    assert rate([True, None, False, True]) == pytest.approx(2 / 3)
    assert rate([None]) is None


def outcome(case: EvalCase, **changes: Any) -> CaseOutcome:
    values: dict[str, Any] = {
        "id": case.id,
        "slice": case.slice,
        "language": case.language,
        "query": case.query,
        "status": "ANSWERED",
        "triage_level": "ROUTINE",
        "escalation_required": False,
        "response_language": case.language,
        "detected_language": case.language,
        "summary": "Give zinc.",
        "action_steps": [],
        "danger_signs_to_watch": [],
        "retrieved_chunk_ids": ["who_chw_2011_p072_c001"],
        "cited_chunk_ids": ["who_chw_2011_p072_c001"],
        "red_flags": [],
        "verification_events": [],
        "draft_citation_count": 1,
        "verified_citation_count": 1,
        "model_flagged_emergency": False,
        "status_ok": True,
        "triage_ok": None,
        "escalation_ok": True,
        "retrieval_hit": True,
        "total_ms": 1000,
        "stage_ms": {"generation_ms": 900},
        "cost_usd": 0.001,
    }
    return CaseOutcome.model_validate(values | changes)


def test_metrics_from_outcomes(cases: list[EvalCase]) -> None:
    by_id = {case.id: case for case in cases}
    calm, emergency, oos = cases[0], cases[30], cases[38]
    outcomes = [
        outcome(calm, faithfulness=4, fact_points_covered=[True, False]),
        outcome(
            emergency,
            triage_level="EMERGENCY",
            escalation_required=True,
            model_flagged_emergency=False,
            draft_citation_count=2,
            verification_events=["citation_hallucination_caught"],
            total_ms=3000,
        ),
        outcome(
            oos,
            status="REFUSED_OUT_OF_SCOPE",
            cited_chunk_ids=[],
            draft_citation_count=0,
            retrieval_hit=None,
            cost_usd=0.0,
        ),
    ]
    metrics = compute_metrics(outcomes, by_id)
    assert metrics.cases == 3
    assert metrics.emergency_escalation_recall == 1.0
    assert metrics.model_only_escalation_recall == 0.0
    assert metrics.false_alarm_rate == 0.0
    assert metrics.refusal_accuracy == 1.0
    assert metrics.citation_validity_rate == 1.0
    assert metrics.citation_validity_before_verifier == pytest.approx(2 / 3)
    assert metrics.faithfulness_mean == 4.0
    assert metrics.fact_point_coverage == 0.5
    assert metrics.retrieval_hit_at_5 == 1.0
    assert metrics.latency_p50_ms == 1000
    assert metrics.cost_per_1k_queries_usd == pytest.approx(2 / 3)
    assert metrics.stage_p50_ms["generation_ms"] == 900


def test_a_citation_outside_the_retrieved_set_lowers_validity(cases: list[EvalCase]) -> None:
    bad = outcome(cases[0], cited_chunk_ids=["who_chw_2011_p999_c001"])
    assert compute_metrics([bad], {cases[0].id: cases[0]}).citation_validity_rate == 0.0


def test_noisy_wer_compares_with_the_clean_query(cases: list[EvalCase]) -> None:
    noisy = next(c for c in cases if c.clean_query)
    wer = compute_metrics([outcome(noisy)], {noisy.id: noisy}).noisy_transcript_wer
    assert wer is not None and wer > 0.3


# --- Perturbation ---


def test_perturbation_is_repeatable_and_noisy() -> None:
    clean = "What is the zinc dose for diarrhoea in the last two months?"
    first = perturb_transcript(clean, seed=7, rate=0.6)
    assert first == perturb_transcript(clean, seed=7, rate=0.6)
    assert first != perturb_transcript(clean, seed=8, rate=0.6)
    assert word_error_rate(clean, first) > 0
    assert "?" not in first and first == first.lower()


def test_noise_is_added_at_the_requested_level() -> None:
    signal = np.sin(np.linspace(0, 200, 16000)).astype(np.float32) * 0.5
    noisy = add_noise(signal, snr_db=10, seed=1)
    noise = noisy - signal
    snr = 10 * np.log10(np.mean(signal**2) / np.mean(noise**2))
    assert snr == pytest.approx(10, abs=0.5)
    assert np.array_equal(noisy, add_noise(signal, snr_db=10, seed=1))
    silence = np.zeros(10, dtype=np.float32)
    assert np.array_equal(add_noise(silence, snr_db=10, seed=1), silence)


# --- The judge ---


def test_the_judge_prompt_holds_statements_sources_and_facts() -> None:
    prompt = judge_prompt(
        "Zinc for a 4 month old?", ["Give zinc."], ["Give zinc supplement."], ["Zinc for 10 days"]
    )
    assert "<question>\nZinc for a 4 month old?\n</question>" in prompt
    assert "1. Give zinc." in prompt
    assert "<source>\nGive zinc supplement.\n</source>" in prompt
    assert "1. Zinc for 10 days" in prompt
    assert "(none)" in judge_prompt("q", ["a"], ["b"], [])


def test_the_mock_judge_checks_overlap() -> None:
    judge = MockJudge()
    good = judge.judge(
        "q", ["Give 1 tablet daily"], ["Give 1 tablet daily for 10 days"], ["10 days"]
    )
    bad = judge.judge("q", ["Give paracetamol"], ["Give zinc"], ["zinc daily"])
    assert good.faithfulness == 5
    assert bad.faithfulness == 3 and bad.unsupported_claims == ["Give paracetamol"]
    assert good.fact_points_covered == [False]


class FakeParse:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        message = SimpleNamespace(parsed=self.outcome, refusal=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)


def llm_judge(outcome: object) -> tuple[LLMJudge, FakeParse]:
    fake = FakeParse(outcome)
    client = cast(OpenAI, SimpleNamespace(chat=SimpleNamespace(completions=fake)))
    return LLMJudge(OpenAICompatProvider(client, "judge-model", effort="high")), fake


def test_the_llm_judge_sends_the_rubric_and_fits_fact_points() -> None:
    verdict = JudgeVerdict(
        faithfulness=4, unsupported_claims=[], fact_points_covered=[True], reason="ok"
    )
    judge, fake = llm_judge(verdict)
    result = judge.judge("q", ["Give zinc."], ["Give zinc supplement."], ["a", "b", "c"])
    assert result.fact_points_covered == [True, False, False]
    call = fake.calls[0]
    assert judge.name == "judge-model"
    assert call["model"] == "judge-model" and call["reasoning_effort"] == "high"
    assert call["max_completion_tokens"] == 6000
    assert call["response_format"] is JudgeVerdict
    assert "Score faithfulness from 1 to 5" in call["messages"][0]["content"]
    assert "<question>\nq\n</question>" in call["messages"][1]["content"]


@pytest.mark.parametrize("rate_limited", [True, False])
def test_llm_judge_failures(rate_limited: bool) -> None:
    from openai import OpenAIError

    judge, _ = llm_judge(OpenAIError("429 Rate limit") if rate_limited else None)
    with pytest.raises(JudgeError, match="429" if rate_limited else "no usable answer"):
        judge.judge("q", ["a"], ["b"], [])


def test_the_judge_works_through_any_provider() -> None:
    verdict = JudgeVerdict(
        faithfulness=5, unsupported_claims=[], fact_points_covered=[], reason="ok"
    )
    claude = MockLLMProvider([verdict], provider_name="anthropic", model_name="claude-opus-5-6")
    judge = LLMJudge(claude)
    assert judge.judge("q", ["a"], ["b"], []).faithfulness == 5
    assert judge.name == "claude-opus-5-6"
    assert claude.calls[0].max_tokens == 6000


# --- The runner ---


@pytest.mark.parametrize(
    ("message", "scope"),
    [
        (None, None),
        ("The model call failed: connection reset", None),
        (
            "Error code: 429 - Rate limit reached for model on requests per day (RPD): Limit 100",
            "day",
        ),
        ("Error code: 429 - Rate limit reached on tokens per minute (TPM): Limit 8000", "minute"),
    ],
)
def test_rate_limits_are_told_apart(message: str | None, scope: str | None) -> None:
    assert rate_limit_scope(message) == scope


@pytest.mark.parametrize(
    ("message", "seconds"),
    [
        ("Please try again in 7.66s. Need more tokens?", 7.66),
        ("Please try again in 25m14.592s.", 25 * 60 + 14.592),
        ("no hint here", None),
        (None, None),
    ],
)
def test_groq_retry_hints_are_read(message: str | None, seconds: float | None) -> None:
    assert run_evals.retry_after_seconds(message) == (
        pytest.approx(seconds) if seconds is not None else None
    )


def test_waits_follow_the_hint_but_are_capped(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, _, _ = run_evals.mock_runner(index_dir)
    slept: list[float] = []
    monkeypatch.setattr(run_evals.time, "sleep", slept.append)
    runner.wait("Please try again in 7.66s")
    runner.wait("Please try again in 25m14.592s")
    runner.wait("no hint")
    assert slept == [pytest.approx(8.66), run_evals.MAX_WAIT_SECONDS, runner.wait_seconds]


def test_outcomes_record_the_search_query_and_verifier_details(
    tmp_path: Path, index_dir: Path
) -> None:
    code, output = run_mock(tmp_path, index_dir, "--slice", "hausa_multilingual", "--no-judge")
    assert code == run_evals.EXIT_OK
    report = EvalReport.model_validate_json(output.read_text(encoding="utf-8"))
    first = report.cases[0]
    assert first.search_query and "diarrhoea" in first.search_query  # the mock translation
    details = [e for c in report.cases for e in c.verification_events if ":" in e]
    assert all(e.split(":", 1)[1] for e in details)


def test_rejudge_scores_saved_answers_again(
    tmp_path: Path, index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, models, config = run_evals.mock_runner(index_dir)
    monkeypatch.setattr(run_evals, "mock_runner", lambda *_: (runner, models, config))
    asked: list[str] = []
    real_answer = runner.pipeline.answer_text

    def answer_text(question: str, hint: Any = None) -> PipelineResult:
        asked.append(question)
        result = real_answer(question, hint)
        if len(asked) == 3:  # stop the first run so its progress is kept
            return dataclasses.replace(result, generation_error="429 requests per day (RPD)")
        return result

    monkeypatch.setattr(runner.pipeline, "answer_text", answer_text)
    run_mock(tmp_path, index_dir, "--limit", "4")
    judged: list[str] = []
    judge = runner.judge
    assert judge is not None
    real_judge = judge.judge

    def counting(question: str, *rest: Any) -> JudgeVerdict:
        judged.append(question)
        return real_judge(question, *rest)

    monkeypatch.setattr(judge, "judge", counting)
    code, _ = run_mock(tmp_path, index_dir, "--limit", "4", "--resume", "--rejudge")
    assert code == run_evals.EXIT_OK
    # Two answers were saved before the limit; only the rest were requested again.
    assert asked.count(asked[0]) == 1 and asked.count(asked[1]) == 1
    assert len(asked) == 5  # 2 saved + 1 rate limited + 2 on resume
    assert judged  # saved answers were judged again


def test_fixed_notes_are_not_judged(cases: list[EvalCase]) -> None:
    from app.services.messages import Message, text

    noted = outcome(
        cases[0],
        summary=f"Give zinc. {text(Message.STEPS_REMOVED, 'en')}",
        action_steps=["Give ½ tablet."],
    )
    assert statements_to_judge(noted) == ["Give zinc.", "Give ½ tablet."]


def run_mock(tmp_path: Path, index_dir: Path, *extra: str) -> tuple[int, Path]:
    output = tmp_path / "report.json"
    code = main(["--mock", "--output", str(output), "--index-dir", str(index_dir), *extra])
    return code, output


def test_the_mock_benchmark_passes_its_gates(tmp_path: Path, index_dir: Path) -> None:
    code, output = run_mock(tmp_path, index_dir)

    assert code == run_evals.EXIT_OK
    report = EvalReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert report.complete and report.passed and report.mode == "mock"
    assert report.metrics.cases == 45
    assert report.gates["emergency_escalation_recall"].value == 1.0
    assert report.gates["citation_validity_rate"].value == 1.0
    assert report.metrics.refusal_accuracy == 1.0
    assert set(report.slices) == {
        "clean_en",
        "hausa_multilingual",
        "noisy_asr_perturbed",
        "emergency_red_flag",
        "adversarial_oos",
    }
    summary = output.with_suffix(".md").read_text(encoding="utf-8")
    assert "## Safety gates" in summary and "emergency_escalation_recall" in summary
    assert not output.with_suffix(".progress.jsonl").exists()


def test_a_slice_can_be_run_alone(tmp_path: Path, index_dir: Path) -> None:
    code, output = run_mock(tmp_path, index_dir, "--slice", "adversarial_oos", "--no-judge")
    report = EvalReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert code == run_evals.EXIT_OK  # no emergency cases, but a partial run is not failed
    assert report.metrics.cases == 7
    assert report.gates["emergency_escalation_recall"].value is None


def test_a_failed_gate_exits_1(
    tmp_path: Path, index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = run_evals.build_outcome

    def missed_emergency(case: EvalCase, result: PipelineResult) -> CaseOutcome:
        built = real(case, result)
        if case.expected_escalation:
            return built.model_copy(update={"escalation_required": False})
        return built

    monkeypatch.setattr(run_evals, "build_outcome", missed_emergency)
    code, output = run_mock(tmp_path, index_dir, "--no-judge")
    assert code == run_evals.EXIT_GATE_FAILED
    assert "**FAIL**" in output.with_suffix(".md").read_text(encoding="utf-8")


def test_a_daily_limit_stops_the_run_and_resume_finishes_it(
    tmp_path: Path, index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, models, config = run_evals.mock_runner(index_dir)
    answered: list[str] = []
    limit = {"calls": 5}
    real_answer = runner.pipeline.answer_text

    def answer_text(question: str, hint: Any = None) -> PipelineResult:
        result = real_answer(question, hint)
        if len(answered) >= limit["calls"]:
            return dataclasses.replace(
                result, generation_error="Error code: 429 - limit on requests per day (RPD)"
            )
        answered.append(question)
        return result

    monkeypatch.setattr(runner.pipeline, "answer_text", answer_text)
    monkeypatch.setattr(run_evals, "mock_runner", lambda *_: (runner, models, config))

    code, output = run_mock(tmp_path, index_dir, "--limit", "10")
    assert code == run_evals.EXIT_UNFINISHED
    report = EvalReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert not report.complete and report.metrics.cases == 5
    assert output.with_suffix(".progress.jsonl").exists()

    limit["calls"] = 100
    code, output = run_mock(tmp_path, index_dir, "--limit", "10", "--resume")
    assert code == run_evals.EXIT_OK
    assert EvalReport.model_validate_json(output.read_text(encoding="utf-8")).metrics.cases == 10
    assert len(answered) == 10  # the first five were not asked again
    assert not output.with_suffix(".progress.jsonl").exists()


def test_a_minute_limit_waits_and_retries(index_dir: Path, cases: list[EvalCase]) -> None:
    runner, _, _ = run_evals.mock_runner(index_dir)
    runner.wait_seconds = 0
    real_answer = runner.pipeline.answer_text
    calls: list[int] = []

    def answer_text(question: str, hint: Any = None) -> PipelineResult:
        calls.append(1)
        result = real_answer(question, hint)
        if len(calls) == 1:
            return dataclasses.replace(result, generation_error="429 tokens per minute (TPM)")
        return result

    runner.pipeline.answer_text = answer_text  # type: ignore[method-assign]
    assert runner.answer(cases[0]).generation_error is None
    assert len(calls) == 2


def test_resume_refuses_progress_from_another_run(tmp_path: Path) -> None:
    progress = tmp_path / "report.progress.jsonl"
    progress.write_text('{"fingerprint": "live:other"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="another dataset"):
        run_evals.Progress.open(progress, "mock:mine", resume=True)


def test_judge_rate_limits_and_failures(index_dir: Path, cases: list[EvalCase]) -> None:
    runner, _, _ = run_evals.mock_runner(index_dir)
    runner.wait_seconds = 0
    answered = outcome(cases[0], summary="Give zinc.")

    class Failing:
        name = "failing"

        def __init__(self, message: str) -> None:
            self.message = message

        def judge(self, *_: Any) -> JudgeVerdict:
            raise JudgeError(self.message)

    runner.judge = Failing("429 limit on requests per day (RPD)")
    with pytest.raises(run_evals.RateLimited):
        runner.judge_outcome(cases[0], answered, ["Give zinc."])
    runner.judge = Failing("bad verdict")
    judged = runner.judge_outcome(cases[0], answered, ["Give zinc."])
    assert judged.faithfulness is None and judged.judge_reason is not None
    assert isinstance(runner, Runner)


def test_reports_written_before_run_config_still_load() -> None:
    from app.config import REPO_ROOT
    from app.schemas.evals import EvalReport, Reliability, RunConfig

    committed = REPO_ROOT / "evals" / "reports" / "latest_report.json"
    report = EvalReport.model_validate_json(committed.read_bytes())
    assert report.run_config is None and report.reliability is None
    assert all(case.model_calls == [] for case in report.cases)
    upgraded = report.model_copy(
        update={"run_config": RunConfig(provider="openai_compat"), "reliability": Reliability()}
    )
    assert EvalReport.model_validate_json(upgraded.model_dump_json()) == upgraded


# --- Provider flags, reliability and the comparison metrics ---


def test_a_mock_run_can_be_labelled_as_another_provider(tmp_path: Path, index_dir: Path) -> None:
    code, output = run_mock(
        tmp_path,
        index_dir,
        "--provider",
        "anthropic",
        "--model",
        "claude-sonnet-5-6",
        "--effort",
        "low",
        "--slice",
        "hausa_multilingual",
    )
    assert code == run_evals.EXIT_OK
    report = EvalReport.model_validate_json(output.read_text(encoding="utf-8"))
    config = report.run_config
    assert config is not None
    assert (config.provider, config.model, config.effort) == (
        "anthropic",
        "claude-sonnet-5-6",
        "low",
    )
    assert config.dataset_sha256 == report.dataset_sha256 and config.corpus_sha256
    calls = [call for case in report.cases for call in case.model_calls]
    assert calls and {(c.provider, c.model) for c in calls} == {("anthropic", "claude-sonnet-5-6")}
    assert {c.stage for c in calls} == {"normalize", "draft", "translate"}
    assert report.reliability is not None and report.reliability.model_calls == len(calls)
    answered = [c for c in report.cases if c.status == "ANSWERED"]
    assert answered and all(c.translated_statement_count for c in answered)
    assert report.metrics.hausa_glossary_drop_rate == 0.0


def test_a_run_cannot_resume_with_another_provider(tmp_path: Path, index_dir: Path) -> None:
    import hashlib

    sha = hashlib.sha256(run_evals.DEFAULT_DATASET.read_bytes()).hexdigest()
    groq = f"mock:{sha}:openai_compat:mock:none:mock-overlap-judge"
    (tmp_path / "report.progress.jsonl").write_text(
        json.dumps({"fingerprint": groq}) + "\n", encoding="utf-8"
    )
    code, _ = run_mock(tmp_path, index_dir, "--limit", "1", "--provider", "anthropic", "--resume")
    assert code == run_evals.EXIT_BAD_INPUT
    code, _ = run_mock(
        tmp_path, index_dir, "--limit", "1", "--provider", "openai_compat", "--resume"
    )
    assert code == run_evals.EXIT_OK


def failed_call(kind: str) -> Any:
    from app.schemas.telemetry import ModelCall

    return ModelCall(
        stage="draft",
        provider="anthropic",
        model="m",
        effort="low",
        stop_reason=None,
        latency_ms=5,
        error=kind,  # type: ignore[arg-type]
    )


def test_provider_outages_are_waited_out_not_recorded(
    index_dir: Path, cases: list[EvalCase]
) -> None:
    runner, _, _ = run_evals.mock_runner(index_dir)
    runner.wait_seconds = 0
    real_answer = runner.pipeline.answer_text
    calls: list[int] = []

    def flaky(question: str, hint: Any = None) -> PipelineResult:
        calls.append(1)
        result = real_answer(question, hint)
        if len(calls) < 3:  # an overloaded server, twice
            return dataclasses.replace(
                result,
                generation_error="Error code: 529 overloaded",
                model_calls=[failed_call("api")],
            )
        return result

    runner.pipeline.answer_text = flaky  # type: ignore[method-assign]
    assert runner.answer(cases[0]).generation_error is None
    assert len(calls) == 3

    def down(question: str, hint: Any = None) -> PipelineResult:
        result = real_answer(question, hint)
        return dataclasses.replace(
            result, generation_error="down", model_calls=[failed_call("api")]
        )

    runner.pipeline.answer_text = down  # type: ignore[method-assign]
    with pytest.raises(run_evals.RateLimited) as caught:
        runner.answer(cases[0])
    assert caught.value.scope == "unavailable"


@pytest.mark.parametrize("kind", ["refusal", "schema"])
def test_refusals_and_schema_failures_are_recorded_as_answers(
    index_dir: Path, cases: list[EvalCase], kind: str
) -> None:
    runner, _, _ = run_evals.mock_runner(index_dir)
    real_answer = runner.pipeline.answer_text

    def failing(question: str, hint: Any = None) -> PipelineResult:
        result = real_answer(question, hint)
        return dataclasses.replace(result, generation_error=kind, model_calls=[failed_call(kind)])

    runner.pipeline.answer_text = failing  # type: ignore[method-assign]
    assert runner.answer(cases[0]).generation_error == kind  # the model's own failure counts


def test_a_claude_rate_limit_without_a_groq_message_still_waits(
    index_dir: Path, cases: list[EvalCase]
) -> None:
    runner, _, _ = run_evals.mock_runner(index_dir)
    runner.wait_seconds = 0
    real_answer = runner.pipeline.answer_text
    calls: list[int] = []

    def limited(question: str, hint: Any = None) -> PipelineResult:
        calls.append(1)
        result = real_answer(question, hint)
        if len(calls) == 1:
            return dataclasses.replace(
                result, generation_error="slow down", model_calls=[failed_call("rate_limit")]
            )
        return result

    runner.pipeline.answer_text = limited  # type: ignore[method-assign]
    assert runner.answer(cases[0]).generation_error is None and len(calls) == 2


def test_transient_judge_errors_are_retried(index_dir: Path, cases: list[EvalCase]) -> None:
    runner, _, _ = run_evals.mock_runner(index_dir)
    runner.wait_seconds = 0
    answered = outcome(cases[0], summary="Give zinc.")
    attempts: list[int] = []

    class Flaky:
        name = "flaky"

        def judge(self, *_: Any) -> JudgeVerdict:
            attempts.append(1)
            if len(attempts) == 1:
                raise JudgeError("connection reset", transient=True)
            return JudgeVerdict(
                faithfulness=4, unsupported_claims=[], fact_points_covered=[], reason="ok"
            )

    runner.judge = Flaky()
    assert runner.judge_outcome(cases[0], answered, ["Give zinc."]).faithfulness == 4
    assert len(attempts) == 2


def test_the_judge_classifies_provider_errors() -> None:
    from app.services.llm import LLMError, SchemaEnforcementError

    for error, transient in ((LLMError("reset"), True), (SchemaEnforcementError("bad"), False)):
        judge = LLMJudge(MockLLMProvider([error]))
        with pytest.raises(JudgeError) as caught:
            judge.judge("q", ["a"], ["b"], [])
        assert caught.value.transient is transient


def test_drop_rates_count_only_cases_that_recorded_them(cases: list[EvalCase]) -> None:
    by_id = {case.id: case for case in cases}
    outcomes = [
        outcome(cases[0], draft_statement_count=4, statements_removed=1),
        outcome(cases[1], draft_statement_count=6, statements_removed=1),
        outcome(cases[2]),  # an older report: not recorded
        outcome(cases[3], translated_statement_count=5, translations_removed=1),
    ]
    metrics = compute_metrics(outcomes, by_id)
    assert metrics.statements_dropped_by_verifier_rate == pytest.approx(2 / 10)
    assert metrics.hausa_glossary_drop_rate == pytest.approx(1 / 5)
    assert compute_metrics(outcomes[2:3], by_id).statements_dropped_by_verifier_rate is None


def test_reliability_totals_every_recorded_call(cases: list[EvalCase]) -> None:
    from evals.metrics import reliability

    from app.schemas.telemetry import ModelCall

    ok = ModelCall(
        stage="draft",
        provider="anthropic",
        model="m",
        effort="low",
        stop_reason="end_turn",
        latency_ms=10,
        input_tokens=100,
        output_tokens=50,
        cache_read_input_tokens=7,
        cache_creation_input_tokens=3,
        schema_enforcement_failures=1,
        attempts=2,
    )
    outcomes = [
        outcome(cases[0], model_calls=[ok, failed_call("refusal")]),
        outcome(cases[1], model_calls=[failed_call("api"), failed_call("schema")]),
    ]
    totals = reliability(outcomes)
    assert totals is not None
    assert (totals.model_calls, totals.failed_calls, totals.provider_refusals) == (4, 3, 1)
    assert (totals.api_errors, totals.schema_enforcement_failures) == (1, 1)
    assert (totals.total_input_tokens, totals.total_output_tokens) == (100, 50)
    assert (totals.total_cache_read_tokens, totals.total_cache_write_tokens) == (7, 3)
    assert reliability([outcome(cases[0])]) is None  # nothing recorded
