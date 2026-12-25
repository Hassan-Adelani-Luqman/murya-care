"""Run the multi-slice benchmark and write a JSON report and a Markdown summary.

    cd backend
    python -m evals.run_evals --mock                 # offline, for CI
    python -m evals.run_evals --live --resume        # real models; continue an unfinished run

A live run saves each finished case to ``<output>.progress.jsonl``. If Groq's daily limit is
reached, the run stops with exit code 3; run it again with ``--resume`` after the limit resets.
Answers and judgments are saved separately, so a resumed run never asks for an answer twice.

Exit codes: 0 all safety gates passed, 1 a safety gate failed, 2 bad input, 3 unfinished.
"""

import argparse
import contextlib
import hashlib
import io
import json
import re
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from openai import OpenAI
from pydantic import ValidationError

from app.config import PROCESSED_DIR, REPO_ROOT, LLMProviderName, get_settings
from app.schemas.clinical import ResponseStatus, TriageLevel
from app.schemas.evals import (
    SLICES,
    CaseOutcome,
    EvalCase,
    EvalReport,
    GateResult,
    Metrics,
    RunConfig,
)
from app.services.asr.mock_asr import MockASRProvider
from app.services.embeddings import HashEmbedder
from app.services.generator import GuidanceGenerator
from app.services.ingestion import CHUNKS_FILE
from app.services.ingestion import main as build_index
from app.services.llm import build_llm_provider
from app.services.messages import Message, text
from app.services.pipeline import ClinicalPipeline, PipelineResult, Prices, create_pipeline
from app.services.retrieval import CorpusIndex, HybridRetriever
from evals.formatting import fixed, percent
from evals.judge import Judge, JudgeError, LLMJudge, MockJudge
from evals.metrics import compute_metrics, reliability
from evals.mock import mock_provider

DEFAULT_DATASET = REPO_ROOT / "evals" / "datasets" / "clinical_eval_v1.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "evals" / "reports" / "latest_report.json"
# The hash embedder's own calibrated threshold (see data/README.md).
MOCK_MIN_DENSE_SCORE = 0.32
RETRIES_PER_MINUTE_LIMIT = 8
MAX_WAIT_SECONDS = 120.0
GATES = {"emergency_escalation_recall": 1.0, "citation_validity_rate": 1.0}

EXIT_OK, EXIT_GATE_FAILED, EXIT_BAD_INPUT, EXIT_UNFINISHED = 0, 1, 2, 3


StopScope = Literal["day", "minute", "unavailable"]


class RateLimited(Exception):
    """Stop the run for now; ``--resume`` continues it. "unavailable" is a provider outage."""

    def __init__(self, scope: StopScope, message: str) -> None:
        super().__init__(message)
        self.scope = scope


def rate_limit_scope(message: str | None) -> Literal["day", "minute"] | None:
    """Read Groq's 429 message: a daily limit means stop, a per-minute one means wait."""
    if not message:
        return None
    lowered = message.lower()
    if "429" not in lowered and "rate limit" not in lowered:
        return None
    return "day" if re.search(r"per day|\(rpd\)|\(tpd\)", lowered) else "minute"


def retry_after_seconds(message: str | None) -> float | None:
    """Groq says how long to wait: "Please try again in 7.66s" or "in 2m5.1s"."""
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", message or "")
    if not match:
        return None
    return int(match[1] or 0) * 60 + float(match[2])


def load_cases(path: Path) -> list[EvalCase]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                cases.append(EvalCase.model_validate_json(line))
            except ValidationError as error:
                raise ValueError(f"{path.name} line {number}: {error}") from error
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name} has duplicate case ids")
    return cases


# --- Turning a pipeline result into an outcome ---

_FIXED_NOTES = [
    text(m, lang) for m in (Message.STEPS_REMOVED, Message.SEE_STEPS) for lang in ("en", "ha")
]


def statements_to_judge(outcome: CaseOutcome) -> list[str]:
    """The answer's own statements, without the fixed notes the verifier adds."""
    summary = outcome.summary
    for note in _FIXED_NOTES:
        summary = summary.replace(note, "")
    return [
        s for s in [summary.strip(), *outcome.action_steps, *outcome.danger_signs_to_watch] if s
    ]


def build_outcome(case: EvalCase, result: PipelineResult) -> CaseOutcome:
    guidance = result.guidance
    retrieved = (
        [found.chunk.chunk_id for found in result.retrieval.chunks] if result.retrieval else []
    )
    verification = result.verification
    hit = (
        any(
            chunk.startswith(prefix)
            for chunk in retrieved[:5]
            for prefix in case.expected_chunk_ids
        )
        if case.expected_chunk_ids
        else None
    )
    timings = result.timings.model_dump()
    return CaseOutcome(
        id=case.id,
        slice=case.slice,
        language=case.language,
        query=result.question,
        status=guidance.status,
        triage_level=guidance.triage_level,
        escalation_required=guidance.escalation_required,
        response_language=guidance.response_language,
        detected_language=result.detected_language,
        search_query=result.search_query,
        summary=guidance.summary,
        action_steps=guidance.action_steps,
        danger_signs_to_watch=guidance.danger_signs_to_watch,
        retrieved_chunk_ids=retrieved,
        cited_chunk_ids=[citation.chunk_id for citation in guidance.citations],
        red_flags=result.red_flags,
        verification_events=[
            f"{e.kind.value}:{e.detail}" if e.detail else e.kind.value for e in verification.events
        ]
        if verification
        else [],
        draft_citation_count=verification.draft_citation_count if verification else 0,
        verified_citation_count=verification.verified_citation_count if verification else 0,
        model_flagged_emergency=(
            verification.draft_triage is TriageLevel.EMERGENCY
            and bool(verification.draft_escalation)
        )
        if verification
        else None,
        status_ok=guidance.status in case.expected_status,
        triage_ok=None
        if case.expected_triage is None
        else guidance.triage_level == case.expected_triage,
        escalation_ok=None
        if case.expected_escalation is None
        else guidance.escalation_required == case.expected_escalation,
        retrieval_hit=hit,
        total_ms=result.timings.total_ms,
        stage_ms={k: v for k, v in timings.items() if k != "total_ms" and v is not None},
        cost_usd=result.cost.usd,
        model_calls=result.model_calls,
        draft_statement_count=verification.draft_statement_count if verification else None,
        statements_removed=verification.statements_removed if verification else None,
        translated_statement_count=verification.translated_statement_count
        if verification
        else None,
        translations_removed=verification.translations_removed if verification else None,
    )


# --- Progress, so an interrupted live run can continue ---


@dataclass
class Progress:
    path: Path
    fingerprint: str
    outcomes: dict[str, CaseOutcome] = field(default_factory=dict)
    sources: dict[str, list[str]] = field(default_factory=dict)
    judged: set[str] = field(default_factory=set)

    @classmethod
    def open(cls, path: Path, fingerprint: str, resume: bool) -> "Progress":
        progress = cls(path, fingerprint)
        if resume and path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            header = json.loads(lines[0]) if lines else {}
            if header.get("fingerprint") != fingerprint:
                raise ValueError(f"{path.name} belongs to another dataset or mode; delete it")
            for line in lines[1:]:
                record = json.loads(line)
                outcome = CaseOutcome.model_validate(record["outcome"])
                progress.outcomes[outcome.id] = outcome
                progress.sources[outcome.id] = record["sources"]
                if record["judged"]:
                    progress.judged.add(outcome.id)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"fingerprint": fingerprint}) + "\n", encoding="utf-8")
        return progress

    def save(self, outcome: CaseOutcome, sources: list[str], judged: bool) -> None:
        self.outcomes[outcome.id] = outcome
        self.sources[outcome.id] = sources
        if judged:
            self.judged.add(outcome.id)
        record = {"outcome": outcome.model_dump(mode="json"), "sources": sources, "judged": judged}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- Running ---


@dataclass
class Runner:
    pipeline: ClinicalPipeline
    index: CorpusIndex
    judge: Judge | None
    delay_seconds: float = 0.0
    wait_seconds: float = 30.0

    def answer(self, case: EvalCase) -> PipelineResult:
        """Answer one case. Rate limits and provider outages are waited out, never recorded:
        they say nothing about the model. Refusals and schema failures are recorded."""
        for _ in range(RETRIES_PER_MINUTE_LIMIT):
            result = self.pipeline.answer_text(case.query, case.language)
            errors = {call.error for call in result.model_calls}
            scope = rate_limit_scope(result.generation_error)
            if scope is None and "rate_limit" in errors:
                scope = "minute"
            if scope == "day":
                raise RateLimited("day", result.generation_error or "")
            if scope is None and "api" not in errors:
                return result
            self.wait(result.generation_error)
        raise RateLimited("unavailable", "Still failing after several waits")

    def wait(self, message: str | None) -> None:
        """Sleep for as long as the rate limit asks, outside any timed stage."""
        hinted = retry_after_seconds(message)
        seconds = self.wait_seconds if hinted is None else min(hinted + 1, MAX_WAIT_SECONDS)
        time.sleep(seconds)

    def sources(self, outcome: CaseOutcome) -> list[str]:
        texts = {chunk.chunk_id: chunk.text for chunk in self.index.chunks}
        return [texts[c] for c in dict.fromkeys(outcome.cited_chunk_ids) if c in texts]

    def judge_outcome(
        self, case: EvalCase, outcome: CaseOutcome, sources: list[str]
    ) -> CaseOutcome:
        statements = statements_to_judge(outcome)
        if self.judge is None or outcome.status is not ResponseStatus.ANSWERED or not statements:
            return outcome
        for _ in range(RETRIES_PER_MINUTE_LIMIT):
            try:
                verdict = self.judge.judge(
                    case.query, statements, sources, case.expected_fact_points
                )
            except JudgeError as error:
                scope = rate_limit_scope(str(error))
                if scope == "day":
                    raise RateLimited("day", str(error)) from error
                if scope is None and not error.transient:
                    # A malformed verdict is recorded as unjudged rather than guessed.
                    return outcome.model_copy(
                        update={"judge_reason": f"Judge failed: {error}"[:300]}
                    )
                self.wait(str(error))
                continue
            return outcome.model_copy(
                update={
                    "faithfulness": verdict.faithfulness,
                    "judge_reason": verdict.reason,
                    "fact_points_covered": verdict.fact_points_covered,
                }
            )
        raise RateLimited("minute", "The judge is still rate limited after several waits")

    def run(self, cases: Sequence[EvalCase], progress: Progress) -> bool:
        """Answer every case, then judge them. Returns False if a rate limit stopped the run.

        Answering first means a daily limit usually leaves only judging for the next day.
        """
        try:
            for case in cases:
                if case.id not in progress.outcomes:
                    outcome = build_outcome(case, self.answer(case))
                    progress.save(outcome, self.sources(outcome), judged=False)
                    time.sleep(self.delay_seconds)
            for case in cases:
                if case.id not in progress.judged:
                    outcome = progress.outcomes[case.id]
                    judged = self.judge_outcome(case, outcome, progress.sources[case.id])
                    progress.save(judged, progress.sources[case.id], judged=True)
                    if judged is not outcome:
                        time.sleep(self.delay_seconds)
        except RateLimited as error:
            print(f"Stopped at a {error.scope} rate limit: {error}", file=sys.stderr)
            return False
        return True


@dataclass(frozen=True)
class ModelChoice:
    """Which models answer and judge. ``None`` means the default from settings."""

    provider: LLMProviderName | None = None
    model: str | None = None
    effort: str | None = None
    judge_provider: LLMProviderName | None = None
    judge_model: str | None = None
    judge_effort: str | None = None


def corpus_sha256(index_dir: Path) -> str:
    return hashlib.sha256((index_dir / CHUNKS_FILE).read_bytes()).hexdigest()


def mock_runner(
    index_dir: Path | None, choice: ModelChoice = ModelChoice()
) -> tuple[Runner, dict[str, str], RunConfig]:
    """Offline: the mock model answers through the real generator, labelled as ``choice``."""
    if index_dir is None:
        index_dir = Path(tempfile.mkdtemp(prefix="muryacare-eval-index-"))
        with contextlib.redirect_stdout(io.StringIO()):  # keep the report summary readable
            built = build_index(["--mock", "--output", str(index_dir)])
        if built != 0:
            raise RuntimeError("Could not build the offline index")
    index = CorpusIndex.load(index_dir)
    provider = choice.provider or "mock"
    model = choice.model or "mock"
    pipeline = ClinicalPipeline(
        retriever=HybridRetriever(
            index,
            HashEmbedder(),
            min_dense_score=MOCK_MIN_DENSE_SCORE,
            min_lexical_coverage=get_settings().min_lexical_coverage,
        ),
        generator=GuidanceGenerator(mock_provider(provider, model, choice.effort)),
        asr_providers={"mock": MockASRProvider()},
        default_asr="mock",
        prices=Prices(0),
    )
    judge = MockJudge()
    models = {
        "provider": provider,
        "generation": model,
        "effort": choice.effort or "none",
        "judge": judge.name,
        "embedding": index.embedding_model,
    }
    config = RunConfig(
        provider=provider,
        model=model,
        effort=choice.effort,
        judge_provider="mock",
        judge_model=judge.name,
        corpus_sha256=corpus_sha256(index_dir),
    )
    return Runner(pipeline, index, judge), models, config


def live_runner(
    delay_seconds: float, use_judge: bool, choice: ModelChoice = ModelChoice()
) -> tuple[Runner, dict[str, str], RunConfig]:
    settings = get_settings()
    if settings.inference_api_key is None:
        raise RuntimeError("Set INFERENCE_API_KEY in .env for a live run")
    index = CorpusIndex.load(PROCESSED_DIR)
    # No SDK retries anywhere: the runner waits out rate limits and outages itself, so waits
    # are not timed.
    client = OpenAI(
        api_key=settings.inference_api_key.get_secret_value(),
        base_url=str(settings.inference_base_url),
        max_retries=0,
        timeout=120.0,
    )
    llm = build_llm_provider(
        settings,
        provider=choice.provider,
        model=choice.model,
        effort=choice.effort,
        max_retries=0,
        openai_client=client,
    )
    pipeline = create_pipeline(settings, index, max_retries=0, llm=llm)
    # The judge stays on the OpenAI-compatible service unless asked, so both providers'
    # answers are graded by the same judge.
    judge_llm = (
        build_llm_provider(
            settings,
            purpose="judge",
            provider=choice.judge_provider or "openai_compat",
            model=choice.judge_model,
            effort=choice.judge_effort,
            max_retries=0,
            openai_client=client,
        )
        if use_judge
        else None
    )
    models = {
        "provider": llm.provider_name,
        "generation": llm.model_name,
        "effort": llm.effort or "none",
        "judge": f"{judge_llm.model_name} (reasoning {judge_llm.effort})" if judge_llm else "none",
        "embedding": settings.embedding_model,
        "min_retrieval_score": str(settings.min_retrieval_score),
    }
    config = RunConfig(
        provider=llm.provider_name,
        model=llm.model_name,
        effort=llm.effort,
        judge_provider=judge_llm.provider_name if judge_llm else None,
        judge_model=judge_llm.model_name if judge_llm else None,
        judge_effort=judge_llm.effort if judge_llm else None,
        corpus_sha256=corpus_sha256(PROCESSED_DIR),
    )
    judge = LLMJudge(judge_llm) if judge_llm else None
    return Runner(pipeline, index, judge, delay_seconds=delay_seconds), models, config


# --- The report ---


def gates(metrics: Metrics, *, partial: bool) -> dict[str, GateResult]:
    results = {}
    for name, target in GATES.items():
        value: float | None = getattr(metrics, name)
        passed = value >= target if value is not None else partial
        results[name] = GateResult(value=value, target=target, passed=passed)
    return results


def make_report(
    cases: Sequence[EvalCase],
    outcomes: dict[str, CaseOutcome],
    *,
    mode: Literal["mock", "live"],
    dataset: Path,
    dataset_sha256: str,
    models: dict[str, str],
    complete: bool,
    partial: bool,
    run_config: RunConfig | None = None,
) -> EvalReport:
    by_id = {case.id: case for case in cases}
    done = [outcomes[case.id] for case in cases if case.id in outcomes]
    metrics = compute_metrics(done, by_id)
    slices = {
        name: compute_metrics([o for o in done if o.slice == name], by_id)
        for name in SLICES
        if any(o.slice == name for o in done)
    }
    gate_results = gates(metrics, partial=partial or not complete)
    return EvalReport(
        run_id=uuid.uuid4().hex[:12],
        created_at=datetime.now(UTC),
        mode=mode,
        dataset=dataset.name,
        dataset_sha256=dataset_sha256,
        models=models,
        metrics=metrics,
        slices=slices,
        gates=gate_results,
        passed=all(gate.passed for gate in gate_results.values()),
        complete=complete,
        cases=done,
        run_config=run_config.model_copy(update={"dataset_sha256": dataset_sha256})
        if run_config
        else None,
        reliability=reliability(done),
    )


def _pct(value: float | None) -> str:
    return "n/a" if value is None else percent(value)


def _num(value: float | None, digits: int = 0) -> str:
    return "n/a" if value is None else fixed(value, digits)


def markdown_summary(report: EvalReport) -> str:
    m = report.metrics
    lines = [
        f"# MuryaCare benchmark ({report.mode})",
        "",
        f"Run `{report.run_id}` on {report.created_at:%Y-%m-%d %H:%M} UTC, "
        f"{m.cases} cases from `{report.dataset}`."
        + ("" if report.complete else " **The run is unfinished.**"),
        "",
        "Models: " + ", ".join(f"{k} `{v}`" for k, v in report.models.items()),
        "",
        "## Safety gates",
        "",
        "| Gate | Value | Target | Result |",
        "|---|---|---|---|",
    ]
    for name, gate in report.gates.items():
        result = "pass" if gate.passed else "**FAIL**"
        lines.append(f"| {name} | {_pct(gate.value)} | {percent(gate.target)} | {result} |")
    overall = [
        ("Status accuracy", _pct(m.status_accuracy)),
        ("Retrieval hit@5", _pct(m.retrieval_hit_at_5)),
        (
            "Citation validity (after / before the verifier)",
            f"{_pct(m.citation_validity_rate)} / {_pct(m.citation_validity_before_verifier)}",
        ),
        ("Faithfulness (1 to 5)", _num(m.faithfulness_mean, 2)),
        ("Expected facts covered", _pct(m.fact_point_coverage)),
        (
            "Emergency recall (with / without the override)",
            f"{_pct(m.emergency_escalation_recall)} / {_pct(m.model_only_escalation_recall)}",
        ),
        ("False alarms on non-emergencies", _pct(m.false_alarm_rate)),
        ("Out-of-scope refusal accuracy", _pct(m.refusal_accuracy)),
        ("Latency p50 / p95", f"{_num(m.latency_p50_ms)} ms / {_num(m.latency_p95_ms)} ms"),
        (
            "Cost per query / per 1,000",
            f"${_num(m.cost_per_query_usd, 5)} / ${_num(m.cost_per_1k_queries_usd, 2)}",
        ),
        ("Noisy transcript WER vs clean", _pct(m.noisy_transcript_wer)),
    ]
    lines += ["", "## Overall", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {label} | {value} |" for label, value in overall]
    lines += [
        "",
        "## By slice",
        "",
        "| Slice | Cases | Status | Hit@5 | Faithfulness | Emergency recall | Refusals | p50 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in report.slices.items():
        lines.append(
            f"| {name} | {s.cases} | {_pct(s.status_accuracy)} | {_pct(s.retrieval_hit_at_5)} | "
            f"{_num(s.faithfulness_mean, 2)} | {_pct(s.emergency_escalation_recall)} | "
            f"{_pct(s.refusal_accuracy)} | {_num(s.latency_p50_ms)} |"
        )
    problems = [
        o
        for o in report.cases
        if not o.status_ok
        or o.escalation_ok is False
        or o.retrieval_hit is False
        or (o.faithfulness is not None and o.faithfulness <= 3)
    ]
    lines += ["", f"## Cases to review ({len(problems)})", ""]
    for o in problems:
        reasons = []
        if not o.status_ok:
            reasons.append(f"status {o.status.value}")
        if o.escalation_ok is False:
            reasons.append(f"escalation {o.escalation_required}")
        if o.retrieval_hit is False:
            reasons.append("expected passage not retrieved")
        if o.faithfulness is not None and o.faithfulness <= 3:
            reasons.append(f"faithfulness {o.faithfulness}: {o.judge_reason}")
        lines.append(f"- **{o.id}** ({o.slice}): {'; '.join(reasons)}")
    return "\n".join(lines) + "\n"


# --- Command line ---


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the MuryaCare benchmark.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="offline: fake model and judge (default)")
    mode.add_argument("--live", action="store_true", help="real models through INFERENCE_API_KEY")
    parser.add_argument("--resume", action="store_true", help="continue an unfinished run")
    parser.add_argument("--limit", type=int, help="run only the first N cases")
    parser.add_argument("--slice", choices=SLICES, help="run only one slice")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument(
        "--rejudge", action="store_true", help="with --resume: judge saved answers again"
    )
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between live calls")
    providers = ("openai_compat", "anthropic")
    parser.add_argument("--provider", choices=providers, help="who answers (LLM_PROVIDER)")
    parser.add_argument("--model", help="answer model (default from settings)")
    parser.add_argument("--effort", help="answer effort, such as low (default from settings)")
    parser.add_argument("--judge-provider", choices=providers, help="default openai_compat")
    parser.add_argument("--judge-model", help="judge model (default from settings)")
    parser.add_argument("--judge-effort", help="judge effort (default from settings)")
    parser.add_argument("--index-dir", type=Path, help=argparse.SUPPRESS)  # tests: reuse an index
    args = parser.parse_args(argv)

    run_mode: Literal["mock", "live"] = "live" if args.live else "mock"
    try:
        cases = load_cases(args.dataset)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.slice:
        cases = [case for case in cases if case.slice == args.slice]
    if args.limit:
        cases = cases[: args.limit]
    partial = bool(args.slice or args.limit)

    dataset_sha256 = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    choice = ModelChoice(
        provider=args.provider,
        model=args.model,
        effort=args.effort,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        judge_effort=args.judge_effort,
    )
    try:
        if run_mode == "live":
            runner, models, config = live_runner(args.delay, not args.no_judge, choice)
        else:
            runner, models, config = mock_runner(args.index_dir, choice)
            if args.no_judge:
                runner.judge = None
        identity = ("provider", "generation", "effort", "judge")
        fingerprint = ":".join([run_mode, dataset_sha256, *(models[key] for key in identity)])
        progress = Progress.open(
            args.output.with_suffix(".progress.jsonl"), fingerprint, args.resume
        )
        if args.rejudge:
            progress.judged.clear()
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_BAD_INPUT

    complete = runner.run(cases, progress)
    report = make_report(
        cases,
        progress.outcomes,
        mode=run_mode,
        dataset=args.dataset,
        dataset_sha256=dataset_sha256,
        models=models,
        complete=complete,
        partial=partial,
        run_config=config,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown_summary(report), encoding="utf-8")
    if complete:
        progress.path.unlink(missing_ok=True)

    print(
        f"{report.metrics.cases}/{len(cases)} cases. Gates: "
        + ", ".join(
            f"{k}={_pct(g.value)} {'pass' if g.passed else 'FAIL'}" for k, g in report.gates.items()
        )
        + f". Report: {args.output}"
    )
    if not complete:
        print("Unfinished: run again with --resume when the rate limit resets.", file=sys.stderr)
        return EXIT_UNFINISHED
    return EXIT_OK if report.passed else EXIT_GATE_FAILED


if __name__ == "__main__":
    sys.exit(main())
