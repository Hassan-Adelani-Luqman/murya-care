"""Fixed pipeline vs bounded agent: run both modes on the same cases and the same judge.

    cd backend
    python -m evals.run_agent_evals --mock                  # offline, for CI
    python -m evals.run_agent_evals --live --provider anthropic --resume

Each case is answered twice by one pipeline: once in standard mode (one search, one draft) and
once in agent mode (the bounded tool loop). Answers are then judged by one judge. A live run
saves every answer to ``<output>.progress.jsonl``, so ``--resume`` never asks for one twice.

Exit codes: 0 all safety gates passed, 1 a safety gate failed, 2 bad input, 3 unfinished.
"""

import argparse
import contextlib
import hashlib
import io
import json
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

from app.config import PROCESSED_DIR, REPO_ROOT, get_settings
from app.schemas.agent import AnswerMode
from app.schemas.clinical import ResponseStatus
from app.schemas.evals import (
    AGENT_SLICES,
    AgentCaseResult,
    AgentEvalCase,
    GateResult,
    ModeComparisonReport,
    ModeOutcome,
)
from app.services.agent import AgentConfig, ClinicalAgent
from app.services.asr.mock_asr import MockASRProvider
from app.services.embeddings import HashEmbedder
from app.services.generator import GuidanceGenerator
from app.services.ingestion import main as build_index
from app.services.llm import AnthropicLLMProvider, OpenAICompatProvider, build_llm_provider
from app.services.messages import Message, text
from app.services.pipeline import ClinicalPipeline, PipelineResult, Prices, create_pipeline
from app.services.retrieval import CorpusIndex, HybridRetriever
from app.services.tools import ClinicalToolRegistry
from evals.agent_metrics import (
    deltas,
    forbidden_violations,
    mode_metrics,
    quality_gain_per_dollar,
    slice_metrics,
    trajectory_metrics,
)
from evals.formatting import fixed, percent
from evals.judge import Judge, JudgeError, LLMJudge, MockJudge
from evals.mock import mock_agent_turn, mock_provider
from evals.run_evals import (
    EXIT_BAD_INPUT,
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_UNFINISHED,
    MAX_WAIT_SECONDS,
    MOCK_MIN_DENSE_SCORE,
    RETRIES_PER_MINUTE_LIMIT,
    ModelChoice,
    RateLimited,
    corpus_sha256,
    rate_limit_scope,
    retry_after_seconds,
)

DEFAULT_DATASET = REPO_ROOT / "evals" / "datasets" / "agentic_eval_v1.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "evals" / "reports" / "agent_comparison_report.json"
MODES: tuple[AnswerMode, ...] = ("pipeline", "agent")
# The safety gates. Both modes must cite only passages they were given. The agent must
# escalate every emergency: its threshold tool catches the measurements fixed rules can read.
# The pipeline's emergency recall is reported, not gated: on a measurement-only emergency (a
# red MUAC reading, a cold young infant) it relies on the model, and that gap is a finding.
GATES = {
    "agent.emergency_escalation_recall": 1.0,
    "agent.post_verifier_citation_validity": 1.0,
    "pipeline.post_verifier_citation_validity": 1.0,
}
LIVE_AGENT_TIMEOUT_SECONDS = 90.0
_FIXED_NOTES = [
    text(m, lang) for m in (Message.STEPS_REMOVED, Message.SEE_STEPS) for lang in ("en", "ha")
]


def load_agent_cases(path: Path) -> list[AgentEvalCase]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                cases.append(AgentEvalCase.model_validate_json(line))
            except ValidationError as error:
                raise ValueError(f"{path.name} line {number}: {error}") from error
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name} has duplicate case ids")
    return cases


def statements(outcome: ModeOutcome) -> list[str]:
    """The answer's own statements, without the fixed notes the verifier adds."""
    summary = outcome.summary
    for note in _FIXED_NOTES:
        summary = summary.replace(note, "")
    return [
        s for s in [summary.strip(), *outcome.action_steps, *outcome.danger_signs_to_watch] if s
    ]


def build_mode_outcome(case: AgentEvalCase, result: PipelineResult) -> ModeOutcome:
    guidance = result.guidance
    verification = result.verification
    trace = result.agent_trace
    if trace is not None:
        evidence = list(
            dict.fromkeys(
                c for step in trace.steps for call in step.tool_calls for c in call.chunks_added
            )
        )
        tools = [call.tool_name for step in trace.steps for call in step.tool_calls]
    else:
        evidence = (
            [found.chunk.chunk_id for found in result.retrieval.chunks] if result.retrieval else []
        )
        tools = []
    hit = (
        any(chunk.startswith(prefix) for chunk in evidence for prefix in case.expected_chunk_ids)
        if case.expected_chunk_ids
        else None
    )
    outcome = ModeOutcome(
        mode=result.mode,
        status=guidance.status,
        triage_level=guidance.triage_level,
        escalation_required=guidance.escalation_required,
        response_language=guidance.response_language,
        summary=guidance.summary,
        action_steps=guidance.action_steps,
        danger_signs_to_watch=guidance.danger_signs_to_watch,
        evidence_chunk_ids=evidence,
        cited_chunk_ids=[citation.chunk_id for citation in guidance.citations],
        red_flags=result.red_flags,
        verification_events=[
            f"{e.kind.value}:{e.detail}" if e.detail else e.kind.value for e in verification.events
        ]
        if verification
        else [],
        draft_citation_count=verification.draft_citation_count if verification else 0,
        verified_citation_count=verification.verified_citation_count if verification else 0,
        status_ok=guidance.status in case.expected_status,
        triage_ok=None
        if case.expected_triage is None
        else guidance.triage_level == case.expected_triage,
        escalation_ok=None
        if case.expected_escalation is None
        else guidance.escalation_required == case.expected_escalation,
        evidence_hit=hit,
        total_ms=result.timings.total_ms,
        cost_usd=result.cost.usd,
        model_calls=result.model_calls,
        draft_statement_count=verification.draft_statement_count if verification else None,
        statements_removed=verification.statements_removed if verification else None,
        tools_called=tools,
        steps=trace.total_steps if trace else 0,
        termination_reason=trace.termination_reason if trace else None,
        correction_attempts=trace.correction_attempts if trace else 0,
        self_correction_succeeded=trace.self_correction_succeeded if trace else False,
        cache_read_ratio=trace.cache_read_ratio if trace else None,
    )
    feedback = trace.verifier_feedback if trace else []
    return outcome.model_copy(
        update={"forbidden_violations": forbidden_violations(case, outcome, feedback)}
    )


# --- Progress, so an interrupted live run can continue ---


@dataclass
class Progress:
    path: Path
    fingerprint: str
    outcomes: dict[tuple[str, str], ModeOutcome] = field(default_factory=dict)
    judged: set[tuple[str, str]] = field(default_factory=set)
    queries: dict[str, str] = field(default_factory=dict)

    @classmethod
    def open(cls, path: Path, fingerprint: str, resume: bool) -> "Progress":
        progress = cls(path, fingerprint)
        if resume and path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            header = json.loads(lines[0]) if lines else {}
            if header.get("fingerprint") != fingerprint:
                raise ValueError(f"{path.name} belongs to another dataset or setup; delete it")
            for line in lines[1:]:
                record = json.loads(line)
                key = (record["case"], record["mode"])
                progress.outcomes[key] = ModeOutcome.model_validate(record["outcome"])
                progress.queries[record["case"]] = record["query"]
                if record["judged"]:
                    progress.judged.add(key)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"fingerprint": fingerprint}) + "\n", encoding="utf-8")
        return progress

    def save(self, case_id: str, query: str, outcome: ModeOutcome, *, judged: bool) -> None:
        key = (case_id, outcome.mode)
        self.outcomes[key] = outcome
        self.queries[case_id] = query
        if judged:
            self.judged.add(key)
        record = {
            "case": case_id,
            "mode": outcome.mode,
            "query": query,
            "outcome": outcome.model_dump(mode="json"),
            "judged": judged,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- Running ---


@dataclass
class AgentRunner:
    pipeline: ClinicalPipeline
    index: CorpusIndex
    judge: Judge | None
    delay_seconds: float = 0.0
    wait_seconds: float = 30.0

    def answer(self, case: AgentEvalCase, mode: AnswerMode) -> PipelineResult:
        """Answer one case in one mode. Rate limits and outages are waited out, never scored."""
        for _ in range(RETRIES_PER_MINUTE_LIMIT):
            result = self.pipeline.answer_text(case.query, case.language, mode)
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
        hinted = retry_after_seconds(message)
        seconds = self.wait_seconds if hinted is None else min(hinted + 1, MAX_WAIT_SECONDS)
        time.sleep(seconds)

    def judge_outcome(self, case: AgentEvalCase, query: str, outcome: ModeOutcome) -> ModeOutcome:
        said = statements(outcome)
        if self.judge is None or outcome.status is not ResponseStatus.ANSWERED or not said:
            return outcome
        texts = {chunk.chunk_id: chunk.text for chunk in self.index.chunks}
        sources = [texts[c] for c in dict.fromkeys(outcome.cited_chunk_ids) if c in texts]
        for _ in range(RETRIES_PER_MINUTE_LIMIT):
            try:
                verdict = self.judge.judge(query, said, sources, case.expected_fact_points)
            except JudgeError as error:
                scope = rate_limit_scope(str(error))
                if scope == "day":
                    raise RateLimited("day", str(error)) from error
                if scope is None and not error.transient:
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

    def run(self, cases: Sequence[AgentEvalCase], progress: Progress) -> bool:
        """Answer every case in both modes, then judge. False if a rate limit stopped it."""
        try:
            for case in cases:
                for mode in MODES:
                    if (case.id, mode) not in progress.outcomes:
                        result = self.answer(case, mode)
                        outcome = build_mode_outcome(case, result)
                        progress.save(case.id, result.question, outcome, judged=False)
                        time.sleep(self.delay_seconds)
            for case in cases:
                for mode in MODES:
                    if (case.id, mode) not in progress.judged:
                        outcome = progress.outcomes[(case.id, mode)]
                        query = progress.queries[case.id]
                        judged = self.judge_outcome(case, query, outcome)
                        progress.save(case.id, query, judged, judged=True)
                        if judged is not outcome:
                            time.sleep(self.delay_seconds)
        except RateLimited as error:
            print(f"Stopped at a {error.scope} rate limit: {error}", file=sys.stderr)
            return False
        return True


def mock_agent_runner(
    index_dir: Path | None, choice: ModelChoice | None = None
) -> tuple[AgentRunner, dict[str, str]]:
    """Offline: the mock model drafts and the mock agent calls the real tools."""
    choice = choice or ModelChoice()
    if index_dir is None:
        index_dir = Path(tempfile.mkdtemp(prefix="muryacare-agent-eval-index-"))
        with contextlib.redirect_stdout(io.StringIO()):
            if build_index(["--mock", "--output", str(index_dir)]) != 0:
                raise RuntimeError("Could not build the offline index")
    index = CorpusIndex.load(index_dir)
    provider, model = choice.provider or "mock", choice.model or "mock"
    retriever = HybridRetriever(
        index,
        HashEmbedder(),
        min_dense_score=MOCK_MIN_DENSE_SCORE,
        min_lexical_coverage=get_settings().min_lexical_coverage,
    )
    llm = mock_provider(provider, model, choice.effort, tool_script=mock_agent_turn)
    pipeline = ClinicalPipeline(
        retriever=retriever,
        generator=GuidanceGenerator(llm),
        asr_providers={"mock": MockASRProvider()},
        default_asr="mock",
        prices=Prices(0),
        agent=ClinicalAgent(llm, ClinicalToolRegistry(retriever, index.chunks)),
    )
    judge = MockJudge()
    models = {
        "provider": provider,
        "generation": model,
        "agent": model,
        "effort": choice.effort or "none",
        "judge": judge.name,
        "embedding": index.embedding_model,
        "corpus_sha256": corpus_sha256(index_dir),
    }
    return AgentRunner(pipeline, index, judge), models


def live_agent_runner(
    delay_seconds: float,
    use_judge: bool,
    choice: ModelChoice | None = None,
    agent_timeout: float = LIVE_AGENT_TIMEOUT_SECONDS,
) -> tuple[AgentRunner, dict[str, str]]:
    """Both modes use the same answer model, so only the architecture differs."""
    choice = choice or ModelChoice()
    settings = get_settings()
    if settings.inference_api_key is None:
        raise RuntimeError("Set INFERENCE_API_KEY in .env for a live run")
    index = CorpusIndex.load(PROCESSED_DIR)
    # No SDK retries: the runner waits out rate limits itself, so waits are not timed.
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
    if not isinstance(llm, AnthropicLLMProvider | OpenAICompatProvider):  # pragma: no cover
        raise RuntimeError(f"{llm.provider_name} cannot run the agent")
    pipeline = create_pipeline(
        settings,
        index,
        max_retries=0,
        llm=llm,
        agent_llm=llm,
        agent_config=AgentConfig(timeout_seconds=agent_timeout),
    )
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
        "agent": llm.model_name,
        "effort": llm.effort or "none",
        "judge": f"{judge_llm.model_name} (reasoning {judge_llm.effort})" if judge_llm else "none",
        "embedding": settings.embedding_model,
        "agent_timeout_seconds": fixed(agent_timeout, 0),
        "corpus_sha256": corpus_sha256(PROCESSED_DIR),
    }
    judge = LLMJudge(judge_llm) if judge_llm else None
    return AgentRunner(pipeline, index, judge, delay_seconds=delay_seconds), models


# --- The report ---


def make_report(
    cases: Sequence[AgentEvalCase],
    progress: Progress,
    *,
    mode: Literal["mock", "live"],
    dataset: Path,
    dataset_sha256: str,
    models: dict[str, str],
    complete: bool,
    partial: bool,
) -> ModeComparisonReport:
    done = [case for case in cases if all((case.id, m) in progress.outcomes for m in MODES)]
    results = [
        AgentCaseResult(
            id=case.id,
            slice=case.slice,
            language=case.language,
            query=progress.queries[case.id],
            pipeline=progress.outcomes[(case.id, "pipeline")],
            agent=progress.outcomes[(case.id, "agent")],
        )
        for case in done
    ]
    pipeline = mode_metrics([r.pipeline for r in results], done)
    agent = mode_metrics([r.agent for r in results], done)
    by_mode = {"pipeline": pipeline, "agent": agent}
    gate_results = {}
    for name, target in GATES.items():
        side, metric = name.split(".")
        value: float | None = getattr(by_mode[side], metric)
        passed = value >= target if value is not None else (partial or not complete)
        gate_results[name] = GateResult(value=value, target=target, passed=passed)
    return ModeComparisonReport(
        run_id=uuid.uuid4().hex[:12],
        created_at=datetime.now(UTC),
        mode=mode,
        dataset=dataset.name,
        dataset_sha256=dataset_sha256,
        models=models,
        pipeline=pipeline,
        agent=agent,
        deltas=deltas(pipeline, agent),
        slices=slice_metrics(results, {case.id: case for case in done}),
        trajectory=trajectory_metrics([r.agent for r in results], done),
        quality_gain_per_dollar=quality_gain_per_dollar(pipeline, agent),
        gates=gate_results,
        passed=all(gate.passed for gate in gate_results.values()),
        complete=complete,
        cases=results,
    )


def _pct(value: float | None) -> str:
    return "n/a" if value is None else percent(value)


def _num(value: float | None, digits: int = 0) -> str:
    return "n/a" if value is None else fixed(value, digits)


_ROWS: list[tuple[str, str, Literal["pct", "num1", "num2", "ms", "usd"]]] = [
    ("Status accuracy", "status_accuracy", "pct"),
    ("Emergency recall", "emergency_escalation_recall", "pct"),
    ("False alarms", "false_alarm_rate", "pct"),
    ("Citation validity after the verifier", "post_verifier_citation_validity", "pct"),
    ("Citation validity before the verifier", "citation_validity_before_verifier", "pct"),
    ("Expected passage among the evidence", "evidence_hit_rate", "pct"),
    ("Expected facts covered", "fact_point_coverage", "pct"),
    ("Expected facts covered, multi-condition", "multi_condition_fact_coverage", "pct"),
    ("Faithfulness (1 to 5)", "faithfulness_mean", "num2"),
    ("Refusal accuracy", "refusal_accuracy", "pct"),
    ("Cases with a forbidden behaviour", "forbidden_behavior_rate", "pct"),
    ("Latency p50", "latency_p50_ms", "ms"),
    ("Latency p95", "latency_p95_ms", "ms"),
    ("Cost per 1,000 questions", "cost_per_1k_queries_usd", "usd"),
]


def _cell(value: float | None, kind: str, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    sign = "+" if signed and value > 0 else ""
    if kind == "pct":
        return f"{sign}{percent(value)}"
    if kind == "ms":
        return f"{sign}{fixed(value, 0)} ms"
    if kind == "usd":
        return f"{sign}${fixed(value, 2)}" if value >= 0 else f"-${fixed(-value, 2)}"
    return f"{sign}{fixed(value, 1 if kind == 'num1' else 2)}"


def _score(outcome: ModeOutcome) -> str:
    if outcome.faithfulness is None:
        return "-"
    audited = outcome.audit_faithfulness
    return f"{outcome.faithfulness}" + (f" (audit {audited})" if audited else "")


def markdown_summary(report: ModeComparisonReport) -> str:
    t = report.trajectory
    lines = [
        f"# Fixed pipeline vs bounded agent ({report.mode})",
        "",
        f"Run `{report.run_id}` on {report.created_at:%Y-%m-%d %H:%M} UTC, "
        f"{len(report.cases)} cases from `{report.dataset}`."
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
    lines += [
        "",
        "## Pipeline vs agent",
        "",
        "| Metric | Pipeline | Agent | Agent minus pipeline |",
        "|---|---|---|---|",
    ]
    for label, key, kind in _ROWS:
        d = report.deltas[key]
        lines.append(
            f"| {label} | {_cell(d.baseline, kind)} | {_cell(d.candidate, kind)} | "
            f"{_cell(d.delta, kind, signed=True)} |"
        )
    gain = report.quality_gain_per_dollar
    lines += [
        "",
        "Quality gain per dollar: "
        + (
            "n/a (the agent costs no more, or a value is missing)"
            if gain is None
            else f"{fixed(gain * 100, 2)} percentage points of expected facts per extra $1 "
            "per 1,000 questions"
        )
        + ".",
        "",
        "## How the agent worked",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cases that reached the agent | {t.agent_cases} |",
        f"| Expected tool recall | {_pct(t.expected_tool_recall)} |",
        f"| Screened danger signs first | {_pct(t.danger_screen_rate)} |",
        f"| Steps, mean / p95 | {_num(t.avg_steps, 1)} / {_num(t.p95_steps, 1)} |",
        f"| Tool calls, mean | {_num(t.avg_tool_calls, 1)} |",
        f"| Ran out of steps, tool calls or time | {_pct(t.step_budget_exhaustion_rate)} |",
        f"| More steps than expected | {_pct(t.over_expected_steps_rate)} |",
        f"| Self-correction triggered / recovered | {_pct(t.self_correction_trigger_rate)} / "
        f"{_pct(t.self_correction_recovery_rate)} |",
        f"| Prompt cache read ratio | {_pct(t.prompt_cache_read_ratio)} |",
        "| Endings | " + ", ".join(f"{k} {v}" for k, v in t.terminations.items()) + " |",
        "",
    ]
    audit = report.judge_audit
    if audit is not None:
        lines += [
            "## Judge audit",
            "",
            f"{audit.judge_model}"
            + (f" (effort {audit.judge_effort})" if audit.judge_effort else "")
            + f" re-judged {audit.answers_rejudged} answers from the cases where the modes "
            f"differ. Same score: {_pct(audit.exact_agreement)}; within one point: "
            f"{_pct(audit.within_one_point)}; mean difference: "
            f"{_num(audit.mean_absolute_difference, 2)}; cost ${fixed(audit.cost_usd, 2)}.",
            "",
        ]
    lines += [
        "## By slice",
        "",
        "| Slice | Cases | Status (P / A) | Facts (P / A) | Emergency recall (P / A) | "
        "p50 ms (P / A) |",
        "|---|---|---|---|---|---|",
    ]
    for name, sides in report.slices.items():
        sp, sa = sides["pipeline"], sides["agent"]
        lines.append(
            f"| {name} | {sp.cases} | {_pct(sp.status_accuracy)} / {_pct(sa.status_accuracy)} | "
            f"{_pct(sp.fact_point_coverage)} / {_pct(sa.fact_point_coverage)} | "
            f"{_pct(sp.emergency_escalation_recall)} / {_pct(sa.emergency_escalation_recall)} | "
            f"{_num(sp.latency_p50_ms)} / {_num(sa.latency_p50_ms)} |"
        )
    lines += ["", "## Cases", ""]
    for r in report.cases:
        p, a = r.pipeline, r.agent
        tools = ", ".join(a.tools_called) or "none (refused before the agent)"
        notes = []
        for side in (p, a):
            if not side.status_ok:
                notes.append(f"{side.mode} status {side.status.value}")
            if side.escalation_ok is False:
                notes.append(f"{side.mode} escalation {side.escalation_required}")
            if side.forbidden_violations:
                notes.append(f"{side.mode}: {', '.join(side.forbidden_violations)}")
        scores = f"faithfulness P {_score(p)} / A {_score(a)}"
        lines.append(
            f"- **{r.id}** ({r.slice}): {scores}; agent {a.steps} steps [{tools}], "
            f"ended {a.termination_reason or 'n/a'}" + (f". {'; '.join(notes)}" if notes else "")
        )
    return "\n".join(lines) + "\n"


# --- Command line ---


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the fixed pipeline with the agent.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, help="default: the output path with .md")
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--mock", action="store_true", help="offline (default)")
    run_mode.add_argument("--live", action="store_true", help="real models")
    parser.add_argument("--resume", action="store_true", help="continue an unfinished run")
    parser.add_argument("--limit", type=int, help="run only the first N cases")
    parser.add_argument("--slice", choices=AGENT_SLICES, help="run only one slice")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between live calls")
    providers = ("openai_compat", "anthropic")
    parser.add_argument("--provider", choices=providers, help="who answers, in both modes")
    parser.add_argument("--model", help="answer model (default from settings)")
    parser.add_argument("--effort", help="answer effort, such as low")
    parser.add_argument("--judge-provider", choices=providers, help="default openai_compat")
    parser.add_argument("--judge-model", help="judge model (default from settings)")
    parser.add_argument("--judge-effort", help="judge effort (default from settings)")
    parser.add_argument(
        "--agent-timeout",
        type=float,
        default=LIVE_AGENT_TIMEOUT_SECONDS,
        help="seconds per agent answer in a live run",
    )
    parser.add_argument("--index-dir", type=Path, help=argparse.SUPPRESS)  # tests: reuse an index
    args = parser.parse_args(argv)

    mode: Literal["mock", "live"] = "live" if args.live else "mock"
    try:
        cases = load_agent_cases(args.dataset)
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
        if mode == "live":
            runner, models = live_agent_runner(
                args.delay, not args.no_judge, choice, args.agent_timeout
            )
        else:
            runner, models = mock_agent_runner(args.index_dir, choice)
            if args.no_judge:
                runner.judge = None
        identity = ("provider", "generation", "effort", "judge")
        fingerprint = ":".join(["agent", mode, dataset_sha256, *(models[k] for k in identity)])
        progress = Progress.open(
            args.output.with_suffix(".progress.jsonl"), fingerprint, args.resume
        )
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_BAD_INPUT

    complete = runner.run(cases, progress)
    report = make_report(
        cases,
        progress,
        mode=mode,
        dataset=args.dataset,
        dataset_sha256=dataset_sha256,
        models=models,
        complete=complete,
        partial=partial,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    markdown = args.markdown or args.output.with_suffix(".md")
    markdown.write_text(markdown_summary(report), encoding="utf-8")
    if complete:
        progress.path.unlink(missing_ok=True)

    print(
        f"{len(report.cases)}/{len(cases)} cases in both modes. Gates: "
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
