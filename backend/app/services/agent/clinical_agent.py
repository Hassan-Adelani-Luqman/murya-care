"""The bounded clinical agent: a small tool-use loop that replaces retrieve-then-draft.

The loop is plain code over ``ToolCallingProvider``, with hard limits on turns, tool calls,
corrections and wall-clock time. It never decides safety on its own:

* The pipeline screens the question for danger signs and prompt injection before the loop,
  and applies ``verifier.assemble`` after it, so every emergency override still applies.
* ``submit_clinical_guidance`` is checked by ``verifier.check_draft`` against the passages the
  tools returned in this request (the session pool). The model cannot cite anything else.
* If the check finds problems, the model gets the issue codes back once and may correct them.
  After that, the verifier's cleaned draft is used: unsupported statements removed.
* Urgent measurements from ``check_clinical_thresholds`` are returned so the pipeline can
  force EMERGENCY, exactly like a danger sign in the question.

Any other ending (budget, timeout, refusal, provider error) returns no draft, and the
pipeline refuses.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.schemas.agent import (
    AgentStepRecord,
    AgentTrace,
    TerminationReason,
    ToolCallRecord,
)
from app.schemas.clinical import GuidanceDraft, ResponseStatus
from app.schemas.telemetry import CallError, ModelCall
from app.services.agent.prompts import (
    AGENT_INSTRUCTIONS,
    NUDGE,
    SCREEN_TOOL,
    SUBMIT_TOOL,
    agent_tools,
    correction_feedback,
    user_prompt,
)
from app.services.llm import (
    LLMError,
    LLMRateLimitError,
    ModelRefusalError,
    SchemaEnforcementError,
    TokenUsage,
    ToolCall,
    ToolCallingProvider,
    ToolResult,
    ToolTurnResult,
)
from app.services.messages import Message
from app.services.tools.registry import (
    BLOCKING_EVENTS,
    ClinicalToolRegistry,
    ToolSession,
)
from app.services.verifier import CheckedDraft, check_draft

_MAX_SUMMARY = 240


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 5
    max_tool_calls: int = 8
    """Tool calls other than submit_clinical_guidance, which is always allowed."""
    max_correction_attempts: int = 1
    timeout_seconds: float = 25.0
    max_tokens: int = 4096
    effort: str | None = None
    """``None`` uses the provider's own effort."""

    @classmethod
    def from_settings(cls, settings: Settings) -> "AgentConfig":
        return cls(
            max_steps=settings.max_agent_steps,
            max_tool_calls=settings.max_tool_calls,
            max_correction_attempts=settings.max_agent_correction_attempts,
            timeout_seconds=settings.agent_timeout_seconds,
        )


@dataclass
class AgentOutcome:
    checked: CheckedDraft | None
    """The verified draft, or ``None`` if the agent ended without one."""
    trace: AgentTrace
    model_calls: list[ModelCall]
    usage: TokenUsage
    urgent_flags: list[str]
    """Urgent measurements, such as ``severe_malnutrition_muac``. They force EMERGENCY."""
    refusal_status: ResponseStatus = ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE
    """Used when ``checked`` is ``None``."""
    refusal_message: Message | None = None
    """``None`` means the default message for ``refusal_status``."""
    error: str | None = None
    """The provider error, if one ended the loop."""


@dataclass
class _Submission:
    checked: CheckedDraft
    issues: list[str]


@dataclass
class _Run:
    """Mutable state of one ``ClinicalAgent.run``."""

    session: ToolSession = field(default_factory=ToolSession)
    steps: list[AgentStepRecord] = field(default_factory=list)
    calls: list[ModelCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    tool_calls: int = 0
    tool_budget_hit: bool = False
    corrections: int = 0
    feedback: list[str] = field(default_factory=list)
    accepted: _Submission | None = None
    rejected: _Submission | None = None
    termination: TerminationReason | None = None
    error: str | None = None


def _issues(checked: CheckedDraft) -> list[str]:
    issues = [
        f"{event.kind.value}:{event.detail}" if event.detail else event.kind.value
        for event in checked.events
        if event.kind in BLOCKING_EVENTS
    ]
    # assemble() would downgrade an answer left with no evidence; say so before it does.
    answered = checked.status is ResponseStatus.ANSWERED
    if answered and (
        not checked.citations or (checked.summary is None and not checked.action_steps)
    ):
        issues.append("downgraded_no_evidence")
    return issues


def _error_kind(error: LLMError) -> CallError:
    if isinstance(error, ModelRefusalError):
        return "refusal"
    if isinstance(error, SchemaEnforcementError):
        return "schema"
    if isinstance(error, LLMRateLimitError):
        return "rate_limit"
    return "api"


def _short(text: str) -> str:
    return text if len(text) <= _MAX_SUMMARY else text[: _MAX_SUMMARY - 1] + "…"


class ClinicalAgent:
    def __init__(
        self,
        provider: ToolCallingProvider,
        registry: ClinicalToolRegistry,
        config: AgentConfig | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._config = config or AgentConfig()
        self._clock = clock
        self._tools = agent_tools()
        self._instructions = AGENT_INSTRUCTIONS.format(
            max_steps=self._config.max_steps, max_tool_calls=self._config.max_tool_calls
        )

    @property
    def provider(self) -> ToolCallingProvider:
        return self._provider

    @property
    def config(self) -> AgentConfig:
        return self._config

    def run(self, *, question: str, english_query: str | None = None) -> AgentOutcome:
        """Answer one scrubbed question. ``english_query`` is the translation of a Hausa one."""
        config = self._config
        state = _Run()
        start = self._clock()
        conversation = self._provider.start_tool_conversation(
            system_prompt=self._instructions,
            tools=self._tools,
            user_text=user_prompt(question, english_query),
            max_tokens=config.max_tokens,
            effort_override=config.effort,
        )
        nudged = False
        for step in range(1, config.max_steps + 1):
            if self._clock() - start > config.timeout_seconds:
                state.termination = "timeout"
                break
            try:
                turn = conversation.turn()
            except LLMError as error:
                self._record_failure(state, error, round((self._clock() - start) * 1000))
                state.termination, state.error = "provider_error", str(error)
                break
            record = self._record_turn(state, step, turn)

            if turn.stop_reason == "refusal":
                state.termination = "model_refusal"
                break
            if not turn.tool_calls:
                if turn.stop_reason == "max_tokens":
                    state.termination = "output_limit"
                    break
                if not nudged and step < config.max_steps:
                    nudged = True
                    conversation.add_user_text(NUDGE)
                    continue
                state.termination = "no_submission"
                break

            results = [
                self._handle(state, call, record, question, last_step=step == config.max_steps)
                for call in turn.tool_calls
            ]
            if state.accepted is not None or state.termination is not None:
                break
            conversation.add_tool_results(results)

        return self._finish(state)

    # --- One tool call ---

    def _handle(
        self,
        state: _Run,
        call: ToolCall,
        record: AgentStepRecord,
        question: str,
        *,
        last_step: bool,
    ) -> ToolResult:
        if state.accepted is not None:  # a call after an accepted submission in the same turn
            return ToolResult(call.id, json.dumps({"error": "already_submitted"}), is_error=True)
        if call.name == SUBMIT_TOOL:
            return self._submit(state, call, record, question, last_step=last_step)
        if call.arguments_invalid:
            return self._refuse_call(record, call, "invalid_arguments", "Send a JSON object.")
        if state.tool_calls >= self._config.max_tool_calls:
            state.tool_budget_hit = True
            return self._refuse_call(
                record,
                call,
                "tool_budget_exhausted",
                "No tool calls left. Call submit_clinical_guidance now.",
            )
        state.tool_calls += 1
        # The danger-sign screen always reads the question itself, never text the model picks,
        # so a passage about referral cannot be screened into a false emergency.
        arguments = {"text": question} if call.name == SCREEN_TOOL else call.input
        outcome = self._registry.execute(call.name, arguments, state.session)
        record.tool_calls.append(
            ToolCallRecord(
                tool_name=call.name,
                arguments={} if call.name == SCREEN_TOOL else outcome.arguments,
                latency_ms=outcome.latency_ms,
                is_error=outcome.is_error,
                result_summary=outcome.summary,
                chunks_added=outcome.chunks_added,
            )
        )
        return ToolResult(call.id, outcome.content, is_error=outcome.is_error)

    def _refuse_call(
        self, record: AgentStepRecord, call: ToolCall, code: str, detail: str
    ) -> ToolResult:
        record.tool_calls.append(
            ToolCallRecord(
                tool_name=call.name,
                arguments={},
                latency_ms=0,
                is_error=True,
                result_summary=f"error {code}",
            )
        )
        return ToolResult(call.id, json.dumps({"error": code, "detail": detail}), is_error=True)

    def _submit(
        self,
        state: _Run,
        call: ToolCall,
        record: AgentStepRecord,
        question: str,
        *,
        last_step: bool,
    ) -> ToolResult:
        start = self._clock()
        can_retry = state.corrections < self._config.max_correction_attempts and not last_step
        try:
            draft = GuidanceDraft.model_validate(call.input)
        except ValidationError:
            draft = None
        if draft is None:
            record.tool_calls.append(
                ToolCallRecord(
                    tool_name=SUBMIT_TOOL,
                    arguments={},
                    latency_ms=0,
                    is_error=True,
                    result_summary="error invalid_submission",
                )
            )
            if can_retry:
                state.corrections += 1
                state.feedback = ["invalid_submission"]
            else:
                state.termination = "no_submission"
            detail = "The submission did not match the schema. Submit again with every field."
            return ToolResult(
                call.id, json.dumps({"error": "invalid_submission", "detail": detail}), True
            )

        checked = check_draft(draft, state.session.chunks, question=question)
        issues = _issues(checked)
        submission = _Submission(checked, issues)
        summary = (
            f"verified: {checked.status.value}, {len(checked.citations)} citations"
            if not issues
            else f"{len(issues)} issues: {', '.join(issues)}"
        )
        record.tool_calls.append(
            ToolCallRecord(
                tool_name=SUBMIT_TOOL,
                arguments={
                    "status": draft.status.value,
                    "triage_level": draft.triage_level.value,
                    "citations": len(draft.citations),
                    "action_steps": len(draft.action_steps),
                },
                latency_ms=round((self._clock() - start) * 1000),
                is_error=bool(issues),
                result_summary=_short(summary),
                chunks_added=[],
            )
        )
        if issues and can_retry:
            state.corrections += 1
            state.feedback = issues
            state.rejected = submission
            return ToolResult(call.id, correction_feedback(issues), is_error=True)
        state.accepted = submission
        state.termination = "verified_with_removals" if issues else "verified_submission"
        return ToolResult(call.id, json.dumps({"accepted": True}))

    # --- Records ---

    def _record_turn(self, state: _Run, step: int, turn: ToolTurnResult) -> AgentStepRecord:
        usage = turn.usage
        state.usage = state.usage + usage
        state.calls.append(
            ModelCall(
                stage="agent",
                provider=self._provider.provider_name,
                model=self._provider.model_name,
                effort=self._config.effort or self._provider.effort,
                stop_reason=turn.stop_reason,
                latency_ms=turn.latency_ms,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_creation_input_tokens=usage.cache_creation_input_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens,
                cost_usd=usage.cost_usd,
            )
        )
        record = AgentStepRecord(
            step_number=step,
            stop_reason=turn.stop_reason,
            latency_ms=turn.latency_ms,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_input_tokens,
            cache_creation_tokens=usage.cache_creation_input_tokens,
        )
        state.steps.append(record)
        return record

    def _record_failure(self, state: _Run, error: LLMError, latency_ms: int) -> None:
        usage = error.usage
        state.usage = state.usage + usage
        state.calls.append(
            ModelCall(
                stage="agent",
                provider=self._provider.provider_name,
                model=self._provider.model_name,
                effort=self._config.effort or self._provider.effort,
                stop_reason=None,
                latency_ms=latency_ms,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_creation_input_tokens=usage.cache_creation_input_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens,
                cost_usd=usage.cost_usd,
                error=_error_kind(error),
            )
        )

    def _finish(self, state: _Run) -> AgentOutcome:
        session = state.session
        termination: TerminationReason = state.termination or (
            "tool_budget_exhausted" if state.tool_budget_hit else "step_budget_exhausted"
        )
        submission = state.accepted
        if (
            submission is None
            and state.rejected is not None
            and termination
            not in (
                "model_refusal",
                "provider_error",
            )
        ):
            # A rejected submission, then no time or turns to correct it: keep the
            # verifier's cleaned version, the same thing the fixed pipeline would show.
            submission = state.rejected
            termination = "verified_with_removals"

        checked = submission.checked if submission else None
        status = ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE
        message: Message | None = None
        if (
            checked is not None
            and checked.status is ResponseStatus.ANSWERED
            and session.all_searches_low_confidence
        ):
            # Every search said the corpus does not cover this: never answer it.
            checked, status = None, ResponseStatus.REFUSED_OUT_OF_SCOPE
        elif checked is None and termination in ("model_refusal", "provider_error", "output_limit"):
            message = Message.SERVICE_UNAVAILABLE

        usage = state.usage
        prompt_tokens = (
            usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens
        )
        trace = AgentTrace(
            provider=self._provider.provider_name,
            model=self._provider.model_name,
            effort=self._config.effort or self._provider.effort,
            total_steps=len(state.steps),
            total_tool_calls=sum(len(step.tool_calls) for step in state.steps),
            unique_chunks_retrieved=len(session.pool),
            correction_attempts=state.corrections,
            self_correction_succeeded=state.corrections > 0
            and termination == "verified_submission",
            verifier_feedback=state.feedback,
            urgent_findings=list(session.threshold_flags),
            all_searches_low_confidence=session.all_searches_low_confidence,
            cache_read_ratio=round(usage.cache_read_input_tokens / prompt_tokens, 4)
            if prompt_tokens
            else 0.0,
            termination_reason=termination,
            steps=state.steps,
        )
        return AgentOutcome(
            checked=checked,
            trace=trace,
            model_calls=state.calls,
            usage=usage,
            urgent_flags=list(session.threshold_flags),
            refusal_status=status,
            refusal_message=message,
            error=state.error,
        )


def compact_trace(trace: AgentTrace) -> dict[str, Any]:
    """What the audit log keeps: tool names, chunk ids and counts. No arguments or text."""
    return {
        "provider": trace.provider,
        "model": trace.model,
        "termination_reason": trace.termination_reason,
        "total_steps": trace.total_steps,
        "correction_attempts": trace.correction_attempts,
        "self_correction_succeeded": trace.self_correction_succeeded,
        "urgent_findings": trace.urgent_findings,
        "cache_read_ratio": trace.cache_read_ratio,
        "steps": [
            [
                {"tool": call.tool_name, "error": call.is_error, "chunks": call.chunks_added}
                for call in step.tool_calls
            ]
            for step in trace.steps
        ],
    }
