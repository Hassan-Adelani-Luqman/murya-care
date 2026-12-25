"""Audit log of answered questions, and health-worker feedback on them.

Only scrubbed text is stored: the question after ``scrub_pii``, the English search query made
from it, and feedback comments after scrubbing. Raw audio, raw transcripts and model output
other than the verified answer's status and citations are never written.
"""

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, ClassVar, Literal

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    inspect,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from app.services.agent import compact_trace
from app.services.pipeline import PipelineResult
from app.services.safety import scrub_pii

Channel = Literal["text", "voice"]
_MAX_ERROR_CHARS = 200


class UnknownQueryError(LookupError):
    """Feedback refers to a query that is not in the log."""


def _now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {dict[str, Any]: JSON, list[Any]: JSON}


class QueryLog(Base):
    __tablename__ = "query_logs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    session_id: Mapped[str | None] = mapped_column(String(64))
    channel: Mapped[str] = mapped_column(String(8))
    question: Mapped[str] = mapped_column(Text)
    """Scrubbed by ``scrub_pii`` before it reaches this table."""
    search_query: Mapped[str | None] = mapped_column(Text)
    detected_language: Mapped[str] = mapped_column(String(8))
    response_language: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(40))
    triage_level: Mapped[str] = mapped_column(String(24))
    escalation_required: Mapped[bool] = mapped_column(Boolean)
    red_flags: Mapped[list[Any]] = mapped_column(JSON)
    prompt_injection: Mapped[bool] = mapped_column(Boolean)
    pii_redactions: Mapped[list[Any]] = mapped_column(JSON)
    citation_ids: Mapped[list[Any]] = mapped_column(JSON)
    verification_events: Mapped[list[Any]] = mapped_column(JSON)
    """Event kinds with a chunk id, number or medicine. Never the user's words."""
    max_dense_score: Mapped[float | None] = mapped_column(Float)
    lexical_coverage: Mapped[float | None] = mapped_column(Float)
    generation_error: Mapped[str | None] = mapped_column(String(_MAX_ERROR_CHARS))
    asr_provider: Mapped[str | None] = mapped_column(String(16))
    asr_warning: Mapped[bool] = mapped_column(Boolean, default=False)
    timings: Mapped[dict[str, Any]] = mapped_column(JSON)
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    cost_usd: Mapped[float] = mapped_column(Float)
    # Provider, model, effort, stop reason, tokens and cost of each model call. Never prompts
    # or answers. Added after the first release, so older rows have none.
    model_calls: Mapped[list[Any] | None] = mapped_column(JSON, nullable=True)
    # Agent mode only: which tools ran, which chunks they returned, and how the loop ended.
    # Never tool arguments or text. Added after the first release, so older rows have none.
    mode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    agent_trace: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class FeedbackEntry(Base):
    __tablename__ = "feedback_entries"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    query_id: Mapped[str] = mapped_column(ForeignKey("query_logs.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    helpful: Mapped[bool] = mapped_column(Boolean)
    issue_type: Mapped[str | None] = mapped_column(String(32))
    comment: Mapped[str | None] = mapped_column(Text)
    """Scrubbed by ``scrub_pii`` before it reaches this table."""


def make_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite"):
        options: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in database_url or database_url in ("sqlite://", "sqlite+pysqlite://"):
            options["poolclass"] = StaticPool  # one shared in-memory database
        return create_engine(database_url, **options)
    return create_engine(database_url, pool_pre_ping=True)


class AuditStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._sessions = sessionmaker(engine, expire_on_commit=False)

    @classmethod
    def from_url(cls, database_url: str) -> "AuditStore":
        store = cls(make_engine(database_url))
        store.create_tables()
        return store

    def create_tables(self) -> None:
        Base.metadata.create_all(self._engine)
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        """Add columns introduced after a database was created. ``create_all`` never alters an
        existing table, and every added column is nullable, so this is safe to run each start."""
        existing = {column["name"] for column in inspect(self._engine).get_columns("query_logs")}
        with self._engine.begin() as connection:
            for column in QueryLog.__table__.columns:
                if column.name not in existing:
                    kind = column.type.compile(dialect=self._engine.dialect)
                    connection.execute(
                        text(f'ALTER TABLE query_logs ADD COLUMN "{column.name}" {kind}')
                    )

    @contextmanager
    def _session(self) -> Iterator[Session]:
        with self._sessions() as session, session.begin():
            yield session

    def record_query(
        self, result: PipelineResult, *, channel: Channel, session_id: str | None
    ) -> str:
        guidance = result.guidance
        verification = result.verification
        retrieval = result.retrieval
        transcription = result.transcription
        error = result.generation_error
        entry = QueryLog(
            id=new_id(),
            session_id=session_id,
            channel=channel,
            question=result.question,
            search_query=result.search_query,
            detected_language=result.detected_language,
            response_language=guidance.response_language,
            status=guidance.status.value,
            triage_level=guidance.triage_level.value,
            escalation_required=guidance.escalation_required,
            red_flags=list(result.red_flags),
            prompt_injection=result.prompt_injection.flagged,
            pii_redactions=list(result.pii_redactions),
            citation_ids=[citation.chunk_id for citation in guidance.citations],
            verification_events=[
                {"kind": event.kind.value, "detail": event.detail}
                for event in (verification.events if verification else [])
            ],
            max_dense_score=retrieval.max_dense_score if retrieval else None,
            lexical_coverage=retrieval.lexical_coverage if retrieval else None,
            generation_error=error[:_MAX_ERROR_CHARS] if error else None,
            asr_provider=transcription.provider if transcription else None,
            asr_warning=bool(transcription and transcription.confidence_warning),
            timings=result.timings.model_dump(),
            input_tokens=result.cost.input_tokens,
            output_tokens=result.cost.output_tokens,
            cost_usd=result.cost.usd,
            model_calls=[call.model_dump(mode="json") for call in result.model_calls],
            mode=result.mode,
            agent_trace=compact_trace(result.agent_trace) if result.agent_trace else None,
        )
        with self._session() as session:
            session.add(entry)
        return entry.id

    def record_feedback(
        self, *, query_id: str, helpful: bool, issue_type: str | None, comment: str | None
    ) -> str:
        scrubbed = scrub_pii(comment)[0].strip() if comment else None
        entry = FeedbackEntry(
            id=new_id(),
            query_id=query_id,
            helpful=helpful,
            issue_type=issue_type,
            comment=scrubbed or None,
        )
        with self._session() as session:
            if session.get(QueryLog, query_id) is None:
                raise UnknownQueryError(query_id)
            session.add(entry)
        return entry.id

    def query(self, query_id: str) -> QueryLog | None:
        with self._sessions() as session:
            return session.get(QueryLog, query_id)

    def feedback_for(self, query_id: str) -> list[FeedbackEntry]:
        with self._sessions() as session:
            statement = select(FeedbackEntry).where(FeedbackEntry.query_id == query_id)
            return list(session.scalars(statement))
