"""Tests for the audit log's model-call telemetry and for upgrading an existing database."""

from pathlib import Path

import pytest
from fakes import ZINC_DRAFT, FakeCompletions, make_pipeline
from sqlalchemy import create_engine, inspect, text

from app.services.audit import AuditStore
from app.services.retrieval import CorpusIndex

QUESTION = "How much zinc do I give a 4 month old with diarrhoea?"


@pytest.fixture(scope="module")
def index(index_dir: Path) -> CorpusIndex:
    return CorpusIndex.load(index_dir)


def test_each_answer_logs_its_model_calls_without_prompts(index: CorpusIndex) -> None:
    store = AuditStore.from_url("sqlite://")
    result = make_pipeline(index, FakeCompletions(ZINC_DRAFT)).answer_text(QUESTION)
    row = store.query(store.record_query(result, channel="text", session_id=None))

    assert row is not None and row.model_calls is not None
    (call,) = row.model_calls
    assert call["stage"] == "draft"
    assert (call["provider"], call["model"], call["effort"]) == ("openai_compat", "model-x", "low")
    assert call["stop_reason"] == "stop"
    assert (call["input_tokens"], call["output_tokens"]) == (1000, 200)
    assert QUESTION not in str(row.model_calls)  # telemetry only, never the text


def test_an_older_database_gets_the_new_column(index: CorpusIndex, tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'old.db'}"
    AuditStore.from_url(url)
    engine = create_engine(url)
    with engine.begin() as connection:  # as created before model_calls existed
        connection.execute(text("ALTER TABLE query_logs DROP COLUMN model_calls"))
    assert "model_calls" not in {c["name"] for c in inspect(engine).get_columns("query_logs")}

    store = AuditStore.from_url(url)  # what the app does at each start
    assert "model_calls" in {c["name"] for c in inspect(engine).get_columns("query_logs")}
    result = make_pipeline(index, FakeCompletions(ZINC_DRAFT)).answer_text(QUESTION)
    row = store.query(store.record_query(result, channel="text", session_id=None))
    assert row is not None and row.model_calls and row.model_calls[0]["stage"] == "draft"

    AuditStore.from_url(url)  # running it again changes nothing
