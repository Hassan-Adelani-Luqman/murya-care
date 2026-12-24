"""HTTP API tests through httpx.AsyncClient, with a fake model, mock ASR and a fake voice."""

import json
import tempfile
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fakes import ZINC, ZINC_DRAFT, FakeCompletions, make_pipeline
from sqlalchemy import text as sql
from sqlalchemy.exc import OperationalError
from starlette import formparsers

from app import main as main_module
from app.config import MANIFEST_PATH, Settings, get_settings
from app.dependencies import Services
from app.limits import limiter
from app.main import build_services, create_app
from app.routers import evals
from app.services.audit import AuditStore
from app.services.ingestion import load_manifest
from app.services.retrieval import CorpusIndex
from app.services.tts import ATTRIBUTION, Samples, SpeechSynthesizer

QUESTION = "How much zinc do I give a 4 month old with diarrhoea?"
PHONE = "0803 123 4567"


class FakeVoice:
    sampling_rate = 1000
    vocabulary = frozenset("'-abcdefghijklmnopqrstuvwxyz ")

    def synthesize(self, text: str) -> Samples:
        return np.zeros(len(text), dtype=np.float32)


@pytest.fixture(scope="module")
def index(index_dir: Path) -> CorpusIndex:
    return CorpusIndex.load(index_dir)


@pytest.fixture(autouse=True)
def fresh_limits() -> Iterator[None]:
    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture
def model() -> FakeCompletions:
    """Tests add the replies the fake model should give."""
    return FakeCompletions()


@pytest.fixture
def services(index: CorpusIndex, model: FakeCompletions) -> Services:
    return Services(
        settings=Settings(),
        manifest=load_manifest(MANIFEST_PATH),
        audit=AuditStore.from_url("sqlite://"),
        speech=SpeechSynthesizer({"en": FakeVoice}),
        index=index,
        pipeline=make_pipeline(index, model),
    )


def client_for(services: Services, *, raise_errors: bool = True) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=create_app(services), raise_app_exceptions=raise_errors)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture
async def client(services: Services) -> AsyncIterator[httpx.AsyncClient]:
    async with client_for(services) as client:
        yield client


def stored_rows(services: Services, table: str) -> list[dict[str, Any]]:
    with services.audit._engine.connect() as connection:
        return [dict(row._mapping) for row in connection.execute(sql(f"SELECT * FROM {table}"))]  # noqa: S608


def error_code(response: httpx.Response) -> str:
    code: str = response.json()["error"]["code"]
    return code


# --- Health ---


async def test_health_reports_what_is_loaded(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/health")
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["corpus_chunks"] == 26
    assert body["asr_providers"] == {"mock": True}
    assert body["tts_languages"] == {"en": True, "ha": False}
    assert body["problems"] == []


async def test_health_is_degraded_without_the_pipeline(services: Services) -> None:
    services.pipeline = None
    services.problems = ["Question service: Set INFERENCE_API_KEY"]
    async with client_for(services) as client:
        body = (await client.get("/api/v1/health")).json()
        assert body["status"] == "degraded"
        assert body["problems"] == ["Question service: Set INFERENCE_API_KEY"]
        response = await client.post("/api/v1/query/text", json={"query": QUESTION})
        assert response.status_code == 503 and error_code(response) == "not_ready"


# --- Text queries ---


async def test_a_text_query_is_answered_and_logged(
    client: httpx.AsyncClient, model: FakeCompletions, services: Services
) -> None:
    model.outcomes.append(ZINC_DRAFT)
    response = await client.post(
        "/api/v1/query/text", json={"query": QUESTION, "session_id": "chw-7"}
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    body = response.json()
    assert len(body["query_id"]) == 32
    assert body["guidance"]["status"] == "ANSWERED"
    assert body["guidance"]["citations"][0]["chunk_id"] == ZINC
    assert body["normalized_query"] == QUESTION
    telemetry = body["telemetry"]
    assert telemetry["verification"]["verified_citation_count"] == 1
    assert ZINC in telemetry["retrieval"]["chunk_ids"]
    assert telemetry["timings"]["total_ms"] >= 0
    assert telemetry["generation_failed"] is False

    [row] = stored_rows(services, "query_logs")
    assert row["id"] == body["query_id"]
    assert (row["channel"], row["session_id"], row["status"]) == ("text", "chw-7", "ANSWERED")
    assert json.loads(row["citation_ids"]) == [ZINC]


async def test_personal_details_are_never_stored_or_echoed(
    client: httpx.AsyncClient, model: FakeCompletions, services: Services
) -> None:
    model.outcomes.append(ZINC_DRAFT)
    question = f"{QUESTION} The patient name is Amina Bello, phone {PHONE}."
    body = (await client.post("/api/v1/query/text", json={"query": question})).json()

    assert "Amina" not in body["original_query"] and PHONE not in body["original_query"]
    assert sorted(body["telemetry"]["pii_redactions"]) == ["REDACTED_NAME", "REDACTED_PHONE"]
    stored = json.dumps(stored_rows(services, "query_logs"), default=str)
    assert "Amina" not in stored and PHONE not in stored


async def test_danger_signs_make_an_emergency(
    client: httpx.AsyncClient, model: FakeCompletions
) -> None:
    model.outcomes.append(ZINC_DRAFT)
    body = (
        await client.post(
            "/api/v1/query/text", json={"query": f"{QUESTION} The baby cannot breastfeed."}
        )
    ).json()
    assert body["guidance"]["triage_level"] == "EMERGENCY"
    assert body["telemetry"]["red_flags"] == ["unable_to_drink_or_breastfeed"]


async def test_a_model_failure_is_a_refusal_not_an_error(
    client: httpx.AsyncClient, model: FakeCompletions
) -> None:
    from fakes import REQUEST
    from openai import APIConnectionError

    model.outcomes.append(APIConnectionError(request=REQUEST))
    response = await client.post("/api/v1/query/text", json={"query": QUESTION})
    assert response.status_code == 200
    assert response.json()["guidance"]["status"] == "REFUSED_INSUFFICIENT_EVIDENCE"
    assert response.json()["telemetry"]["generation_failed"] is True


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 1001},
        {"query": QUESTION, "language_hint": "fr"},
        {"query": QUESTION, "session_id": "has spaces"},
        {"query": QUESTION, "unexpected": True},
        {},
    ],
)
async def test_invalid_text_queries_are_rejected(
    client: httpx.AsyncClient, body: dict[str, Any]
) -> None:
    response = await client.post("/api/v1/query/text", json=body)
    assert response.status_code == 422
    assert error_code(response) == "invalid_request"


async def test_validation_errors_never_echo_what_was_sent(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/api/v1/query/text", json={"query": f"phone {PHONE} " + "x" * 1000}
    )
    assert response.status_code == 422
    assert PHONE not in response.text
    assert "query" in response.json()["error"]["message"]


async def test_an_audit_failure_does_not_lose_the_answer(
    client: httpx.AsyncClient,
    model: FakeCompletions,
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: Any, **__: Any) -> str:
        raise OperationalError("INSERT", {}, Exception("disk full"))

    monkeypatch.setattr(services.audit, "record_query", broken)
    model.outcomes.append(ZINC_DRAFT)
    response = await client.post("/api/v1/query/text", json={"query": QUESTION})
    assert response.status_code == 200
    assert response.json()["guidance"]["status"] == "ANSWERED"


async def test_unexpected_errors_give_a_plain_500(
    services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert services.pipeline is not None

    def crash(*_: Any) -> None:
        raise RuntimeError(f"secret detail {PHONE}")

    monkeypatch.setattr(services.pipeline, "answer_text", crash)
    async with client_for(services, raise_errors=False) as client:
        response = await client.post("/api/v1/query/text", json={"query": QUESTION})
    assert response.status_code == 500
    assert PHONE not in response.text and "secret" not in response.text


# --- Voice queries ---


def voice_files(
    audio: bytes = QUESTION.encode(), media_type: str = "audio/webm", name: str = "q.webm"
) -> dict[str, tuple[str, bytes, str]]:
    return {"audio": (name, audio, media_type)}


async def test_a_voice_query_is_transcribed_answered_and_logged(
    client: httpx.AsyncClient, model: FakeCompletions, services: Services
) -> None:
    model.outcomes.append(ZINC_DRAFT)
    response = await client.post(
        "/api/v1/query/voice",
        files=voice_files(media_type="audio/webm;codecs=opus"),
        data={"language_hint": "en"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["transcription"]["text"] == QUESTION
    assert body["transcription"]["provider"] == "mock"
    assert body["guidance"]["status"] == "ANSWERED"
    assert body["telemetry"]["timings"]["asr_ms"] is not None
    [row] = stored_rows(services, "query_logs")
    assert (row["channel"], row["asr_provider"]) == ("voice", "mock")


async def test_a_recording_without_a_usable_name_gets_one_from_its_type(
    client: httpx.AsyncClient, model: FakeCompletions
) -> None:
    model.outcomes.append(ZINC_DRAFT)
    response = await client.post(
        "/api/v1/query/voice", files=voice_files(media_type="audio/mp4", name="blob")
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("kwargs", "status", "code"),
    [
        ({"files": {"language_hint": (None, "en")}}, 422, "missing_audio"),
        ({"files": voice_files(media_type="text/plain")}, 415, "unsupported_audio"),
        ({"files": voice_files(), "data": {"language_hint": "fr"}}, 422, "invalid_language_hint"),
        ({"files": voice_files(), "data": {"asr_provider": "siri"}}, 422, "invalid_asr_provider"),
        ({"files": voice_files(audio=b"   ")}, 422, "asr_failed"),
        ({"json": {"audio": "aGVsbG8="}}, 415, "unsupported_media_type"),
    ],
)
async def test_bad_voice_uploads_are_rejected(
    client: httpx.AsyncClient, kwargs: dict[str, Any], status: int, code: str
) -> None:
    response = await client.post("/api/v1/query/voice", **kwargs)
    assert response.status_code == status
    assert error_code(response) == code


async def test_oversized_bodies_are_refused_before_they_are_read(
    client: httpx.AsyncClient,
) -> None:
    big = voice_files(audio=b"a" * (10 * 1024 * 1024 + 70 * 1024))
    response = await client.post("/api/v1/query/voice", files=big)
    assert response.status_code == 413 and error_code(response) == "body_too_large"
    response = await client.post("/api/v1/query/text", json={"query": "x" * 70_000})
    assert response.status_code == 413


async def test_a_body_without_a_length_is_refused(client: httpx.AsyncClient) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield b'{"query": "zinc"}'

    response = await client.post(
        "/api/v1/query/text", content=chunks(), headers={"content-type": "application/json"}
    )
    assert response.status_code == 411


async def test_a_recording_over_10_mb_is_rejected(client: httpx.AsyncClient) -> None:
    # Fits under the body limit with the form overhead, but the audio itself is too large.
    response = await client.post(
        "/api/v1/query/voice", files=voice_files(audio=b"a" * (10 * 1024 * 1024 + 1))
    )
    assert response.status_code == 413 and error_code(response) == "audio_too_large"


async def test_recordings_stay_in_memory(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    rolled_over: list[bool] = []

    class Watched(tempfile.SpooledTemporaryFile[bytes]):
        def rollover(self) -> None:
            rolled_over.append(True)
            super().rollover()

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", Watched)
    # 3 MB is well over Starlette's 1 MB default, after which it would write a temporary file.
    await client.post("/api/v1/query/voice", files=voice_files(audio=b"a " * 1_500_000))
    assert rolled_over == []


# --- Speech ---


async def test_speech_is_returned_as_wav(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/api/v1/tts", json={"text": "Give zinc for 10 days.", "language": "en"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["x-audio-attribution"] == ATTRIBUTION
    assert response.content[:4] == b"RIFF"


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"text": "A ba shi zinc.", "language": "ha"}, 503),  # no Hausa voice in this test
        ({"text": "Give 2.5 ml.", "language": "en"}, 503),  # cannot be read aloud safely
        ({"text": "x" * 1001, "language": "en"}, 422),
        ({"text": "Give zinc.", "language": "fr"}, 422),
    ],
)
async def test_speech_that_cannot_be_made_is_an_error(
    client: httpx.AsyncClient, body: dict[str, str], status: int
) -> None:
    response = await client.post("/api/v1/tts", json=body)
    assert response.status_code == status


async def test_hausa_speech_carries_the_unreviewed_notice(services: Services) -> None:
    services.speech = SpeechSynthesizer({"ha": FakeVoice})
    async with client_for(services) as client:
        response = await client.post(
            "/api/v1/tts", json={"text": "A ba shi zinc.", "language": "ha"}
        )
    assert response.status_code == 200
    assert "not yet reviewed" in response.headers["x-audio-notice"]


# --- Guidelines ---


async def test_the_loaded_guidelines_are_listed(client: httpx.AsyncClient) -> None:
    documents = (await client.get("/api/v1/guidelines")).json()
    assert {d["doc_slug"] for d in documents} == {
        "who_chw_2011",
        "who_imci_2014",
        "who_pcpnc_2015",
        "who_young_infant_2019",
    }
    assert sum(d["chunk_count"] for d in documents) == 26


async def test_a_passage_can_be_fetched_by_id(client: httpx.AsyncClient) -> None:
    passage = (await client.get(f"/api/v1/guidelines/{ZINC}")).json()
    assert passage["chunk_id"] == ZINC
    assert "Give zinc supplement" in passage["text"]
    assert passage["page"] == "70"
    assert passage["clinically_reviewed"] is False


@pytest.mark.parametrize(
    ("chunk_id", "status"), [("who_chw_2011_p999_c001", 404), ("../../etc/passwd", 404), ("x", 422)]
)
async def test_unknown_passages(client: httpx.AsyncClient, chunk_id: str, status: int) -> None:
    response = await client.get(f"/api/v1/guidelines/{chunk_id}")
    assert response.status_code == status


async def test_guidelines_need_the_index(services: Services) -> None:
    services.index = None
    async with client_for(services) as client:
        response = await client.get("/api/v1/guidelines")
    assert response.status_code == 503


# --- Feedback ---


async def test_feedback_is_recorded_with_the_comment_scrubbed(
    client: httpx.AsyncClient, model: FakeCompletions, services: Services
) -> None:
    model.outcomes.append(ZINC_DRAFT)
    query_id = (await client.post("/api/v1/query/text", json={"query": QUESTION})).json()[
        "query_id"
    ]
    response = await client.post(
        "/api/v1/feedback",
        json={
            "query_id": query_id,
            "helpful": False,
            "issue_type": "wrong_citation",
            "comment": f"Wrong page. Call me on {PHONE}.",
        },
    )

    assert response.status_code == 201
    assert response.json()["recorded"] is True
    [row] = stored_rows(services, "feedback_entries")
    assert row["query_id"] == query_id
    assert row["comment"] == "Wrong page. Call me on [REDACTED_PHONE]."
    assert row["issue_type"] == "wrong_citation"


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"query_id": "0" * 32, "helpful": True}, 404),
        ({"query_id": "not-an-id", "helpful": True}, 422),
        ({"query_id": "0" * 32, "helpful": True, "issue_type": "rude"}, 422),
        ({"query_id": "0" * 32, "helpful": True, "comment": "x" * 501}, 422),
    ],
)
async def test_bad_feedback_is_rejected(
    client: httpx.AsyncClient, body: dict[str, Any], status: int
) -> None:
    response = await client.post("/api/v1/feedback", json=body)
    assert response.status_code == status


# --- Evals ---


async def test_the_latest_eval_report_is_served(services: Services, tmp_path: Path) -> None:
    from app.schemas.evals import EvalReport, Metrics

    report_file = tmp_path / "latest_report.json"
    nothing = {name: None for name in Metrics.model_fields}
    empty = Metrics.model_validate(nothing | {"cases": 0, "stage_p50_ms": {}, "stage_p95_ms": {}})
    report = EvalReport(
        run_id="r1",
        created_at=datetime(2026, 12, 22, tzinfo=UTC),
        mode="mock",
        dataset="clinical_eval_v1.jsonl",
        dataset_sha256="0" * 64,
        models={"generation": "mock"},
        metrics=empty,
        slices={},
        gates={},
        passed=True,
        complete=True,
        cases=[],
    )
    app = create_app(services)
    app.dependency_overrides[evals.report_path] = lambda: report_file
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get("/api/v1/evals/latest")).status_code == 404
        report_file.write_text(report.model_dump_json(), encoding="utf-8")
        body = (await client.get("/api/v1/evals/latest")).json()
        assert body["run_id"] == "r1" and body["mode"] == "mock"
        for broken in ("{broken", '{"run_id": "r1"}'):
            report_file.write_text(broken, encoding="utf-8")
            assert (await client.get("/api/v1/evals/latest")).status_code == 503


async def test_the_model_comparison_is_served(services: Services, tmp_path: Path) -> None:
    from app.schemas.evals import ComparisonReport, RunSummary

    report_file = tmp_path / "comparison_report.json"
    run = RunSummary(
        run_id="r1",
        label="gpt-oss-120b",
        provider="openai_compat",
        model="openai/gpt-oss-120b",
        effort="low",
        judge_model="openai/gpt-oss-120b",
        complete=True,
        passed=True,
        cases=45,
    )
    report = ComparisonReport(
        created_at=datetime(2026, 12, 24, tzinfo=UTC),
        dataset_sha256="0" * 64,
        datasets_match=True,
        case_ids_match=True,
        baseline=run,
        candidate=run.model_copy(update={"run_id": "r2", "provider": "anthropic"}),
        overall={},
        slices={},
        wins=1,
        losses=2,
        ties=3,
        case_diffs=[],
    )
    app = create_app(services)
    app.dependency_overrides[evals.comparison_path] = lambda: report_file
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        missing = await client.get("/api/v1/evals/comparison")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "no_comparison_report"
        report_file.write_text(report.model_dump_json(), encoding="utf-8")
        body = (await client.get("/api/v1/evals/comparison")).json()
        assert body["candidate"]["provider"] == "anthropic" and body["losses"] == 2
        report_file.write_text("{broken", encoding="utf-8")
        assert (await client.get("/api/v1/evals/comparison")).status_code == 503


# --- Rate limits and CORS ---


async def test_requests_over_the_limit_are_refused(
    services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    get_settings.cache_clear()
    async with client_for(services) as client:
        statuses = [
            (await client.post("/api/v1/tts", json={"text": "Give zinc.", "language": "en"}))
            for _ in range(3)
        ]
    assert [r.status_code for r in statuses] == [200, 200, 429]
    assert statuses[-1].headers["retry-after"] == "60"
    assert error_code(statuses[-1]) == "rate_limited"


async def test_cors_allows_only_the_configured_origin(client: httpx.AsyncClient) -> None:
    def preflight(origin: str) -> dict[str, str]:
        return {
            "origin": origin,
            "access-control-request-method": "POST",
            "access-control-request-headers": "content-type",
        }

    allowed = await client.options("/api/v1/query/text", headers=preflight("http://localhost:3000"))
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    refused = await client.options("/api/v1/query/text", headers=preflight("https://evil.example"))
    assert "access-control-allow-origin" not in refused.headers


async def test_the_openapi_schema_describes_the_api(client: httpx.AsyncClient) -> None:
    paths = (await client.get("/openapi.json")).json()["paths"]
    assert {"/api/v1/query/text", "/api/v1/query/voice", "/api/v1/tts", "/api/v1/feedback"} <= set(
        paths
    )


# --- Startup ---


def test_startup_reports_what_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, index_dir: Path
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    get_settings.cache_clear()
    monkeypatch.setattr(main_module, "PROCESSED_DIR", tmp_path)  # no index here
    services = build_services(get_settings())
    assert services.index is None and services.pipeline is None
    assert any("Guideline index" in problem for problem in services.problems)

    monkeypatch.setattr(main_module, "PROCESSED_DIR", index_dir)  # an index, but no API key
    services = build_services(get_settings())
    assert services.index is not None and services.pipeline is None
    assert any("INFERENCE_API_KEY" in problem for problem in services.problems)


async def test_the_app_builds_its_services_at_startup(
    monkeypatch: pytest.MonkeyPatch, services: Services
) -> None:
    monkeypatch.setattr(main_module, "build_services", lambda settings: services)
    app = create_app()
    async with app.router.lifespan_context(app):
        assert app.state.services is services
