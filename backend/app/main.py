"""The FastAPI application. Run it with ``uvicorn app.main:create_app --factory``.

Tests pass in ready-made services; in production they are built from settings at startup. If
the index, model key or voices cannot be loaded, the app still starts and the health check
says what is missing, so a deployment problem is easy to see.
"""

import importlib.util
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import MANIFEST_PATH, PROCESSED_DIR, Settings, get_settings
from app.dependencies import Services, ServiceUnavailableError
from app.errors import ApiError
from app.limits import limiter, read_limit
from app.routers import evals, feedback, guidelines, query
from app.schemas.api import HealthResponse
from app.services.asr.base import MAX_AUDIO_BYTES, ASRError, ASRUnavailableError, AudioRejectedError
from app.services.audit import AuditStore
from app.services.ingestion import load_manifest
from app.services.pipeline import InvalidQuestionError, create_pipeline
from app.services.retrieval import CorpusIndex, CorpusIndexError
from app.services.tts import SpeechSynthesizer, TTSError, mms_synthesizer

logger = logging.getLogger(__name__)

MAX_JSON_BODY_BYTES = 64 * 1024
MAX_VOICE_BODY_BYTES = MAX_AUDIO_BYTES + 64 * 1024
VOICE_PATH = "/api/v1/query/voice"


def app_version() -> str:
    try:
        return version("muryacare-backend")
    except PackageNotFoundError:  # pragma: no cover - only when run from an unbuilt checkout
        return "0.0.0"


def build_services(settings: Settings) -> Services:
    """Load everything the routes need, noting what could not be loaded instead of failing."""
    problems: list[str] = []
    if importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
        speech = mms_synthesizer(
            {"en": settings.tts_model_en, "ha": settings.tts_model_ha}, settings.model_cache_dir
        )
    else:
        speech = SpeechSynthesizer({})
        problems.append("Spoken answers are off: install the voice extra (uv sync --extra voice).")
    services = Services(
        settings=settings,
        manifest=load_manifest(MANIFEST_PATH),
        audit=AuditStore.from_url(settings.database_url),
        speech=speech,
    )
    try:
        services.index = CorpusIndex.load(PROCESSED_DIR)
    except CorpusIndexError as error:
        problems.append(f"Guideline index: {error}")
    if services.index is not None:
        try:
            services.pipeline = create_pipeline(settings, services.index)
        except Exception as error:  # missing key, model download, mismatched index
            logger.exception("Could not build the question pipeline")
            problems.append(f"Question service: {error}")
    services.problems = problems
    return services


class BodySizeLimit:
    """Refuse oversized or unsized request bodies before anything reads them."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] in ("POST", "PUT", "PATCH"):
            limit = MAX_VOICE_BODY_BYTES if scope["path"] == VOICE_PATH else MAX_JSON_BODY_BYTES
            headers = dict(scope["headers"])
            length = headers.get(b"content-length")
            problem = None
            if length is None or not length.isdigit():
                problem = (411, "length_required", "Send a Content-Length header.")
            elif int(length) > limit:
                problem = (413, "body_too_large", "The request is too large.")
            if problem:
                status, code, message = problem
                response = _error(status, code, message)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> Response:
    return JSONResponse(
        {"error": {"code": code, "message": message}}, status_code=status, headers=headers
    )


def _add_error_handlers(app: FastAPI) -> None:
    def handle(exception_type: type[Exception], status: int, code: str) -> None:
        async def handler(_: Request, error: Exception) -> Response:
            return _error(status, code, str(error))

        app.add_exception_handler(exception_type, handler)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, error: ApiError) -> Response:
        return _error(error.status_code, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> Response:
        # Name the fields, but never echo what was sent: it may hold personal details.
        fields = sorted({".".join(str(p) for p in e["loc"] if p != "body") for e in error.errors()})
        message = "Invalid request" + (f": check {', '.join(fields)}." if fields else ".")
        return _error(422, "invalid_request", message)

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(_: Request, error: RateLimitExceeded) -> Response:
        return _error(
            429, "rate_limited", "Too many requests. Wait a minute.", {"Retry-After": "60"}
        )

    # Order does not matter: Starlette picks the most specific class.
    handle(InvalidQuestionError, 422, "invalid_question")
    handle(AudioRejectedError, 422, "audio_rejected")
    handle(ASRUnavailableError, 503, "asr_unavailable")
    handle(ASRError, 422, "asr_failed")
    handle(TTSError, 503, "audio_unavailable")
    handle(ServiceUnavailableError, 503, "not_ready")


def create_app(services: Services | None = None) -> FastAPI:
    settings = services.settings if services else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is None:
            app.state.services = build_services(settings)
            for problem in app.state.services.problems:
                logger.warning("Degraded: %s", problem)
        yield

    app = FastAPI(
        title="MuryaCare API",
        version=app_version(),
        description="Grounded WHO guidance for community health workers. Demo only.",
        lifespan=lifespan,
    )
    if services is not None:
        app.state.services = services
    app.state.limiter = limiter

    @app.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")  # answers are not cached
        return response

    app.add_middleware(BodySizeLimit)
    # Added last so it is outermost: error responses from the size check also get CORS headers.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Audio-Notice", "X-Audio-Attribution", "Retry-After"],
        allow_credentials=False,
    )
    _add_error_handlers(app)

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["service"])
    @limiter.limit(read_limit)
    async def health(request: Request) -> HealthResponse:
        state: Services = request.app.state.services
        pipeline = state.pipeline
        return HealthResponse(
            status="ok" if pipeline is not None and state.index is not None else "degraded",
            version=app.version,
            corpus_chunks=len(state.index.chunks) if state.index else 0,
            asr_providers=dict(pipeline.asr_status()) if pipeline else {},
            tts_languages={lang: state.speech.is_available(lang) for lang in ("en", "ha")},
            agent_mode=pipeline.agent_enabled if pipeline else False,
            problems=state.problems,
        )

    for router in (query.router, guidelines.router, feedback.router, evals.router):
        app.include_router(router)
    return app
