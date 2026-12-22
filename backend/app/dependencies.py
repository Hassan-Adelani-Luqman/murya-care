"""The services the routes share, built once at startup and kept on ``app.state``."""

from dataclasses import dataclass, field

from fastapi import Request

from app.config import Settings
from app.schemas.corpus import Manifest
from app.services.audit import AuditStore
from app.services.pipeline import ClinicalPipeline
from app.services.retrieval import CorpusIndex
from app.services.tts import SpeechSynthesizer


class ServiceUnavailableError(Exception):
    """A part of the service is not ready. The message is safe to show to the user."""


@dataclass
class Services:
    settings: Settings
    manifest: Manifest
    audit: AuditStore
    speech: SpeechSynthesizer
    index: CorpusIndex | None = None
    pipeline: ClinicalPipeline | None = None
    problems: list[str] = field(default_factory=list)
    """Why something could not be loaded. Shown by the health check."""

    def require_pipeline(self) -> ClinicalPipeline:
        if self.pipeline is None:
            raise ServiceUnavailableError("The question service is not ready. Try again later.")
        return self.pipeline

    def require_index(self) -> CorpusIndex:
        if self.index is None:
            raise ServiceUnavailableError("The guideline index is not loaded.")
        return self.index


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services
