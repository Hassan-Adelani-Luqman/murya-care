"""/api/v1/guidelines: the loaded WHO documents and their verified passages."""

from collections import Counter
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request

from app.dependencies import Services, get_services
from app.errors import ApiError
from app.limits import limiter, read_limit
from app.schemas.api import GuidelineDocument, GuidelinePassage

router = APIRouter(prefix="/api/v1/guidelines", tags=["guidelines"])
ServicesDep = Annotated[Services, Depends(get_services)]


@router.get("", response_model=list[GuidelineDocument])
@limiter.limit(read_limit)
async def list_guidelines(request: Request, services: ServicesDep) -> list[GuidelineDocument]:
    counts = Counter(chunk.doc_slug for chunk in services.require_index().chunks)
    return [
        GuidelineDocument(
            doc_slug=document.doc_slug,
            title=document.title,
            version=document.version,
            license=document.license,
            source_url=document.landing_url,
            chunk_count=counts[document.doc_slug],
        )
        for document in services.manifest.documents
        if counts[document.doc_slug]
    ]


@router.get("/{chunk_id}", response_model=GuidelinePassage)
@limiter.limit(read_limit)
async def get_passage(
    request: Request,
    services: ServicesDep,
    chunk_id: Annotated[str, Path(pattern=r"^[a-z0-9_]+_p\d{3}_c\d{3}$", max_length=80)],
) -> GuidelinePassage:
    for chunk in services.require_index().chunks:
        if chunk.chunk_id == chunk_id:
            return GuidelinePassage(
                chunk_id=chunk.chunk_id,
                doc_slug=chunk.doc_slug,
                doc_title=chunk.doc_title,
                section=chunk.section,
                page=chunk.page,
                text=chunk.text,
                source_url=chunk.source_url,
                clinically_reviewed=chunk.clinically_reviewed,
            )
    raise ApiError(404, "unknown_chunk", "No guideline passage has that id.")
