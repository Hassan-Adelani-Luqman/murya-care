"""/api/v1/feedback: a health worker's or reviewer's rating of an answer."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool

from app.dependencies import Services, get_services
from app.errors import ApiError
from app.limits import limiter, write_limit
from app.schemas.api import FeedbackRequest, FeedbackResponse
from app.services.audit import UnknownQueryError

router = APIRouter(prefix="/api/v1", tags=["feedback"])
ServicesDep = Annotated[Services, Depends(get_services)]


@router.post("/feedback", response_model=FeedbackResponse, status_code=201)
@limiter.limit(write_limit)
async def submit_feedback(
    request: Request, body: FeedbackRequest, services: ServicesDep
) -> FeedbackResponse:
    try:
        feedback_id = await run_in_threadpool(
            lambda: services.audit.record_feedback(
                query_id=body.query_id,
                helpful=body.helpful,
                issue_type=body.issue_type,
                comment=body.comment,  # scrubbed by the store before it is written
            )
        )
    except UnknownQueryError as error:
        raise ApiError(404, "unknown_query", "No answer has that query_id.") from error
    return FeedbackResponse(feedback_id=feedback_id)
