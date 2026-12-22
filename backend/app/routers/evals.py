"""/api/v1/evals/latest: the most recent benchmark report written by evals/run_evals.py."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError

from app.config import REPO_ROOT
from app.errors import ApiError
from app.limits import limiter, read_limit
from app.schemas.evals import EvalReport

router = APIRouter(prefix="/api/v1/evals", tags=["evals"])
LATEST_REPORT = REPO_ROOT / "evals" / "reports" / "latest_report.json"


def report_path() -> Path:
    return LATEST_REPORT


@router.get("/latest", response_model=EvalReport)
@limiter.limit(read_limit)
async def latest_report(
    request: Request, path: Annotated[Path, Depends(report_path)]
) -> EvalReport:
    if not path.exists():
        raise ApiError(404, "no_eval_report", "No evaluation report has been published yet.")
    try:
        return EvalReport.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ApiError(
            503, "unreadable_eval_report", "The evaluation report is unreadable."
        ) from error
