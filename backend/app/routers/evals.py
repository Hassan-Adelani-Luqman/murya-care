"""/api/v1/evals/latest: the most recent benchmark report written by evals/run_evals.py."""

import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request

from app.config import REPO_ROOT
from app.errors import ApiError
from app.limits import limiter, read_limit

router = APIRouter(prefix="/api/v1/evals", tags=["evals"])
LATEST_REPORT = REPO_ROOT / "evals" / "reports" / "latest_report.json"


def report_path() -> Path:
    return LATEST_REPORT


@router.get("/latest")
@limiter.limit(read_limit)
async def latest_report(
    request: Request, path: Annotated[Path, Depends(report_path)]
) -> dict[str, Any]:
    # Phase 5 adds the EvalReport schema and validates the report against it.
    if not path.exists():
        raise ApiError(404, "no_eval_report", "No evaluation report has been published yet.")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ApiError(
            503, "unreadable_eval_report", "The evaluation report is unreadable."
        ) from error
    if not isinstance(report, dict):
        raise ApiError(503, "unreadable_eval_report", "The evaluation report is unreadable.")
    return report
