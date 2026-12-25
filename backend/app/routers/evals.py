"""Benchmark reports: /latest from evals/run_evals.py, /comparison from evals/compare_evals.py,
and /agent-comparison from evals/run_agent_evals.py."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError

from app.config import REPO_ROOT
from app.errors import ApiError
from app.limits import limiter, read_limit
from app.schemas.evals import ComparisonReport, EvalReport, ModeComparisonReport

router = APIRouter(prefix="/api/v1/evals", tags=["evals"])
LATEST_REPORT = REPO_ROOT / "evals" / "reports" / "latest_report.json"
COMPARISON_REPORT = REPO_ROOT / "evals" / "reports" / "comparison_report.json"
AGENT_COMPARISON_REPORT = REPO_ROOT / "evals" / "reports" / "agent_comparison_report.json"


def report_path() -> Path:
    return LATEST_REPORT


def comparison_path() -> Path:
    return COMPARISON_REPORT


def agent_comparison_path() -> Path:
    return AGENT_COMPARISON_REPORT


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


@router.get("/comparison", response_model=ComparisonReport)
@limiter.limit(read_limit)
async def comparison_report(
    request: Request, path: Annotated[Path, Depends(comparison_path)]
) -> ComparisonReport:
    if not path.exists():
        raise ApiError(404, "no_comparison_report", "No model comparison has been published yet.")
    try:
        return ComparisonReport.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ApiError(
            503, "unreadable_comparison_report", "The model comparison is unreadable."
        ) from error


@router.get("/agent-comparison", response_model=ModeComparisonReport)
@limiter.limit(read_limit)
async def agent_comparison_report(
    request: Request, path: Annotated[Path, Depends(agent_comparison_path)]
) -> ModeComparisonReport:
    if not path.exists():
        raise ApiError(
            404, "no_agent_comparison", "No pipeline vs agent comparison has been published yet."
        )
    try:
        return ModeComparisonReport.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ApiError(
            503, "unreadable_agent_comparison", "The pipeline vs agent comparison is unreadable."
        ) from error
