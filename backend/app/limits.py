"""Per-IP rate limits (slowapi). Limits are read from settings on each request."""

from fastapi import Request
from limits import parse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from slowapi.wrappers import Limit

from app.config import get_settings

# In-memory counts: right for one container. Several replicas would need a shared store.
limiter = Limiter(key_func=get_remote_address, storage_uri="memory://")


def write_limit() -> str:
    """For routes that run the model or a voice."""
    return f"{get_settings().rate_limit_per_minute}/minute"


def read_limit() -> str:
    return f"{4 * get_settings().rate_limit_per_minute}/minute"


def check_agent_limit(request: Request) -> None:
    """Agent mode makes several model calls per answer, so it has a tighter per-IP limit, on
    top of the route's own. Raises ``RateLimitExceeded`` like the route limits do."""
    item = parse(f"{get_settings().agent_rate_limit_per_minute}/minute")
    if not limiter.limiter.hit(item, "agent", get_remote_address(request)):
        raise RateLimitExceeded(
            Limit(
                item,
                key_func=get_remote_address,
                scope="agent",
                per_method=False,
                methods=None,
                error_message=None,
                exempt_when=None,
                cost=1,
                override_defaults=False,
            )
        )
