"""Per-IP rate limits (slowapi). Limits are read from settings on each request."""

from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import get_settings

# In-memory counts: right for one container. Several replicas would need a shared store.
limiter = Limiter(key_func=get_remote_address, storage_uri="memory://")


def write_limit() -> str:
    """For routes that run the model or a voice."""
    return f"{get_settings().rate_limit_per_minute}/minute"


def read_limit() -> str:
    return f"{4 * get_settings().rate_limit_per_minute}/minute"
