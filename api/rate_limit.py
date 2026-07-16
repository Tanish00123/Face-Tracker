"""
api/rate_limit.py
==================
slowapi rate limiter configuration.

Limits (per API key):
- POST /recognize       : 60 requests/minute
- POST /identities      : 10 requests/minute (enroll)
- All other endpoints   : 120 requests/minute (default)
"""

from slowapi import Limiter
from slowapi.util import get_remote_address
from fastapi import Request


def _get_api_key(request: Request) -> str:
    """Key requests by API key header; fall back to IP address."""
    return request.headers.get("X-API-Key") or get_remote_address(request)


limiter = Limiter(key_func=_get_api_key, default_limits=["120/minute"])
