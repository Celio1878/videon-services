"""HTTP middleware factories for PNA loopback access, strict Origin CSRF protection, LAN auth, and request IDs."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from uuid import uuid4

import structlog
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.security import verify_device_token

MiddlewareFn = Callable[[Request, Callable[[Request], Awaitable[Response]]], Awaitable[Response]]

_LAN_EXEMPT_PATHS = ("/api/pairing/start", "/api/pairing/complete")


def is_allowed_origin(
    origin: str,
    allowed_origins: set[str],
    origin_regex: re.Pattern[str] | None,
) -> bool:
    """Return True if `origin` matches the explicit allowlist or loopback origin regex."""
    if origin in allowed_origins:
        return True
    if origin_regex is not None and origin_regex.match(origin) is not None:
        return True
    return False


def create_pna_middleware(
    allowed_origins: list[str],
    allowed_origin_regex: str | None = None,
) -> MiddlewareFn:
    """Create middleware sending `Access-Control-Allow-Private-Network: true` strictly to allowlisted origins."""
    allowed_set = set(allowed_origins)
    compiled_regex = re.compile(allowed_origin_regex) if allowed_origin_regex else None

    async def _pna_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        origin = request.headers.get("origin")
        if (
            origin
            and is_allowed_origin(origin, allowed_set, compiled_regex)
            and request.headers.get("access-control-request-private-network") == "true"
        ):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        elif "access-control-allow-private-network" in response.headers:
            del response.headers["access-control-allow-private-network"]
        return response

    return _pna_middleware


def create_strict_origin_middleware(
    allowed_origins: list[str],
    allowed_origin_regex: str | None = None,
) -> MiddlewareFn:
    """Create middleware blocking untrusted browser `Origin` requests to `/api/*`."""
    allowed_set = set(allowed_origins)
    compiled_regex = re.compile(allowed_origin_regex) if allowed_origin_regex else None

    async def _strict_origin_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        origin = request.headers.get("origin")
        if (
            origin
            and request.url.path.startswith("/api/")
            and not is_allowed_origin(origin, allowed_set, compiled_regex)
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Origin not allowed for local VideOn API.", "error_code": "forbidden_origin"},
            )
        return await call_next(request)

    return _strict_origin_middleware


def create_lan_device_auth_middleware(
    *,
    lan_mode: bool,
    get_secret: Callable[[], str] | str,
) -> MiddlewareFn:
    """Create middleware enforcing `X-VideOn-Device` HMAC token on `/api/*` when `--lan` mode is enabled."""

    async def _lan_auth_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if (
            lan_mode
            and request.method != "OPTIONS"
            and request.url.path.startswith("/api/")
            and request.url.path not in _LAN_EXEMPT_PATHS
        ):
            token = request.headers.get("x-videon-device", "")
            secret = get_secret() if callable(get_secret) else str(get_secret)
            if not verify_device_token(token, str(secret)):
                return JSONResponse(
                    status_code=401,
                    content={
                        "detail": "Missing or invalid X-VideOn-Device LAN pairing token.",
                        "error_code": "lan_device_unauthorized",
                    },
                )
        return await call_next(request)

    return _lan_auth_middleware


def create_request_id_middleware() -> MiddlewareFn:
    """Create middleware binding a correlation `request_id` into structlog contextvars and headers."""

    async def _request_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("x-request-id") or str(uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            structlog.contextvars.clear_contextvars()

    return _request_id_middleware
