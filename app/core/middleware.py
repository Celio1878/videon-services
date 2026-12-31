"""Pure ASGI middleware factories for PNA loopback access, strict Origin CSRF, LAN auth, and request IDs."""

from __future__ import annotations

import re
from collections.abc import Callable
from uuid import uuid4

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.security import verify_device_token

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
    app: ASGIApp,
    *,
    allowed_origins: list[str],
    allowed_origin_regex: str | None = None,
) -> ASGIApp:
    """Pure ASGI middleware setting `Access-Control-Allow-Private-Network: true` for allowlisted origins."""
    allowed_set = set(allowed_origins)
    compiled_regex = re.compile(allowed_origin_regex) if allowed_origin_regex else None

    async def _pna_middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        allow_pna = bool(
            origin
            and is_allowed_origin(origin, allowed_set, compiled_regex)
            and headers.get("access-control-request-private-network") == "true"
        )

        async def _send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                resp_headers = MutableHeaders(scope=message)
                if allow_pna:
                    resp_headers["Access-Control-Allow-Private-Network"] = "true"
                elif "access-control-allow-private-network" in resp_headers:
                    del resp_headers["access-control-allow-private-network"]
            await send(message)

        await app(scope, receive, _send_wrapper)

    return _pna_middleware


def create_strict_origin_middleware(
    app: ASGIApp,
    *,
    allowed_origins: list[str],
    allowed_origin_regex: str | None = None,
) -> ASGIApp:
    """Pure ASGI middleware blocking untrusted browser `Origin` requests to `/api/*`."""
    allowed_set = set(allowed_origins)
    compiled_regex = re.compile(allowed_origin_regex) if allowed_origin_regex else None

    async def _strict_origin_middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        origin = Headers(scope=scope).get("origin")
        path = str(scope.get("path", ""))
        if origin and path.startswith("/api/") and not is_allowed_origin(origin, allowed_set, compiled_regex):
            resp = JSONResponse(
                status_code=403,
                content={"detail": "Origin not allowed for local VideOn API.", "error_code": "forbidden_origin"},
            )
            await resp(scope, receive, send)
            return
        await app(scope, receive, send)

    return _strict_origin_middleware


def create_lan_device_auth_middleware(
    app: ASGIApp,
    *,
    lan_mode: bool,
    get_secret: Callable[[], str] | str,
) -> ASGIApp:
    """Pure ASGI middleware enforcing `X-VideOn-Device` HMAC token on `/api/*` when `--lan` mode is enabled."""

    async def _lan_auth_middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        if (
            lan_mode
            and scope.get("method") != "OPTIONS"
            and path.startswith("/api/")
            and path not in _LAN_EXEMPT_PATHS
        ):
            token = Headers(scope=scope).get("x-videon-device", "")
            secret = get_secret() if callable(get_secret) else str(get_secret)
            if not verify_device_token(token, str(secret)):
                resp = JSONResponse(
                    status_code=401,
                    content={
                        "detail": "Missing or invalid X-VideOn-Device LAN pairing token.",
                        "error_code": "lan_device_unauthorized",
                    },
                )
                await resp(scope, receive, send)
                return
        await app(scope, receive, send)

    return _lan_auth_middleware


def create_request_id_middleware(app: ASGIApp) -> ASGIApp:
    """Pure ASGI middleware binding a correlation `request_id` into structlog contextvars and response headers."""

    async def _request_id_middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        req_id = Headers(scope=scope).get("x-request-id") or str(uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id)

        async def _send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = req_id
            await send(message)

        try:
            await app(scope, receive, _send_wrapper)
        finally:
            structlog.contextvars.clear_contextvars()

    return _request_id_middleware
