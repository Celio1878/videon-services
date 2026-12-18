"""HTTP middlewares for PNA loopback access, strict Origin CSRF protection, optional LAN auth, and request IDs."""

from __future__ import annotations

import re
from uuid import uuid4

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.security import verify_device_token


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


class PrivateNetworkAccessMiddleware(BaseHTTPMiddleware):
    """Send `Access-Control-Allow-Private-Network: true` strictly to allowlisted origins."""

    def __init__(
        self,
        app: object,
        allowed_origins: list[str],
        allowed_origin_regex: str | None = None,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origins = set(allowed_origins)
        self._origin_regex = re.compile(allowed_origin_regex) if allowed_origin_regex else None

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        origin = request.headers.get("origin")
        if (
            origin
            and is_allowed_origin(origin, self._allowed_origins, self._origin_regex)
            and request.headers.get("access-control-request-private-network") == "true"
        ):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        elif "access-control-allow-private-network" in response.headers:
            del response.headers["access-control-allow-private-network"]
        return response


class StrictOriginMiddleware(BaseHTTPMiddleware):
    """Block untrusted browser `Origin` requests to `/api/*` (defense against localhost CSRF & DNS rebinding)."""

    def __init__(
        self,
        app: object,
        allowed_origins: list[str],
        allowed_origin_regex: str | None = None,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origins = set(allowed_origins)
        self._origin_regex = re.compile(allowed_origin_regex) if allowed_origin_regex else None

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        origin = request.headers.get("origin")
        if (
            origin
            and request.url.path.startswith("/api/")
            and not is_allowed_origin(origin, self._allowed_origins, self._origin_regex)
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Origin not allowed for local VideOn API.", "error_code": "forbidden_origin"},
            )
        return await call_next(request)


class LanDeviceAuthMiddleware(BaseHTTPMiddleware):
    """Enforce `X-VideOn-Device` HMAC token on `/api/*` only when `--lan` mode is enabled."""

    _EXEMPT_PATHS = ("/api/pairing/start", "/api/pairing/complete")

    def __init__(self, app: object, *, lan_mode: bool, get_secret: object) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._lan_mode = lan_mode
        self._get_secret = get_secret

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if (
            self._lan_mode
            and request.method != "OPTIONS"
            and request.url.path.startswith("/api/")
            and request.url.path not in self._EXEMPT_PATHS
        ):
            token = request.headers.get("x-videon-device", "")
            secret = self._get_secret() if callable(self._get_secret) else str(self._get_secret)
            if not verify_device_token(token, str(secret)):
                return JSONResponse(
                    status_code=401,
                    content={
                        "detail": "Missing or invalid X-VideOn-Device LAN pairing token.",
                        "error_code": "lan_device_unauthorized",
                    },
                )
        return await call_next(request)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Bind a correlation request_id into structlog contextvars and response headers."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        req_id = request.headers.get("x-request-id") or str(uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            structlog.contextvars.clear_contextvars()
