"""Bounded, Firefox/Chromium-safe RFC 7233 byte-range proxy streamer."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from email.utils import formatdate
from pathlib import Path
from typing import Literal

import anyio
from fastapi import Request
from fastapi.responses import FileResponse, Response, StreamingResponse

DEFAULT_OPEN_RANGE_BYTES = 4 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _parse_single_range(
    header: str, file_size: int, max_open_chunk_bytes: int
) -> tuple[int, int] | Literal["invalid", "unsatisfiable"]:
    """Return `(start, end)` inclusive, `'invalid'` (400), or `'unsatisfiable'` (416)."""
    match = _RANGE_RE.match(header.strip())
    if not match:
        return "invalid"
    start_s, end_s = match.groups()
    if not start_s and not end_s:
        return "invalid"
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            return "unsatisfiable"
        return (max(0, file_size - suffix), file_size - 1)
    start = int(start_s)
    if start >= file_size:
        return "unsatisfiable"
    if not end_s:
        end = min(file_size - 1, start + max_open_chunk_bytes - 1)
    else:
        end = int(end_s)
        if end < start:
            return "invalid"
        end = min(end, file_size - 1)
    return (start, end)


def _iter_file_range(path: Path, start: int, end: int) -> AsyncIterator[bytes]:
    async def _gen() -> AsyncIterator[bytes]:
        def _open_and_seek() -> object:
            fh = path.open("rb")
            fh.seek(start)
            return fh

        fh = await anyio.to_thread.run_sync(_open_and_seek)
        remaining = end - start + 1
        try:
            while remaining > 0:
                to_read = min(_READ_CHUNK_BYTES, remaining)
                chunk = await anyio.to_thread.run_sync(fh.read, to_read)  # type: ignore[attr-defined]
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk
        finally:
            await anyio.to_thread.run_sync(fh.close)  # type: ignore[attr-defined]

    return _gen()


def build_bounded_proxy_response(
    path: Path, request: Request, *, max_open_chunk_bytes: int = DEFAULT_OPEN_RANGE_BYTES
) -> Response:
    """Serve MP4 proxy with `private, no-cache`, validators, and bounded open-ended `206` Range windows."""
    stat = path.stat()
    file_size = stat.st_size
    etag = f'"{stat.st_mtime_ns:x}-{file_size:x}"'
    base_headers = {
        "Cache-Control": "private, no-cache",
        "Accept-Ranges": "bytes",
        "ETag": etag,
        "Last-Modified": formatdate(stat.st_mtime, usegmt=True),
        "X-Content-Type-Options": "nosniff",
    }
    range_header = request.headers.get("range")
    is_head = request.method.upper() == "HEAD"

    if not range_header:
        if is_head:
            hdrs = {**base_headers, "Content-Length": str(file_size)}
            return Response(status_code=200, media_type="video/mp4", headers=hdrs)
        return FileResponse(path=path, media_type="video/mp4", headers=base_headers)
    parsed = _parse_single_range(range_header, file_size, max_open_chunk_bytes)
    if parsed == "invalid":
        return Response(status_code=400, headers=base_headers)
    if parsed == "unsatisfiable":
        return Response(status_code=416, headers={**base_headers, "Content-Range": f"bytes */{file_size}"})
    start, end = parsed
    cr = f"bytes {start}-{end}/{file_size}"
    hdrs = {**base_headers, "Content-Range": cr, "Content-Length": str(end - start + 1)}
    if is_head:
        return Response(status_code=206, media_type="video/mp4", headers=hdrs)
    return StreamingResponse(_iter_file_range(path, start, end), status_code=206, media_type="video/mp4", headers=hdrs)
