"""Security utilities: allowlisted path confinement, FFmpeg sanitization, prompt delimiting, LAN HMAC."""

from __future__ import annotations

import hashlib
import hmac
import io
import re
import secrets
from pathlib import Path

import segno

_FORBIDDEN_SHELL_CHARS = re.compile(r"[;&|`$><\r\n\x00]")
_SAFE_FILTER_TEXT = re.compile(r"^[\w.,:=+\-*/\s'\"()\[\]%#\\]+$")


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg `ass=` or `lut3d=` filter arguments."""
    raw = path.as_posix()
    return raw.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def sanitize_ffmpeg_command(args: list[str]) -> list[str]:
    """Validate an entire FFmpeg CLI argument list, using complex-filtergraph validation after `-filter_complex`."""
    out: list[str] = []
    expect_complex = False
    for arg in args:
        if expect_complex:
            out.append(validate_complex_filtergraph(arg))
            expect_complex = False
        elif arg == "-filter_complex":
            out.append(sanitize_ffmpeg_arg(arg))
            expect_complex = True
        else:
            out.append(sanitize_ffmpeg_arg(arg))
    return out


def resolve_allowlisted_media_path(raw_path: str | Path, allowlisted_roots: list[Path]) -> Path:
    """Resolve a media path canonically and reject traversal or symlink escapes outside allowlisted roots."""
    candidate = Path(raw_path)
    if ".." in candidate.parts:
        raise PermissionError("Path traversal '..' segments are forbidden")
    resolved_roots = [r.resolve() for r in allowlisted_roots]
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Media path does not exist: {raw_path}") from exc

    for root in resolved_roots:
        if resolved == root or resolved.is_relative_to(root):
            return resolved
    raise PermissionError(f"Path '{resolved}' escapes allowlisted media roots")


def sanitize_ffmpeg_arg(value: str) -> str:
    """Validate a scalar FFmpeg CLI argument, rejecting shell metacharacters and control characters."""
    if not value or _FORBIDDEN_SHELL_CHARS.search(value):
        raise ValueError(f"Unsafe FFmpeg argument rejected: {value!r}")
    return value


def validate_filter_text(expr: str) -> str:
    """Validate an FFmpeg filtergraph expression against injection characters."""
    if not expr or _FORBIDDEN_SHELL_CHARS.search(expr) or not _SAFE_FILTER_TEXT.match(expr):
        raise ValueError(f"Unsafe FFmpeg filter expression rejected: {expr!r}")
    return expr


def validate_complex_filtergraph(expr: str) -> str:
    """Validate a multi-chain FFmpeg filter_complex graph allowing `;` strictly before `[pad]`."""
    stripped = re.sub(r";(?=(?:\[|anullsrc=))", ",", expr)
    validate_filter_text(stripped)
    return expr


def sanitize_untrusted_text(text: str, max_chars: int = 24000) -> str:
    """Strip control characters, truncate, and wrap untrusted transcript/OCR text in strict delimiters."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    cleaned = cleaned.replace("</untrusted_data>", "[/untrusted_data]")
    truncated = cleaned[:max_chars]
    return f"<untrusted_data>\n{truncated}\n</untrusted_data>"


def generate_lan_secret() -> str:
    """Generate a high-entropy secret for LAN device HMAC tokens."""
    return secrets.token_hex(32)


def sign_device_token(device_id: str, secret: str) -> str:
    """Create a deterministic HMAC-SHA256 device token (`device_id.signature`)."""
    sig = hmac.new(secret.encode("utf-8"), device_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{device_id}.{sig}"


def verify_device_token(token: str, secret: str) -> str | None:
    """Verify `X-VideOn-Device` token in constant time; returns `device_id` or `None`."""
    if "." not in token or not secret:
        return None
    device_id, provided_sig = token.split(".", 1)
    if not device_id or not provided_sig:
        return None
    expected_sig = hmac.new(secret.encode("utf-8"), device_id.encode("utf-8"), hashlib.sha256).hexdigest()
    if hmac.compare_digest(provided_sig, expected_sig):
        return device_id
    return None


def build_pairing_qr_svg(payload_uri: str) -> str:
    """Render an SVG QR code string for optional LAN device pairing."""
    buf = io.BytesIO()
    qr = segno.make(payload_uri)
    qr.save(buf, kind="svg", xmldecl=False, scale=4)
    return buf.getvalue().decode("utf-8")
