"""Pure deterministic natural, chronological, asset, and timeline clip ordering helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from app.models.schema import MediaAsset, TimelineClip

_SPLIT_RE = re.compile(r"(\d+)")
_CREATION_TAG_KEYS = ("creation_time", "com.apple.quicktime.creationdate")


def natural_sort_key(text: str) -> tuple[tuple[int, int | str], ...]:
    """Build numeric-aware case-insensitive key so clip_2 sorts before clip_10."""
    return tuple(
        (0, int(tok)) if tok.isdigit() else (1, tok)
        for tok in _SPLIT_RE.split(text.casefold())
        if tok
    )


def sort_explorer_files(
    files: list[dict[str, Any]],
    sort_by: Literal["name", "oldest", "newest", "size"] = "name",
) -> list[dict[str, Any]]:
    """Sort explorer file dicts by natural name, oldest mtime, newest mtime, or size."""
    if sort_by == "oldest":
        return sorted(files, key=lambda f: (int(f["mtime_ms"]), natural_sort_key(str(f["name"]))))
    if sort_by == "newest":
        return sorted(files, key=lambda f: (-int(f["mtime_ms"]), natural_sort_key(str(f["name"]))))
    if sort_by == "size":
        return sorted(files, key=lambda f: (-int(f["size_bytes"]), natural_sort_key(str(f["name"]))))
    return sorted(files, key=lambda f: natural_sort_key(str(f["name"])))


def _parse_iso_to_ms(raw: Any) -> int | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.astimezone(UTC).timestamp() * 1000)


def _lookup_creation_tag(tags: Any) -> int | None:
    if not isinstance(tags, dict):
        return None
    lowered = {str(k).lower(): v for k, v in tags.items()}
    for k in _CREATION_TAG_KEYS:
        parsed = _parse_iso_to_ms(lowered.get(k))
        if parsed is not None and parsed > 0:
            return parsed
    return None


def extract_recorded_at_ms(probe_data: dict[str, Any], file_path: Path) -> int:
    """Extract media creation_time from ffprobe tags, falling back to file mtime ms."""
    fmt = probe_data.get("format")
    if isinstance(fmt, dict) and (parsed := _lookup_creation_tag(fmt.get("tags"))) is not None:
        return parsed
    for stream in probe_data.get("streams") or ():
        if isinstance(stream, dict) and stream.get("codec_type") == "video":
            if (parsed := _lookup_creation_tag(stream.get("tags"))) is not None:
                return parsed
            break
    try:
        return int(file_path.stat().st_mtime * 1000)
    except OSError:
        return 0


def order_project_assets(assets: Sequence[MediaAsset]) -> list[MediaAsset]:
    """Return project MediaAssets sorted by persistent order_index, created_at, id."""
    return sorted(assets, key=lambda a: (int(getattr(a, "order_index", 0)), a.created_at, a.id))


def order_timeline_clips(clips: Sequence[TimelineClip]) -> list[TimelineClip]:
    """Return TimelineClips sorted by persistent order_index, timeline_start_ms, source_in_ms, id."""
    return sorted(
        clips,
        key=lambda c: (int(getattr(c, "order_index", 0)), c.timeline_start_ms, c.source_in_ms, c.id),
    )
