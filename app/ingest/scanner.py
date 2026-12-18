"""Non-destructive read-only media scanner for 1080p OBS multi-audio & paired clips."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sqlmodel import Session

from app.core.security import resolve_allowlisted_media_path
from app.ingest.runner import MediaRunner
from app.models.schema import AudioStream, MediaAsset

_ROLE_LABELS = ("mic", "game", "desktop", "bgm")


def _partial_sha256(path: Path, max_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(max_bytes))
    return h.hexdigest()


async def scan_media_assets(
    session: Session,
    *,
    project_id: str,
    paths: list[str],
    roles: Mapping[str, str],
    allowlisted_roots: list[Path],
    runner: MediaRunner,
) -> list[MediaAsset]:
    """Resolve paths strictly within allowlisted roots and index video + audio streams read-only."""
    indexed: list[MediaAsset] = []
    for raw_path in paths:
        resolved = resolve_allowlisted_media_path(raw_path, allowlisted_roots)
        if not resolved.is_file():
            raise ValueError(f"Expected media file, got directory or special file: {resolved}")

        probe_data: dict[str, Any] = await runner.probe(str(resolved))
        streams = list(probe_data.get("streams", []))
        fmt = dict(probe_data.get("format", {}))

        video_stream: dict[str, Any] = next((s for s in streams if s.get("codec_type") == "video"), {})
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

        fps_raw = str(video_stream.get("r_frame_rate", "60/1"))
        if "/" in fps_raw:
            num, den = fps_raw.split("/", 1)
            fps = round(float(num) / max(float(den), 1.0), 3)
        else:
            fps = float(fps_raw)

        duration_ms = int(float(fmt.get("duration", 0.0)) * 1000)
        asset = MediaAsset(
            project_id=project_id,
            role=roles.get(raw_path, roles.get(str(resolved), "main")),
            source_path=str(resolved),
            sha256_head=_partial_sha256(resolved),
            container_format=resolved.suffix.lstrip(".").lower() or "mp4",
            width=int(video_stream.get("width", 1920)),
            height=int(video_stream.get("height", 1080)),
            fps=fps,
            duration_ms=duration_ms,
        )
        session.add(asset)
        session.flush()

        for idx, a_stream in enumerate(audio_streams):
            tags = a_stream.get("tags", {}) if isinstance(a_stream.get("tags"), dict) else {}
            title = str(tags.get("title", "")).lower()
            inferred_role = next((r for r in _ROLE_LABELS if r in title), _ROLE_LABELS[min(idx, len(_ROLE_LABELS) - 1)])
            session.add(
                AudioStream(
                    media_asset_id=asset.id,
                    stream_index=int(a_stream.get("index", idx)),
                    role=inferred_role,
                    codec=str(a_stream.get("codec_name", "aac")),
                    sample_rate=int(a_stream.get("sample_rate", 48000)),
                    channels=int(a_stream.get("channels", 2)),
                    ducking_enabled=inferred_role != "mic",
                )
            )
        indexed.append(asset)

    session.commit()
    for asset in indexed:
        session.refresh(asset)
    return indexed
