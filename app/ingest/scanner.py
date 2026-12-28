"""Non-destructive read-only media scanner for 1080p OBS multi-audio & paired clips."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from app.core.ordering import extract_recorded_at_ms
from app.core.security import resolve_allowlisted_media_path
from app.ingest.runner import MediaRunner
from app.models.schema import AudioStream, MediaAsset

_ROLE_LABELS = ("mic", "game", "desktop", "bgm")


def _partial_sha256(path: Path, max_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(max_bytes))
    return h.hexdigest()


def _parse_fps(raw: str) -> float | None:
    if not raw or raw in ("0/0", "0"):
        return None
    try:
        if "/" in raw:
            num, den = raw.split("/", 1)
            val = float(num) / max(float(den), 1.0)
        else:
            val = float(raw)
        if 1.0 <= val <= 240.0:
            return round(val, 3)
    except ValueError:
        return None
    return None


def _extract_rotation_deg(video_stream: dict[str, Any]) -> int:
    """Return normalized clockwise rotation in {0, 90, 180, 270} from tags or QuickTime Display Matrix."""
    tags = video_stream.get("tags")
    if isinstance(tags, dict) and "rotate" in tags:
        try:
            deg = int(round(float(str(tags["rotate"])))) % 360
            return deg if deg in (0, 90, 180, 270) else 0
        except ValueError:
            pass
    side_data = video_stream.get("side_data_list")
    if isinstance(side_data, list):
        for item in side_data:
            if isinstance(item, dict) and "rotation" in item:
                try:
                    deg = int(round(float(str(item["rotation"])))) % 360
                    return deg if deg in (0, 90, 180, 270) else 0
                except ValueError:
                    pass
    return 0


def _is_hdr_stream(video_stream: dict[str, Any]) -> bool:
    transfer = str(video_stream.get("color_transfer", "") or "").lower()
    if transfer in {"arib-std-b67", "smpte2084"}:
        return True
    pix_fmt = str(video_stream.get("pix_fmt", "") or "").lower()
    primaries = str(video_stream.get("color_primaries", "") or "").lower()
    return any(tok in pix_fmt for tok in ("10le", "10be", "p010")) and primaries == "bt2020"


def _is_vfr_stream(video_stream: dict[str, Any]) -> bool:
    avg_fps = _parse_fps(str(video_stream.get("avg_frame_rate", "")))
    r_fps = _parse_fps(str(video_stream.get("r_frame_rate", "")))
    if avg_fps is None or r_fps is None:
        return False
    return abs(avg_fps - r_fps) > 0.05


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
    existing_assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
    next_order_idx = max((int(getattr(a, "order_index", 0)) for a in existing_assets), default=-1) + 1
    indexed: list[MediaAsset] = []
    for raw_path in paths:
        resolved = resolve_allowlisted_media_path(raw_path, allowlisted_roots)
        if not resolved.is_file():
            raise ValueError(f"Expected media file, got directory or special file: {resolved}")

        probe_data: dict[str, Any] = await runner.probe(str(resolved))
        streams = list(probe_data.get("streams", []))
        fmt = dict(probe_data.get("format", {}))

        video_streams = [s for s in streams if s.get("codec_type") == "video"]
        video_stream: dict[str, Any] = next(
            (
                s
                for s in video_streams
                if not (isinstance(s.get("disposition"), dict) and int(s["disposition"].get("attached_pic", 0)) == 1)
            ),
            video_streams[0] if video_streams else {},
        )
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
        is_audio_only = (not video_stream) and len(audio_streams) > 0

        if is_audio_only:
            fps = 0.0
            disp_w, disp_h = 0, 0
            video_codec = "none"
            pix_fmt = "none"
            color_transfer = "none"
            rotation_deg = 0
            is_hdr = False
            is_vfr = False
        else:
            fps = (
                _parse_fps(str(video_stream.get("avg_frame_rate", "")))
                or _parse_fps(str(video_stream.get("r_frame_rate", "")))
                or 60.0
            )
            raw_w = int(video_stream.get("width", 1920))
            raw_h = int(video_stream.get("height", 1080))
            rotation_deg = _extract_rotation_deg(video_stream)
            if rotation_deg in (90, 270):
                disp_w, disp_h = raw_h, raw_w
            else:
                disp_w, disp_h = raw_w, raw_h
            video_codec = str(video_stream.get("codec_name") or "h264").lower()
            pix_fmt = str(video_stream.get("pix_fmt") or "yuv420p").lower()
            color_transfer = str(video_stream.get("color_transfer") or "bt709").lower()
            is_hdr = _is_hdr_stream(video_stream)
            is_vfr = _is_vfr_stream(video_stream)

        dur_raw = (
            fmt.get("duration")
            or video_stream.get("duration")
            or (audio_streams[0].get("duration") if audio_streams else 0.0)
            or 0.0
        )
        duration_ms = int(float(dur_raw) * 1000)
        default_role = "bgm" if is_audio_only else "main"
        asset = MediaAsset(
            project_id=project_id,
            role=roles.get(raw_path, roles.get(str(resolved), default_role)),
            source_path=str(resolved),
            sha256_head=_partial_sha256(resolved),
            container_format=resolved.suffix.lstrip(".").lower() or "mp4",
            video_codec=video_codec,
            pix_fmt=pix_fmt,
            color_transfer=color_transfer,
            rotation_deg=rotation_deg,
            is_hdr=is_hdr,
            is_vfr=is_vfr,
            width=disp_w,
            height=disp_h,
            fps=fps,
            duration_ms=duration_ms,
            order_index=next_order_idx,
            recorded_at_ms=extract_recorded_at_ms(probe_data, resolved),
        )
        next_order_idx += 1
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
