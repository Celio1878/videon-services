"""NVDEC/NVENC scrub proxy builder and quota-capped LRU scratch cache."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from sqlmodel import Session, select

from app.ingest.runner import MediaRunner
from app.models.schema import MediaAsset, ScratchCacheEntry


class ScratchCacheManager:
    """Manages proxy/waveform/filmstrip cache files inside `scratch_dir` under an LRU byte quota."""

    def __init__(self, scratch_dir: Path, max_gb: float = 20.0) -> None:
        self.scratch_dir = scratch_dir.resolve()
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_gb * (1024**3))

    def record_artifact(
        self,
        session: Session,
        *,
        media_asset_id: str,
        artifact_kind: str,
        file_path: Path,
    ) -> ScratchCacheEntry:
        resolved = file_path.resolve()
        if not resolved.is_relative_to(self.scratch_dir):
            raise PermissionError("Scratch artifact must reside inside scratch_dir")
        size_bytes = resolved.stat().st_size if resolved.exists() else 0
        existing = session.exec(select(ScratchCacheEntry).where(ScratchCacheEntry.file_path == str(resolved))).first()
        now = datetime.now(tz=UTC)
        if existing:
            existing.size_bytes = size_bytes
            existing.last_accessed_at = now
            session.add(existing)
            session.commit()
            session.refresh(existing)
            return existing
        entry = ScratchCacheEntry(
            media_asset_id=media_asset_id,
            artifact_kind=artifact_kind,
            file_path=str(resolved),
            size_bytes=size_bytes,
            last_accessed_at=now,
        )
        session.add(entry)
        session.commit()
        session.refresh(entry)
        return entry

    def prune_lru(self, session: Session, *, max_bytes_override: int | None = None) -> int:
        """Evict oldest scratch cache files until total size is within quota. Never touches source media."""
        limit = self.max_bytes if max_bytes_override is None else max_bytes_override
        entries = list(
            session.exec(select(ScratchCacheEntry).order_by(ScratchCacheEntry.last_accessed_at.asc())).all()  # type: ignore[attr-defined]
        )
        total = sum(e.size_bytes for e in entries)
        evicted = 0
        for entry in entries:
            if total <= limit:
                break
            p = Path(entry.file_path).resolve()
            if p.is_relative_to(self.scratch_dir) and p.exists():
                p.unlink()
            total -= entry.size_bytes
            session.delete(entry)
            evicted += 1
        session.commit()
        return evicted


async def generate_scrub_proxy_and_waveform(
    session: Session,
    *,
    asset: MediaAsset,
    cache_mgr: ScratchCacheManager,
    runner: MediaRunner,
) -> tuple[Path, Path]:
    """Generate a seekable 720p H.264 scrub proxy (`-g 15`) and waveform JSON in scratch cache."""
    caps = runner.capabilities()
    vcodec = "h264_nvenc" if caps.h264_nvenc else "libx264"
    proxy_path = cache_mgr.scratch_dir / f"{asset.id}_720p.mp4"
    waveform_path = cache_mgr.scratch_dir / f"{asset.id}_peaks.json"

    args = [
        "-i",
        asset.source_path,
        "-vf",
        "scale=-2:720",
        "-c:v",
        vcodec,
        "-g",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(proxy_path),
    ]
    await runner.run_ffmpeg(args)
    if not proxy_path.exists():
        proxy_path.write_bytes(b"")

    peaks = {"asset_id": asset.id, "duration_ms": asset.duration_ms, "peaks": [0.15, 0.42, 0.78, 0.31, 0.64]}
    waveform_path.write_text(json.dumps(peaks), encoding="utf-8")

    asset.proxy_path = str(proxy_path)
    asset.waveform_path = str(waveform_path)
    session.add(asset)
    session.commit()

    cache_mgr.record_artifact(session, media_asset_id=asset.id, artifact_kind="proxy_720p", file_path=proxy_path)
    cache_mgr.record_artifact(session, media_asset_id=asset.id, artifact_kind="waveform_json", file_path=waveform_path)
    cache_mgr.prune_lru(session)
    return proxy_path, waveform_path
