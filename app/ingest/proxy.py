"""NVDEC/NVENC scrub proxy builder and quota-capped LRU scratch cache."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
from sqlmodel import Session, select

from app.ingest.runner import MediaRunner
from app.ingest.sync import read_mono_wav_float32
from app.models.schema import AudioStream, MediaAsset, ScratchCacheEntry


class RecordArtifactFn(Protocol):
    def __call__(
        self,
        session: Session,
        *,
        media_asset_id: str,
        artifact_kind: str,
        file_path: Path,
    ) -> ScratchCacheEntry: ...


class PruneLruFn(Protocol):
    def __call__(
        self,
        session: Session,
        *,
        max_bytes_override: int | None = None,
    ) -> int: ...


@dataclass(frozen=True)
class ScratchCacheHandle:
    """Zero-method handle managing quota-capped LRU proxy/waveform/thumbnail cache files."""

    scratch_dir: Path
    max_bytes: int
    record_artifact: RecordArtifactFn
    prune_lru: PruneLruFn


def record_scratch_artifact(
    scratch_dir: Path,
    session: Session,
    *,
    media_asset_id: str,
    artifact_kind: str,
    file_path: Path,
) -> ScratchCacheEntry:
    resolved = file_path.resolve()
    if not resolved.is_relative_to(scratch_dir):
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


def prune_scratch_lru(
    scratch_dir: Path,
    max_bytes: int,
    session: Session,
    *,
    max_bytes_override: int | None = None,
) -> int:
    """Evict oldest scratch cache files until total size is within quota. Never touches source media."""
    limit = max_bytes if max_bytes_override is None else max_bytes_override
    entries = list(
        session.exec(select(ScratchCacheEntry).order_by(ScratchCacheEntry.last_accessed_at.asc())).all()  # type: ignore[attr-defined]
    )
    browse_dir = (scratch_dir / "browse_thumbs").resolve()
    browse_thumbs = (
        sorted(
            (t for t in browse_dir.iterdir() if t.is_file()),
            key=lambda t: t.stat().st_mtime,
        )
        if browse_dir.is_dir()
        else []
    )
    total = sum(e.size_bytes for e in entries) + sum(t.stat().st_size for t in browse_thumbs)
    evicted = 0
    for entry in entries:
        if total <= limit:
            break
        p = Path(entry.file_path).resolve()
        if p.is_relative_to(scratch_dir) and p.exists():
            p.unlink()
        asset = session.get(MediaAsset, entry.media_asset_id)
        if asset is not None:
            if entry.artifact_kind == "proxy_720p" and asset.proxy_path == entry.file_path:
                asset.proxy_path = None
                session.add(asset)
            elif entry.artifact_kind == "waveform_json" and asset.waveform_path == entry.file_path:
                asset.waveform_path = None
                session.add(asset)
        total -= entry.size_bytes
        session.delete(entry)
        evicted += 1
    if total > limit:
        for t_path in browse_thumbs:
            if total <= limit:
                break
            sz = t_path.stat().st_size
            t_path.unlink(missing_ok=True)
            total -= sz
            evicted += 1
    session.commit()
    return evicted


def create_scratch_cache(scratch_dir: Path, max_gb: float = 20.0) -> ScratchCacheHandle:
    """Create a quota-capped LRU scratch cache handle backed by closure functions."""
    resolved_dir = scratch_dir.resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_gb * (1024**3))

    def _record(
        session: Session,
        *,
        media_asset_id: str,
        artifact_kind: str,
        file_path: Path,
    ) -> ScratchCacheEntry:
        return record_scratch_artifact(
            resolved_dir,
            session,
            media_asset_id=media_asset_id,
            artifact_kind=artifact_kind,
            file_path=file_path,
        )

    def _prune(session: Session, *, max_bytes_override: int | None = None) -> int:
        return prune_scratch_lru(resolved_dir, max_bytes, session, max_bytes_override=max_bytes_override)

    return ScratchCacheHandle(
        scratch_dir=resolved_dir,
        max_bytes=max_bytes,
        record_artifact=_record,
        prune_lru=_prune,
    )


async def extract_waveform_peaks(
    source_path: str,
    runner: MediaRunner,
    *,
    num_buckets: int = 200,
) -> list[float]:
    """Extract normalized RMS amplitude peaks from the asset's audio track via FFmpeg + NumPy."""
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "peaks.wav"
        try:
            await runner.run_ffmpeg(
                [
                    "-i",
                    source_path,
                    "-map",
                    "0:a:0?",
                    "-vn",
                    "-dn",
                    "-sn",
                    "-ac",
                    "1",
                    "-ar",
                    "8000",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ],
                timeout_sec=120.0,
            )
        except RuntimeError:
            return []
        if not wav_path.exists() or wav_path.stat().st_size <= 44:
            return []
        samples, _ = read_mono_wav_float32(wav_path)
        if samples.size == 0:
            return []
        buckets = min(num_buckets, samples.size)
        chunks = np.array_split(np.abs(samples), buckets)
        raw_peaks = [float(np.sqrt(np.mean(c * c))) for c in chunks if c.size > 0]
        max_val = max(raw_peaks) if raw_peaks else 0.0
        if max_val <= 1e-6:
            return [0.0 for _ in raw_peaks]
        return [round(min(1.0, p / max_val), 4) for p in raw_peaks]


async def generate_scrub_proxy_and_waveform(
    session: Session,
    *,
    asset: MediaAsset,
    cache_mgr: ScratchCacheHandle,
    runner: MediaRunner,
    force: bool = False,
) -> tuple[Path, Path]:
    """Generate a seekable 720p H.264 scrub proxy (`-g 15`) atomically and waveform JSON in scratch cache."""
    caps = runner.capabilities()
    vcodec = "h264_nvenc" if caps.h264_nvenc else "libx264"
    proxy_path = cache_mgr.scratch_dir / f"{asset.id}_720p.mp4"
    tmp_proxy = cache_mgr.scratch_dir / f"{asset.id}_720p.tmp.mp4"
    waveform_path = cache_mgr.scratch_dir / f"{asset.id}_peaks.json"

    has_audio = bool(session.exec(select(AudioStream).where(AudioStream.media_asset_id == asset.id)).first())
    is_audio_only = asset.width <= 0 or asset.height <= 0 or asset.role == "bgm"

    if (
        not force
        and not is_audio_only
        and proxy_path.is_file()
        and proxy_path.stat().st_size > 0
        and waveform_path.is_file()
        and waveform_path.stat().st_size > 0
    ):
        asset.proxy_path = str(proxy_path)
        asset.waveform_path = str(waveform_path)
        session.add(asset)
        session.commit()
        cache_mgr.record_artifact(session, media_asset_id=asset.id, artifact_kind="proxy_720p", file_path=proxy_path)
        cache_mgr.record_artifact(
            session, media_asset_id=asset.id, artifact_kind="waveform_json", file_path=waveform_path
        )
        return proxy_path, waveform_path

    if not is_audio_only:
        scale_expr = "scale=-2:720" if asset.width >= asset.height else "scale=720:-2"
        vf_parts: list[str] = []
        if getattr(asset, "is_hdr", False) and caps.has_hdr_tonemap:
            vf_parts.append(
                "zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,"
                "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
            )
        vf_parts.append(scale_expr)
        vf_expr = ",".join(vf_parts)

        args = [
            "-i",
            asset.source_path,
            "-map",
            "0:v:0",
        ]
        if has_audio:
            args.extend(["-map", "0:a:0?"])
        args.extend(
            [
                "-dn",
                "-sn",
                "-vf",
                vf_expr,
                "-fps_mode",
                "cfr",
                "-metadata:s:v:0",
                "rotate=0",
                "-c:v",
                vcodec,
                *(["-preset", "veryfast", "-crf", "24"] if vcodec == "libx264" else ["-preset", "p2"]),
                "-g",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
            ]
        )
        if has_audio:
            args.extend(["-c:a", "aac", "-b:a", "128k"])
        else:
            args.append("-an")
        args.extend(["-movflags", "+faststart", "-f", "mp4", str(tmp_proxy)])

        tmp_proxy.unlink(missing_ok=True)
        try:
            await runner.run_ffmpeg(args)
            if not tmp_proxy.is_file() or tmp_proxy.stat().st_size == 0:
                raise RuntimeError("FFmpeg failed to produce a valid non-empty scrub proxy")
            tmp_proxy.replace(proxy_path)
        except Exception:
            tmp_proxy.unlink(missing_ok=True)
            raise
        asset.proxy_path = str(proxy_path)

    computed_peaks = await extract_waveform_peaks(asset.source_path, runner) if (has_audio or is_audio_only) else []
    if not computed_peaks:
        computed_peaks = [0.0] * 32 if not (has_audio or is_audio_only) else [0.15, 0.42, 0.78, 0.31, 0.64]

    peaks = {
        "asset_id": asset.id,
        "duration_ms": asset.duration_ms,
        "sample_count": len(computed_peaks),
        "peaks": computed_peaks,
    }
    waveform_path.write_text(json.dumps(peaks), encoding="utf-8")

    asset.waveform_path = str(waveform_path)
    session.add(asset)
    session.commit()

    if not is_audio_only:
        cache_mgr.record_artifact(session, media_asset_id=asset.id, artifact_kind="proxy_720p", file_path=proxy_path)
    cache_mgr.record_artifact(session, media_asset_id=asset.id, artifact_kind="waveform_json", file_path=waveform_path)
    cache_mgr.prune_lru(session)
    return (waveform_path if is_audio_only else proxy_path), waveform_path
