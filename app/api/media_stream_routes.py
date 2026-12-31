"""FileResponse proxy streaming and throttled asset-keyed thumbnail routes."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from PIL import Image as PILImage
from sqlmodel import Session, select

from app.extras.enhancers import extract_video_frame_for_thumbnail
from app.models.schema import MediaAsset, Project, ScratchCacheEntry

media_stream_router = APIRouter()
_CLIP_THUMB_SEMAPHORE = asyncio.Semaphore(2)


async def render_asset_thumbnail_response(
    settings: Any,
    runner: Any,
    *,
    project_id: str,
    asset: MediaAsset,
    at_ms: int,
) -> FileResponse:
    """Serve a cached 100ms-bucketed JPEG thumbnail behind a 2-slot FFmpeg semaphore."""
    bucket_ms = (max(0, at_ms) // 100) * 100
    src_path = Path(asset.source_path)
    is_hdr = bool(getattr(asset, "is_hdr", False))
    thumb_dir = (settings.scratch_dir / "clip_thumbs" / project_id).resolve()
    thumb_dir.mkdir(parents=True, exist_ok=True)
    target = (thumb_dir / f"{asset.id}_{bucket_ms}.jpg").resolve()
    if not target.is_relative_to(thumb_dir):
        raise HTTPException(status_code=403, detail="Invalid clip thumbnail path")

    if not target.is_file() or target.stat().st_size == 0:
        async with _CLIP_THUMB_SEMAPHORE:
            if not target.is_file() or target.stat().st_size == 0:
                extracted: Path | None = None
                if runner.capabilities().ffmpeg_available and src_path.is_file():
                    extracted = await extract_video_frame_for_thumbnail(
                        src_path, target, runner, timestamp_sec=max(0.05, bucket_ms / 1000.0), is_hdr=is_hdr
                    )
                if extracted is None or not target.is_file() or target.stat().st_size == 0:
                    PILImage.new("RGB", (320, 180), (15, 23, 42)).save(target, format="JPEG", quality=80)

    return FileResponse(
        path=target, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400, immutable"}
    )


@media_stream_router.get("/api/media/{media_id}/proxy", tags=["ingest"])
@media_stream_router.head("/api/media/{media_id}/proxy", tags=["ingest"], include_in_schema=False)
async def stream_proxy(media_id: str, request: Request) -> FileResponse:
    """Serve seekable 720p proxy via Starlette FileResponse (GET/HEAD, Range, ETag, If-Range)."""
    with Session(request.app.state.engine) as session:
        asset = session.get(MediaAsset, media_id)
        if not asset or not asset.proxy_path:
            raise HTTPException(status_code=404, detail="Proxy not generated")
        p = Path(asset.proxy_path)
        if not p.is_file() or p.stat().st_size == 0:
            raise HTTPException(status_code=404, detail="Proxy missing or empty — rebuild proxy")
        entry = session.exec(select(ScratchCacheEntry).where(ScratchCacheEntry.file_path == str(p.resolve()))).first()
        if entry is not None:
            entry.last_accessed_at = datetime.now(tz=UTC)
            session.add(entry)
            session.commit()
    return FileResponse(
        path=p, media_type="video/mp4", headers={"Cache-Control": "private, max-age=3600", "Accept-Ranges": "bytes"}
    )


@media_stream_router.get("/api/projects/{project_id}/assets/{asset_id}/thumbnail", tags=["timeline"])
async def get_asset_thumbnail(
    project_id: str, asset_id: str, request: Request, at_ms: int = Query(default=0, ge=0)
) -> FileResponse:
    """Stable asset-keyed thumbnail endpoint unaffected by timeline revision clip UUID churn."""
    with Session(request.app.state.engine) as session:
        if not session.get(Project, project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        asset = session.get(MediaAsset, asset_id)
        if not asset or asset.project_id != project_id:
            raise HTTPException(status_code=404, detail="Media asset not found")
        return await render_asset_thumbnail_response(
            request.app.state.settings,
            request.app.state.media_runner,
            project_id=project_id,
            asset=asset,
            at_ms=at_ms,
        )
