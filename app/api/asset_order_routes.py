"""Project media asset reordering route (explicit drag-drop order or natural/chronological sort)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from sqlmodel import Session, select

from app.core.ordering import natural_sort_key, order_project_assets
from app.models.dto import AssetReorderRequest, MediaAssetResponse
from app.models.schema import AudioStream, MediaAsset, Project, RenderJob

asset_order_router = APIRouter()


def _to_asset_dto(session: Session, a: MediaAsset) -> MediaAssetResponse:
    audio_count = len(list(session.exec(select(AudioStream).where(AudioStream.media_asset_id == a.id)).all()))
    return MediaAssetResponse(
        id=a.id,
        project_id=a.project_id,
        role=a.role,
        source_path=a.source_path,
        sha256_head=a.sha256_head,
        container_format=a.container_format,
        video_codec=getattr(a, "video_codec", "h264"),
        pix_fmt=getattr(a, "pix_fmt", "yuv420p"),
        color_transfer=getattr(a, "color_transfer", "bt709"),
        rotation_deg=getattr(a, "rotation_deg", 0),
        is_hdr=bool(getattr(a, "is_hdr", False)),
        is_vfr=bool(getattr(a, "is_vfr", False)),
        width=a.width,
        height=a.height,
        fps=a.fps,
        duration_ms=a.duration_ms,
        sync_offset_ms=a.sync_offset_ms,
        order_index=int(getattr(a, "order_index", 0)),
        recorded_at_ms=int(getattr(a, "recorded_at_ms", 0)),
        proxy_path=a.proxy_path,
        waveform_path=a.waveform_path,
        audio_tracks=audio_count,
    )


def _compute_asset_order(ordered: list[MediaAsset], payload: AssetReorderRequest) -> list[MediaAsset]:
    if payload.asset_ids:
        by_id = {a.id: a for a in ordered}
        unknown = [aid for aid in payload.asset_ids if aid not in by_id]
        if unknown:
            raise HTTPException(status_code=400, detail=f"Unknown asset_ids: {', '.join(unknown[:5])}")
        picked = list(dict.fromkeys(payload.asset_ids))
        seen = set(picked)
        return [by_id[aid] for aid in picked] + [a for a in ordered if a.id not in seen]
    if payload.sort_by == "name":
        return sorted(ordered, key=lambda a: natural_sort_key(Path(a.source_path).name))
    if payload.sort_by == "oldest":
        return sorted(
            ordered,
            key=lambda a: (int(getattr(a, "recorded_at_ms", 0)), natural_sort_key(Path(a.source_path).name)),
        )
    if payload.sort_by == "newest":
        return sorted(
            ordered,
            key=lambda a: (-int(getattr(a, "recorded_at_ms", 0)), natural_sort_key(Path(a.source_path).name)),
        )
    raise HTTPException(status_code=400, detail="Provide either asset_ids or sort_by")


@asset_order_router.patch(
    "/api/projects/{project_id}/assets/reorder",
    response_model=list[MediaAssetResponse],
    tags=["ingest"],
)
async def reorder_project_assets(
    project_id: str,
    payload: AssetReorderRequest,
    request: Request,
) -> list[MediaAssetResponse]:
    with Session(request.app.state.engine) as session:
        if not session.get(Project, project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        active_job = session.exec(
            select(RenderJob).where(
                RenderJob.project_id == project_id,
                RenderJob.status.in_(["running", "queued"]),  # type: ignore[attr-defined]
            )
        ).first()
        if active_job is not None:
            raise HTTPException(status_code=409, detail="Cannot reorder assets while a job is running or queued")
        ordered = order_project_assets(
            list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        )
        next_order = _compute_asset_order(ordered, payload)
        for idx, asset in enumerate(next_order):
            asset.order_index = idx
            session.add(asset)
        session.commit()
        return [_to_asset_dto(session, a) for a in next_order]
