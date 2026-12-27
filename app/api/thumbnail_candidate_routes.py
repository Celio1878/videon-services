"""Multi-clip thumbnail candidate scoring and serving routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app.api.thumbnail_ctx import load_thumbnail_project_context
from app.extras.thumbnail.keyframes import ClipFrameSource, extract_multiclip_keyframes
from app.extras.thumbnails import score_frame_image
from app.models.dto import ThumbnailCandidateItem, ThumbnailCandidatesResponse

thumbnail_candidate_router = APIRouter()


@thumbnail_candidate_router.get(
    "/api/projects/{project_id}/thumbnail/candidates",
    response_model=ThumbnailCandidatesResponse,
    tags=["export"],
)
async def get_thumbnail_candidates(
    project_id: str,
    request: Request,
    asset_id: str | None = None,
) -> ThumbnailCandidatesResponse:
    settings = request.app.state.settings
    runner = request.app.state.media_runner
    ctx = load_thumbnail_project_context(request.app.state.engine, project_id)
    sources = [
        ClipFrameSource(
            asset_id=a.id,
            source_path=Path(a.source_path),
            duration_ms=max(1000, a.duration_ms),
            is_hdr=bool(getattr(a, "is_hdr", False)),
            label=ctx.clip_labels.get(a.id, ""),
        )
        for a in ctx.video_assets
    ]
    cand_dir = (settings.scratch_dir / "thumb_candidates" / project_id).resolve()
    cands = await extract_multiclip_keyframes(
        sources, out_dir=cand_dir, runner=runner, score_fn=score_frame_image, asset_filter=asset_id, max_candidates=9
    )
    items = [
        ThumbnailCandidateItem(
            id=c.id,
            filename=c.filename,
            frame_pct=c.frame_pct,
            timestamp_sec=c.timestamp_sec,
            sharpness_score=c.sharpness_score,
            exposure_score=c.exposure_score,
            combined_score=c.combined_score,
            label=c.label,
            preview_url=f"/api/projects/{project_id}/thumbnail/candidates/{c.filename}",
            asset_id=c.asset_id,
            asset_label=c.asset_label,
        )
        for c in cands
    ]
    return ThumbnailCandidatesResponse(project_id=project_id, candidates=items)


@thumbnail_candidate_router.get("/api/projects/{project_id}/thumbnail/candidates/{filename}", tags=["export"])
async def serve_thumbnail_candidate(project_id: str, filename: str, request: Request) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=403, detail="Invalid candidate filename")
    cand_dir = (request.app.state.settings.scratch_dir / "thumb_candidates" / project_id).resolve()
    target = (cand_dir / filename).resolve()
    if not target.is_relative_to(cand_dir) or not target.is_file():
        raise HTTPException(status_code=404, detail="Thumbnail candidate not found")
    return FileResponse(path=target, media_type="image/jpeg")
