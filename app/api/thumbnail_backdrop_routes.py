"""Reusable Diffusers backdrop generation, serving, and set-primary routes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image
from sqlmodel import Session

from app.api.thumbnail_ctx import load_thumbnail_project_context
from app.api.thumbnail_helpers import finalize_thumb_job, mark_custom_primary, update_manifest_files
from app.extras import thumbnails as thumb_mod
from app.extras.thumbnail.backdrops import (
    resolve_cached_backdrop_path,
    sanitize_diffusers_scene_prompt,
    save_cached_backdrop,
)
from app.extras.thumbnails import save_thumbnail_image
from app.models.thumbnail_preview_dto import (
    ThumbnailBackdropRequest,
    ThumbnailBackdropResponse,
    ThumbnailSetPrimaryResponse,
)

thumbnail_backdrop_router = APIRouter()


@thumbnail_backdrop_router.post(
    "/api/projects/{project_id}/thumbnail/backdrop",
    response_model=ThumbnailBackdropResponse,
    tags=["export"],
)
async def generate_thumbnail_backdrop(
    project_id: str,
    payload: ThumbnailBackdropRequest,
    request: Request,
) -> ThumbnailBackdropResponse:
    settings, vram, queue = request.app.state.settings, request.app.state.vram_manager, request.app.state.job_queue
    load_thumbnail_project_context(request.app.state.engine, project_id)
    backends = thumb_mod._call_detect_thumbnail_backends(settings.hf_home)
    if not backends[payload.backend]["available"]:
        raise HTTPException(
            status_code=400, detail=f"Optional [thumbnails] packages not installed for {payload.backend}."
        )
    job = queue.create_job(project_id, "thumbnail")
    diff_w, diff_h = (1024, 576) if payload.orientation == "landscape" else (576, 1024)
    est_vram = 3.5 if payload.backend == "sana_sprint" else 6.2
    try:
        await queue.start_stage(job.id, stage_name="thumb_diffusers", progress_pct=45.0, vram_used_gb=est_vram)
        clean_prompt = sanitize_diffusers_scene_prompt(payload.prompt)
        async with vram.stage(f"diffusers_{payload.backend}", estimated_vram_gb=est_vram):
            img = await asyncio.to_thread(
                thumb_mod._run_diffusers_thumbnail_sync,
                backend=payload.backend,
                prompt=clean_prompt,
                hf_home=settings.hf_home,
                width=diff_w,
                height=diff_h,
            )
        bd_id, _ = save_cached_backdrop(
            settings.scratch_dir, project_id, img, backend=payload.backend, orientation=payload.orientation
        )
        await finalize_thumb_job(request, job.id, project_id, "completed", "done", 100.0, result={"backdrop_id": bd_id})
    except Exception as exc:  # noqa: BLE001
        await finalize_thumb_job(request, job.id, project_id, "failed", "failed", 0.0, error_message=str(exc))
        raise
    return ThumbnailBackdropResponse(
        project_id=project_id,
        backdrop_id=bd_id,
        url=f"/api/projects/{project_id}/thumbnail/backdrops/{bd_id}",
        backend_used=payload.backend,
        orientation=payload.orientation,
    )


@thumbnail_backdrop_router.get("/api/projects/{project_id}/thumbnail/backdrops/{backdrop_id}", tags=["export"])
async def serve_thumbnail_backdrop(project_id: str, backdrop_id: str, request: Request) -> FileResponse:
    path = resolve_cached_backdrop_path(request.app.state.settings.scratch_dir, project_id, backdrop_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Backdrop not found")
    return FileResponse(path=path, media_type="image/jpeg")


@thumbnail_backdrop_router.post(
    "/api/projects/{project_id}/thumbnails/{filename}/set-primary",
    response_model=ThumbnailSetPrimaryResponse,
    tags=["export"],
)
async def set_primary_thumbnail(
    project_id: str, filename: str, request: Request, output_dir: str | None = None
) -> ThumbnailSetPrimaryResponse:
    from app.api.router import _resolve_project_delivery_dir

    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=403, detail="Invalid thumbnail filename")
    with Session(request.app.state.engine) as session:
        delivery_dir = _resolve_project_delivery_dir(session, request.app.state.settings, project_id, output_dir)
    thumbs_dir = (delivery_dir / "thumbnails").resolve()
    src = (thumbs_dir / filename).resolve()
    if not src.is_relative_to(thumbs_dir) or not src.is_file():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    compat = thumbs_dir / "thumb_primary.png"
    with Image.open(src) as im:
        save_thumbnail_image(im, compat, fmt="png")
    mark_custom_primary(delivery_dir, filename, "custom")
    update_manifest_files(delivery_dir, [compat])
    return ThumbnailSetPrimaryResponse(
        project_id=project_id,
        filename=filename,
        relpath="thumbnails/thumb_primary.png",
        url=f"/api/projects/{project_id}/exports/thumbnails/thumb_primary.png",
    )
