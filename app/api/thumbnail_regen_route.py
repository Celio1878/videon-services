"""Multi-language & multi-platform thumbnail regeneration endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from sqlmodel import Session

from app.api.thumbnail_ctx import load_thumbnail_project_context, resolve_asset_for_thumb
from app.api.thumbnail_helpers import finalize_thumb_job, update_manifest_files
from app.api.thumbnail_regen_prep import prepare_shared_backdrops, prepare_shared_concept_and_copy
from app.api.thumbnail_regen_render import render_thumbnail_matrix
from app.core.languages import normalize_language_code
from app.extras.thumbnail.backdrops import get_or_extract_cached_frame
from app.extras.thumbnail.layout_controls import ThumbnailLayoutOptions
from app.extras.thumbnail.localization import resolve_thumbnail_language
from app.extras.thumbnails import ThumbnailPlatformId, resolve_concrete_style
from app.jobs.queue import JobCancelledError
from app.models.dto import ThumbnailRegenerateRequest, ThumbnailRegenerateResponse

thumbnail_regen_router = APIRouter()


@thumbnail_regen_router.post(
    "/api/projects/{project_id}/thumbnail/regenerate",
    response_model=ThumbnailRegenerateResponse,
    tags=["export"],
)
async def regenerate_thumbnail(
    project_id: str,
    payload: ThumbnailRegenerateRequest,
    request: Request,
) -> ThumbnailRegenerateResponse:
    from app.api.router import _resolve_project_delivery_dir

    st = request.app.state
    ctx = load_thumbnail_project_context(st.engine, project_id)
    with Session(st.engine) as session:
        delivery_dir = _resolve_project_delivery_dir(session, st.settings, project_id, payload.output_dir)
    thumbs_dir = delivery_dir / "thumbnails"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    primary_lang = resolve_thumbnail_language(
        payload.language,
        project_primary_language=ctx.project.primary_language,
        cue_languages=ctx.cue_languages,
        ui_language=payload.ui_language,
    )
    target_langs: list[str] = (
        list(dict.fromkeys(str(normalize_language_code(lg)) for lg in payload.languages))
        if payload.languages
        else [primary_lang]
    )
    req_plats: list[ThumbnailPlatformId] = (
        list(dict.fromkeys(payload.platforms)) if payload.platforms else [payload.platform]
    )
    prim_plat: ThumbnailPlatformId = "youtube" if "youtube" in req_plats else req_plats[0]
    prim_style = resolve_concrete_style(payload.style, platform=prim_plat, archetype=ctx.project.archetype)
    preset_label = "1440p 60fps" if ctx.project.target_resolution == "1440p60" else "1080p 60fps"
    layout = ThumbnailLayoutOptions(payload.text_position, payload.text_align, payload.scrim_strength)
    job = st.job_queue.create_job(project_id, "thumbnail")
    try:
        await st.job_queue.start_stage(job.id, stage_name="thumb_frames", progress_pct=15.0, vram_used_gb=0.0)
        asset = resolve_asset_for_thumb(ctx, payload.asset_id)
        bd_jpg = (
            await get_or_extract_cached_frame(
                scratch_dir=st.settings.scratch_dir,
                project_id=project_id,
                asset_id=asset.id,
                source_path=Path(asset.source_path),
                duration_sec=max(1.0, asset.duration_ms / 1000.0),
                frame_pct=payload.frame_pct,
                runner=st.media_runner,
                is_hdr=bool(getattr(asset, "is_hdr", False)),
            )
            if asset
            else None
        )
        sec_a = resolve_asset_for_thumb(ctx, payload.secondary_asset_id or payload.asset_id)
        sec_jpg = (
            await get_or_extract_cached_frame(
                scratch_dir=st.settings.scratch_dir,
                project_id=project_id,
                asset_id=sec_a.id,
                source_path=Path(sec_a.source_path),
                duration_sec=max(1.0, sec_a.duration_ms / 1000.0),
                frame_pct=payload.secondary_frame_pct,
                runner=st.media_runner,
                is_hdr=bool(getattr(sec_a, "is_hdr", False)),
            )
            if (sec_a and payload.secondary_frame_pct is not None)
            else None
        )
        concept, copy_map = await prepare_shared_concept_and_copy(
            payload=payload,
            ctx=ctx,
            primary_lang=primary_lang,
            target_langs=target_langs,
            prim_plat=prim_plat,
            prim_style=prim_style,
            backdrop_jpg=bd_jpg,
            vram=st.vram_manager,
            llm=st.llm_provider,
            queue=st.job_queue,
            job_id=job.id,
        )
        backdrops, backend_used, fb_reason = await prepare_shared_backdrops(
            payload=payload,
            settings=st.settings,
            project_id=project_id,
            archetype=ctx.project.archetype,
            req_plats=req_plats,
            shared_concept=concept,
            vram=st.vram_manager,
            queue=st.job_queue,
            job_id=job.id,
        )
        await st.job_queue.start_stage(job.id, stage_name="thumb_composite", progress_pct=90.0, vram_used_gb=0.0)
        items, files, prim_res = await render_thumbnail_matrix(
            project_id=project_id,
            payload=payload,
            ctx=ctx,
            delivery_dir=delivery_dir,
            thumbs_dir=thumbs_dir,
            primary_lang=primary_lang,
            target_langs=target_langs,
            req_plats=req_plats,
            preset_label=preset_label,
            layout=layout,
            backdrop_jpg=bd_jpg,
            sec_jpg=sec_jpg,
            shared_concept=concept,
            copy_map=copy_map,
            shared_backdrops=backdrops,
            backend_used=backend_used,
            fallback_reason=fb_reason,
            settings=st.settings,
            vram=st.vram_manager,
            llm=st.llm_provider,
        )
        update_manifest_files(delivery_dir, files)
        assert prim_res is not None
        p_item = next((i for i in items if i.platform == prim_res.platform and i.language == primary_lang), items[0])
        await finalize_thumb_job(
            request,
            job.id,
            project_id,
            "completed",
            "done",
            100.0,
            result={"count": len(items), "backend_used": prim_res.backend_used},
        )
    except JobCancelledError:
        await finalize_thumb_job(
            request, job.id, project_id, "cancelled", "cancelled", 0.0, error_message="Thumbnail generation cancelled"
        )
        raise HTTPException(status_code=409, detail="Thumbnail generation cancelled") from None
    except Exception as exc:  # noqa: BLE001
        await finalize_thumb_job(request, job.id, project_id, "failed", "failed", 0.0, error_message=str(exc))
        raise
    return ThumbnailRegenerateResponse(
        project_id=project_id,
        relpath=p_item.relpath,
        url=p_item.url,
        delivery_dir=str(delivery_dir),
        platform=prim_res.platform,
        style_used=prim_res.style_used,
        format=prim_res.format,
        size_bytes=prim_res.size_bytes,
        backend_requested=prim_res.backend_requested,
        backend_used=prim_res.backend_used,
        fallback_reason=prim_res.fallback_reason,
        headline=prim_res.headline,
        subheadline=prim_res.subheadline,
        badge=prim_res.badge,
        prompt_used=prim_res.prompt_used,
        width=prim_res.width,
        height=prim_res.height,
        resolved_language=primary_lang,
        items=items,
    )
