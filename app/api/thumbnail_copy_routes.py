"""AI thumbnail copy ideas and batch copy translation routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request

from app.api.thumbnail_ctx import load_thumbnail_project_context, resolve_asset_for_thumb
from app.extras.thumbnail.backdrops import get_or_extract_cached_frame
from app.extras.thumbnail.localization import resolve_thumbnail_language
from app.extras.thumbnails import resolve_concrete_style
from app.llm.thumbnail_copy import build_localized_ideas_fallback
from app.models.thumbnail_dto import (
    ThumbnailCopyPayload,
    ThumbnailIdeaItem,
    ThumbnailIdeasRequest,
    ThumbnailIdeasResponse,
    ThumbnailTranslateCopyRequest,
    ThumbnailTranslateCopyResponse,
)

thumbnail_copy_router = APIRouter()


@thumbnail_copy_router.post(
    "/api/projects/{project_id}/thumbnail/ideas",
    response_model=ThumbnailIdeasResponse,
    tags=["export"],
)
async def suggest_thumbnail_ideas(
    project_id: str,
    payload: ThumbnailIdeasRequest,
    request: Request,
) -> ThumbnailIdeasResponse:
    settings, vram = request.app.state.settings, request.app.state.vram_manager
    runner, llm = request.app.state.media_runner, request.app.state.llm_provider
    ctx = load_thumbnail_project_context(request.app.state.engine, project_id)
    lang = resolve_thumbnail_language(
        payload.language,
        project_primary_language=ctx.project.primary_language,
        cue_languages=ctx.cue_languages,
        ui_language=payload.ui_language,
    )
    style = resolve_concrete_style(payload.style, platform=payload.platform, archetype=ctx.project.archetype)
    asset = resolve_asset_for_thumb(ctx, payload.asset_id)
    frame_p = (
        await get_or_extract_cached_frame(
            scratch_dir=settings.scratch_dir,
            project_id=project_id,
            asset_id=asset.id,
            source_path=Path(asset.source_path),
            duration_sec=max(1.0, asset.duration_ms / 1000.0),
            frame_pct=payload.frame_pct,
            runner=runner,
            is_hdr=bool(getattr(asset, "is_hdr", False)),
        )
        if asset
        else None
    )
    if llm.plan_thumbnail_ideas is not None:
        async with vram.stage("ollama_thumb_ideas", estimated_vram_gb=5.8, unload_cb=llm.unload):
            raw = await llm.plan_thumbnail_ideas(
                archetype=ctx.project.archetype,
                project_name=ctx.project.name,
                transcript_text=ctx.transcript_snippet,
                user_prompt=payload.user_prompt,
                language=lang,
                platform=payload.platform,
                style=style,
                context_hints=ctx.context_hints,
                frame_image_path=frame_p,
                count=payload.count,
            )
    else:
        raw = build_localized_ideas_fallback(
            ctx.project.archetype, ctx.project.name, payload.platform, style, lang, ctx.context_hints
        )[: payload.count]
    return ThumbnailIdeasResponse(
        project_id=project_id, resolved_language=lang, ideas=[ThumbnailIdeaItem(**it) for it in raw]
    )


@thumbnail_copy_router.post(
    "/api/projects/{project_id}/thumbnail/translate-copy",
    response_model=ThumbnailTranslateCopyResponse,
    tags=["export"],
)
async def translate_thumbnail_copy_route(
    project_id: str,
    payload: ThumbnailTranslateCopyRequest,
    request: Request,
) -> ThumbnailTranslateCopyResponse:
    vram, llm = request.app.state.vram_manager, request.app.state.llm_provider
    load_thumbnail_project_context(request.app.state.engine, project_id)
    if llm.translate_thumbnail_copy is not None:
        async with vram.stage("ollama_thumb_translate", estimated_vram_gb=5.8, unload_cb=llm.unload):
            raw = await llm.translate_thumbnail_copy(
                source_language=payload.source_language,
                target_languages=list(payload.target_languages),
                headline=payload.headline,
                subheadline=payload.subheadline,
                badge=payload.badge,
            )
    else:
        base = {"headline": payload.headline, "subheadline": payload.subheadline, "badge": payload.badge}
        raw = {t: base for t in payload.target_languages if t != payload.source_language}
    return ThumbnailTranslateCopyResponse(
        source_language=payload.source_language, translations={k: ThumbnailCopyPayload(**v) for k, v in raw.items()}
    )
