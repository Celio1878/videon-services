"""Stateless loopback fast WebP live preview route for Thumbnail Studio."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import Response
from PIL import Image

from app.api.thumbnail_ctx import ThumbProjectCtx, load_thumbnail_project_context, resolve_asset_for_thumb
from app.extras.thumbnail.backdrops import get_or_extract_cached_frame, load_cached_backdrop
from app.extras.thumbnail.layout_controls import ThumbnailLayoutOptions
from app.extras.thumbnail.localization import get_localized_thumb_strings, resolve_thumbnail_language
from app.extras.thumbnails import (
    DEFAULT_THEME_BY_ARCHETYPE,
    SOCIAL_PLATFORMS,
    composite_social_thumbnail,
    resolve_concrete_style,
)
from app.models.thumbnail_preview_dto import ThumbnailPreviewRequest

thumbnail_preview_router = APIRouter()


async def _load_rgb_frame(
    settings: Any, runner: Any, project_id: str, ctx: ThumbProjectCtx, asset_id: str | None, pct: float
) -> Image.Image | None:
    asset = resolve_asset_for_thumb(ctx, asset_id)
    if asset is None:
        return None
    fp = await get_or_extract_cached_frame(
        scratch_dir=settings.scratch_dir,
        project_id=project_id,
        asset_id=asset.id,
        source_path=Path(asset.source_path),
        duration_sec=max(1.0, asset.duration_ms / 1000.0),
        frame_pct=pct,
        runner=runner,
        is_hdr=bool(getattr(asset, "is_hdr", False)),
    )
    if fp is None or not fp.is_file():
        return None
    with Image.open(fp) as raw:
        return raw.convert("RGB")


@thumbnail_preview_router.post("/api/projects/{project_id}/thumbnail/preview", tags=["export"])
async def preview_thumbnail(project_id: str, payload: ThumbnailPreviewRequest, request: Request) -> Response:
    settings, runner = request.app.state.settings, request.app.state.media_runner
    ctx = load_thumbnail_project_context(request.app.state.engine, project_id)
    lang = resolve_thumbnail_language(
        payload.language,
        project_primary_language=ctx.project.primary_language,
        cue_languages=ctx.cue_languages,
        ui_language=payload.ui_language,
    )
    loc = get_localized_thumb_strings(lang)
    plat = SOCIAL_PLATFORMS.get(payload.platform, SOCIAL_PLATFORMS["youtube"])
    style = resolve_concrete_style(payload.style, platform=payload.platform, archetype=ctx.project.archetype)
    theme_id = payload.theme or DEFAULT_THEME_BY_ARCHETYPE.get(ctx.project.archetype, "cinema_amber")
    base = load_cached_backdrop(settings.scratch_dir, project_id, payload.backdrop_id) if payload.backdrop_id else None
    if base is None:
        base = await _load_rgb_frame(settings, runner, project_id, ctx, payload.asset_id, payload.frame_pct)
    sec: Image.Image | None = None
    if style == "split_screen_collage" and payload.secondary_frame_pct is not None:
        sec_id = payload.secondary_asset_id or payload.asset_id
        sec = await _load_rgb_frame(settings, runner, project_id, ctx, sec_id, payload.secondary_frame_pct)
    arch_badge = str(loc["archetype_badges"].get(ctx.project.archetype, ctx.project.archetype.upper()))
    scale = min(1.0, 960.0 / max(plat.width, plat.height))
    img = composite_social_thumbnail(
        base,
        headline=payload.headline.strip() or ctx.project.name or str(loc["fallback_headline"]),
        subheadline=payload.subheadline.strip(),
        badge=payload.badge.strip() or arch_badge,
        brand_handle=payload.brand_handle.strip(),
        platform=payload.platform,
        style=style,
        theme_id=theme_id,
        secondary_img=sec,
        enhance_frame=payload.enhance_frame,
        overlay_text=payload.overlay_text,
        width=max(240, int(round(plat.width * scale))),
        height=max(240, int(round(plat.height * scale))),
        language=lang,
        layout=ThumbnailLayoutOptions(payload.text_position, payload.text_align, payload.scrim_strength),
    )
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="WEBP", quality=82, method=2)
    return Response(
        content=buf.getvalue(),
        media_type="image/webp",
        headers={"Cache-Control": "no-store", "X-Resolved-Language": lang},
    )
