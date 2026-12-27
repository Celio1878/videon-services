"""Multi-language / multi-platform thumbnail compositing loop helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from app.api.thumbnail_ctx import ThumbProjectCtx
from app.api.thumbnail_helpers import mark_custom_primary
from app.extras.thumbnail.layout_controls import ThumbnailLayoutOptions
from app.extras.thumbnails import (
    SOCIAL_PLATFORMS,
    ThumbnailPlatformId,
    regenerate_project_thumbnail,
    resolve_concrete_style,
    save_thumbnail_image,
)
from app.models.dto import ThumbnailRegenerateRequest, ThumbnailVariantItem


async def render_thumbnail_matrix(
    *,
    project_id: str,
    payload: ThumbnailRegenerateRequest,
    ctx: ThumbProjectCtx,
    delivery_dir: Path,
    thumbs_dir: Path,
    primary_lang: str,
    target_langs: list[str],
    req_plats: list[ThumbnailPlatformId],
    preset_label: str,
    layout: ThumbnailLayoutOptions,
    backdrop_jpg: Path | None,
    sec_jpg: Path | None,
    shared_concept: dict[str, Any] | None,
    copy_map: dict[str, dict[str, str]],
    shared_backdrops: dict[str, Image.Image],
    backend_used: str,
    fallback_reason: str | None,
    settings: Any,
    vram: Any,
    llm: Any,
) -> tuple[list[ThumbnailVariantItem], list[Path], Any]:
    generated: list[ThumbnailVariantItem] = []
    files: list[Path] = []
    primary_res: Any = None
    for lg in target_langs:
        lg_ov = copy_map.get(lg, {})
        for plat_id in req_plats:
            ps = SOCIAL_PLATFORMS[plat_id]
            orient = "landscape" if ps.width >= ps.height else "portrait"
            c_style = resolve_concrete_style(payload.style, platform=plat_id, archetype=ctx.project.archetype)
            out_file = thumbs_dir / f"thumb_{plat_id}_{c_style}_{lg}.{payload.format}"
            res = await regenerate_project_thumbnail(
                vram=vram,
                llm_provider=llm,
                settings=settings,
                archetype=ctx.project.archetype,
                project_name=ctx.project.name,
                preset_label=preset_label,
                transcript_text=ctx.transcript_snippet,
                out_path=out_file,
                platform=plat_id,
                style=c_style,
                output_format=payload.format,
                backend=payload.backend,
                user_prompt=payload.prompt,
                user_headline=lg_ov.get("headline", payload.headline) if lg != primary_lang else payload.headline,
                user_subheadline=lg_ov.get("subheadline", payload.subheadline)
                if lg != primary_lang
                else payload.subheadline,
                user_badge=lg_ov.get("badge", payload.badge) if lg != primary_lang else payload.badge,
                brand_handle=payload.brand_handle,
                theme_id=payload.theme,
                frame_pct=payload.frame_pct,
                enhance_frame=payload.enhance_frame,
                overlay_text=payload.overlay_text,
                use_ai_prompt=payload.use_ai_prompt,
                backdrop_image_path=backdrop_jpg,
                secondary_image_path=sec_jpg,
                language=lg,
                precomputed_concept=shared_concept if lg == primary_lang else None,
                precomputed_base_img=shared_backdrops.get(orient),
                precomputed_backend_used=backend_used,
                precomputed_fallback_reason=fallback_reason,
                layout=layout,
            )
            rel = f"thumbnails/{out_file.name}"
            generated.append(
                ThumbnailVariantItem(
                    platform=res.platform,
                    style_used=res.style_used,
                    format=res.format,
                    relpath=rel,
                    url=f"/api/projects/{project_id}/exports/{rel}",
                    width=res.width,
                    height=res.height,
                    size_bytes=res.size_bytes,
                    headline=res.headline,
                    subheadline=res.subheadline,
                    badge=res.badge,
                    language=lg,
                )
            )
            files.append(out_file)
            if lg == primary_lang and (primary_res is None or plat_id == "youtube"):
                primary_res = res
                if plat_id == "youtube" or (len(req_plats) == 1 and len(target_langs) == 1):
                    compat = thumbs_dir / "thumb_primary.png"
                    with Image.open(out_file) as im:
                        save_thumbnail_image(im, compat, fmt="png")
                    mark_custom_primary(delivery_dir, out_file.name, lg)
                    files.append(compat)
    return generated, files, primary_res
