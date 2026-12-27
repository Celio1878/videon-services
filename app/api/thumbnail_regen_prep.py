"""Preparation stage for thumbnail regeneration: concept, copy translation & Diffusers backdrops."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from PIL import Image

from app.api.thumbnail_ctx import ThumbProjectCtx
from app.extras import thumbnails as thumb_mod
from app.extras.thumbnail.backdrops import load_cached_backdrop, sanitize_diffusers_scene_prompt
from app.extras.thumbnails import SOCIAL_PLATFORMS, ThumbnailPlatformId
from app.models.dto import ThumbnailRegenerateRequest


async def prepare_shared_concept_and_copy(
    *,
    payload: ThumbnailRegenerateRequest,
    ctx: ThumbProjectCtx,
    primary_lang: str,
    target_langs: list[str],
    prim_plat: ThumbnailPlatformId,
    prim_style: str,
    backdrop_jpg: Path | None,
    vram: Any,
    llm: Any,
    queue: Any,
    job_id: str,
) -> tuple[dict[str, Any] | None, dict[str, dict[str, str]]]:
    shared_concept: dict[str, Any] | None = None
    if payload.use_ai_prompt and not (payload.headline.strip() and payload.subheadline.strip()):
        await queue.start_stage(job_id, stage_name="thumb_ai_copy", progress_pct=35.0, vram_used_gb=5.8)
        async with vram.stage("ollama_thumb_concept", estimated_vram_gb=5.8, unload_cb=llm.unload):
            shared_concept = await llm.plan_thumbnail(
                archetype=ctx.project.archetype,
                project_name=ctx.project.name,
                transcript_text=ctx.transcript_snippet,
                user_prompt=payload.prompt,
                language=primary_lang,
                platform=prim_plat,
                style=prim_style,
                frame_image_path=backdrop_jpg,
            )
    loc_src = payload.localized_copy or {}
    copy_map: dict[str, dict[str, str]] = {
        lg: {"headline": val.headline, "subheadline": val.subheadline, "badge": val.badge}
        for lg, val in loc_src.items()
    }
    base_hl = payload.headline.strip() or (
        str(shared_concept.get("headline", "")) if shared_concept else ctx.project.name
    )
    base_sub = payload.subheadline.strip() or (str(shared_concept.get("subheadline", "")) if shared_concept else "")
    base_bdg = payload.badge.strip() or (str(shared_concept.get("badge", "")) if shared_concept else "")
    missing = [lg for lg in target_langs if lg != primary_lang and lg not in copy_map]
    if missing and llm.translate_thumbnail_copy is not None:
        async with vram.stage("ollama_thumb_translate", estimated_vram_gb=5.8, unload_cb=llm.unload):
            translated = await llm.translate_thumbnail_copy(
                source_language=primary_lang,
                target_languages=missing,
                headline=base_hl,
                subheadline=base_sub,
                badge=base_bdg,
            )
            copy_map.update(translated)
    return shared_concept, copy_map


async def prepare_shared_backdrops(
    *,
    payload: ThumbnailRegenerateRequest,
    settings: Any,
    project_id: str,
    archetype: str,
    req_plats: list[ThumbnailPlatformId],
    shared_concept: dict[str, Any] | None,
    vram: Any,
    queue: Any,
    job_id: str,
) -> tuple[dict[str, Image.Image], str, str | None]:
    cached = (
        load_cached_backdrop(settings.scratch_dir, project_id, payload.backdrop_id) if payload.backdrop_id else None
    )
    resolved = "video_frame" if payload.backend == "auto" else payload.backend
    if cached is not None:
        return {"landscape": cached, "portrait": cached}, "cached_backdrop", None
    if resolved not in ("sana_sprint", "flux_schnell_nf4"):
        return {}, resolved, None
    backends = thumb_mod._call_detect_thumbnail_backends(settings.hf_home)
    if not backends[resolved]["available"]:
        reason = (
            f"Optional [thumbnails] packages not installed for {resolved}; using video frame + art engine fallback."
        )
        return {}, "video_frame_fallback", reason
    est_vram = 3.5 if resolved == "sana_sprint" else 6.2
    raw_prompt = payload.prompt.strip() or (
        str(shared_concept.get("visual_prompt", "")) if shared_concept else f"Cinematic dark scene for {archetype}"
    )
    orients = list(
        dict.fromkeys(
            "landscape" if SOCIAL_PLATFORMS[p].width >= SOCIAL_PLATFORMS[p].height else "portrait" for p in req_plats
        )
    )
    await queue.start_stage(job_id, stage_name="thumb_diffusers", progress_pct=65.0, vram_used_gb=est_vram)
    backdrops: dict[str, Image.Image] = {}
    clean_p = sanitize_diffusers_scene_prompt(raw_prompt)
    for orient in orients:
        dw, dh = (1024, 576) if orient == "landscape" else (576, 1024)
        async with vram.stage(f"diffusers_{resolved}", estimated_vram_gb=est_vram):
            backdrops[orient] = await asyncio.to_thread(
                thumb_mod._run_diffusers_thumbnail_sync,
                backend=resolved,
                prompt=clean_p,
                hf_home=settings.hf_home,
                width=dw,
                height=dh,
            )
    return backdrops, resolved, None
