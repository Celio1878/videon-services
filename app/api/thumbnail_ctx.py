"""Project context loading helpers for VideOn Thumbnail Studio routes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from sqlmodel import Session, select

from app.core.languages import humanize_media_stem
from app.models.schema import CaptionCue, MediaAsset, OverlayElement, Project


@dataclass(frozen=True, slots=True)
class ThumbProjectCtx:
    project: Project
    video_assets: list[MediaAsset]
    primary_asset: MediaAsset | None
    cues: list[CaptionCue]
    cue_languages: list[str]
    transcript_snippet: str
    context_hints: str
    clip_labels: dict[str, str]


def load_thumbnail_project_context(engine: Any, project_id: str) -> ThumbProjectCtx:
    with Session(engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        video_assets = [a for a in assets if a.role != "bgm"]
        primary = next(
            (a for a in video_assets if a.role in ("main", "screen")), video_assets[0] if video_assets else None
        )
        cues = list(session.exec(select(CaptionCue).where(CaptionCue.project_id == project_id)).all())
        overlays = (
            list(
                session.exec(select(OverlayElement).where(OverlayElement.revision_id == proj.active_revision_id)).all()
            )
            if proj.active_revision_id
            else []
        )
        session.expunge_all()
    cue_langs = [c.language for c in cues if c.language]
    transcript = " ".join(c.text for c in cues[:8])
    ov_titles = [o.title for o in overlays[:6] if o.title]
    clip_labels = {a.id: humanize_media_stem(Path(a.source_path).stem) for a in video_assets}
    hints = " · ".join(ov_titles) if ov_titles else " · ".join(list(clip_labels.values())[:4])
    return ThumbProjectCtx(proj, video_assets, primary, cues, cue_langs, transcript, hints, clip_labels)


def resolve_asset_for_thumb(ctx: ThumbProjectCtx, asset_id: str | None) -> MediaAsset | None:
    if asset_id and asset_id != "all":
        match = next((a for a in ctx.video_assets if a.id == asset_id), None)
        if match is not None:
            return match
    return ctx.primary_asset
