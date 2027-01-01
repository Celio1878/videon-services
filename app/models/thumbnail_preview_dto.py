"""Pydantic v2 DTOs for Thumbnail Studio backdrops, fast WebP preview, and set-primary."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.core.languages import LanguageHintLiteral
from app.models.thumbnail_dto import ThumbAlignLit, ThumbPlatformLit, ThumbPosLit, ThumbStyleLit, ThumbThemeLit


class ThumbnailBackdropRequest(BaseModel):
    backend: Literal["sana_sprint", "flux_schnell_nf4"] = "sana_sprint"
    prompt: str = Field(min_length=1, max_length=400)
    orientation: Literal["landscape", "portrait"] = "landscape"


class ThumbnailBackdropResponse(BaseModel):
    project_id: str
    backdrop_id: str
    url: str
    backend_used: str
    orientation: str
    fallback_reason: str | None = None


class ThumbnailPreviewRequest(BaseModel):
    platform: ThumbPlatformLit = "youtube"
    style: ThumbStyleLit = "auto"
    theme: ThumbThemeLit | None = None
    headline: str = Field(default="", max_length=90)
    subheadline: str = Field(default="", max_length=120)
    badge: str = Field(default="", max_length=36)
    brand_handle: str = Field(default="", max_length=40)
    language: LanguageHintLiteral = "auto"
    ui_language: LanguageHintLiteral | None = None
    asset_id: str | None = None
    frame_pct: float = Field(default=0.25, ge=0.0, le=0.95)
    secondary_asset_id: str | None = None
    secondary_frame_pct: float | None = Field(default=None, ge=0.0, le=0.95)
    backdrop_id: str | None = None
    enhance_frame: bool = True
    overlay_text: bool = True
    text_position: ThumbPosLit = "auto"
    text_align: ThumbAlignLit = "auto"
    scrim_strength: float = Field(default=1.0, ge=0.0, le=1.6)


class ThumbnailSetPrimaryResponse(BaseModel):
    project_id: str
    filename: str
    relpath: str
    url: str
