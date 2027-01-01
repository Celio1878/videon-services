"""Pydantic v2 DTOs for Thumbnail Studio copy ideas and batch copy translation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.core.languages import LanguageCodeLiteral, LanguageHintLiteral

ThumbPlatformLit = Literal[
    "youtube",
    "shorts_reels",
    "linkedin_feed",
    "social_square",
    "instagram_portrait",
    "twitch_vod",
    "x_twitter",
]
ThumbStyleLit = Literal[
    "auto",
    "youtube_bold_impact",
    "linkedin_editorial",
    "twitch_neon_hud",
    "x_minimal_punch",
    "split_screen_collage",
    "magazine_cover",
    "dark_duotone_tech",
    "clean_photo_first",
]
ThumbThemeLit = Literal[
    "cinema_amber",
    "neon_gaming",
    "code_terminal",
    "warm_studio",
    "gym_grit",
    "react_pop",
    "stage_warm",
    "bench_crisp",
]
ThumbPosLit = Literal["auto", "bottom", "top", "center"]
ThumbAlignLit = Literal["auto", "left", "center", "right"]


class ThumbnailCopyPayload(BaseModel):
    headline: str = Field(default="", max_length=90)
    subheadline: str = Field(default="", max_length=120)
    badge: str = Field(default="", max_length=36)


class ThumbnailIdeasRequest(BaseModel):
    language: LanguageHintLiteral = "auto"
    ui_language: LanguageHintLiteral | None = None
    platform: ThumbPlatformLit = "youtube"
    style: ThumbStyleLit = "auto"
    user_prompt: str = Field(default="", max_length=400)
    asset_id: str | None = None
    frame_pct: float = Field(default=0.25, ge=0.0, le=0.95)
    count: int = Field(default=4, ge=2, le=5)


class ThumbnailIdeaItem(BaseModel):
    angle: str
    headline: str
    subheadline: str
    badge: str
    visual_prompt: str


class ThumbnailIdeasResponse(BaseModel):
    project_id: str
    resolved_language: str
    ideas: list[ThumbnailIdeaItem]


class ThumbnailTranslateCopyRequest(BaseModel):
    source_language: LanguageCodeLiteral
    target_languages: list[LanguageCodeLiteral] = Field(min_length=1, max_length=7)
    headline: str = Field(default="", max_length=90)
    subheadline: str = Field(default="", max_length=120)
    badge: str = Field(default="", max_length=36)


class ThumbnailTranslateCopyResponse(BaseModel):
    source_language: str
    translations: dict[str, ThumbnailCopyPayload]
