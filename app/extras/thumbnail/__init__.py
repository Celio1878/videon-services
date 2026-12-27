"""Modular multilingual thumbnail rendering, caching, and layout package."""

from app.extras.thumbnail.backdrops import (
    get_or_extract_cached_frame,
    load_cached_backdrop,
    resolve_cached_backdrop_path,
    sanitize_diffusers_scene_prompt,
    save_cached_backdrop,
)
from app.extras.thumbnail.compositor import composite_social_thumbnail_core
from app.extras.thumbnail.keyframes import ClipFrameSource, ScoredKeyframe, extract_multiclip_keyframes
from app.extras.thumbnail.layout_controls import ThumbnailLayoutOptions
from app.extras.thumbnail.localization import (
    LOCALIZED_THUMB_STRINGS,
    build_localized_export_thumbnail_copy,
    get_localized_thumb_strings,
    resolve_thumbnail_language,
)
from app.extras.thumbnail.primitives import enhance_video_frame
from app.extras.thumbnail.text_fit import fit_text_block, format_display_case, wrap_text_pixel_width

__all__ = [
    "LOCALIZED_THUMB_STRINGS",
    "ClipFrameSource",
    "ScoredKeyframe",
    "ThumbnailLayoutOptions",
    "build_localized_export_thumbnail_copy",
    "composite_social_thumbnail_core",
    "enhance_video_frame",
    "extract_multiclip_keyframes",
    "fit_text_block",
    "format_display_case",
    "get_localized_thumb_strings",
    "get_or_extract_cached_frame",
    "load_cached_backdrop",
    "resolve_cached_backdrop_path",
    "resolve_thumbnail_language",
    "sanitize_diffusers_scene_prompt",
    "save_cached_backdrop",
    "wrap_text_pixel_width",
]
