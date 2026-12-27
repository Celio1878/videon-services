"""Unified multilingual social thumbnail compositor dispatching all 8 styles."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PIL import Image

from app.core.languages import normalize_language_code
from app.extras.thumbnail.layout_controls import ThumbnailLayoutOptions
from app.extras.thumbnail.localization import get_localized_thumb_strings
from app.extras.thumbnail.render_ctx import StyleRenderContext
from app.extras.thumbnail.style_duotone import render_dark_duotone_tech
from app.extras.thumbnail.style_linkedin import render_linkedin_editorial
from app.extras.thumbnail.style_magazine import render_magazine_cover
from app.extras.thumbnail.style_minimal import render_x_minimal_punch
from app.extras.thumbnail.style_photo import render_clean_photo_first
from app.extras.thumbnail.style_split import render_split_screen_collage
from app.extras.thumbnail.style_twitch import render_twitch_neon_hud
from app.extras.thumbnail.style_youtube import render_youtube_bold_impact
from app.extras.thumbnail.text_fit import format_display_case

STYLE_RENDERERS: dict[str, Callable[[StyleRenderContext], Image.Image]] = {
    "youtube_bold_impact": render_youtube_bold_impact,
    "linkedin_editorial": render_linkedin_editorial,
    "twitch_neon_hud": render_twitch_neon_hud,
    "x_minimal_punch": render_x_minimal_punch,
    "split_screen_collage": render_split_screen_collage,
    "magazine_cover": render_magazine_cover,
    "dark_duotone_tech": render_dark_duotone_tech,
    "clean_photo_first": render_clean_photo_first,
}


def composite_social_thumbnail_core(
    base_img: Image.Image | None,
    *,
    headline: str,
    badge: str,
    subheadline: str = "",
    brand_handle: str = "",
    plat_spec: Any,
    style: str,
    theme: Any,
    secondary_img: Image.Image | None = None,
    enhance_frame: bool = True,
    overlay_text: bool = True,
    width: int | None = None,
    height: int | None = None,
    language: str = "en",
    layout: ThumbnailLayoutOptions | None = None,
) -> Image.Image:
    """Render any of 8 styles with pixel-fit multilingual typography & zero English leaks."""
    lang = normalize_language_code(language) if language and language != "auto" else "en"
    loc = get_localized_thumb_strings(lang)
    w = width or plat_spec.width
    h = height or plat_spec.height
    u = min(w, h) / 720.0
    ctx = StyleRenderContext(
        base_img=base_img,
        secondary_img=secondary_img,
        w=w,
        h=h,
        u=u,
        is_tall=h > w * 1.1,
        margin=int(round(44 * u)),
        theme=theme,
        plat_id=plat_spec.id,
        plat_aspect=plat_spec.aspect,
        headline=(headline or str(loc["fallback_headline"])).strip()[:68],
        subheadline=(subheadline or "").strip()[:88],
        badge=format_display_case((badge or plat_spec.label).strip()[:26], uppercase=True, language=lang),
        handle=(brand_handle or "").strip()[:32],
        loc=loc,
        enhance=enhance_frame,
        overlay_text=overlay_text,
        language=lang,
        layout=layout or ThumbnailLayoutOptions(),
    )
    renderer = STYLE_RENDERERS.get(style, render_clean_photo_first)
    return renderer(ctx)
