"""Dynamic Multi-Platform Social Thumbnail Studio (7 platforms, 8 visual styles, Smart Keyframe Picker)."""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

from app.core.config import Settings, get_settings
from app.core.languages import contains_cjk, is_cjk_language, normalize_language_code
from app.extras.enhancers import extract_video_frame_for_thumbnail
from app.graphics.typography import load_multilingual_font, wrap_text_multilingual
from app.ingest.runner import MediaRunner
from app.jobs.vram import RTX3070VRAMStageManager
from app.llm.ollama import LLMProvider

ThumbnailBackendId = Literal["auto", "video_frame", "sana_sprint", "flux_schnell_nf4"]
ThumbnailThemeId = Literal[
    "cinema_amber",
    "neon_gaming",
    "code_terminal",
    "warm_studio",
    "gym_grit",
    "react_pop",
    "stage_warm",
    "bench_crisp",
]
ThumbnailPlatformId = Literal[
    "youtube",
    "shorts_reels",
    "linkedin_feed",
    "social_square",
    "instagram_portrait",
    "twitch_vod",
    "x_twitter",
]
ThumbnailStyleId = Literal[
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
ConcreteThumbnailStyleId = Literal[
    "youtube_bold_impact",
    "linkedin_editorial",
    "twitch_neon_hud",
    "x_minimal_punch",
    "split_screen_collage",
    "magazine_cover",
    "dark_duotone_tech",
    "clean_photo_first",
]
ThumbnailFormatId = Literal["png", "jpg", "webp"]
FontFamilyId = Literal["condensed", "sans", "serif", "mono"]


@dataclass(frozen=True, slots=True)
class ThumbnailTheme:
    id: ThumbnailThemeId
    label: str
    bg_start: tuple[int, int, int]
    bg_end: tuple[int, int, int]
    accent: tuple[int, int, int]
    text: tuple[int, int, int]
    muted: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class SocialPlatformSpec:
    id: ThumbnailPlatformId
    label: str
    aspect: str
    width: int
    height: int
    default_style: ConcreteThumbnailStyleId
    safe_zone_note: str


@dataclass(frozen=True, slots=True)
class ThumbnailStyleSpec:
    id: ConcreteThumbnailStyleId
    label: str
    description: str
    font_family: FontFamilyId


@dataclass(frozen=True, slots=True)
class KeyframeCandidate:
    id: str
    filename: str
    path: Path
    frame_pct: float
    timestamp_sec: float
    sharpness_score: float
    exposure_score: float
    combined_score: float
    label: str


@dataclass(frozen=True)
class ThumbnailGenerationResult:
    path: Path
    platform: ThumbnailPlatformId
    style_used: ConcreteThumbnailStyleId
    format: ThumbnailFormatId
    size_bytes: int
    backend_requested: str
    backend_used: str
    fallback_reason: str | None
    headline: str
    subheadline: str
    badge: str
    prompt_used: str
    frame_pct: float
    width: int
    height: int


THUMBNAIL_THEMES: dict[ThumbnailThemeId, ThumbnailTheme] = {
    "cinema_amber": ThumbnailTheme(
        "cinema_amber", "Cinema Amber", (14, 16, 26), (58, 36, 12), (245, 158, 11), (248, 250, 252), (252, 211, 77)
    ),
    "neon_gaming": ThumbnailTheme(
        "neon_gaming", "Neon Gaming", (18, 10, 24), (88, 16, 48), (244, 63, 94), (255, 241, 242), (253, 164, 175)
    ),
    "code_terminal": ThumbnailTheme(
        "code_terminal", "Code Terminal", (9, 14, 24), (17, 36, 62), (34, 211, 238), (240, 249, 255), (125, 211, 252)
    ),
    "warm_studio": ThumbnailTheme(
        "warm_studio", "Warm Studio", (20, 14, 14), (62, 39, 24), (56, 189, 248), (248, 250, 252), (186, 230, 253)
    ),
    "gym_grit": ThumbnailTheme(
        "gym_grit", "Gym Grit", (12, 12, 16), (68, 24, 10), (249, 115, 22), (255, 247, 237), (253, 186, 116)
    ),
    "react_pop": ThumbnailTheme(
        "react_pop", "React Pop", (16, 10, 28), (58, 20, 86), (236, 72, 153), (253, 242, 248), (249, 168, 212)
    ),
    "stage_warm": ThumbnailTheme(
        "stage_warm", "Stage Warm", (22, 14, 10), (74, 38, 12), (234, 179, 8), (254, 252, 232), (253, 224, 71)
    ),
    "bench_crisp": ThumbnailTheme(
        "bench_crisp", "Bench Crisp", (10, 18, 24), (20, 48, 56), (45, 212, 191), (240, 253, 250), (153, 246, 228)
    ),
}

SOCIAL_PLATFORMS: dict[ThumbnailPlatformId, SocialPlatformSpec] = {
    "youtube": SocialPlatformSpec(
        "youtube", "YouTube", "16:9", 1280, 720, "youtube_bold_impact", "Keep bottom-right clear for duration badge"
    ),
    "shorts_reels": SocialPlatformSpec(
        "shorts_reels", "Shorts / Reels / TikTok", "9:16", 1080, 1920, "magazine_cover", "Center-safe vertical band"
    ),
    "linkedin_feed": SocialPlatformSpec(
        "linkedin_feed",
        "LinkedIn Feed",
        "1.91:1",
        1200,
        627,
        "linkedin_editorial",
        "Clean left-to-right editorial card",
    ),
    "social_square": SocialPlatformSpec(
        "social_square", "LinkedIn / IG Square", "1:1", 1080, 1080, "x_minimal_punch", "Balanced square feed framing"
    ),
    "instagram_portrait": SocialPlatformSpec(
        "instagram_portrait", "Instagram Portrait", "4:5", 1080, 1350, "magazine_cover", "Editorial 4:5 vertical feed"
    ),
    "twitch_vod": SocialPlatformSpec(
        "twitch_vod", "Twitch VOD / Banner", "16:9", 1920, 1080, "twitch_neon_hud", "Broadcast HUD & live corner tags"
    ),
    "x_twitter": SocialPlatformSpec(
        "x_twitter", "X / Twitter Card", "16:9", 1600, 900, "x_minimal_punch", "High-contrast crisp card margins"
    ),
}

THUMBNAIL_STYLES: dict[ConcreteThumbnailStyleId, ThumbnailStyleSpec] = {
    "youtube_bold_impact": ThumbnailStyleSpec(
        "youtube_bold_impact",
        "YouTube Bold Impact",
        "High-CTR condensed headline with stroke, diagonal accent stripe & duration-safe layout.",
        "condensed",
    ),
    "linkedin_editorial": ThumbnailStyleSpec(
        "linkedin_editorial",
        "LinkedIn Editorial",
        "Asymmetric split card with clean typography, divider hairline & author handle.",
        "sans",
    ),
    "twitch_neon_hud": ThumbnailStyleSpec(
        "twitch_neon_hud",
        "Twitch Neon HUD",
        "Broadcast HUD corner brackets, scanline grid, live/VOD pill & mono metadata bar.",
        "mono",
    ),
    "x_minimal_punch": ThumbnailStyleSpec(
        "x_minimal_punch",
        "X Minimal Punch",
        "Airy vignette card with floating category chip, bold punchline & crisp handle.",
        "sans",
    ),
    "split_screen_collage": ThumbnailStyleSpec(
        "split_screen_collage",
        "Split-Screen Collage",
        "Dual-frame angled divider comparison with central impact badge & lower banner.",
        "condensed",
    ),
    "magazine_cover": ThumbnailStyleSpec(
        "magazine_cover",
        "Magazine Cover",
        "Editorial masthead, hero graded frame, serif display headline & pull-quote subhead.",
        "serif",
    ),
    "dark_duotone_tech": ThumbnailStyleSpec(
        "dark_duotone_tech",
        "Dark Duotone Tech",
        "Theme duotone photo grade, technical dot-grid overlay & frosted title block.",
        "mono",
    ),
    "clean_photo_first": ThumbnailStyleSpec(
        "clean_photo_first",
        "Clean Photo-First",
        "Minimalist cinematic grade keeping the video frame front and center.",
        "sans",
    ),
}

DEFAULT_THEME_BY_ARCHETYPE: dict[str, ThumbnailThemeId] = {
    "gaming": "neon_gaming",
    "code-screen": "code_terminal",
    "talking-head": "warm_studio",
    "idea-pitch": "cinema_amber",
    "gym-workout": "gym_grit",
    "react": "react_pop",
    "music": "stage_warm",
    "maintenance": "bench_crisp",
}

DEFAULT_STYLE_BY_ARCHETYPE: dict[str, ConcreteThumbnailStyleId] = {
    "gaming": "twitch_neon_hud",
    "code-screen": "dark_duotone_tech",
    "talking-head": "linkedin_editorial",
    "idea-pitch": "magazine_cover",
    "gym-workout": "youtube_bold_impact",
    "react": "split_screen_collage",
    "music": "magazine_cover",
    "maintenance": "dark_duotone_tech",
}

DIFFUSERS_THUMBNAIL_MODELS: dict[str, dict[str, str]] = {
    "sana_sprint": {
        "repo_id": "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        "license": "Apache-2.0",
        "label": "Sana Sprint 0.6B (Fast 2-Step, ~3.5 GB VRAM)",
        "vram_gb": "3.5",
    },
    "flux_schnell_nf4": {
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "license": "Apache-2.0",
        "label": "FLUX.1-schnell 4-bit NF4 (High Quality 4-Step, ~6.2 GB VRAM)",
        "vram_gb": "6.2",
    },
}


_FONT_CANDIDATES: dict[tuple[FontFamilyId, bool], list[str]] = {
    ("condensed", True): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    ("condensed", False): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Regular.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    ("sans", True): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
    ],
    ("sans", False): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
    ],
    ("serif", True): [
        "/usr/share/fonts/opentype/urw-base35/P052-Bold.otf",
        "/usr/share/fonts/opentype/urw-base35/C059-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    ("serif", False): [
        "/usr/share/fonts/opentype/urw-base35/P052-Roman.otf",
        "/usr/share/fonts/opentype/urw-base35/C059-Roman.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    ("mono", True): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Bold.otf",
    ],
    ("mono", False): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Regular.otf",
    ],
}


_ACTIVE_THUMB_LANG = "en"
_ACTIVE_THUMB_TEXT = ""


def _load_style_font(
    family: FontFamilyId,
    size: int,
    *,
    bold: bool = True,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return load_multilingual_font(
        family,
        size,
        bold=bold,
        text=_ACTIVE_THUMB_TEXT,
        language=_ACTIVE_THUMB_LANG,
    )


def _load_font(size: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return _load_style_font("sans", size, bold=bold)


def _wrap_headline(text: str, max_chars: int = 24, max_lines: int = 3) -> list[str]:
    return wrap_text_multilingual(text, max_units=max_chars, max_lines=max_lines)


def _render_gradient_backdrop(
    width: int,
    height: int,
    theme: ThumbnailTheme,
    *,
    diagonal: bool = False,
) -> Image.Image:
    r1, g1, b1 = theme.bg_start
    r2, g2, b2 = theme.bg_end
    if diagonal:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        t = (xx / max(1, width - 1) * 0.55 + yy / max(1, height - 1) * 0.45).clip(0.0, 1.0)
    else:
        t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        t = np.broadcast_to(t, (height, width))
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = (r1 + (r2 - r1) * t).astype(np.uint8)
    arr[:, :, 1] = (g1 + (g2 - g1) * t).astype(np.uint8)
    arr[:, :, 2] = (b1 + (b2 - b1) * t).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _apply_vignette(img: Image.Image, strength: float = 0.35) -> Image.Image:
    if strength <= 0.0:
        return img
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / max(1.0, w * 0.55)
    ny = (yy - h * 0.5) / max(1.0, h * 0.55)
    dist = np.sqrt(nx * nx + ny * ny).clip(0.0, 1.4)
    mask = (1.0 - strength * np.clip((dist - 0.35) / 1.05, 0.0, 1.0) ** 1.6).clip(0.25, 1.0)
    arr = np.asarray(img, dtype=np.float32) * mask[:, :, None]
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="RGB")


def enhance_video_frame(
    img: Image.Image,
    *,
    contrast: float = 1.12,
    color: float = 1.14,
    sharpness: float = 1.25,
    vignette: float = 0.32,
) -> Image.Image:
    """Apply studio photo-grading (autocontrast, clarity, color pop, subtle vignette) to raw video frames."""
    graded = ImageOps.autocontrast(img.convert("RGB"), cutoff=1)
    graded = ImageEnhance.Contrast(graded).enhance(contrast)
    graded = ImageEnhance.Color(graded).enhance(color)
    graded = ImageEnhance.Sharpness(graded).enhance(sharpness)
    return _apply_vignette(graded, strength=vignette)


def _apply_duotone(img: Image.Image, dark: tuple[int, int, int], light: tuple[int, int, int]) -> Image.Image:
    gray = np.asarray(ImageOps.autocontrast(img.convert("L"), cutoff=1), dtype=np.float32) / 255.0
    # Slight S-curve for punchy tech contrast
    t = (gray * gray * (3.0 - 2.0 * gray)).clip(0.0, 1.0)
    d = np.array(dark, dtype=np.float32)
    lt = np.array(light, dtype=np.float32)
    out = d[None, None, :] + (lt - d)[None, None, :] * t[:, :, None]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")


def _draw_linear_scrim(
    base_rgba: Image.Image,
    *,
    start_ratio: float,
    max_alpha: int = 230,
    direction: Literal["bottom", "left"] = "bottom",
    color: tuple[int, int, int] = (6, 8, 14),
) -> Image.Image:
    w, h = base_rgba.size
    scrim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if direction == "bottom":
        sy = int(h * start_ratio)
        grad = np.zeros((h, w, 4), dtype=np.uint8)
        span = max(1, h - sy)
        ys = np.arange(sy, h, dtype=np.float32)
        alphas = (max_alpha * ((ys - sy) / span) ** 1.15).clip(0, 255).astype(np.uint8)
        grad[sy:, :, 0] = color[0]
        grad[sy:, :, 1] = color[1]
        grad[sy:, :, 2] = color[2]
        grad[sy:, :, 3] = alphas[:, None]
        scrim = Image.fromarray(grad, mode="RGBA")
    else:
        sx = int(w * start_ratio)
        grad = np.zeros((h, w, 4), dtype=np.uint8)
        span = max(1, sx)
        xs = np.arange(0, sx, dtype=np.float32)
        alphas = (max_alpha * (1.0 - xs / span) ** 1.2).clip(0, 255).astype(np.uint8)
        grad[:, :sx, 0] = color[0]
        grad[:, :sx, 1] = color[1]
        grad[:, :sx, 2] = color[2]
        grad[:, :sx, 3] = alphas[None, :]
        scrim = Image.fromarray(grad, mode="RGBA")
    return Image.alpha_composite(base_rgba, scrim)


def _draw_dot_grid(
    rgba: Image.Image,
    accent: tuple[int, int, int],
    *,
    spacing: int = 34,
    alpha: int = 34,
) -> Image.Image:
    w, h = rgba.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for y in range(spacing // 2, h, spacing):
        for x in range(spacing // 2, w, spacing):
            d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(*accent, alpha))
    return Image.alpha_composite(rgba, layer)


def _draw_scanlines(rgba: Image.Image, *, step: int = 6, alpha: int = 24) -> Image.Image:
    w, h = rgba.size
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[::step, :, 3] = alpha
    return Image.alpha_composite(rgba, Image.fromarray(arr, mode="RGBA"))


def _draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    color: tuple[int, int, int],
    *,
    margin: int,
    arm: int,
    thickness: int,
) -> None:
    c = (*color, 240)
    # Top-left
    draw.rectangle([margin, margin, margin + arm, margin + thickness], fill=c)
    draw.rectangle([margin, margin, margin + thickness, margin + arm], fill=c)
    # Top-right
    draw.rectangle([w - margin - arm, margin, w - margin, margin + thickness], fill=c)
    draw.rectangle([w - margin - thickness, margin, w - margin, margin + arm], fill=c)
    # Bottom-left
    draw.rectangle([margin, h - margin - thickness, margin + arm, h - margin], fill=c)
    draw.rectangle([margin, h - margin - arm, margin + thickness, h - margin], fill=c)
    # Bottom-right
    draw.rectangle([w - margin - arm, h - margin - thickness, w - margin, h - margin], fill=c)
    draw.rectangle([w - margin - thickness, h - margin - arm, w - margin, h - margin], fill=c)


def _draw_pill_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    bg_rgba: tuple[int, int, int, int],
    fg_rgba: tuple[int, int, int, int],
    pad_x: int = 18,
    pad_y: int = 10,
    radius: int = 10,
    dot_color: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    dot_extra = int(th * 0.9) if dot_color is not None else 0
    pw = tw + pad_x * 2 + dot_extra
    ph = th + pad_y * 2
    draw.rounded_rectangle([x, y, x + pw, y + ph], radius=radius, fill=bg_rgba)
    tx = x + pad_x
    if dot_color is not None:
        r = max(4, int(th * 0.28))
        cx = tx + r
        cy = y + ph // 2
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=dot_color)
        tx += dot_extra
    draw.text((tx, y + pad_y - bbox[1]), text, fill=fg_rgba, font=font)
    return int(pw), int(ph)


def _fit_photo(
    img: Image.Image | None,
    width: int,
    height: int,
    theme: ThumbnailTheme,
    *,
    enhance: bool,
) -> Image.Image:
    if img is None:
        return _render_gradient_backdrop(width, height, theme, diagonal=True)
    fitted = ImageOps.fit(img.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
    return enhance_video_frame(fitted) if enhance else fitted


def resolve_concrete_style(
    requested: ThumbnailStyleId,
    *,
    platform: ThumbnailPlatformId,
    archetype: str,
) -> ConcreteThumbnailStyleId:
    if requested != "auto":
        return requested
    spec = SOCIAL_PLATFORMS.get(platform)
    if spec is not None and platform != "youtube":
        return spec.default_style
    return DEFAULT_STYLE_BY_ARCHETYPE.get(archetype, spec.default_style if spec else "youtube_bold_impact")


def composite_social_thumbnail(
    base_img: Image.Image | None,
    *,
    headline: str,
    badge: str,
    subheadline: str = "",
    brand_handle: str = "",
    platform: ThumbnailPlatformId = "youtube",
    style: ConcreteThumbnailStyleId = "youtube_bold_impact",
    theme_id: ThumbnailThemeId = "cinema_amber",
    secondary_img: Image.Image | None = None,
    enhance_frame: bool = True,
    overlay_text: bool = True,
    width: int | None = None,
    height: int | None = None,
    language: str = "en",
) -> Image.Image:
    """Render any of 8 distinct social thumbnail styles across 7 platform aspect ratios with CJK support."""
    global _ACTIVE_THUMB_LANG, _ACTIVE_THUMB_TEXT
    _ACTIVE_THUMB_LANG = normalize_language_code(language) if language and language != "auto" else "en"
    _ACTIVE_THUMB_TEXT = f"{headline} {subheadline} {badge} {brand_handle}"
    is_cjk_copy = is_cjk_language(_ACTIVE_THUMB_LANG) or contains_cjk(_ACTIVE_THUMB_TEXT)
    plat = SOCIAL_PLATFORMS.get(platform, SOCIAL_PLATFORMS["youtube"])
    w = width or plat.width
    h = height or plat.height
    min_dim = min(w, h)
    u = min_dim / 720.0  # Proportional layout scale factor across 16:9, 1.91:1, 1:1, 4:5, 9:16
    is_tall = h > w * 1.1
    theme = THUMBNAIL_THEMES.get(theme_id, THUMBNAIL_THEMES["cinema_amber"])

    clean_headline = (headline or "VideOn Studio").strip()[:68]
    display_headline = clean_headline if is_cjk_copy else clean_headline.upper()
    clean_badge = (badge or plat.label).strip()[:26]
    if not is_cjk_copy:
        clean_badge = clean_badge.upper()
    clean_sub = (subheadline or "").strip()[:88]
    clean_handle = (brand_handle or "").strip()[:32]
    margin = int(round(44 * u))
    _ = display_headline

    # --- Style 1: YouTube Bold Impact ---
    if style == "youtube_bold_impact":
        photo = _fit_photo(base_img, w, h, theme, enhance=enhance_frame)
        rgba = photo.convert("RGBA")
        if overlay_text:
            rgba = _draw_linear_scrim(rgba, start_ratio=0.72, max_alpha=215, direction="left")
            rgba = _draw_linear_scrim(rgba, start_ratio=0.45, max_alpha=225, direction="bottom")
            # Subtle translucent diagonal energy slash composited on its own RGBA layer
            slash_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            slash_draw = ImageDraw.Draw(slash_layer)
            slash_w = max(8, int(14 * u))
            slash_draw.polygon(
                [(0, h), (int(w * 0.14), h), (int(w * 0.24), 0), (int(w * 0.24) - slash_w, 0)],
                fill=(*theme.accent, 42),
            )
            rgba = Image.alpha_composite(rgba, slash_layer)
            draw = ImageDraw.Draw(rgba)
            # Top accent bar
            draw.rectangle([0, 0, w, max(6, int(10 * u))], fill=(*theme.accent, 255))
            badge_font = _load_style_font("condensed", int(24 * u), bold=True)
            _draw_pill_badge(
                draw,
                margin,
                margin,
                clean_badge,
                badge_font,
                bg_rgba=(*theme.accent, 255),
                fg_rgba=(10, 12, 20, 255),
                pad_x=int(20 * u),
                pad_y=int(10 * u),
                radius=int(10 * u),
            )
            title_size = int((76 if not is_tall else 64) * u)
            title_font = _load_style_font("condensed", title_size, bold=True)
            max_chars = 16 if is_tall else 18
            lines = _wrap_headline(clean_headline.upper(), max_chars=max_chars, max_lines=3 if is_tall else 2)
            line_h = int(title_size * 1.08)
            safe_bottom = int(96 * u if not is_tall else 180 * u)
            y_pos = h - safe_bottom - line_h * len(lines) - (int(42 * u) if clean_sub else 0)
            stroke_w = max(2, int(5 * u))
            for line in lines:
                draw.text((margin + int(5 * u), y_pos + int(5 * u)), line, fill=(0, 0, 0, 220), font=title_font)
                draw.text(
                    (margin, y_pos),
                    line,
                    fill=(*theme.text, 255),
                    font=title_font,
                    stroke_width=stroke_w,
                    stroke_fill=(8, 10, 16, 255),
                )
                y_pos += line_h
            meta_line = "  ·  ".join(x for x in (clean_sub, clean_handle) if x)
            if meta_line:
                sub_font = _load_style_font("sans", int(23 * u), bold=True)
                draw.text((margin, y_pos + int(10 * u)), meta_line[:58], fill=(*theme.muted, 255), font=sub_font)
        return rgba.convert("RGB")

    # --- Style 2: LinkedIn Editorial ---
    if style == "linkedin_editorial":
        canvas = _render_gradient_backdrop(w, h, theme, diagonal=True).convert("RGBA")
        if is_tall:
            photo_h = int(h * 0.56)
            photo = _fit_photo(base_img, w, photo_h, theme, enhance=enhance_frame)
            canvas.paste(photo, (0, 0))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([0, photo_h, w, photo_h + max(4, int(6 * u))], fill=(*theme.accent, 255))
            panel_x, panel_y, panel_w = margin, photo_h + int(42 * u), w - margin * 2
        else:
            split_x = int(w * 0.48)
            photo = _fit_photo(base_img, w - split_x, h, theme, enhance=enhance_frame)
            canvas.paste(photo, (split_x, 0))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([split_x - max(4, int(5 * u)), 0, split_x, h], fill=(*theme.accent, 255))
            panel_x, panel_y, panel_w = margin, margin, split_x - margin * 2

        if overlay_text:
            # Subtle left accent rule
            draw.rectangle(
                [panel_x, panel_y, panel_x + int(56 * u), panel_y + max(4, int(6 * u))],
                fill=(*theme.accent, 255),
            )
            kicker_font = _load_style_font("sans", int(19 * u), bold=True)
            draw.text((panel_x, panel_y + int(18 * u)), clean_badge, fill=(*theme.accent, 255), font=kicker_font)

            title_size = int((50 if not is_tall else 56) * u)
            title_font = _load_style_font("sans", title_size, bold=True)
            max_chars = max(12, int(panel_w / max(10.0, title_size * 0.58)))
            lines = _wrap_headline(clean_headline, max_chars=max_chars, max_lines=3)
            ty = panel_y + int(56 * u)
            for line in lines:
                draw.text((panel_x, ty), line, fill=(*theme.text, 255), font=title_font)
                ty += int(title_size * 1.18)

            if clean_sub:
                sub_size = int(22 * u)
                sub_font = _load_style_font("sans", sub_size, bold=False)
                sub_lines = _wrap_headline(
                    clean_sub,
                    max_chars=max(18, int(panel_w / max(8.0, sub_size * 0.54))),
                    max_lines=2,
                )
                sy = ty + int(18 * u)
                for sl in sub_lines:
                    draw.text((panel_x, sy), sl, fill=(203, 213, 225, 255), font=sub_font)
                    sy += int(sub_size * 1.32)

            footer_y = h - margin - int(28 * u)
            # Subtle divider rule
            foot_bg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(foot_bg).rectangle(
                [panel_x, footer_y - int(14 * u), panel_x + panel_w, footer_y - int(12 * u)],
                fill=(71, 85, 105, 190),
            )
            canvas = Image.alpha_composite(canvas, foot_bg)
            draw = ImageDraw.Draw(canvas)
            foot_font = _load_style_font("mono", int(18 * u), bold=True)
            foot_text = clean_handle or "VIDEON STUDIO"
            draw.text((panel_x, footer_y), foot_text, fill=(*theme.muted, 255), font=foot_font)
        return canvas.convert("RGB")

    # --- Style 3: Twitch Neon HUD ---
    if style == "twitch_neon_hud":
        photo = _fit_photo(base_img, w, h, theme, enhance=enhance_frame)
        rgba = photo.convert("RGBA")
        rgba = _draw_scanlines(rgba, step=max(4, int(5 * u)), alpha=26)
        if overlay_text:
            rgba = _draw_linear_scrim(rgba, start_ratio=0.38, max_alpha=225, direction="bottom", color=(10, 8, 20))
            draw = ImageDraw.Draw(rgba)
            _draw_corner_brackets(
                draw, w, h, theme.accent, margin=int(24 * u), arm=int(64 * u), thickness=max(3, int(6 * u))
            )
            badge_font = _load_style_font("mono", int(22 * u), bold=True)
            _draw_pill_badge(
                draw,
                margin,
                margin,
                clean_badge,
                badge_font,
                bg_rgba=(14, 10, 28, 230),
                fg_rgba=(*theme.text, 255),
                pad_x=int(18 * u),
                pad_y=int(10 * u),
                radius=int(8 * u),
                dot_color=(244, 63, 94, 255),
            )
            # Skewed neon accent bar above headline
            title_size = int(66 * u)
            title_font = _load_style_font("condensed", title_size, bold=True)
            lines = _wrap_headline(clean_headline.upper(), max_chars=18 if is_tall else 22, max_lines=2)
            bar_y = h - int(112 * u) - int(title_size * 1.1) * len(lines)
            draw.polygon(
                [
                    (margin, bar_y),
                    (margin + int(160 * u), bar_y),
                    (margin + int(146 * u), bar_y + max(6, int(10 * u))),
                    (margin, bar_y + max(6, int(10 * u))),
                ],
                fill=(*theme.accent, 255),
            )
            ty = bar_y + int(18 * u)
            for line in lines:
                draw.text((margin + int(4 * u), ty + int(4 * u)), line, fill=(*theme.accent, 140), font=title_font)
                draw.text((margin, ty), line, fill=(*theme.text, 255), font=title_font)
                ty += int(title_size * 1.1)

            mono_font = _load_style_font("mono", int(19 * u), bold=True)
            hud_text = " // ".join(x for x in (clean_sub or plat.aspect, clean_handle or "VOD 60FPS") if x)
            draw.rectangle([margin, h - int(74 * u), w - margin, h - int(72 * u)], fill=(*theme.accent, 160))
            draw.text((margin, h - int(60 * u)), hud_text[:64], fill=(*theme.muted, 255), font=mono_font)
        return rgba.convert("RGB")

    # --- Style 4: X / Twitter Minimal Punch ---
    if style == "x_minimal_punch":
        photo = _fit_photo(base_img, w, h, theme, enhance=enhance_frame)
        rgba = _apply_vignette(photo, strength=0.45).convert("RGBA")
        if overlay_text:
            rgba = _draw_linear_scrim(rgba, start_ratio=0.35, max_alpha=215, direction="bottom", color=(8, 10, 15))
            draw = ImageDraw.Draw(rgba)
            pad = int(56 * u)
            # Crisp thin inner border
            draw.rounded_rectangle(
                [int(22 * u), int(22 * u), w - int(22 * u), h - int(22 * u)],
                radius=int(20 * u),
                outline=(255, 255, 255, 48),
                width=max(1, int(2 * u)),
            )
            chip_font = _load_style_font("sans", int(19 * u), bold=True)
            _draw_pill_badge(
                draw,
                pad,
                pad,
                clean_badge,
                chip_font,
                bg_rgba=(15, 23, 42, 200),
                fg_rgba=(*theme.accent, 255),
                pad_x=int(18 * u),
                pad_y=int(9 * u),
                radius=int(24 * u),
            )
            title_size = int(60 * u)
            title_font = _load_style_font("sans", title_size, bold=True)
            lines = _wrap_headline(clean_headline, max_chars=18 if is_tall else 22, max_lines=3)
            ty = h - pad - int(title_size * 1.16) * len(lines) - int(52 * u)
            for line in lines:
                draw.text((pad, ty), line, fill=(255, 255, 255, 255), font=title_font)
                ty += int(title_size * 1.16)

            draw.rectangle([pad, ty + int(8 * u), pad + int(72 * u), ty + int(12 * u)], fill=(*theme.accent, 255))
            foot_font = _load_style_font("sans", int(22 * u), bold=False)
            foot_txt = "  ·  ".join(x for x in (clean_sub, clean_handle) if x)
            if foot_txt:
                draw.text((pad, ty + int(22 * u)), foot_txt[:60], fill=(203, 213, 225, 255), font=foot_font)
        return rgba.convert("RGB")

    # --- Style 5: Split-Screen Collage ---
    if style == "split_screen_collage":
        canvas = Image.new("RGB", (w, h), theme.bg_start)
        if secondary_img is None and base_img is not None:
            # Generate a dynamic close-up secondary frame when only 1 frame is available
            bw, bh = base_img.size
            crop_box = (int(bw * 0.14), int(bh * 0.08), int(bw * 0.86), int(bh * 0.82))
            sec_source: Image.Image | None = base_img.crop(crop_box)
        else:
            sec_source = secondary_img

        if is_tall:
            half_h = h // 2
            top_p = _fit_photo(base_img, w, half_h, theme, enhance=enhance_frame)
            bot_p = _fit_photo(sec_source, w, h - half_h, theme, enhance=enhance_frame)
            canvas.paste(top_p, (0, 0))
            canvas.paste(bot_p, (0, half_h))
            rgba = canvas.convert("RGBA")
            draw = ImageDraw.Draw(rgba)
            div_t = max(6, int(10 * u))
            draw.rectangle([0, half_h - div_t // 2, w, half_h + div_t // 2], fill=(*theme.accent, 255))
            badge_font = _load_style_font("condensed", int(26 * u), bold=True)
            bw_est = max(140, len(clean_badge) * int(15 * u) + int(42 * u))
            _draw_pill_badge(
                draw,
                (w - bw_est) // 2,
                half_h - int(26 * u),
                clean_badge,
                badge_font,
                bg_rgba=(*theme.accent, 255),
                fg_rgba=(10, 12, 20, 255),
                pad_x=int(20 * u),
                pad_y=int(10 * u),
                radius=int(24 * u),
            )
        else:
            half_w = w // 2
            left_p = _fit_photo(base_img, half_w, h, theme, enhance=enhance_frame)
            right_p = _fit_photo(sec_source, w - half_w, h, theme, enhance=enhance_frame)
            canvas.paste(left_p, (0, 0))
            canvas.paste(right_p, (half_w, 0))
            rgba = canvas.convert("RGBA")
            draw = ImageDraw.Draw(rgba)
            slant = int(38 * u)
            div_t = max(6, int(10 * u))
            draw.polygon(
                [
                    (half_w + slant - div_t // 2, 0),
                    (half_w + slant + div_t // 2, 0),
                    (half_w - slant + div_t // 2, h),
                    (half_w - slant - div_t // 2, h),
                ],
                fill=(*theme.accent, 255),
            )
            badge_font = _load_style_font("condensed", int(25 * u), bold=True)
            _draw_pill_badge(
                draw,
                half_w - int(110 * u),
                margin,
                clean_badge,
                badge_font,
                bg_rgba=(*theme.accent, 255),
                fg_rgba=(10, 12, 20, 255),
                pad_x=int(20 * u),
                pad_y=int(10 * u),
                radius=int(22 * u),
            )

        if overlay_text:
            rgba = _draw_linear_scrim(rgba, start_ratio=0.58, max_alpha=235, direction="bottom")
            draw = ImageDraw.Draw(rgba)
            title_size = int(62 * u)
            title_font = _load_style_font("condensed", title_size, bold=True)
            lines = _wrap_headline(clean_headline.upper(), max_chars=22 if not is_tall else 16, max_lines=2)
            ty = h - margin - int(title_size * 1.1) * len(lines) - (int(34 * u) if clean_sub else 0)
            for line in lines:
                draw.text(
                    (margin, ty),
                    line,
                    fill=(*theme.text, 255),
                    font=title_font,
                    stroke_width=max(2, int(4 * u)),
                    stroke_fill=(8, 10, 16, 255),
                )
                ty += int(title_size * 1.1)
            if clean_sub or clean_handle:
                sub_font = _load_style_font("sans", int(21 * u), bold=True)
                draw.text(
                    (margin, ty + int(6 * u)),
                    "  ·  ".join(x for x in (clean_sub, clean_handle) if x)[:64],
                    fill=(*theme.muted, 255),
                    font=sub_font,
                )
        return rgba.convert("RGB")

    # --- Style 6: Magazine Cover ---
    if style == "magazine_cover":
        photo = _fit_photo(base_img, w, h, theme, enhance=enhance_frame)
        rgba = photo.convert("RGBA")
        if overlay_text:
            rgba = _draw_linear_scrim(rgba, start_ratio=0.45, max_alpha=235, direction="bottom", color=(10, 9, 12))
            draw = ImageDraw.Draw(rgba)
            # Top editorial masthead band
            mast_h = int(112 * u if is_tall else 84 * u)
            draw.rectangle([0, 0, w, mast_h], fill=(10, 10, 14, 215))
            draw.rectangle([0, mast_h, w, mast_h + max(2, int(3 * u))], fill=(*theme.accent, 255))
            mast_font = _load_style_font("serif", int(46 * u if is_tall else 36 * u), bold=True)
            draw.text((margin, int(22 * u)), clean_handle.upper() or "VIDEON", fill=(*theme.text, 255), font=mast_font)
            issue_font = _load_style_font("mono", int(18 * u), bold=True)
            issue_bbox = draw.textbbox((0, 0), clean_badge, font=issue_font)
            draw.text(
                (w - margin - (issue_bbox[2] - issue_bbox[0]), int(36 * u)),
                clean_badge,
                fill=(*theme.accent, 255),
                font=issue_font,
            )

            # Frame outline
            draw.rectangle(
                [int(16 * u), int(16 * u), w - int(16 * u), h - int(16 * u)],
                outline=(255, 255, 255, 70),
                width=max(1, int(2 * u)),
            )

            title_size = int(66 * u if is_tall else 56 * u)
            title_font = _load_style_font("serif", title_size, bold=True)
            lines = _wrap_headline(clean_headline, max_chars=15 if is_tall else 22, max_lines=3)
            ty = h - margin - int(title_size * 1.12) * len(lines) - int(58 * u)
            for line in lines:
                draw.text((margin, ty), line, fill=(255, 255, 255, 255), font=title_font)
                ty += int(title_size * 1.12)

            if clean_sub:
                sub_font = _load_style_font("serif", int(24 * u), bold=False)
                draw.rectangle(
                    [margin, ty + int(10 * u), margin + int(5 * u), ty + int(42 * u)],
                    fill=(*theme.accent, 255),
                )
                draw.text(
                    (margin + int(18 * u), ty + int(12 * u)),
                    clean_sub[:54],
                    fill=(*theme.muted, 255),
                    font=sub_font,
                )
        return rgba.convert("RGB")

    # --- Style 7: Dark Duotone Tech ---
    if style == "dark_duotone_tech":
        raw_p = _fit_photo(base_img, w, h, theme, enhance=False)
        duotone = _apply_duotone(raw_p, theme.bg_start, theme.accent)
        rgba = duotone.convert("RGBA")
        rgba = _draw_dot_grid(rgba, theme.text, spacing=max(24, int(36 * u)), alpha=28)
        if overlay_text:
            rgba = _draw_linear_scrim(rgba, start_ratio=0.35, max_alpha=210, direction="bottom", color=(6, 10, 18))
            draw = ImageDraw.Draw(rgba)
            card_pad = int(34 * u)
            title_size = int(54 * u)
            title_font = _load_style_font("mono", title_size, bold=True)
            lines = _wrap_headline(clean_headline, max_chars=16 if is_tall else 20, max_lines=3)
            card_h = int(title_size * 1.2) * len(lines) + int(130 * u)
            card_y = h - margin - card_h
            draw.rounded_rectangle(
                [margin, card_y, w - margin, h - margin],
                radius=int(18 * u),
                fill=(8, 12, 22, 215),
                outline=(*theme.accent, 180),
                width=max(2, int(3 * u)),
            )
            kicker_font = _load_style_font("mono", int(20 * u), bold=True)
            draw.text(
                (margin + card_pad, card_y + int(24 * u)),
                f"> {clean_badge}",
                fill=(*theme.accent, 255),
                font=kicker_font,
            )
            ty = card_y + int(62 * u)
            for line in lines:
                draw.text((margin + card_pad, ty), line, fill=(*theme.text, 255), font=title_font)
                ty += int(title_size * 1.2)
            foot_font = _load_style_font("mono", int(19 * u), bold=False)
            foot_txt = "  |  ".join(x for x in (clean_sub, clean_handle or "LOCAL AI") if x)
            draw.text(
                (margin + card_pad, h - margin - int(40 * u)),
                foot_txt[:60],
                fill=(*theme.muted, 255),
                font=foot_font,
            )
        return rgba.convert("RGB")

    # --- Style 8: Clean Photo-First ---
    photo = _fit_photo(base_img, w, h, theme, enhance=enhance_frame)
    rgba = photo.convert("RGBA")
    if overlay_text:
        rgba = _draw_linear_scrim(rgba, start_ratio=0.62, max_alpha=185, direction="bottom")
        draw = ImageDraw.Draw(rgba)
        if clean_badge:
            badge_font = _load_style_font("sans", int(18 * u), bold=True)
            _draw_pill_badge(
                draw,
                margin,
                margin,
                clean_badge,
                badge_font,
                bg_rgba=(8, 10, 16, 155),
                fg_rgba=(255, 255, 255, 235),
                pad_x=int(16 * u),
                pad_y=int(8 * u),
                radius=int(20 * u),
            )
        title_size = int(46 * u)
        title_font = _load_style_font("sans", title_size, bold=True)
        lines = _wrap_headline(clean_headline, max_chars=22 if is_tall else 28, max_lines=2)
        ty = h - margin - int(title_size * 1.18) * len(lines)
        for line in lines:
            draw.text((margin + int(2 * u), ty + int(2 * u)), line, fill=(0, 0, 0, 160), font=title_font)
            draw.text((margin, ty), line, fill=(255, 255, 255, 250), font=title_font)
            ty += int(title_size * 1.18)
        if clean_handle:
            hf = _load_style_font("sans", int(19 * u), bold=False)
            hb = draw.textbbox((0, 0), clean_handle, font=hf)
            draw.text(
                (w - margin - (hb[2] - hb[0]), margin + int(6 * u)),
                clean_handle,
                fill=(255, 255, 255, 200),
                font=hf,
            )
    return rgba.convert("RGB")


def composite_thumbnail_image(
    base_img: Image.Image | None,
    *,
    headline: str,
    badge: str,
    subtitle: str,
    theme_id: ThumbnailThemeId = "cinema_amber",
    overlay_text: bool = True,
    width: int = 1280,
    height: int = 720,
) -> Image.Image:
    """Backward-compatible wrapper around `composite_social_thumbnail`."""
    return composite_social_thumbnail(
        base_img,
        headline=headline,
        badge=badge,
        subheadline=subtitle,
        platform="youtube",
        style="youtube_bold_impact",
        theme_id=theme_id,
        overlay_text=overlay_text,
        width=width,
        height=height,
    )


def save_thumbnail_image(
    img: Image.Image,
    out_path: Path,
    fmt: ThumbnailFormatId = "png",
    *,
    max_jpg_bytes: int = 1_950_000,
) -> Path:
    """Save thumbnail as PNG, WebP, or YouTube-safe JPEG (< 2 MB cap via adaptive quality stepping)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    if fmt == "jpg":
        for q in (92, 86, 80, 72, 64):
            rgb.save(out_path, format="JPEG", quality=q, optimize=True, progressive=True)
            if out_path.stat().st_size <= max_jpg_bytes:
                break
        return out_path
    if fmt == "webp":
        rgb.save(out_path, format="WEBP", quality=90, method=4)
        return out_path
    rgb.save(out_path, format="PNG", optimize=True)
    return out_path


def score_frame_image(img: Image.Image) -> tuple[float, float, float]:
    """Score frame sharpness (discrete Laplacian variance), exposure balance, and combined quality (0..100)."""
    gray = np.asarray(img.convert("L").resize((320, 180)), dtype=np.float32)
    # 4-neighbor Laplacian kernel via slicing (zero extra dependencies)
    lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    sharp_var = float(np.var(lap))
    sharpness = float(min(100.0, np.log1p(sharp_var) * 14.5))
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    # Peak exposure score near mid-tones (105..145), penalizing blown-out (>225) or black (<25)
    exposure = float(max(0.0, 100.0 - abs(mean_luma - 122.0) * 1.1))
    contrast_bonus = float(min(25.0, std_luma * 0.45))
    combined = round(min(100.0, sharpness * 0.55 + exposure * 0.30 + contrast_bonus * 0.60), 1)
    return round(sharpness, 1), round(exposure, 1), combined


async def extract_smart_keyframes(
    *,
    source_path: Path,
    duration_ms: int,
    out_dir: Path,
    runner: MediaRunner,
    is_hdr: bool = False,
    peak_times_ms: list[int] | None = None,
    max_candidates: int = 6,
) -> list[KeyframeCandidate]:
    """Extract & rank diverse sharp/well-exposed keyframes as clickable 320x180 preview JPEGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dur_s = max(1.0, duration_ms / 1000.0)
    pct_grid = [0.08, 0.16, 0.25, 0.34, 0.43, 0.52, 0.61, 0.70, 0.80, 0.90]
    if peak_times_ms:
        for pm in peak_times_ms[:4]:
            pct = max(0.05, min(0.92, (pm / 1000.0) / dur_s))
            if all(abs(pct - existing) >= 0.05 for existing in pct_grid):
                pct_grid.append(pct)
    pct_grid = sorted(pct_grid)[:12]

    scored: list[KeyframeCandidate] = []
    for idx, pct in enumerate(pct_grid):
        ts = max(0.1, dur_s * pct)
        raw_jpg = out_dir / f"_raw_{idx:02d}.jpg"
        extracted = await extract_video_frame_for_thumbnail(
            source_path, raw_jpg, runner, timestamp_sec=ts, is_hdr=is_hdr
        )
        if extracted is None:
            continue
        try:
            with Image.open(extracted) as im:
                rgb = im.convert("RGB")
                sharp, exp, comb = score_frame_image(rgb)
                preview = ImageOps.fit(rgb, (320, 180), method=Image.Resampling.LANCZOS)
                fname = f"cand_{idx:02d}_{int(round(pct * 100)):02d}.jpg"
                preview_path = out_dir / fname
                preview.save(preview_path, format="JPEG", quality=82, optimize=True)
            scored.append(
                KeyframeCandidate(
                    id=fname.rsplit(".", 1)[0],
                    filename=fname,
                    path=preview_path,
                    frame_pct=round(pct, 3),
                    timestamp_sec=round(ts, 1),
                    sharpness_score=sharp,
                    exposure_score=exp,
                    combined_score=comb,
                    label=f"{int(round(pct * 100))}% ({ts:.1f}s)",
                )
            )
        finally:
            if extracted.exists():
                extracted.unlink()

    scored.sort(key=lambda c: c.combined_score, reverse=True)
    kept = scored[:max_candidates]
    kept_names = {k.filename for k in kept}
    for extra in out_dir.glob("cand_*.jpg"):
        if extra.name not in kept_names:
            extra.unlink()
    return kept


def _probe_cuda_fast() -> bool:
    """Detect CUDA availability without triggering a cold `import torch` (~29s)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            return bool(torch_mod.cuda.is_available())
        except Exception:  # noqa: BLE001
            return False
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return bool(pynvml.nvmlDeviceGetCount() > 0)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return False


def is_diffusers_model_cached(
    backend: Literal["sana_sprint", "flux_schnell_nf4"],
    hf_home: Path | None = None,
) -> bool:
    """Return True iff the Hugging Face snapshot for `backend` is completely present locally."""
    spec = DIFFUSERS_THUMBNAIL_MODELS.get(backend)
    if not spec:
        return False
    base_home = (hf_home or get_settings().hf_home).resolve()
    folder_name = f"models--{spec['repo_id'].replace('/', '--')}"
    model_dir = base_home / "hub" / folder_name
    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return False
    blobs_dir = model_dir / "blobs"
    if blobs_dir.is_dir() and any(blobs_dir.glob("*.incomplete")):
        return False
    for snap in snapshots_dir.iterdir():
        if not snap.is_dir():
            continue
        if (snap / "model_index.json").exists() and (snap / "transformer").is_dir() and (snap / "vae").is_dir():
            return True
    return False


def download_thumbnail_model(
    backend: Literal["sana_sprint", "flux_schnell_nf4"],
    hf_home: Path,
) -> dict[str, Any]:
    """Pre-download a Diffusers thumbnail model into `<hf_home>/hub` outside HTTP requests."""
    spec = DIFFUSERS_THUMBNAIL_MODELS[backend]
    resolved_home = hf_home.resolve()
    hub_cache = resolved_home / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(resolved_home)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    from huggingface_hub import snapshot_download

    snapshot_path = snapshot_download(repo_id=spec["repo_id"], cache_dir=str(hub_cache))
    return {
        "backend": backend,
        "repo_id": spec["repo_id"],
        "cached": is_diffusers_model_cached(backend, resolved_home),
        "snapshot_dir": str(snapshot_path),
    }


def detect_thumbnail_backends(hf_home: Path | None = None) -> dict[str, dict[str, Any]]:
    """Inspect installed optional AI packages, CUDA readiness, and local HF cache without importing torch eagerly."""
    diffusers_installed = importlib.util.find_spec("diffusers") is not None
    torch_installed = importlib.util.find_spec("torch") is not None
    bnb_installed = importlib.util.find_spec("bitsandbytes") is not None
    cuda_available = _probe_cuda_fast() if torch_installed else False

    return {
        "video_frame": {
            "id": "video_frame",
            "available": True,
            "cuda_ready": True,
            "cached": True,
            "license": "Apache-2.0",
            "label": "Video Frame + Art Engine (0 GB VRAM)",
            "vram_gb": 0.0,
        },
        "sana_sprint": {
            "id": "sana_sprint",
            "available": diffusers_installed and torch_installed,
            "cuda_ready": cuda_available,
            "cached": is_diffusers_model_cached("sana_sprint", hf_home),
            "license": DIFFUSERS_THUMBNAIL_MODELS["sana_sprint"]["license"],
            "label": DIFFUSERS_THUMBNAIL_MODELS["sana_sprint"]["label"],
            "vram_gb": 3.5,
        },
        "flux_schnell_nf4": {
            "id": "flux_schnell_nf4",
            "available": diffusers_installed and torch_installed and bnb_installed,
            "cuda_ready": cuda_available,
            "cached": is_diffusers_model_cached("flux_schnell_nf4", hf_home),
            "license": DIFFUSERS_THUMBNAIL_MODELS["flux_schnell_nf4"]["license"],
            "label": DIFFUSERS_THUMBNAIL_MODELS["flux_schnell_nf4"]["label"],
            "vram_gb": 6.2,
        },
    }


def _call_detect_thumbnail_backends(hf_home: Path | None = None) -> dict[str, dict[str, Any]]:
    """Call `detect_thumbnail_backends` compatibly with 0-arg unit test monkeypatches."""
    if hf_home is None:
        return detect_thumbnail_backends()
    try:
        return detect_thumbnail_backends(hf_home)
    except TypeError:
        return detect_thumbnail_backends()


def _run_diffusers_thumbnail_sync(
    *,
    backend: Literal["sana_sprint", "flux_schnell_nf4"],
    prompt: str,
    hf_home: Path,
    width: int = 1024,
    height: int = 576,
) -> Image.Image:
    resolved_home = hf_home.resolve()
    hub_cache = resolved_home / "hub"
    os.environ["HF_HOME"] = str(resolved_home)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    hub_cache.mkdir(parents=True, exist_ok=True)
    cached_locally = is_diffusers_model_cached(backend, resolved_home)

    import torch

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    pipe: Any = None
    try:
        if backend == "sana_sprint":
            from diffusers import SanaSprintPipeline

            repo_id = DIFFUSERS_THUMBNAIL_MODELS["sana_sprint"]["repo_id"]
            if cached_locally:
                try:
                    pipe = SanaSprintPipeline.from_pretrained(  # type: ignore[no-untyped-call]
                        repo_id,
                        dtype=dtype,
                        cache_dir=str(hub_cache),
                        local_files_only=True,
                    )
                except OSError:
                    pipe = None
            if pipe is None:
                pipe = SanaSprintPipeline.from_pretrained(  # type: ignore[no-untyped-call]
                    repo_id,
                    dtype=dtype,
                    cache_dir=str(hub_cache),
                )
            if torch.cuda.is_available():
                pipe.enable_model_cpu_offload()
            result = pipe(prompt=prompt, height=height, width=width, num_inference_steps=2, guidance_scale=4.5)
            sana_img: Image.Image = result.images[0]
            return sana_img

        from diffusers import BitsAndBytesConfig, FluxPipeline, FluxTransformer2DModel

        repo_id = DIFFUSERS_THUMBNAIL_MODELS["flux_schnell_nf4"]["repo_id"]
        quant_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)  # type: ignore[no-untyped-call]
        transformer: Any = None
        if cached_locally:
            try:
                transformer = FluxTransformer2DModel.from_pretrained(  # type: ignore[no-untyped-call]
                    repo_id,
                    subfolder="transformer",
                    quantization_config=quant_cfg,
                    dtype=dtype,
                    cache_dir=str(hub_cache),
                    local_files_only=True,
                )
                pipe = FluxPipeline.from_pretrained(  # type: ignore[no-untyped-call]
                    repo_id,
                    transformer=transformer,
                    dtype=dtype,
                    cache_dir=str(hub_cache),
                    local_files_only=True,
                )
            except OSError:
                transformer = None
                pipe = None
        if pipe is None:
            transformer = FluxTransformer2DModel.from_pretrained(  # type: ignore[no-untyped-call]
                repo_id,
                subfolder="transformer",
                quantization_config=quant_cfg,
                dtype=dtype,
                cache_dir=str(hub_cache),
            )
            pipe = FluxPipeline.from_pretrained(  # type: ignore[no-untyped-call]
                repo_id,
                transformer=transformer,
                dtype=dtype,
                cache_dir=str(hub_cache),
            )
        if torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        result = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=4,
            guidance_scale=0.0,
            max_sequence_length=256,
        )
        flux_img: Image.Image = result.images[0]
        return flux_img
    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


async def regenerate_project_thumbnail(
    *,
    vram: RTX3070VRAMStageManager,
    llm_provider: LLMProvider,
    settings: Settings,
    archetype: str,
    project_name: str,
    preset_label: str,
    transcript_text: str,
    out_path: Path,
    platform: ThumbnailPlatformId = "youtube",
    style: ThumbnailStyleId = "auto",
    output_format: ThumbnailFormatId = "png",
    backend: ThumbnailBackendId = "auto",
    user_prompt: str = "",
    user_headline: str = "",
    user_subheadline: str = "",
    user_badge: str = "",
    brand_handle: str = "",
    theme_id: ThumbnailThemeId | None = None,
    frame_pct: float = 0.25,
    enhance_frame: bool = True,
    overlay_text: bool = True,
    use_ai_prompt: bool = True,
    backdrop_image_path: Path | None = None,
    secondary_image_path: Path | None = None,
    language: str = "auto",
    precomputed_concept: dict[str, Any] | None = None,
    precomputed_base_img: Image.Image | None = None,
    precomputed_backend_used: str | None = None,
    precomputed_fallback_reason: str | None = None,
) -> ThumbnailGenerationResult:
    """Regenerate a single platform thumbnail using Ollama copywriting + 8-style art engine."""
    plat_spec = SOCIAL_PLATFORMS.get(platform, SOCIAL_PLATFORMS["youtube"])
    concrete_style = resolve_concrete_style(style, platform=platform, archetype=archetype)
    resolved_theme: ThumbnailThemeId = theme_id or DEFAULT_THEME_BY_ARCHETYPE.get(archetype, "cinema_amber")
    resolved_lang = normalize_language_code(language) if language and language != "auto" else "en"

    ai_headline = project_name[:52] or f"VideOn {archetype}"
    ai_subheadline = f"{preset_label} · {plat_spec.label}"
    ai_badge = plat_spec.label.upper()[:24]
    ai_prompt = (
        user_prompt.strip()
        or f"Cinematic {plat_spec.label} thumbnail background for {archetype} ({concrete_style}), dramatic lighting"
    )
    effective_frame_pct = frame_pct

    concept: dict[str, Any] | None = precomputed_concept
    if concept is None and use_ai_prompt:
        async with vram.stage("ollama_thumb_concept", estimated_vram_gb=5.8, unload_cb=llm_provider.unload):
            concept = await llm_provider.plan_thumbnail(
                archetype=archetype,
                project_name=project_name,
                transcript_text=transcript_text,
                user_prompt=user_prompt,
                language=language or "auto",
                platform=platform,
                style=concrete_style,
                frame_image_path=backdrop_image_path,
            )
    if concept is not None:
        ai_headline = str(concept.get("headline") or ai_headline)[:64]
        ai_subheadline = str(concept.get("subheadline") or ai_subheadline)[:96]
        ai_badge = str(concept.get("badge") or ai_badge)[:26]
        if not user_prompt.strip() and concept.get("visual_prompt"):
            ai_prompt = str(concept["visual_prompt"])[:360]
        if isinstance(concept.get("frame_pct"), (int, float)):
            effective_frame_pct = max(0.05, min(0.9, float(concept["frame_pct"])))

    final_headline = user_headline.strip()[:68] if user_headline.strip() else ai_headline
    final_subheadline = user_subheadline.strip()[:96] if user_subheadline.strip() else ai_subheadline
    final_badge = user_badge.strip()[:26] if user_badge.strip() else ai_badge

    resolved_backend: Literal["video_frame", "sana_sprint", "flux_schnell_nf4"]
    if backend == "auto":
        resolved_backend = "video_frame"
    else:
        resolved_backend = backend

    fallback_reason: str | None = precomputed_fallback_reason
    backend_used: str = precomputed_backend_used or resolved_backend
    base_img: Image.Image | None = precomputed_base_img

    if (
        base_img is None
        and precomputed_backend_used is None
        and resolved_backend in ("sana_sprint", "flux_schnell_nf4")
    ):
        backends = _call_detect_thumbnail_backends(settings.hf_home)
        if backends[resolved_backend]["available"]:
            est_vram = 3.5 if resolved_backend == "sana_sprint" else 6.2
            diff_w = 1024 if plat_spec.width >= plat_spec.height else 576
            diff_h = 576 if plat_spec.width >= plat_spec.height else 1024
            async with vram.stage(f"diffusers_{resolved_backend}", estimated_vram_gb=est_vram):
                base_img = await asyncio.to_thread(
                    _run_diffusers_thumbnail_sync,
                    backend=resolved_backend,
                    prompt=ai_prompt,
                    hf_home=settings.hf_home,
                    width=diff_w,
                    height=diff_h,
                )
        else:
            backend_used = "video_frame_fallback"
            fallback_reason = (
                f"Optional [ai] packages (torch/diffusers) not installed for {resolved_backend}; "
                "using video frame + art engine fallback."
            )

    if base_img is None and backdrop_image_path is not None and backdrop_image_path.exists():
        with Image.open(backdrop_image_path) as raw:
            base_img = raw.convert("RGB")

    secondary_img: Image.Image | None = None
    if secondary_image_path is not None and secondary_image_path.exists():
        with Image.open(secondary_image_path) as raw_sec:
            secondary_img = raw_sec.convert("RGB")

    rendered = composite_social_thumbnail(
        base_img,
        headline=final_headline,
        subheadline=final_subheadline,
        badge=final_badge,
        brand_handle=brand_handle,
        platform=platform,
        style=concrete_style,
        theme_id=resolved_theme,
        secondary_img=secondary_img,
        enhance_frame=enhance_frame,
        overlay_text=overlay_text,
        language=resolved_lang,
    )
    save_thumbnail_image(rendered, out_path, fmt=output_format)
    return ThumbnailGenerationResult(
        path=out_path,
        platform=platform,
        style_used=concrete_style,
        format=output_format,
        size_bytes=out_path.stat().st_size if out_path.exists() else 0,
        backend_requested=backend,
        backend_used=backend_used,
        fallback_reason=fallback_reason,
        headline=final_headline,
        subheadline=final_subheadline,
        badge=final_badge,
        prompt_used=ai_prompt,
        frame_pct=effective_frame_pct,
        width=rendered.width,
        height=rendered.height,
    )


def build_thumbnail_presets_payload(hf_home: Path | None = None) -> dict[str, Any]:
    """Return full serialized catalog of platforms, styles, themes, formats, and AI backends."""
    return {
        "platforms": [
            {
                "id": p.id,
                "label": p.label,
                "aspect": p.aspect,
                "width": p.width,
                "height": p.height,
                "default_style": p.default_style,
                "safe_zone_note": p.safe_zone_note,
            }
            for p in SOCIAL_PLATFORMS.values()
        ],
        "styles": [
            {
                "id": s.id,
                "label": s.label,
                "description": s.description,
                "font_family": s.font_family,
            }
            for s in THUMBNAIL_STYLES.values()
        ],
        "themes": [{"id": t.id, "label": t.label} for t in THUMBNAIL_THEMES.values()],
        "formats": ["png", "jpg", "webp"],
        "backends": list(_call_detect_thumbnail_backends(hf_home).values()),
    }
