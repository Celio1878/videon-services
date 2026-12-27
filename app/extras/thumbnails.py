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
from app.core.languages import normalize_language_code
from app.extras.enhancers import extract_video_frame_for_thumbnail
from app.extras.thumbnail.backdrops import sanitize_diffusers_scene_prompt
from app.extras.thumbnail.compositor import composite_social_thumbnail_core
from app.extras.thumbnail.layout_controls import ThumbnailLayoutOptions
from app.extras.thumbnail.localization import get_localized_thumb_strings
from app.graphics.typography import load_multilingual_font, wrap_text_multilingual
from app.ingest.runner import MediaRunner
from app.jobs.vram import VRAMStageHandle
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
    asset_id: str = ""
    asset_label: str = ""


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
    language: str = "en"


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
    layout: ThumbnailLayoutOptions | None = None,
) -> Image.Image:
    """Render any of 8 distinct social thumbnail styles across 7 platform aspect ratios with CJK support."""
    plat = SOCIAL_PLATFORMS.get(platform, SOCIAL_PLATFORMS["youtube"])
    theme = THUMBNAIL_THEMES.get(theme_id, THUMBNAIL_THEMES["cinema_amber"])
    return composite_social_thumbnail_core(
        base_img,
        headline=headline,
        badge=badge,
        subheadline=subheadline,
        brand_handle=brand_handle,
        plat_spec=plat,
        style=style,
        theme=theme,
        secondary_img=secondary_img,
        enhance_frame=enhance_frame,
        overlay_text=overlay_text,
        width=width,
        height=height,
        language=language,
        layout=layout,
    )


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
    vram: VRAMStageHandle,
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
    layout: ThumbnailLayoutOptions | None = None,
) -> ThumbnailGenerationResult:
    """Regenerate a single platform thumbnail using Ollama copywriting + 8-style art engine."""
    plat_spec = SOCIAL_PLATFORMS.get(platform, SOCIAL_PLATFORMS["youtube"])
    concrete_style = resolve_concrete_style(style, platform=platform, archetype=archetype)
    resolved_theme: ThumbnailThemeId = theme_id or DEFAULT_THEME_BY_ARCHETYPE.get(archetype, "cinema_amber")
    resolved_lang = normalize_language_code(language) if language and language != "auto" else "en"

    loc_strings = get_localized_thumb_strings(resolved_lang)
    arch_badge = str(loc_strings["archetype_badges"].get(archetype, archetype.upper()))
    ai_headline = project_name[:52] or str(loc_strings["fallback_headline"])
    ai_subheadline = f"{preset_label} · {arch_badge}"
    ai_badge = arch_badge[:24]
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
                    prompt=sanitize_diffusers_scene_prompt(ai_prompt),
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
        layout=layout,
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
        language=resolved_lang,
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
