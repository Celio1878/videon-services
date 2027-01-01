"""Pillow overlay primitives: scrims, dot grids, scanlines, badges & aligned text."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw

from app.extras.thumbnail.layout_controls import resolve_line_x, scale_scrim_alpha
from app.extras.thumbnail.photo_ops import RGB, apply_duotone, apply_vignette, enhance_video_frame, fit_photo

RGBA = tuple[int, int, int, int]
ScrimDir = Literal["bottom", "top", "left", "full"]


def scrim_dir_for(pos: str) -> ScrimDir:
    return "top" if pos == "top" else ("full" if pos == "center" else "bottom")


def rgba(rgb: RGB, alpha: int = 255) -> RGBA:
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]), int(alpha))


def draw_linear_scrim(
    base_rgba: Image.Image,
    *,
    start_ratio: float,
    max_alpha: int = 230,
    direction: ScrimDir = "bottom",
    color: RGB = (6, 8, 14),
    strength: float = 1.0,
) -> Image.Image:
    scaled = scale_scrim_alpha(max_alpha, strength)
    if scaled <= 0:
        return base_rgba
    w, h = base_rgba.size
    grad = np.zeros((h, w, 4), dtype=np.uint8)
    grad[:, :, :3] = color
    if direction == "full":
        grad[:, :, 3] = int(round(scaled * 0.72))
    elif direction == "bottom":
        sy = int(h * start_ratio)
        ys = np.arange(sy, h, dtype=np.float32)
        grad[sy:, :, 3] = (scaled * ((ys - sy) / max(1, h - sy)) ** 1.15).clip(0, 255).astype(np.uint8)[:, None]
    elif direction == "top":
        ey = max(1, int(h * start_ratio))
        ys = np.arange(0, ey, dtype=np.float32)
        grad[:ey, :, 3] = (scaled * (1.0 - ys / ey) ** 1.15).clip(0, 255).astype(np.uint8)[:, None]
    else:
        sx = max(1, int(w * start_ratio))
        xs = np.arange(0, sx, dtype=np.float32)
        grad[:, :sx, 3] = (scaled * (1.0 - xs / sx) ** 1.2).clip(0, 255).astype(np.uint8)[None, :]
    return Image.alpha_composite(base_rgba, Image.fromarray(grad, mode="RGBA"))


def draw_dot_grid(base: Image.Image, accent: RGB, *, spacing: int = 34, alpha: int = 34) -> Image.Image:
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    fill = rgba(accent, alpha)
    for y in range(spacing // 2, base.size[1], spacing):
        for x in range(spacing // 2, base.size[0], spacing):
            d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=fill)
    return Image.alpha_composite(base, layer)


def draw_scanlines(base: Image.Image, *, step: int = 6, alpha: int = 24) -> Image.Image:
    arr = np.zeros((base.size[1], base.size[0], 4), dtype=np.uint8)
    arr[::step, :, 3] = alpha
    return Image.alpha_composite(base, Image.fromarray(arr, mode="RGBA"))


def draw_corner_brackets(
    draw: ImageDraw.ImageDraw, w: int, h: int, color: RGB, *, margin: int, arm: int, t: int
) -> None:
    c = rgba(color, 240)
    for x0, y0, dx, dy in (
        (margin, margin, 1, 1),
        (w - margin, margin, -1, 1),
        (margin, h - margin, 1, -1),
        (w - margin, h - margin, -1, -1),
    ):
        draw.rectangle(
            [min(x0, x0 + dx * arm), min(y0, y0 + dy * t), max(x0, x0 + dx * arm), max(y0, y0 + dy * t)], fill=c
        )
        draw.rectangle(
            [min(x0, x0 + dx * t), min(y0, y0 + dy * arm), max(x0, x0 + dx * t), max(y0, y0 + dy * arm)], fill=c
        )


def draw_pill_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: Any,
    *,
    bg: RGBA,
    fg: RGBA,
    px: int = 18,
    py: int = 10,
    r: int = 10,
    dot: RGBA | None = None,
) -> tuple[int, int]:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = max(1, int(bb[2] - bb[0])), max(1, int(bb[3] - bb[1]))
    de = int(th * 0.9) if dot is not None else 0
    pw, ph = tw + px * 2 + de, th + py * 2
    draw.rounded_rectangle([x, y, x + pw, y + ph], radius=r, fill=bg)
    tx = x + px
    if dot is not None:
        dr = max(4, int(th * 0.28))
        draw.ellipse([tx, y + ph // 2 - dr, tx + dr * 2, y + ph // 2 + dr], fill=dot)
        tx += de
    draw.text((tx, y + py - bb[1]), text, fill=fg, font=font)
    return pw, ph


def draw_aligned_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: Any,
    *,
    left_x: int,
    box_w: int,
    y: int,
    lh: int,
    align: str,
    fill: RGBA,
    stroke: int = 0,
    shadow: int = 0,
    shadow_fill: RGBA = (0, 0, 0, 200),
) -> int:
    cy = y
    for line in lines:
        bb = draw.textbbox((0, 0), line, font=font)
        lx = resolve_line_x(align, left_x=left_x, box_w=box_w, line_w=bb[2] - bb[0])
        if shadow:
            draw.text((lx + shadow, cy + shadow), line, fill=shadow_fill, font=font)
        draw.text((lx, cy), line, fill=fill, font=font, stroke_width=stroke, stroke_fill=(8, 10, 16, 255))
        cy += lh
    return cy


__all__ = [
    "RGBA",
    "ScrimDir",
    "apply_duotone",
    "apply_vignette",
    "draw_aligned_lines",
    "draw_corner_brackets",
    "draw_dot_grid",
    "draw_linear_scrim",
    "draw_pill_badge",
    "draw_scanlines",
    "enhance_video_frame",
    "fit_photo",
    "rgba",
    "scrim_dir_for",
]
