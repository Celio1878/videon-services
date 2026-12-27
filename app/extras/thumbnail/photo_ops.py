"""Photo grading, gradient backdrop, vignette, and duotone helpers for thumbnails."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

RGB = tuple[int, int, int]


def render_gradient_backdrop(w: int, h: int, bg_start: RGB, bg_end: RGB, *, diagonal: bool = False) -> Image.Image:
    if diagonal:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (xx / max(1, w - 1) * 0.55 + yy / max(1, h - 1) * 0.45).clip(0.0, 1.0)
    else:
        t = np.broadcast_to(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (h, w))
    arr = np.empty((h, w, 3), dtype=np.uint8)
    for i in range(3):
        arr[:, :, i] = (bg_start[i] + (bg_end[i] - bg_start[i]) * t).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def apply_vignette(img: Image.Image, strength: float = 0.35) -> Image.Image:
    if strength <= 0.0:
        return img
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / max(1.0, w * 0.55)
    ny = (yy - h * 0.5) / max(1.0, h * 0.55)
    dist = np.sqrt(nx * nx + ny * ny).clip(0.0, 1.4)
    mask = (1.0 - strength * np.clip((dist - 0.35) / 1.05, 0.0, 1.0) ** 1.6).clip(0.25, 1.0)
    arr = (np.asarray(img, dtype=np.float32) * mask[:, :, None]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def enhance_video_frame(
    img: Image.Image,
    *,
    contrast: float = 1.12,
    color: float = 1.14,
    sharpness: float = 1.25,
    vignette: float = 0.32,
) -> Image.Image:
    graded = ImageOps.autocontrast(img.convert("RGB"), cutoff=1)
    graded = ImageEnhance.Contrast(graded).enhance(contrast)
    graded = ImageEnhance.Color(graded).enhance(color)
    graded = ImageEnhance.Sharpness(graded).enhance(sharpness)
    return apply_vignette(graded, strength=vignette)


def apply_duotone(img: Image.Image, dark: RGB, light: RGB) -> Image.Image:
    gray = np.asarray(ImageOps.autocontrast(img.convert("L"), cutoff=1), dtype=np.float32) / 255.0
    t = (gray * gray * (3.0 - 2.0 * gray)).clip(0.0, 1.0)
    d, lt = np.array(dark, dtype=np.float32), np.array(light, dtype=np.float32)
    out = (d[None, None, :] + (lt - d)[None, None, :] * t[:, :, None]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def fit_photo(img: Image.Image | None, w: int, h: int, bg_start: RGB, bg_end: RGB, *, enhance: bool) -> Image.Image:
    if img is None:
        return render_gradient_backdrop(w, h, bg_start, bg_end, diagonal=True)
    fitted = ImageOps.fit(img.convert("RGB"), (w, h), method=Image.Resampling.LANCZOS)
    return enhance_video_frame(fitted) if enhance else fitted
