"""Pixel-width text wrapping and display-case helpers for thumbnails."""

from __future__ import annotations

from typing import Any

from PIL import ImageDraw

from app.core.languages import contains_cjk, is_cjk_language

_CJK_NO_LINE_START: frozenset[str] = frozenset("，。！？、；：》」』）】,.!?;:)]}")


def format_display_case(text: str, *, uppercase: bool, language: str) -> str:
    """Apply uppercase only when appropriate (never alters CJK scripts)."""
    clean = (text or "").strip()
    if not clean:
        return ""
    if uppercase and not (is_cjk_language(language) or contains_cjk(clean)):
        return clean.upper()
    return clean


def measure_text_w(draw: ImageDraw.ImageDraw, text: str, font: Any) -> float:
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(max(0, bbox[2] - bbox[0]))


def trim_with_ellipsis(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> str:
    if measure_text_w(draw, text, font) <= max_w or len(text) <= 1:
        return text
    cur = text
    while len(cur) > 1 and measure_text_w(draw, f"{cur}…", font) > max_w:
        cur = cur[:-1]
    return f"{cur.rstrip()}…"


def wrap_text_pixel_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width_px: int,
    max_lines: int = 3,
) -> list[str]:
    """Wrap Latin text by word or CJK text by character using exact bbox pixel widths."""
    clean = (text or "").strip()
    if not clean:
        return [""]
    limit_w = max(24, int(max_width_px))
    if not contains_cjk(clean):
        words = clean.split()
        lines: list[str] = []
        cur = ""
        for idx, word in enumerate(words):
            cand = f"{cur} {word}".strip()
            if measure_text_w(draw, cand, font) <= limit_w:
                cur = cand
                continue
            if cur:
                lines.append(cur)
                if len(lines) >= max_lines:
                    lines[-1] = trim_with_ellipsis(draw, f"{lines[-1]} {word}", font, limit_w)
                    return lines
            cur = trim_with_ellipsis(draw, word, font, limit_w)
            if idx == len(words) - 1 and cur:
                lines.append(cur)
                return lines[:max_lines]
        if cur:
            lines.append(cur)
        return lines[:max_lines] or [clean]

    out: list[str] = []
    cur = ""
    for ch in clean:
        cand = cur + ch
        if cur and measure_text_w(draw, cand, font) > limit_w and ch not in _CJK_NO_LINE_START:
            out.append(cur)
            if len(out) >= max_lines:
                out[-1] = trim_with_ellipsis(draw, out[-1], font, limit_w)
                return out
            cur = "" if ch.isspace() else ch
        else:
            cur = cand
    if cur and len(out) < max_lines:
        out.append(cur)
    return out[:max_lines] or [clean]
