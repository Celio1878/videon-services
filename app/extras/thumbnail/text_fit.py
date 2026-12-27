"""Auto-fit typography block sizing for multilingual thumbnails."""

from __future__ import annotations

from typing import Any

from PIL import ImageDraw

from app.extras.thumbnail.text_wrap import format_display_case, measure_text_w, wrap_text_pixel_width
from app.graphics.typography import FontFamilyId, load_multilingual_font


def fit_text_block(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    family: FontFamilyId,
    max_width_px: int,
    max_height_px: int,
    max_size: int,
    min_size: int = 16,
    max_lines: int = 3,
    bold: bool = True,
    language: str = "en",
    uppercase: bool = False,
    line_spacing: float = 1.12,
) -> tuple[Any, list[str], int]:
    """Shrink font size until wrapped lines fit inside (max_width_px x max_height_px)."""
    display = format_display_case(text, uppercase=uppercase, language=language)
    hi = max(int(min_size), int(max_size))
    lo = max(10, int(min_size))
    best: tuple[Any, list[str], int] | None = None
    size = hi
    while size >= lo:
        font = load_multilingual_font(family, size, bold=bold, text=display, language=language)
        lines = wrap_text_pixel_width(draw, display, font, max_width_px, max_lines=max_lines)
        line_h = int(round(size * line_spacing))
        total_h = line_h * max(1, len(lines))
        widest = max((measure_text_w(draw, ln, font) for ln in lines), default=0.0)
        best = (font, lines, line_h)
        if total_h <= max_height_px and widest <= max_width_px * 1.02:
            return best
        size -= max(2, int(round(hi * 0.06)))
    assert best is not None
    return best


__all__ = ["fit_text_block", "format_display_case", "wrap_text_pixel_width"]
