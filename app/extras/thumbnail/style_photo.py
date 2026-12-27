"""Clean Photo-First social thumbnail style renderer."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.extras.thumbnail.layout_controls import resolve_align, resolve_block_y, resolve_position
from app.extras.thumbnail.primitives import (
    draw_aligned_lines,
    draw_linear_scrim,
    draw_pill_badge,
    fit_photo,
    scrim_dir_for,
)
from app.extras.thumbnail.render_ctx import StyleRenderContext
from app.extras.thumbnail.text_fit import fit_text_block
from app.graphics.typography import load_multilingual_font


def render_clean_photo_first(c: StyleRenderContext) -> Image.Image:
    base = fit_photo(c.base_img, c.w, c.h, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance).convert("RGBA")
    if not c.overlay_text:
        return base.convert("RGB")
    pos = resolve_position(c.layout.text_position, "bottom")
    align = resolve_align(c.layout.text_align, "left")
    base = draw_linear_scrim(
        base,
        start_ratio=0.60 if pos != "top" else 0.45,
        max_alpha=185,
        direction=scrim_dir_for(pos),
        strength=c.layout.scrim_strength,
    )
    draw = ImageDraw.Draw(base)
    if c.badge:
        bf = load_multilingual_font("sans", int(18 * c.u), bold=True, text=c.badge, language=c.language)
        by = c.h - c.margin - int(40 * c.u) if pos == "top" else c.margin
        draw_pill_badge(
            draw,
            c.margin,
            by,
            c.badge,
            bf,
            bg=(8, 10, 16, 155),
            fg=(255, 255, 255, 235),
            px=int(16 * c.u),
            py=int(8 * c.u),
            r=int(20 * c.u),
        )
    if c.handle:
        hf = load_multilingual_font("sans", int(19 * c.u), bold=False, text=c.handle, language=c.language)
        hb = draw.textbbox((0, 0), c.handle, font=hf)
        hy = c.h - c.margin - int(32 * c.u) if pos == "top" else c.margin + int(6 * c.u)
        draw.text((c.w - c.margin - int(hb[2] - hb[0]), hy), c.handle, fill=(255, 255, 255, 200), font=hf)
    box_w = c.w - c.margin * 2
    tf, lines, lh = fit_text_block(
        draw,
        c.headline,
        family="sans",
        max_width_px=box_w,
        max_height_px=int(c.h * 0.34),
        max_size=int(46 * c.u),
        min_size=int(22 * c.u),
        max_lines=2,
        language=c.language,
        line_spacing=1.18,
    )
    ty = resolve_block_y(pos, h=c.h, block_h=lh * len(lines), top_y=c.margin, bottom_y=c.h - c.margin)
    draw_aligned_lines(
        draw,
        lines,
        tf,
        left_x=c.margin,
        box_w=box_w,
        y=ty,
        lh=lh,
        align=align,
        fill=(255, 255, 255, 250),
        shadow=int(2 * c.u),
        shadow_fill=(0, 0, 0, 160),
    )
    return base.convert("RGB")
