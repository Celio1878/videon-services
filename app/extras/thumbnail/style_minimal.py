"""X / Twitter Minimal Punch social thumbnail style renderer."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.extras.thumbnail.layout_controls import resolve_align, resolve_block_y, resolve_line_x, resolve_position
from app.extras.thumbnail.primitives import (
    apply_vignette,
    draw_aligned_lines,
    draw_linear_scrim,
    draw_pill_badge,
    fit_photo,
    rgba,
    scrim_dir_for,
)
from app.extras.thumbnail.render_ctx import StyleRenderContext
from app.extras.thumbnail.text_fit import fit_text_block
from app.graphics.typography import load_multilingual_font


def render_x_minimal_punch(c: StyleRenderContext) -> Image.Image:
    base = apply_vignette(
        fit_photo(c.base_img, c.w, c.h, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance), strength=0.45
    ).convert("RGBA")
    if not c.overlay_text:
        return base.convert("RGB")
    pos = resolve_position(c.layout.text_position, "bottom")
    align = resolve_align(c.layout.text_align, "left")
    base = draw_linear_scrim(
        base,
        start_ratio=0.35 if pos != "top" else 0.55,
        max_alpha=215,
        direction=scrim_dir_for(pos),
        color=(8, 10, 15),
        strength=c.layout.scrim_strength,
    )
    draw = ImageDraw.Draw(base)
    pad = int(56 * c.u)
    draw.rounded_rectangle(
        [int(22 * c.u), int(22 * c.u), c.w - int(22 * c.u), c.h - int(22 * c.u)],
        radius=int(20 * c.u),
        outline=(255, 255, 255, 48),
        width=max(1, int(2 * c.u)),
    )
    cf = load_multilingual_font("sans", int(19 * c.u), bold=True, text=c.badge, language=c.language)
    cy = c.h - pad - int(42 * c.u) if pos == "top" else pad
    draw_pill_badge(
        draw,
        pad,
        cy,
        c.badge,
        cf,
        bg=(15, 23, 42, 200),
        fg=rgba(c.theme.accent),
        px=int(18 * c.u),
        py=int(9 * c.u),
        r=int(24 * c.u),
    )
    box_w = c.w - pad * 2
    foot = "  ·  ".join(x for x in (c.subheadline, c.handle) if x)
    tf, lines, lh = fit_text_block(
        draw,
        c.headline,
        family="sans",
        max_width_px=box_w,
        max_height_px=int(c.h * 0.44),
        max_size=int(60 * c.u),
        min_size=int(24 * c.u),
        max_lines=3,
        language=c.language,
        line_spacing=1.16,
    )
    ty = resolve_block_y(pos, h=c.h, block_h=lh * len(lines) + int(56 * c.u), top_y=pad, bottom_y=c.h - pad)
    end_y = draw_aligned_lines(
        draw, lines, tf, left_x=pad, box_w=box_w, y=ty, lh=lh, align=align, fill=(255, 255, 255, 255)
    )
    rx = resolve_line_x(align, left_x=pad, box_w=box_w, line_w=int(72 * c.u))
    draw.rectangle([rx, end_y + int(8 * c.u), rx + int(72 * c.u), end_y + int(12 * c.u)], fill=rgba(c.theme.accent))
    if foot:
        ff, flines, flh = fit_text_block(
            draw,
            foot,
            family="sans",
            max_width_px=box_w,
            max_height_px=int(36 * c.u),
            max_size=int(22 * c.u),
            min_size=int(13 * c.u),
            max_lines=1,
            bold=False,
            language=c.language,
        )
        draw_aligned_lines(
            draw,
            flines,
            ff,
            left_x=pad,
            box_w=box_w,
            y=end_y + int(22 * c.u),
            lh=flh,
            align=align,
            fill=(203, 213, 225, 255),
        )
    return base.convert("RGB")
