"""Twitch Neon HUD social thumbnail style renderer."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.extras.thumbnail.layout_controls import resolve_align, resolve_block_y, resolve_line_x, resolve_position
from app.extras.thumbnail.primitives import (
    draw_aligned_lines,
    draw_corner_brackets,
    draw_linear_scrim,
    draw_pill_badge,
    draw_scanlines,
    fit_photo,
    rgba,
    scrim_dir_for,
)
from app.extras.thumbnail.render_ctx import StyleRenderContext
from app.extras.thumbnail.text_fit import fit_text_block
from app.graphics.typography import load_multilingual_font


def render_twitch_neon_hud(c: StyleRenderContext) -> Image.Image:
    base = draw_scanlines(
        fit_photo(c.base_img, c.w, c.h, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance).convert("RGBA"),
        step=max(4, int(5 * c.u)),
        alpha=26,
    )
    if not c.overlay_text:
        return base.convert("RGB")
    pos = resolve_position(c.layout.text_position, "bottom")
    align = resolve_align(c.layout.text_align, "left")
    base = draw_linear_scrim(
        base,
        start_ratio=0.38 if pos != "top" else 0.52,
        max_alpha=225,
        direction=scrim_dir_for(pos),
        color=(10, 8, 20),
        strength=c.layout.scrim_strength,
    )
    draw = ImageDraw.Draw(base)
    draw_corner_brackets(
        draw, c.w, c.h, c.theme.accent, margin=int(24 * c.u), arm=int(64 * c.u), t=max(3, int(6 * c.u))
    )
    bf = load_multilingual_font("mono", int(22 * c.u), bold=True, text=c.badge, language=c.language)
    by = c.h - c.margin - int(110 * c.u) if pos == "top" else c.margin
    draw_pill_badge(
        draw,
        c.margin,
        by,
        c.badge,
        bf,
        bg=(14, 10, 28, 230),
        fg=rgba(c.theme.text),
        px=int(18 * c.u),
        py=int(10 * c.u),
        r=int(8 * c.u),
        dot=(244, 63, 94, 255),
    )
    box_w = c.w - c.margin * 2
    tf, lines, lh = fit_text_block(
        draw,
        c.headline,
        family="condensed",
        max_width_px=box_w,
        max_height_px=int(c.h * 0.36),
        max_size=int(66 * c.u),
        min_size=int(26 * c.u),
        max_lines=2,
        language=c.language,
        uppercase=True,
        line_spacing=1.1,
    )
    bar_h = max(6, int(10 * c.u))
    ty = resolve_block_y(
        pos, h=c.h, block_h=lh * len(lines) + int(28 * c.u), top_y=c.margin, bottom_y=c.h - int(100 * c.u)
    )
    bx = resolve_line_x(align, left_x=c.margin, box_w=box_w, line_w=int(160 * c.u))
    draw.polygon(
        [(bx, ty), (bx + int(160 * c.u), ty), (bx + int(146 * c.u), ty + bar_h), (bx, ty + bar_h)],
        fill=rgba(c.theme.accent),
    )
    draw_aligned_lines(
        draw,
        lines,
        tf,
        left_x=c.margin,
        box_w=box_w,
        y=ty + int(18 * c.u),
        lh=lh,
        align=align,
        fill=rgba(c.theme.text),
        shadow=int(4 * c.u),
        shadow_fill=rgba(c.theme.accent, 140),
    )
    hud = " // ".join(x for x in (c.subheadline or c.plat_aspect, c.handle or str(c.loc["vod_tag"])) if x)
    mf, mlines, mlh = fit_text_block(
        draw,
        hud,
        family="mono",
        max_width_px=box_w,
        max_height_px=int(32 * c.u),
        max_size=int(19 * c.u),
        min_size=int(12 * c.u),
        max_lines=1,
        language=c.language,
    )
    draw.rectangle([c.margin, c.h - int(74 * c.u), c.w - c.margin, c.h - int(72 * c.u)], fill=rgba(c.theme.accent, 160))
    draw_aligned_lines(
        draw,
        mlines,
        mf,
        left_x=c.margin,
        box_w=box_w,
        y=c.h - int(60 * c.u),
        lh=mlh,
        align=align,
        fill=rgba(c.theme.muted),
    )
    return base.convert("RGB")
