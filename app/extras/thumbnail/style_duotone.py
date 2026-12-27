"""Dark Duotone Tech social thumbnail style renderer."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.extras.thumbnail.layout_controls import resolve_align, resolve_block_y, resolve_position
from app.extras.thumbnail.primitives import (
    apply_duotone,
    draw_aligned_lines,
    draw_dot_grid,
    draw_linear_scrim,
    fit_photo,
    rgba,
)
from app.extras.thumbnail.render_ctx import StyleRenderContext
from app.extras.thumbnail.text_fit import fit_text_block
from app.graphics.typography import load_multilingual_font


def render_dark_duotone_tech(c: StyleRenderContext) -> Image.Image:
    raw = fit_photo(c.base_img, c.w, c.h, c.theme.bg_start, c.theme.bg_end, enhance=False)
    base = draw_dot_grid(
        apply_duotone(raw, c.theme.bg_start, c.theme.accent).convert("RGBA"),
        c.theme.text,
        spacing=max(24, int(36 * c.u)),
        alpha=28,
    )
    if not c.overlay_text:
        return base.convert("RGB")
    pos = resolve_position(c.layout.text_position, "bottom")
    align = resolve_align(c.layout.text_align, "left")
    base = draw_linear_scrim(
        base,
        start_ratio=0.35,
        max_alpha=210,
        direction="top" if pos == "top" else "bottom",
        color=(6, 10, 18),
        strength=c.layout.scrim_strength,
    )
    draw = ImageDraw.Draw(base)
    pad = int(34 * c.u)
    inner_w = max(120, c.w - c.margin * 2 - pad * 2)
    tf, lines, lh = fit_text_block(
        draw,
        c.headline,
        family="mono",
        max_width_px=inner_w,
        max_height_px=int(c.h * 0.38),
        max_size=int(54 * c.u),
        min_size=int(22 * c.u),
        max_lines=3,
        language=c.language,
        line_spacing=1.2,
    )
    card_h = lh * len(lines) + int(130 * c.u)
    cy = resolve_block_y(pos, h=c.h, block_h=card_h, top_y=c.margin, bottom_y=c.h - c.margin)
    draw.rounded_rectangle(
        [c.margin, cy, c.w - c.margin, cy + card_h],
        radius=int(18 * c.u),
        fill=(8, 12, 22, 215),
        outline=rgba(c.theme.accent, 180),
        width=max(2, int(3 * c.u)),
    )
    kf = load_multilingual_font("mono", int(20 * c.u), bold=True, text=c.badge, language=c.language)
    draw_aligned_lines(
        draw,
        [f"> {c.badge}"],
        kf,
        left_x=c.margin + pad,
        box_w=inner_w,
        y=cy + int(24 * c.u),
        lh=int(26 * c.u),
        align=align,
        fill=rgba(c.theme.accent),
    )
    draw_aligned_lines(
        draw,
        lines,
        tf,
        left_x=c.margin + pad,
        box_w=inner_w,
        y=cy + int(62 * c.u),
        lh=lh,
        align=align,
        fill=rgba(c.theme.text),
    )
    foot = "  |  ".join(x for x in (c.subheadline, c.handle or str(c.loc["local_tag"])) if x)
    ff, flines, flh = fit_text_block(
        draw,
        foot,
        family="mono",
        max_width_px=inner_w,
        max_height_px=int(32 * c.u),
        max_size=int(19 * c.u),
        min_size=int(12 * c.u),
        max_lines=1,
        bold=False,
        language=c.language,
    )
    draw_aligned_lines(
        draw,
        flines,
        ff,
        left_x=c.margin + pad,
        box_w=inner_w,
        y=cy + card_h - int(40 * c.u),
        lh=flh,
        align=align,
        fill=rgba(c.theme.muted),
    )
    return base.convert("RGB")
