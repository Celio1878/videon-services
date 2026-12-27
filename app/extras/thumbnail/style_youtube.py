"""YouTube Bold Impact social thumbnail style renderer."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.extras.thumbnail.layout_controls import effective_text_box_w, resolve_align, resolve_block_y, resolve_position
from app.extras.thumbnail.primitives import (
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


def render_youtube_bold_impact(c: StyleRenderContext) -> Image.Image:
    base = fit_photo(c.base_img, c.w, c.h, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance).convert("RGBA")
    if not c.overlay_text:
        return base.convert("RGB")
    pos = resolve_position(c.layout.text_position, "bottom")
    align = resolve_align(c.layout.text_align, "left")
    base = draw_linear_scrim(base, start_ratio=0.72, max_alpha=205, direction="left", strength=c.layout.scrim_strength)
    base = draw_linear_scrim(
        base,
        start_ratio=0.45 if pos != "top" else 0.55,
        max_alpha=225,
        direction=scrim_dir_for(pos),
        strength=c.layout.scrim_strength,
    )
    slash = Image.new("RGBA", (c.w, c.h), (0, 0, 0, 0))
    sw = max(8, int(14 * c.u))
    ImageDraw.Draw(slash).polygon(
        [(0, c.h), (int(c.w * 0.14), c.h), (int(c.w * 0.24), 0), (int(c.w * 0.24) - sw, 0)],
        fill=rgba(c.theme.accent, 42),
    )
    base = Image.alpha_composite(base, slash)
    draw = ImageDraw.Draw(base)
    draw.rectangle([0, 0, c.w, max(6, int(10 * c.u))], fill=rgba(c.theme.accent))
    bf = load_multilingual_font("condensed", int(24 * c.u), bold=True, text=c.badge, language=c.language)
    by = c.h - c.margin - int(52 * c.u) if pos == "top" else c.margin
    draw_pill_badge(
        draw,
        c.margin,
        by,
        c.badge,
        bf,
        bg=rgba(c.theme.accent),
        fg=(10, 12, 20, 255),
        px=int(20 * c.u),
        py=int(10 * c.u),
        r=int(10 * c.u),
    )
    box_w = effective_text_box_w(c.w, c.margin, platform=c.plat_id, position=pos, align=align)
    meta = "  ·  ".join(x for x in (c.subheadline, c.handle) if x)
    mh = int(38 * c.u) if meta else 0
    tf, lines, lh = fit_text_block(
        draw,
        c.headline,
        family="condensed",
        max_width_px=box_w,
        max_height_px=int(c.h * 0.44),
        max_size=int((76 if not c.is_tall else 64) * c.u),
        min_size=int(28 * c.u),
        max_lines=3 if c.is_tall else 2,
        language=c.language,
        uppercase=True,
        line_spacing=1.08,
    )
    safe_b = c.h - int((96 if not c.is_tall else 180) * c.u)
    y0 = resolve_block_y(pos, h=c.h, block_h=lh * len(lines) + mh, top_y=c.margin, bottom_y=safe_b)
    end_y = draw_aligned_lines(
        draw,
        lines,
        tf,
        left_x=c.margin,
        box_w=box_w,
        y=y0,
        lh=lh,
        align=align,
        fill=rgba(c.theme.text),
        stroke=max(2, int(5 * c.u)),
        shadow=int(5 * c.u),
    )
    if meta:
        sf, slines, slh = fit_text_block(
            draw,
            meta,
            family="sans",
            max_width_px=box_w,
            max_height_px=int(42 * c.u),
            max_size=int(23 * c.u),
            min_size=int(14 * c.u),
            max_lines=1,
            language=c.language,
        )
        draw_aligned_lines(
            draw,
            slines,
            sf,
            left_x=c.margin,
            box_w=box_w,
            y=end_y + int(10 * c.u),
            lh=slh,
            align=align,
            fill=rgba(c.theme.muted),
        )
    return base.convert("RGB")
