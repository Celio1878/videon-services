"""Magazine Cover social thumbnail style renderer."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.extras.thumbnail.layout_controls import resolve_align, resolve_block_y, resolve_position
from app.extras.thumbnail.primitives import draw_aligned_lines, draw_linear_scrim, fit_photo, rgba, scrim_dir_for
from app.extras.thumbnail.render_ctx import StyleRenderContext
from app.extras.thumbnail.text_fit import fit_text_block, format_display_case
from app.graphics.typography import load_multilingual_font


def render_magazine_cover(c: StyleRenderContext) -> Image.Image:
    base = fit_photo(c.base_img, c.w, c.h, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance).convert("RGBA")
    if not c.overlay_text:
        return base.convert("RGB")
    pos = resolve_position(c.layout.text_position, "bottom")
    align = resolve_align(c.layout.text_align, "left")
    base = draw_linear_scrim(
        base,
        start_ratio=0.45 if pos != "top" else 0.55,
        max_alpha=235,
        direction=scrim_dir_for(pos),
        color=(10, 9, 12),
        strength=c.layout.scrim_strength,
    )
    draw = ImageDraw.Draw(base)
    mh = int((112 if c.is_tall else 84) * c.u)
    draw.rectangle([0, 0, c.w, mh], fill=(10, 10, 14, 215))
    draw.rectangle([0, mh, c.w, mh + max(2, int(3 * c.u))], fill=rgba(c.theme.accent))
    mast = format_display_case(c.handle or str(c.loc["studio_tag"]), uppercase=True, language=c.language)
    mf = load_multilingual_font(
        "serif", int((42 if c.is_tall else 34) * c.u), bold=True, text=mast, language=c.language
    )
    draw.text((c.margin, int(22 * c.u)), mast[:22], fill=rgba(c.theme.text), font=mf)
    isf = load_multilingual_font("mono", int(18 * c.u), bold=True, text=c.badge, language=c.language)
    ib = draw.textbbox((0, 0), c.badge, font=isf)
    draw.text((c.w - c.margin - int(ib[2] - ib[0]), int(36 * c.u)), c.badge, fill=rgba(c.theme.accent), font=isf)
    draw.rectangle(
        [int(16 * c.u), int(16 * c.u), c.w - int(16 * c.u), c.h - int(16 * c.u)],
        outline=(255, 255, 255, 70),
        width=max(1, int(2 * c.u)),
    )
    box_w = c.w - c.margin * 2
    tf, lines, lh = fit_text_block(
        draw,
        c.headline,
        family="serif",
        max_width_px=box_w,
        max_height_px=int(c.h * 0.40),
        max_size=int((66 if c.is_tall else 56) * c.u),
        min_size=int(24 * c.u),
        max_lines=3,
        language=c.language,
        line_spacing=1.12,
    )
    ty = resolve_block_y(
        pos,
        h=c.h,
        block_h=lh * len(lines) + (int(56 * c.u) if c.subheadline else 0),
        top_y=mh + int(28 * c.u),
        bottom_y=c.h - c.margin,
    )
    end_y = draw_aligned_lines(
        draw, lines, tf, left_x=c.margin, box_w=box_w, y=ty, lh=lh, align=align, fill=(255, 255, 255, 255)
    )
    if c.subheadline:
        off = int(18 * c.u) if align == "left" else 0
        sf, slines, slh = fit_text_block(
            draw,
            c.subheadline,
            family="serif",
            max_width_px=box_w - off,
            max_height_px=int(50 * c.u),
            max_size=int(24 * c.u),
            min_size=int(14 * c.u),
            max_lines=1,
            bold=False,
            language=c.language,
        )
        if align == "left":
            draw.rectangle(
                [c.margin, end_y + int(10 * c.u), c.margin + int(5 * c.u), end_y + int(40 * c.u)],
                fill=rgba(c.theme.accent),
            )
        draw_aligned_lines(
            draw,
            slines,
            sf,
            left_x=c.margin + off,
            box_w=box_w - off,
            y=end_y + int(12 * c.u),
            lh=slh,
            align=align,
            fill=rgba(c.theme.muted),
        )
    return base.convert("RGB")
