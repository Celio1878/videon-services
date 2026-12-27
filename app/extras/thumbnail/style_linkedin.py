"""LinkedIn Editorial social thumbnail style renderer."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.extras.thumbnail.layout_controls import resolve_align, resolve_block_y, resolve_line_x, resolve_position
from app.extras.thumbnail.photo_ops import render_gradient_backdrop
from app.extras.thumbnail.primitives import draw_aligned_lines, fit_photo, rgba
from app.extras.thumbnail.render_ctx import StyleRenderContext
from app.extras.thumbnail.text_fit import fit_text_block
from app.graphics.typography import load_multilingual_font


def render_linkedin_editorial(c: StyleRenderContext) -> Image.Image:
    canvas = render_gradient_backdrop(c.w, c.h, c.theme.bg_start, c.theme.bg_end, diagonal=True).convert("RGBA")
    if c.is_tall:
        ph = int(c.h * 0.56)
        canvas.paste(fit_photo(c.base_img, c.w, ph, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance), (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, ph, c.w, ph + max(4, int(6 * c.u))], fill=rgba(c.theme.accent))
        px, py, pw, mh = c.margin, ph + int(36 * c.u), c.w - c.margin * 2, c.h - ph - c.margin - int(90 * c.u)
    else:
        sx = int(c.w * 0.48)
        canvas.paste(fit_photo(c.base_img, c.w - sx, c.h, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance), (sx, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([sx - max(4, int(5 * c.u)), 0, sx, c.h], fill=rgba(c.theme.accent))
        px, py, pw, mh = c.margin, c.margin, sx - c.margin * 2, c.h - c.margin * 2 - int(80 * c.u)
    if not c.overlay_text:
        return canvas.convert("RGB")
    align = resolve_align(c.layout.text_align, "left")
    pos = resolve_position(c.layout.text_position, "top")
    rx = resolve_line_x(align, left_x=px, box_w=pw, line_w=int(56 * c.u))
    draw.rectangle([rx, py, rx + int(56 * c.u), py + max(4, int(6 * c.u))], fill=rgba(c.theme.accent))
    kf = load_multilingual_font("sans", int(19 * c.u), bold=True, text=c.badge, language=c.language)
    draw_aligned_lines(
        draw,
        [c.badge],
        kf,
        left_x=px,
        box_w=pw,
        y=py + int(18 * c.u),
        lh=int(24 * c.u),
        align=align,
        fill=rgba(c.theme.accent),
    )
    tf, lines, lh = fit_text_block(
        draw,
        c.headline,
        family="sans",
        max_width_px=pw,
        max_height_px=max(80, int(mh * 0.65)),
        max_size=int((50 if not c.is_tall else 56) * c.u),
        min_size=int(22 * c.u),
        max_lines=3,
        language=c.language,
        line_spacing=1.18,
    )
    ty = resolve_block_y(
        pos,
        h=c.h,
        block_h=lh * len(lines) + (int(76 * c.u) if c.subheadline else 0),
        top_y=py + int(54 * c.u),
        bottom_y=c.h - c.margin - int(54 * c.u),
    )
    end_y = draw_aligned_lines(draw, lines, tf, left_x=px, box_w=pw, y=ty, lh=lh, align=align, fill=rgba(c.theme.text))
    if c.subheadline:
        sf, slines, slh = fit_text_block(
            draw,
            c.subheadline,
            family="sans",
            max_width_px=pw,
            max_height_px=int(80 * c.u),
            max_size=int(22 * c.u),
            min_size=int(13 * c.u),
            max_lines=2,
            bold=False,
            language=c.language,
            line_spacing=1.32,
        )
        draw_aligned_lines(
            draw,
            slines,
            sf,
            left_x=px,
            box_w=pw,
            y=end_y + int(14 * c.u),
            lh=slh,
            align=align,
            fill=(203, 213, 225, 255),
        )
    fy = c.h - c.margin - int(28 * c.u)
    rule = Image.new("RGBA", (c.w, c.h), (0, 0, 0, 0))
    ImageDraw.Draw(rule).rectangle([px, fy - int(14 * c.u), px + pw, fy - int(12 * c.u)], fill=(71, 85, 105, 190))
    canvas = Image.alpha_composite(canvas, rule)
    ft = c.handle or str(c.loc["studio_tag"])
    ff = load_multilingual_font("mono", int(18 * c.u), bold=True, text=ft, language=c.language)
    draw_aligned_lines(
        ImageDraw.Draw(canvas),
        [ft],
        ff,
        left_x=px,
        box_w=pw,
        y=fy,
        lh=int(22 * c.u),
        align=align,
        fill=rgba(c.theme.muted),
    )
    return canvas.convert("RGB")
