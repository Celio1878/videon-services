"""Split-Screen Collage social thumbnail style renderer."""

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


def _fallback_secondary(base_img: Image.Image | None) -> Image.Image | None:
    if base_img is None:
        return None
    bw, bh = base_img.size
    return base_img.crop((int(bw * 0.14), int(bh * 0.08), int(bw * 0.86), int(bh * 0.82)))


def render_split_screen_collage(c: StyleRenderContext) -> Image.Image:
    canvas = Image.new("RGB", (c.w, c.h), c.theme.bg_start)
    sec = c.secondary_img if c.secondary_img is not None else _fallback_secondary(c.base_img)
    dt = max(6, int(10 * c.u))
    if c.is_tall:
        hh = c.h // 2
        canvas.paste(fit_photo(c.base_img, c.w, hh, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance), (0, 0))
        canvas.paste(fit_photo(sec, c.w, c.h - hh, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance), (0, hh))
        base = canvas.convert("RGBA")
        draw = ImageDraw.Draw(base)
        draw.rectangle([0, hh - dt // 2, c.w, hh + dt // 2], fill=rgba(c.theme.accent))
        by, rad = int(hh - int(26 * c.u)), int(24 * c.u)
    else:
        hw, slant = c.w // 2, int(38 * c.u)
        canvas.paste(fit_photo(c.base_img, hw, c.h, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance), (0, 0))
        canvas.paste(fit_photo(sec, c.w - hw, c.h, c.theme.bg_start, c.theme.bg_end, enhance=c.enhance), (hw, 0))
        base = canvas.convert("RGBA")
        draw = ImageDraw.Draw(base)
        draw.polygon(
            [
                (hw + slant - dt // 2, 0),
                (hw + slant + dt // 2, 0),
                (hw - slant + dt // 2, c.h),
                (hw - slant - dt // 2, c.h),
            ],
            fill=rgba(c.theme.accent),
        )
        by, rad = int(c.margin), int(22 * c.u)
    bf = load_multilingual_font("condensed", int(25 * c.u), bold=True, text=c.badge, language=c.language)
    bb = draw.textbbox((0, 0), c.badge, font=bf)
    bw = int(bb[2] - bb[0]) + int(40 * c.u)
    draw_pill_badge(
        draw,
        int((c.w - bw) // 2),
        by,
        c.badge,
        bf,
        bg=rgba(c.theme.accent),
        fg=(10, 12, 20, 255),
        px=int(20 * c.u),
        py=int(10 * c.u),
        r=rad,
    )
    if not c.overlay_text:
        return base.convert("RGB")
    pos = resolve_position(c.layout.text_position, "bottom")
    align = resolve_align(c.layout.text_align, "left")
    base = draw_linear_scrim(
        base,
        start_ratio=0.58 if pos != "top" else 0.48,
        max_alpha=235,
        direction=scrim_dir_for(pos),
        strength=c.layout.scrim_strength,
    )
    draw = ImageDraw.Draw(base)
    box_w = effective_text_box_w(c.w, c.margin, platform=c.plat_id, position=pos, align=align)
    meta = "  ·  ".join(x for x in (c.subheadline, c.handle) if x)
    tf, lines, lh = fit_text_block(
        draw,
        c.headline,
        family="condensed",
        max_width_px=box_w,
        max_height_px=int(c.h * 0.36),
        max_size=int(62 * c.u),
        min_size=int(26 * c.u),
        max_lines=2,
        language=c.language,
        uppercase=True,
        line_spacing=1.1,
    )
    y0 = resolve_block_y(
        pos, h=c.h, block_h=lh * len(lines) + (int(34 * c.u) if meta else 0), top_y=c.margin, bottom_y=c.h - c.margin
    )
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
        stroke=max(2, int(4 * c.u)),
    )
    if meta:
        sf, slines, slh = fit_text_block(
            draw,
            meta,
            family="sans",
            max_width_px=box_w,
            max_height_px=int(36 * c.u),
            max_size=int(21 * c.u),
            min_size=int(13 * c.u),
            max_lines=1,
            language=c.language,
        )
        draw_aligned_lines(
            draw,
            slines,
            sf,
            left_x=c.margin,
            box_w=box_w,
            y=end_y + int(6 * c.u),
            lh=slh,
            align=align,
            fill=rgba(c.theme.muted),
        )
    return base.convert("RGB")
