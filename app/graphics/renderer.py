"""Native 2560x1440@60fps and 1080x1920@60fps .ass caption compiler and overlay renderer."""

from __future__ import annotations

import html
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.core.languages import get_language_spec, is_cjk_language
from app.graphics.typography import load_multilingual_font
from app.models.schema import CaptionCue, OverlayElement, TimelineClip


def _load_overlay_font(
    size: int,
    *,
    text: str = "",
    language: str = "en",
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return load_multilingual_font("sans", size, bold=True, text=text, language=language)


def resolve_cue_text(cue: CaptionCue, language: str) -> str:
    """Resolve cue text for `language` from source text, `translations_json`, or legacy `translated_text`."""
    if language == cue.language:
        return cue.text
    raw_map = getattr(cue, "translations_json", "{}") or "{}"
    try:
        parsed = json.loads(raw_map)
        if isinstance(parsed, dict) and isinstance(parsed.get(language), str) and parsed[language].strip():
            return str(parsed[language])
    except Exception:  # noqa: BLE001
        pass
    if cue.translated_text and language in ("en", "pt-BR"):
        return cue.translated_text
    return cue.text


_WORKOUT_PHASE_ACCENTS: dict[str, tuple[str, tuple[int, int, int, int]]] = {
    "stretching": ("#22D3EE", (34, 211, 238, 255)),
    "warmup": ("#EAB308", (234, 179, 8, 255)),
    "working_set": ("#F97316", (249, 115, 22, 255)),
    "pr_set": ("#F43F5E", (244, 63, 94, 255)),
    "cooldown": ("#10B981", (16, 185, 129, 255)),
    "setup_rest": ("#94A3B8", (148, 163, 184, 255)),
}


def format_workout_overlay_body(workout: dict[str, object], fallback_body: str = "") -> str:
    """Format structured workout metadata into a clean readable body string."""
    exercise = str(workout.get("exercise") or "").strip()
    weight = str(workout.get("weight") or "").strip()
    reps = str(workout.get("reps") or "").strip()
    rpe = str(workout.get("rpe") or "").strip()
    parts: list[str] = []
    if exercise:
        parts.append(exercise)
    load_rep = " × ".join(x for x in (weight, reps) if x)
    if load_rep:
        parts.append(load_rep)
    if rpe:
        rpe_label = rpe if rpe.upper().startswith("RPE") else f"RPE {rpe}"
        parts.append(rpe_label)
    if parts:
        return " · ".join(parts)
    return fallback_body


def resolve_overlay_text(overlay: OverlayElement, language: str | None = None) -> tuple[str, str]:
    """Resolve `(title, body)` for an overlay card, honoring `translations_json[language]` when present."""
    payload = json.loads(overlay.payload_json or "{}")
    base_title = overlay.title
    base_body = str(payload.get("body", ""))
    if not language or language == "auto":
        return base_title, base_body
    raw_tr = getattr(overlay, "translations_json", "{}") or "{}"
    try:
        parsed = json.loads(raw_tr)
        entry = parsed.get(language) if isinstance(parsed, dict) else None
        if isinstance(entry, dict):
            loc_title = str(entry.get("title") or base_title)
            loc_body = str(entry.get("body") if entry.get("body") is not None else base_body)
            return loc_title, loc_body
    except Exception:  # noqa: BLE001
        pass
    return base_title, base_body


def _ass_time(ms: int) -> str:
    total_cs = max(ms, 0) // 10
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(
    cues: list[CaptionCue],
    *,
    width: int = 2560,
    height: int = 1440,
    theme: str = "bold-amber",
    language: str = "pt-BR",
) -> str:
    """Compile word-level active-highlight ASS subtitles natively at 2560x1440 or 1080x1920."""
    is_portrait = height > width
    if is_portrait:
        font_size = 64
        margin_v = 280  # 9:16 safe-zone above Shorts UI
    elif width >= 2560:
        font_size = 76
        margin_v = 110
    else:
        scale = height / 1440.0
        font_size = max(44, int(round(76 * scale)))
        margin_v = max(60, int(round(110 * scale)))
    primary = "&H0012B5F5" if theme == "bold-amber" else "&H00FFFFFF"
    font_name = get_language_spec(language).ass_font_name
    cjk_lang = is_cjk_language(language)
    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Default,{font_name},{font_size},{primary},&H00FFFFFF,&H00101014,&H80000000,"
            f"-1,0,0,0,100,100,0,0,1,4,2,2,60,60,{margin_v},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
    events: list[str] = []
    for cue in cues:
        words = json.loads(cue.words_json or "[]")
        text_line = resolve_cue_text(cue, language)
        if words and language == cue.language:
            karaoke_parts = []
            for w in words:
                dur_cs = max(1, (int(w["end_ms"]) - int(w["start_ms"])) // 10)
                karaoke_parts.append(f"{{\\k{dur_cs}}}{w['text']}")
            dialogue_text = ("" if cjk_lang else " ").join(karaoke_parts)
        else:
            dialogue_text = text_line
        events.append(f"Dialogue: 0,{_ass_time(cue.start_ms)},{_ass_time(cue.end_ms)},Default,,0,0,0,,{dialogue_text}")
    return header + "\n" + "\n".join(events) + "\n"


def _shift_cue_words(
    words_json: str,
    *,
    clip_in: int,
    clip_out: int,
    offset_ms: int,
    speed: float = 1.0,
) -> str:
    spd = max(0.25, float(speed))
    words = json.loads(words_json or "[]")
    shifted: list[dict[str, object]] = []
    for w in words:
        w_s = int(w["start_ms"])
        w_e = int(w["end_ms"])
        if w_e <= clip_in or w_s >= clip_out:
            continue
        ns = max(0, offset_ms + int(round((max(clip_in, w_s) - clip_in) / spd)))
        ne = max(ns + 10, offset_ms + int(round((min(clip_out, w_e) - clip_in) / spd)))
        shifted.append({"text": w["text"], "start_ms": ns, "end_ms": ne})
    return json.dumps(shifted)


def remap_cues_to_clips(cues: list[CaptionCue], clips: list[TimelineClip]) -> list[CaptionCue]:
    """Remap source-time CaptionCues onto the assembled EDL timeline, honoring clip.speed."""
    enabled_clips = sorted(
        [c for c in clips if c.enabled and c.source_out_ms > c.source_in_ms],
        key=lambda c: c.timeline_start_ms,
    )
    if not cues or not enabled_clips:
        return cues

    remapped: list[CaptionCue] = []
    t_cursor = 0
    for clip in enabled_clips:
        spd = max(0.25, float(getattr(clip, "speed", 1.0)))
        clip_dur = clip.source_out_ms - clip.source_in_ms
        eff_dur = max(100, int(round(clip_dur / spd)))
        for cue in cues:
            if cue.end_ms <= clip.source_in_ms or cue.start_ms >= clip.source_out_ms:
                continue
            ov_s = max(clip.source_in_ms, cue.start_ms)
            ov_e = min(clip.source_out_ms, cue.end_ms)
            if ov_e <= ov_s:
                continue
            new_s = t_cursor + int(round((ov_s - clip.source_in_ms) / spd))
            new_e = max(new_s + 50, t_cursor + int(round((ov_e - clip.source_in_ms) / spd)))
            remapped.append(
                CaptionCue(
                    project_id=cue.project_id,
                    language=cue.language,
                    start_ms=new_s,
                    end_ms=new_e,
                    text=cue.text,
                    translated_text=cue.translated_text,
                    translations_json=getattr(cue, "translations_json", "{}") or "{}",
                    words_json=_shift_cue_words(
                        cue.words_json,
                        clip_in=clip.source_in_ms,
                        clip_out=clip.source_out_ms,
                        offset_ms=t_cursor,
                        speed=spd,
                    ),
                )
            )
        t_cursor += eff_dur
    return remapped or cues


def slice_cues_for_window(cues: list[CaptionCue], start_ms: int, end_ms: int) -> list[CaptionCue]:
    """Filter and shift CaptionCues into [0, end_ms - start_ms] for `-ss` trimmed Shorts."""
    if not cues or end_ms <= start_ms:
        return []
    sliced: list[CaptionCue] = []
    for cue in cues:
        if cue.end_ms <= start_ms or cue.start_ms >= end_ms:
            continue
        ov_s = max(start_ms, cue.start_ms)
        ov_e = min(end_ms, cue.end_ms)
        if ov_e <= ov_s:
            continue
        new_s = max(0, ov_s - start_ms)
        new_e = max(new_s + 50, ov_e - start_ms)
        sliced.append(
            CaptionCue(
                project_id=cue.project_id,
                language=cue.language,
                start_ms=new_s,
                end_ms=new_e,
                text=cue.text,
                translated_text=cue.translated_text,
                translations_json=getattr(cue, "translations_json", "{}") or "{}",
                words_json=_shift_cue_words(
                    cue.words_json,
                    clip_in=start_ms,
                    clip_out=end_ms,
                    offset_ms=0,
                ),
            )
        )
    return sliced


def render_overlay_card_assets(
    overlay: OverlayElement,
    *,
    out_dir: Path,
    canvas_width: int = 2560,
    canvas_height: int = 1440,
    language: str | None = None,
) -> tuple[Path, Path]:
    """Render deterministic SVG + alpha-channel PNG overlay card sized for 1080p/1440p compositing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    title_text, body = resolve_overlay_text(overlay, language)
    safe_title = html.escape(title_text[:80])
    safe_body = html.escape(body[:240])

    lang_suffix = f"_{language}" if (language and language != "auto") else ""
    svg_path = out_dir / f"{overlay.id}{lang_suffix}.svg"
    png_path = out_dir / f"{overlay.id}{lang_suffix}.png"

    payload = json.loads(overlay.payload_json or "{}")
    workout_meta = (
        payload.get("workout") if isinstance(payload, dict) and isinstance(payload.get("workout"), dict) else None
    )
    scale = canvas_height / 1440.0
    eff_lang = language if (language and language != "auto") else "en"

    if workout_meta is not None:
        phase = str(workout_meta.get("phase") or "working_set")
        accent_hex, accent_rgba = _WORKOUT_PHASE_ACCENTS.get(phase, _WORKOUT_PHASE_ACCENTS["working_set"])
        is_pr = bool(workout_meta.get("is_pr")) or phase == "pr_set"
        exercise = str(workout_meta.get("exercise") or "").strip() or body or title_text
        weight = str(workout_meta.get("weight") or "").strip()
        reps = str(workout_meta.get("reps") or "").strip()
        rpe = str(workout_meta.get("rpe") or "").strip()

        chips: list[str] = []
        if weight:
            chips.append(weight)
        if reps:
            chips.append(f"× {reps}" if weight else f"{reps} reps")
        if rpe:
            chips.append(rpe if rpe.upper().startswith("RPE") else f"RPE {rpe}")

        x0 = max(24, int(round(72 * scale)))
        box_w = max(380, int(round(980 * scale)))
        box_h = max(112, int(round((220 if chips else 172) * scale)))
        y0 = max(20, canvas_height - int(round((300 if chips else 255) * scale)))
        radius = max(10, int(round(18 * scale)))
        bar_w = max(6, int(round(12 * scale)))
        pad_x = max(20, int(round(36 * scale)))
        text_x = x0 + bar_w + pad_x
        kicker_size = max(13, int(round(24 * scale)))
        head_size = max(20, int(round(44 * scale)))
        chip_size = max(13, int(round(22 * scale)))

        safe_ex = html.escape(exercise[:64])
        safe_kicker = html.escape(title_text[:40])
        pr_svg = (
            f'  <rect x="{text_x + max(120, int(round(len(title_text[:24]) * kicker_size * 0.72 + 44 * scale)))}" '
            f'y="{y0 + int(round(24 * scale))}" width="{int(round(78 * scale))}" height="{int(round(38 * scale))}" '
            f'rx="{int(round(10 * scale))}" fill="#F43F5E"/>\n'
            f'  <text x="{text_x + max(120, int(round(len(title_text[:24]) * kicker_size * 0.72 + 64 * scale)))}" '
            f'y="{y0 + int(round(51 * scale))}" fill="#FFFFFF" font-size="{kicker_size}" font-weight="bold">PR</text>\n'
            if is_pr
            else ""
        )
        chip_svg = (
            f'  <text x="{text_x}" y="{y0 + box_h - int(round(28 * scale))}" fill="#E2E8F0" '
            f'font-size="{chip_size}" font-family="Noto Sans CJK SC, monospace">'
            f"{html.escape('  •  '.join(chips))}</text>\n"
            if chips
            else ""
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width}" height="{canvas_height}" '
            f'viewBox="0 0 {canvas_width} {canvas_height}">\n'
            f'  <rect x="{x0}" y="{y0}" width="{box_w}" height="{box_h}" rx="{radius}" '
            f'fill="#090B12" fill-opacity="0.92" stroke="{accent_hex}" '
            f'stroke-width="{max(2, int(round(3 * scale)))}"/>\n'
            f'  <rect x="{x0}" y="{y0}" width="{bar_w}" height="{box_h}" rx="{radius // 2}" fill="{accent_hex}"/>\n'
            f'  <text x="{text_x}" y="{y0 + int(round(51 * scale))}" fill="{accent_hex}" font-size="{kicker_size}" '
            f'font-family="Noto Sans CJK SC, sans-serif" font-weight="bold">{safe_kicker}</text>\n'
            f"{pr_svg}"
            f'  <text x="{text_x}" y="{y0 + int(round(122 * scale))}" fill="#FFFFFF" font-size="{head_size}" '
            f'font-family="Noto Sans CJK SC, sans-serif" font-weight="bold">{safe_ex}</text>\n'
            f"{chip_svg}"
            f"</svg>\n"
        )
        svg_path.write_text(svg, encoding="utf-8")

        img = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        kicker_font = _load_overlay_font(kicker_size, text=title_text, language=eff_lang)
        head_font = _load_overlay_font(head_size, text=exercise, language=eff_lang)
        chip_font = _load_overlay_font(chip_size, text=" ".join(chips), language=eff_lang)

        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=radius,
            fill=(9, 11, 18, 232),
            outline=accent_rgba,
            width=max(2, int(round(3 * scale))),
        )
        draw.rounded_rectangle([x0, y0, x0 + bar_w, y0 + box_h], radius=max(4, radius // 2), fill=accent_rgba)

        pill_y = y0 + max(12, int(round(24 * scale)))
        pill_h = max(24, int(round(38 * scale)))
        k_bbox = draw.textbbox((0, 0), title_text[:32], font=kicker_font)
        k_w = max(60, int(k_bbox[2] - k_bbox[0]) + max(18, int(round(30 * scale))))
        draw.rounded_rectangle(
            [text_x, pill_y, text_x + k_w, pill_y + pill_h],
            radius=max(6, int(round(10 * scale))),
            fill=(accent_rgba[0], accent_rgba[1], accent_rgba[2], 45),
            outline=accent_rgba,
            width=max(1, int(round(2 * scale))),
        )
        draw.text(
            (text_x + max(9, int(round(15 * scale))), pill_y + max(3, int(round(5 * scale)))),
            title_text[:32],
            fill=accent_rgba,
            font=kicker_font,
        )
        if is_pr:
            pr_x = text_x + k_w + max(8, int(round(14 * scale)))
            pr_w = max(46, int(round(74 * scale)))
            draw.rounded_rectangle(
                [pr_x, pill_y, pr_x + pr_w, pill_y + pill_h],
                radius=max(6, int(round(10 * scale))),
                fill=(244, 63, 94, 255),
            )
            draw.text(
                (pr_x + max(10, int(round(16 * scale))), pill_y + max(3, int(round(5 * scale)))),
                "PR",
                fill=(255, 255, 255, 255),
                font=kicker_font,
            )

        draw.text(
            (text_x, pill_y + pill_h + max(10, int(round(18 * scale)))),
            exercise[:64],
            fill=(255, 255, 255, 255),
            font=head_font,
        )
        if chips:
            chip_y = y0 + box_h - max(30, int(round(52 * scale)))
            cx_cur = text_x
            for ch in chips:
                c_bbox = draw.textbbox((0, 0), ch, font=chip_font)
                c_w = max(44, int(c_bbox[2] - c_bbox[0]) + max(16, int(round(26 * scale))))
                c_h = max(24, int(round(36 * scale)))
                draw.rounded_rectangle(
                    [cx_cur, chip_y, cx_cur + c_w, chip_y + c_h],
                    radius=max(6, int(round(8 * scale))),
                    fill=(30, 41, 59, 230),
                    outline=(71, 85, 105, 255),
                    width=1,
                )
                draw.text(
                    (cx_cur + max(8, int(round(13 * scale))), chip_y + max(3, int(round(5 * scale)))),
                    ch,
                    fill=(226, 232, 240, 255),
                    font=chip_font,
                )
                cx_cur += c_w + max(8, int(round(14 * scale)))

        img.save(png_path, format="PNG")
        return svg_path, png_path

    x0 = max(24, int(round(80 * scale)))
    box_w = max(360, int(round(920 * scale)))
    box_h = max(90, int(round(170 * scale)))
    y0 = max(20, canvas_height - int(round(260 * scale)))
    radius = max(8, int(round(20 * scale)))
    stroke_w = max(2, int(round(4 * scale)))
    text_x = x0 + max(16, int(round(40 * scale)))
    title_size = max(18, int(round(38 * scale)))
    body_size = max(14, int(round(26 * scale)))

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width}" height="{canvas_height}" '
        f'viewBox="0 0 {canvas_width} {canvas_height}">\n'
        f'  <rect x="{x0}" y="{y0}" width="{box_w}" height="{box_h}" rx="{radius}" '
        f'fill="#090B12" fill-opacity="0.90" stroke="#F59E0B" stroke-width="{stroke_w}"/>\n'
        f'  <text x="{text_x}" y="{y0 + int(round(70 * scale))}" fill="#F59E0B" font-size="{title_size}" '
        f'font-family="Noto Sans CJK SC, Noto Sans CJK JP, sans-serif" font-weight="bold">{safe_title}</text>\n'
        f'  <text x="{text_x}" y="{y0 + int(round(125 * scale))}" fill="#E2E8F0" font-size="{body_size}" '
        f'font-family="Noto Sans CJK SC, Noto Sans CJK JP, monospace">{safe_body}</text>\n'
        f"</svg>\n"
    )
    svg_path.write_text(svg, encoding="utf-8")

    # Deterministic alpha-channel PNG via Pillow with script-aware TrueType/CJK typography
    eff_lang = language if (language and language != "auto") else "en"
    img = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    title_font = _load_overlay_font(title_size, text=title_text, language=eff_lang)
    body_font = _load_overlay_font(body_size, text=body, language=eff_lang)
    draw.rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + box_h],
        radius=radius,
        fill=(9, 11, 18, 230),
        outline=(245, 158, 11, 255),
        width=stroke_w,
    )
    draw.text(
        (text_x, y0 + max(14, int(round(36 * scale)))),
        title_text[:80],
        fill=(245, 158, 11, 255),
        font=title_font,
    )
    if body:
        draw.text((text_x, y0 + max(48, int(round(98 * scale)))), body[:100], fill=(226, 232, 240, 255), font=body_font)
    img.save(png_path, format="PNG")
    return svg_path, png_path
