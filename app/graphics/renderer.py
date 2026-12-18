"""Native 2560x1440@60fps and 1080x1920@60fps .ass caption compiler and overlay renderer."""

from __future__ import annotations

import html
import json
from pathlib import Path

from PIL import Image, ImageDraw

from app.models.schema import CaptionCue, OverlayElement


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
    font_size = 76 if width >= 2560 else 64
    margin_v = 110 if width >= 2560 else 280  # 9:16 safe-zone above Shorts UI
    primary = "&H0012B5F5" if theme == "bold-amber" else "&H00FFFFFF"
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
            f"Style: Default,Inter,{font_size},{primary},&H00FFFFFF,&H00101014,&H80000000,"
            f"-1,0,0,0,100,100,0,0,1,4,2,2,60,60,{margin_v},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
    events: list[str] = []
    for cue in cues:
        words = json.loads(cue.words_json or "[]")
        text_line = cue.text if language == cue.language else (cue.translated_text or cue.text)
        if words and language == cue.language:
            karaoke_parts = []
            for w in words:
                dur_cs = max(1, (int(w["end_ms"]) - int(w["start_ms"])) // 10)
                karaoke_parts.append(f"{{\\k{dur_cs}}}{w['text']}")
            dialogue_text = " ".join(karaoke_parts)
        else:
            dialogue_text = text_line
        events.append(f"Dialogue: 0,{_ass_time(cue.start_ms)},{_ass_time(cue.end_ms)},Default,,0,0,0,,{dialogue_text}")
    return header + "\n" + "\n".join(events) + "\n"


def render_overlay_card_assets(
    overlay: OverlayElement,
    *,
    out_dir: Path,
    canvas_width: int = 2560,
    canvas_height: int = 1440,
) -> tuple[Path, Path]:
    """Render deterministic SVG + alpha-channel PNG overlay card sized for 1440p60 compositing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(overlay.payload_json or "{}")
    body = str(payload.get("body", ""))
    safe_title = html.escape(overlay.title[:80])
    safe_body = html.escape(body[:240])

    svg_path = out_dir / f"{overlay.id}.svg"
    png_path = out_dir / f"{overlay.id}.png"

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width}" height="{canvas_height}" '
        f'viewBox="0 0 {canvas_width} {canvas_height}">\n'
        f'  <rect x="80" y="{canvas_height - 260}" width="920" height="170" rx="20" '
        f'fill="#090B12" fill-opacity="0.90" stroke="#F59E0B" stroke-width="4"/>\n'
        f'  <text x="120" y="{canvas_height - 190}" fill="#F59E0B" font-size="38" font-family="sans-serif" '
        f'font-weight="bold">{safe_title}</text>\n'
        f'  <text x="120" y="{canvas_height - 135}" fill="#E2E8F0" font-size="26" font-family="monospace">'
        f"{safe_body}</text>\n"
        f"</svg>\n"
    )
    svg_path.write_text(svg, encoding="utf-8")

    # Deterministic alpha-channel PNG via Pillow
    img = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    y0 = canvas_height - 260
    draw.rounded_rectangle(
        [80, y0, 1000, y0 + 170], radius=20, fill=(9, 11, 18, 230), outline=(245, 158, 11, 255), width=4
    )
    draw.text((120, y0 + 48), overlay.title[:80], fill=(245, 158, 11, 255))
    if body:
        draw.text((120, y0 + 104), body[:100], fill=(226, 232, 240, 255))
    img.save(png_path, format="PNG")
    return svg_path, png_path
