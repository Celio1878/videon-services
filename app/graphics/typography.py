"""Script-aware multilingual font resolution (including NotoSansCJK TTC faces) and line wrapping."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from PIL import ImageFont

from app.core.languages import contains_cjk, get_language_spec, is_cjk_language

FontFamilyId = Literal["condensed", "sans", "serif", "mono"]

_LATIN_FONT_CANDIDATES: dict[tuple[FontFamilyId, bool], list[str]] = {
    ("condensed", True): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    ("condensed", False): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Regular.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    ("sans", True): [
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
    ],
    ("sans", False): [
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
    ],
    ("serif", True): [
        "/usr/share/fonts/opentype/urw-base35/P052-Bold.otf",
        "/usr/share/fonts/opentype/urw-base35/C059-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    ("serif", False): [
        "/usr/share/fonts/opentype/urw-base35/P052-Roman.otf",
        "/usr/share/fonts/opentype/urw-base35/C059-Roman.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    ("mono", True): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Bold.otf",
    ],
    ("mono", False): [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Regular.otf",
    ],
}

_CJK_BOLD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Bold.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)

_CJK_REGULAR_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    *_CJK_BOLD_CANDIDATES,
)

_CJK_NO_LINE_START: frozenset[str] = frozenset("，。！？、；：》」』）】,.!?;:)]}")


@lru_cache(maxsize=16)
def resolve_cjk_font_face(ttc_hint: str, bold: bool) -> tuple[str, int] | None:
    """Locate the matching (font_path, face_index) inside installed NotoSansCJK TTC collections."""
    candidates = _CJK_BOLD_CANDIDATES if bold else _CJK_REGULAR_CANDIDATES
    hint_upper = (ttc_hint or "SC").upper()
    fallback_found: tuple[str, int] | None = None

    for fp in candidates:
        if not Path(fp).is_file():
            continue
        if fp.lower().endswith(".ttc"):
            for face_idx in range(10):
                try:
                    probe = ImageFont.truetype(fp, size=16, index=face_idx)
                    name = " ".join(str(part) for part in probe.getname()).upper()
                except OSError:
                    break
                if fallback_found is None:
                    fallback_found = (fp, face_idx)
                if hint_upper in name:
                    return (fp, face_idx)
        else:
            return (fp, 0)
    return fallback_found


def load_multilingual_font(
    family: FontFamilyId,
    size: int,
    *,
    bold: bool = True,
    text: str = "",
    language: str = "en",
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a Pillow TrueType font supporting both Latin diacritics and CJK (`zh`/`ja`) glyphs."""
    clamped = max(10, int(size))
    needs_cjk = is_cjk_language(language) or contains_cjk(text)
    if needs_cjk:
        hint = get_language_spec(language).cjk_ttc_hint or "SC"
        resolved = resolve_cjk_font_face(hint, bold)
        if resolved is not None:
            fp, face_idx = resolved
            try:
                return ImageFont.truetype(fp, size=clamped, index=face_idx)
            except OSError:
                pass

    for fp in _LATIN_FONT_CANDIDATES.get((family, bold), _LATIN_FONT_CANDIDATES[("sans", True)]):
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=clamped)
            except OSError:
                continue
    return ImageFont.load_default()


def _char_visual_width(ch: str) -> float:
    return 1.8 if (ord(ch) > 0x2E7F) else 1.0


def wrap_text_multilingual(text: str, *, max_units: int = 24, max_lines: int = 3) -> list[str]:
    """Wrap Latin text on word boundaries and CJK text by visual width units without orphan punctuation."""
    clean = (text or "").strip()
    if not clean:
        return ["VideOn Studio"]

    if not contains_cjk(clean):
        words = clean.split()
        lines: list[str] = []
        current = ""
        for word in words:
            cand = f"{current} {word}".strip()
            if len(cand) <= max_units:
                current = cand
            else:
                if current:
                    lines.append(current)
                current = word if len(word) <= max_units else f"{word[: max(1, max_units - 1)]}…"
                if len(lines) >= max_lines:
                    break
        if current and len(lines) < max_lines:
            lines.append(current)
        return lines[:max_lines] or [clean[:max_units]]

    # CJK width-aware wrapping
    lines_cjk: list[str] = []
    cur = ""
    cur_w = 0.0
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        cw = _char_visual_width(ch)
        if cur and cur_w + cw > float(max_units) and ch not in _CJK_NO_LINE_START:
            lines_cjk.append(cur)
            if len(lines_cjk) >= max_lines:
                if i < n:
                    prev = lines_cjk[-1]
                    lines_cjk[-1] = (prev[:-1] if len(prev) > 1 else prev) + "…"
                return lines_cjk
            cur = "" if ch.isspace() else ch
            cur_w = 0.0 if ch.isspace() else cw
        else:
            cur += ch
            cur_w += cw
        i += 1
    if cur and len(lines_cjk) < max_lines:
        lines_cjk.append(cur)
    return lines_cjk[:max_lines] or [clean]
