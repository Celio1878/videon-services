"""Multilingual language resolution and export copy builders for thumbnails."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from app.core.languages import LanguageCodeLiteral, normalize_language_code
from app.extras.thumbnail.localization_data import LOCALIZED_THUMB_STRINGS as _BASE
from app.extras.thumbnail.localization_extra import LOCALIZED_THUMB_STRINGS_EXTRA as _EXTRA

LOCALIZED_THUMB_STRINGS: dict[str, dict[str, Any]] = {**_BASE, **_EXTRA}


def get_localized_thumb_strings(language: str | None) -> dict[str, Any]:
    """Return localized fallback chrome tokens and archetype badges for any supported code."""
    return LOCALIZED_THUMB_STRINGS[normalize_language_code(language)]


def resolve_thumbnail_language(
    requested: str | None,
    *,
    project_primary_language: str | None = None,
    cue_languages: Sequence[str] = (),
    ui_language: str | None = None,
) -> LanguageCodeLiteral:
    """Resolve thumbnail language: explicit -> project -> majority cue -> UI -> en."""
    if requested and requested.strip().lower() != "auto":
        return normalize_language_code(requested)
    if project_primary_language and project_primary_language.strip().lower() != "auto":
        return normalize_language_code(project_primary_language)
    valid_cues = [normalize_language_code(c) for c in cue_languages if c and c.strip().lower() != "auto"]
    if valid_cues:
        return Counter(valid_cues).most_common(1)[0][0]
    if ui_language and ui_language.strip().lower() != "auto":
        return normalize_language_code(ui_language)
    return "en"


def build_localized_export_thumbnail_copy(
    *,
    project_name: str,
    archetype: str,
    preset: str,
    language: str,
    director_meta: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Return localized (headline, badge, subheadline) for auto-generated export thumbnails."""
    lang = normalize_language_code(language)
    loc = get_localized_thumb_strings(lang)
    meta = director_meta or {}
    headline = ""
    loc_map = meta.get("localized")
    if isinstance(loc_map, dict) and isinstance(loc_map.get(lang), dict):
        titles = loc_map[lang].get("seo_titles")
        if isinstance(titles, list) and titles and str(titles[0]).strip():
            headline = str(titles[0]).strip()
    if not headline and lang in ("pt-BR", "en"):
        key = "seo_titles_pt" if lang == "pt-BR" else "seo_titles_en"
        alt = meta.get(key)
        if isinstance(alt, list) and alt and str(alt[0]).strip():
            headline = str(alt[0]).strip()
    if not headline:
        headline = (project_name or str(loc["fallback_headline"])).strip()
    arch_badge = str(loc["archetype_badges"].get(archetype, archetype.upper()))
    res_label = "1440p 60fps" if preset == "1440p60" else "1080p 60fps"
    subheadline = f"{res_label} {loc['master_label']} · {arch_badge}"
    return headline[:68], arch_badge[:26], subheadline[:96]
