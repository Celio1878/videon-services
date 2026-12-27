"""Unit tests for 7-language thumbnail resolution, localized export copy & prompt sanitization."""

from __future__ import annotations

from app.core.languages import SUPPORTED_LANGUAGE_CODES
from app.extras.thumbnail.backdrops import sanitize_diffusers_scene_prompt
from app.extras.thumbnail.localization import (
    LOCALIZED_THUMB_STRINGS,
    build_localized_export_thumbnail_copy,
    resolve_thumbnail_language,
)


def test_language_resolution_priority_and_all_7_locales() -> None:
    assert (
        resolve_thumbnail_language("es", project_primary_language="pt-BR", cue_languages=["de"], ui_language="fr")
        == "es"
    )
    assert (
        resolve_thumbnail_language("auto", project_primary_language="pt-BR", cue_languages=["de"], ui_language="fr")
        == "pt-BR"
    )
    assert (
        resolve_thumbnail_language(
            "auto", project_primary_language="auto", cue_languages=["de", "de", "fr"], ui_language="it"
        )
        == "de"
    )
    assert (
        resolve_thumbnail_language("auto", project_primary_language="auto", cue_languages=[], ui_language="fr") == "fr"
    )
    assert (
        resolve_thumbnail_language("auto", project_primary_language="auto", cue_languages=[], ui_language=None) == "en"
    )
    assert set(SUPPORTED_LANGUAGE_CODES) == set(LOCALIZED_THUMB_STRINGS.keys())


def test_localized_export_copy_and_prompt_sanitization() -> None:
    hl_pt, bdg_pt, sub_pt = build_localized_export_thumbnail_copy(
        project_name="Meu Treino",
        archetype="gym-workout",
        preset="1080p60",
        language="pt-BR",
        director_meta={"localized": {"pt-BR": {"seo_titles": ["Treino Pesado de Costas"]}}},
    )
    assert hl_pt == "Treino Pesado de Costas"
    assert bdg_pt == "TREINO"
    assert "Local AI Studio" not in sub_pt
    assert "TREINO" in sub_pt

    hl_zh, bdg_zh, sub_zh = build_localized_export_thumbnail_copy(
        project_name="剪辑实战",
        archetype="code-screen",
        preset="1440p60",
        language="zh",
        director_meta={},
    )
    assert hl_zh == "剪辑实战" and bdg_zh == "编程实录" and "母带" in sub_zh

    sanitized = sanitize_diffusers_scene_prompt("YouTube thumbnail magazine cover headline cyberpunk desk text")
    assert "thumbnail" not in sanitized.lower()
    assert "zero text" in sanitized.lower()
