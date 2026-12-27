"""Language prompt anchors, JSON cleanup, and English-leak heuristic detector."""

from __future__ import annotations

import re

from app.core.languages import contains_cjk, normalize_language_code

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

LANGUAGE_PROMPT_ANCHORS: dict[str, str] = {
    "en": "Write headline, subheadline, and badge STRICTLY in English.",
    "pt-BR": (
        "Escreva headline, subheadline e badge SOMENTE em Português Brasileiro natural "
        "(nunca em inglês). Escreva visual_prompt em inglês sem nenhum texto na imagem."
    ),
    "es": (
        "Escribe headline, subheadline y badge SOLAMENTE en Español natural "
        "(nunca en inglés). Escribe visual_prompt en inglés sin ningún texto en la imagen."
    ),
    "de": (
        "Schreibe headline, subheadline und badge AUSSCHLIESSLICH auf natürlichem Deutsch "
        "(niemals auf Englisch). Schreibe visual_prompt auf Englisch ohne Text im Bild."
    ),
    "zh": (
        "请务必只用自然流畅的简体中文编写 headline、subheadline 和 badge（禁止英文）。"
        "visual_prompt 请用英文描述无文字的电影感背景画面。"
    ),
    "fr": (
        "Rédigez headline, subheadline et badge STRICTEMENT en Français naturel "
        "(jamais en anglais). Rédigez visual_prompt en anglais sans aucun texte."
    ),
    "it": (
        "Scrivi headline, subheadline e badge ESCLUSIVAMENTE in Italiano naturale "
        "(mai in inglese). Scrivi visual_prompt in inglese senza testo nell'immagine."
    ),
}

_EN_STOP = frozenset(
    {
        "the",
        "and",
        "with",
        "for",
        "how",
        "your",
        "this",
        "from",
        "best",
        "guide",
        "master",
        "studio",
        "new",
        "video",
        "local",
        "build",
        "building",
    }
)
_TGT_STOP: dict[str, frozenset[str]] = {
    "pt-BR": frozenset({"de", "do", "da", "em", "para", "com", "como", "seu", "sua", "mais", "sem", "treino", "guia"}),
    "es": frozenset({"de", "del", "la", "el", "en", "para", "con", "cómo", "tu", "más", "sin", "guía", "entreno"}),
    "de": frozenset({"der", "die", "das", "und", "mit", "für", "wie", "dein", "ohne", "neu", "training", "anleitung"}),
    "fr": frozenset({"le", "la", "les", "de", "du", "et", "avec", "pour", "comment", "sans", "nouveau", "guide"}),
    "it": frozenset({"il", "la", "di", "del", "con", "per", "come", "senza", "nuovo", "video", "guida"}),
}


def clean_json_block(raw: str) -> str:
    cleaned = _THINK_RE.sub("", raw or "").strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
    if not starts:
        return cleaned
    start = min(starts)
    end = cleaned.rfind("]" if cleaned[start] == "[" else "}")
    return cleaned[start : end + 1] if end > start else cleaned


def looks_english_copy(headline: str, subheadline: str, target_lang: str) -> bool:
    """Return True when generated copy appears to have slipped into English."""
    lang = normalize_language_code(target_lang)
    if lang == "en":
        return False
    combined = f"{headline} {subheadline}".strip()
    if not combined:
        return False
    if lang == "zh":
        return not contains_cjk(combined)
    tokens = re.findall(r"[a-zA-ZÀ-ÿ]+", combined.lower())
    if len(tokens) < 2:
        return False
    en_hits = sum(1 for tok in tokens if tok in _EN_STOP)
    tgt_hits = sum(1 for tok in tokens if tok in _TGT_STOP.get(lang, frozenset()))
    has_non_ascii = any(ord(ch) > 127 for ch in combined)
    return en_hits >= 2 and tgt_hits == 0 and not has_non_ascii
