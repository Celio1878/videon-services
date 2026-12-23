"""Central language registry for VideOn's 7 first-class supported languages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

LanguageCodeLiteral = Literal["en", "pt-BR", "es", "de", "zh", "fr", "it"]
LanguageHintLiteral = Literal["auto", "en", "pt-BR", "es", "de", "zh", "fr", "it"]
AdrDubLanguageLiteral = Literal["off", "en", "pt-BR", "es", "de", "zh", "fr", "it"]
AdrDubModeLiteral = Literal["replace_voice", "voiceover_duck", "multi_track"]

SUPPORTED_LANGUAGE_CODES: tuple[LanguageCodeLiteral, ...] = (
    "en",
    "pt-BR",
    "es",
    "de",
    "zh",
    "fr",
    "it",
)

EN_FILLERS: frozenset[str] = frozenset({"um", "uh", "er", "ah", "like", "you know"})


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    """Declarative metadata for STT, AI Director, subtitles, CJK fonts, TTS & overlays."""

    code: LanguageCodeLiteral
    iso639_2: str
    whisper_code: str
    label_en: str
    label_native: str
    is_cjk: bool
    ass_font_name: str
    cjk_ttc_hint: str | None
    kokoro_lang_code: str | None
    kokoro_default_voice: str | None
    piper_voice_relpath: str | None
    filler_tokens: frozenset[str]
    set_prefix: str
    step_prefix: str
    timelapse_label: str
    live_session_label: str
    stt_prompt_prefix: str


LANGUAGE_REGISTRY: dict[str, LanguageSpec] = {
    "en": LanguageSpec(
        code="en",
        iso639_2="eng",
        whisper_code="en",
        label_en="English",
        label_native="English",
        is_cjk=False,
        ass_font_name="Inter",
        cjk_ttc_hint=None,
        kokoro_lang_code="a",
        kokoro_default_voice="af_heart",
        piper_voice_relpath="en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        filler_tokens=EN_FILLERS,
        set_prefix="SET",
        step_prefix="STEP",
        timelapse_label="Timelapse",
        live_session_label="Live Session · Music-Safe Master",
        stt_prompt_prefix="English technical and creator commentary transcript",
    ),
    "pt-BR": LanguageSpec(
        code="pt-BR",
        iso639_2="por",
        whisper_code="pt",
        label_en="Portuguese (Brazil)",
        label_native="Português (BR)",
        is_cjk=False,
        ass_font_name="Inter",
        cjk_ttc_hint=None,
        kokoro_lang_code="p",
        kokoro_default_voice="pf_dora",
        piper_voice_relpath="pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx",
        filler_tokens=frozenset({"é", "tipo", "hã", "ahm", "eh", "né", "então"}),
        set_prefix="SÉRIE",
        step_prefix="PASSO",
        timelapse_label="Timelapse",
        live_session_label="Sessão ao Vivo · Master Musical",
        stt_prompt_prefix="Transcrição em português brasileiro com termos técnicos",
    ),
    "es": LanguageSpec(
        code="es",
        iso639_2="spa",
        whisper_code="es",
        label_en="Spanish",
        label_native="Español",
        is_cjk=False,
        ass_font_name="Inter",
        cjk_ttc_hint=None,
        kokoro_lang_code="e",
        kokoro_default_voice="ef_dora",
        piper_voice_relpath="es/es_MX/claude/high/es_MX-claude-high.onnx",
        filler_tokens=frozenset({"eh", "este", "pues", "bueno", "o sea", "mm"}),
        set_prefix="SERIE",
        step_prefix="PASO",
        timelapse_label="Cámara rápida",
        live_session_label="Sesión en Vivo · Master Musical",
        stt_prompt_prefix="Transcripción en español con términos técnicos",
    ),
    "de": LanguageSpec(
        code="de",
        iso639_2="deu",
        whisper_code="de",
        label_en="German",
        label_native="Deutsch",
        is_cjk=False,
        ass_font_name="Inter",
        cjk_ttc_hint=None,
        kokoro_lang_code=None,
        kokoro_default_voice=None,
        piper_voice_relpath="de/de_DE/thorsten/high/de_DE-thorsten-high.onnx",
        filler_tokens=frozenset({"äh", "ähm", "hm", "also", "halt", "quasi"}),
        set_prefix="SATZ",
        step_prefix="SCHRITT",
        timelapse_label="Zeitraffer",
        live_session_label="Live-Session · Musik-Master",
        stt_prompt_prefix="Deutsches Transkript mit englischen Fachbegriffen",
    ),
    "zh": LanguageSpec(
        code="zh",
        iso639_2="zho",
        whisper_code="zh",
        label_en="Chinese (Simplified)",
        label_native="中文（简体）",
        is_cjk=True,
        ass_font_name="Noto Sans CJK SC",
        cjk_ttc_hint="SC",
        kokoro_lang_code="z",
        kokoro_default_voice="zf_xiaobei",
        piper_voice_relpath="zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx",
        filler_tokens=frozenset({"呃", "嗯", "那个", "就是", "然后"}),
        set_prefix="第",
        step_prefix="步骤",
        timelapse_label="延时",
        live_session_label="现场演奏 · 音乐母带",
        stt_prompt_prefix="简体中文技术与创作解说字幕，保留英文术语",
    ),
    "fr": LanguageSpec(
        code="fr",
        iso639_2="fra",
        whisper_code="fr",
        label_en="French",
        label_native="Français",
        is_cjk=False,
        ass_font_name="Inter",
        cjk_ttc_hint=None,
        kokoro_lang_code="f",
        kokoro_default_voice="ff_siwis",
        piper_voice_relpath="fr/fr_FR/tom/medium/fr_FR-tom-medium.onnx",
        filler_tokens=frozenset({"euh", "ben", "bah", "du coup", "genre"}),
        set_prefix="SÉRIE",
        step_prefix="ÉTAPE",
        timelapse_label="Accéléré",
        live_session_label="Session Live · Master Musical",
        stt_prompt_prefix="Transcription en français avec termes techniques",
    ),
    "it": LanguageSpec(
        code="it",
        iso639_2="ita",
        whisper_code="it",
        label_en="Italian",
        label_native="Italiano",
        is_cjk=False,
        ass_font_name="Inter",
        cjk_ttc_hint=None,
        kokoro_lang_code="i",
        kokoro_default_voice="if_sara",
        piper_voice_relpath="it/it_IT/riccardo/x_low/it_IT-riccardo-x_low.onnx",
        filler_tokens=frozenset({"ehm", "cioè", "tipo", "allora", "insomma"}),
        set_prefix="SERIE",
        step_prefix="PASSO",
        timelapse_label="Timelapse",
        live_session_label="Sessione Live · Master Musicale",
        stt_prompt_prefix="Trascrizione in italiano con termini tecnici",
    ),
}

_ALIAS_MAP: dict[str, LanguageCodeLiteral] = {
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "pt": "pt-BR",
    "pt-br": "pt-BR",
    "pt_br": "pt-BR",
    "pt-pt": "pt-BR",
    "es": "es",
    "es-es": "es",
    "es-mx": "es",
    "de": "de",
    "de-de": "de",
    "zh": "zh",
    "zh-cn": "zh",
    "zh-hans": "zh",
    "zh-tw": "zh",
    "zh-hk": "zh",
    "fr": "fr",
    "fr-fr": "fr",
    "it": "it",
    "it-it": "it",
}

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_ACRONYM_TOKENS: frozenset[str] = frozenset(
    {"PR", "RDL", "OHP", "DB", "BB", "KB", "AI", "PC", "CPU", "GPU", "PCB", "FPS", "OBS", "HDR", "LUT", "SSD", "NVME"}
)


def normalize_language_code(raw: str | None) -> LanguageCodeLiteral:
    """Normalize arbitrary Whisper/BCP-47 language strings into one of VideOn's 7 codes."""
    if not raw:
        return "en"
    key = raw.strip().lower().replace("_", "-")
    if key in _ALIAS_MAP:
        return _ALIAS_MAP[key]
    base = key.split("-", 1)[0]
    if base in _ALIAS_MAP:
        return _ALIAS_MAP[base]
    return "en"


def to_whisper_language(hint: str | None) -> str | None:
    """Convert a VideOn language hint into faster-whisper's ISO-639-1 language argument (None for auto)."""
    if not hint or hint.strip().lower() == "auto":
        return None
    norm = normalize_language_code(hint)
    return LANGUAGE_REGISTRY[norm].whisper_code


def get_language_spec(code: str | None) -> LanguageSpec:
    """Return LanguageSpec for any supported code/alias, defaulting safely to `en`."""
    return LANGUAGE_REGISTRY[normalize_language_code(code)]


def is_cjk_language(code: str | None) -> bool:
    """Return True when the normalized language uses CJK script (`zh`)."""
    return get_language_spec(code).is_cjk


def contains_cjk(text: str) -> bool:
    """Return True when text contains Han, Hiragana, or Katakana characters."""
    return bool(text and _CJK_RE.search(text))


def format_set_title(set_idx: int, language: str = "en") -> str:
    """Format a workout set card title (`SET 01`, `SÉRIE 01`, `SATZ 01`, `第 01 组`, etc.)."""
    spec = get_language_spec(language)
    if spec.code == "zh":
        return f"第 {set_idx:02d} 组"
    return f"{spec.set_prefix} {set_idx:02d}"


def format_step_title(step_idx: int, language: str = "en") -> str:
    """Format a maintenance step card title (`STEP 01`, `PASSO 01`, `SCHRITT 01`, `步骤 01`, etc.)."""
    spec = get_language_spec(language)
    return f"{spec.step_prefix} {step_idx:02d}"


def humanize_media_stem(stem: str) -> str:
    """Convert raw filenames like `crucifixo_maquina_1` into clean display titles (`Crucifixo Maquina 1`)."""
    cleaned = re.sub(r"[_\-.]+", " ", (stem or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "Exercise"
    parts: list[str] = []
    for tok in cleaned.split(" "):
        if tok.upper() in _ACRONYM_TOKENS:
            parts.append(tok.upper())
        elif tok.isdigit():
            parts.append(tok)
        else:
            parts.append(tok[:1].upper() + tok[1:].lower())
    return " ".join(parts)


def list_language_specs(tts_readiness: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Serialize all 7 language specs for `GET /api/languages`."""
    readiness = tts_readiness or {}
    return [
        {
            "code": spec.code,
            "iso639_2": spec.iso639_2,
            "whisper_code": spec.whisper_code,
            "label_en": spec.label_en,
            "label_native": spec.label_native,
            "is_cjk": spec.is_cjk,
            "ass_font_name": spec.ass_font_name,
            "kokoro_supported": spec.kokoro_lang_code is not None,
            "piper_supported": spec.piper_voice_relpath is not None,
            "tts_ready_engine": readiness.get(spec.code, "missing"),
        }
        for spec in LANGUAGE_REGISTRY.values()
    ]
