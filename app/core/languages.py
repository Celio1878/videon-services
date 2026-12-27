"""Central language registry for VideOn's 7 first-class supported languages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

LanguageCodeLiteral = Literal["en", "pt-BR", "es", "de", "zh", "fr", "it"]
LanguageHintLiteral = Literal["auto", "en", "pt-BR", "es", "de", "zh", "fr", "it"]
AdrDubLanguageLiteral = Literal["off", "en", "pt-BR", "es", "de", "zh", "fr", "it"]
AdrDubModeLiteral = Literal["replace_voice", "voiceover_duck", "multi_track"]
WorkoutPhaseLiteral = Literal["stretching", "warmup", "working_set", "pr_set", "cooldown", "setup_rest"]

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
    stretching_prefix: str
    warmup_prefix: str
    cooldown_prefix: str
    setup_rest_label: str
    default_exercise_by_phase: dict[str, str]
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
        stretching_prefix="STRETCHING",
        warmup_prefix="WARM-UP",
        cooldown_prefix="COOLDOWN",
        setup_rest_label="SETUP / REST",
        default_exercise_by_phase={
            "stretching": "Mobility / Stretch",
            "warmup": "Warm-Up",
            "working_set": "Working Set",
            "pr_set": "PR Attempt",
            "cooldown": "Cooldown",
            "setup_rest": "Setup / Rest",
        },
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
        stretching_prefix="ALONGAMENTO",
        warmup_prefix="AQUECIMENTO",
        cooldown_prefix="VOLTA À CALMA",
        setup_rest_label="PREPARO / DESCANSO",
        default_exercise_by_phase={
            "stretching": "Mobilidade / Alongamento",
            "warmup": "Aquecimento",
            "working_set": "Série Principal",
            "pr_set": "Tentativa de PR",
            "cooldown": "Volta à Calma",
            "setup_rest": "Preparo / Descanso",
        },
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
        stretching_prefix="ESTIRAMIENTO",
        warmup_prefix="CALENTAMIENTO",
        cooldown_prefix="ENFRIAMIENTO",
        setup_rest_label="PREPARACIÓN",
        default_exercise_by_phase={
            "stretching": "Movilidad / Estiramiento",
            "warmup": "Calentamiento",
            "working_set": "Serie Efectiva",
            "pr_set": "Intento de PR",
            "cooldown": "Enfriamiento",
            "setup_rest": "Preparación",
        },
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
        stretching_prefix="DEHNEN",
        warmup_prefix="AUFWÄRMEN",
        cooldown_prefix="COOLDOWN",
        setup_rest_label="VORBEREITUNG",
        default_exercise_by_phase={
            "stretching": "Mobilität / Dehnen",
            "warmup": "Aufwärmen",
            "working_set": "Arbeitssatz",
            "pr_set": "PR-Versuch",
            "cooldown": "Cooldown",
            "setup_rest": "Vorbereitung",
        },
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
        stretching_prefix="拉伸",
        warmup_prefix="热身",
        cooldown_prefix="放松",
        setup_rest_label="准备 / 休息",
        default_exercise_by_phase={
            "stretching": "拉伸放松",
            "warmup": "热身组",
            "working_set": "正式组",
            "pr_set": "PR 挑战",
            "cooldown": "整理放松",
            "setup_rest": "准备 / 休息",
        },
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
        stretching_prefix="ÉTIREMENT",
        warmup_prefix="ÉCHAUFFEMENT",
        cooldown_prefix="RETOUR AU CALME",
        setup_rest_label="PRÉPARATION",
        default_exercise_by_phase={
            "stretching": "Mobilité / Étirement",
            "warmup": "Échauffement",
            "working_set": "Série de Travail",
            "pr_set": "Tentative de PR",
            "cooldown": "Retour au Calme",
            "setup_rest": "Préparation",
        },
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
        stretching_prefix="STRETCHING",
        warmup_prefix="RISCALDAMENTO",
        cooldown_prefix="DEFATICAMENTO",
        setup_rest_label="PREPARAZIONE",
        default_exercise_by_phase={
            "stretching": "Mobilità / Stretching",
            "warmup": "Riscaldamento",
            "working_set": "Serie Allenante",
            "pr_set": "Tentativo di PR",
            "cooldown": "Defaticamento",
            "setup_rest": "Preparazione",
        },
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


_GENERIC_CAMERA_STEM_RE = re.compile(
    r"^(?:img|vid|mov|dsc|dsci|mvi|pxl|c|gx|gh|gp|clip|rec|video|movie|dcim|dji|sam|shot)[_\-\s]*\d[\d_\-\s]*$"
    r"|^\d{6,}(?:[_\-\s]+\d+)*$",
    re.IGNORECASE,
)


def is_generic_camera_stem(stem: str) -> bool:
    """Return True for raw camera identifiers like `IMG_4821`, `VID_20261226_1020`, `DSC_0012`, `C0041`."""
    raw = (stem or "").strip()
    if not raw:
        return True
    return bool(_GENERIC_CAMERA_STEM_RE.match(raw))


def sanitize_workout_exercise_stem(stem: str, phase: str = "working_set", language: str = "en") -> str:
    """Return a humanized exercise/stretch label or a localized phase fallback for generic camera stems."""
    if is_generic_camera_stem(stem):
        spec = get_language_spec(language)
        return spec.default_exercise_by_phase.get(phase, spec.default_exercise_by_phase["working_set"])
    return humanize_media_stem(stem)


def format_workout_phase_title(
    phase: str,
    phase_idx: int = 1,
    phase_total: int = 1,
    language: str = "en",
) -> str:
    """Format a localized workout HUD badge keeping `SET 01..N` strictly for working/PR sets."""
    spec = get_language_spec(language)
    if phase in ("working_set", "pr_set"):
        return format_set_title(max(1, phase_idx), language)
    if phase == "warmup":
        return spec.warmup_prefix if phase_total <= 1 else f"{spec.warmup_prefix} {max(1, phase_idx):02d}"
    if phase == "stretching":
        return spec.stretching_prefix if phase_total <= 1 else f"{spec.stretching_prefix} {max(1, phase_idx):02d}"
    if phase == "cooldown":
        return spec.cooldown_prefix if phase_total <= 1 else f"{spec.cooldown_prefix} {max(1, phase_idx):02d}"
    if phase == "setup_rest":
        return spec.setup_rest_label
    return format_set_title(max(1, phase_idx), language)


def is_auto_generated_phase_title(title: str) -> bool:
    """Return True when `title` matches any auto-generated 7-language SET/STEP/phase badge."""
    t = (title or "").strip().upper()
    if not t:
        return True
    if re.match(r"^第\s*\d+\s*组$", t):
        return True
    for spec in LANGUAGE_REGISTRY.values():
        prefixes = (
            spec.set_prefix,
            spec.step_prefix,
            spec.stretching_prefix,
            spec.warmup_prefix,
            spec.cooldown_prefix,
        )
        for p in prefixes:
            pu = p.upper()
            if t == pu or re.match(rf"^{re.escape(pu)}\s+\d{{1,3}}$", t):
                return True
        if t == spec.setup_rest_label.upper():
            return True
    return False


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
