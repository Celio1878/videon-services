"""Modular STTProvider protocol and faster-whisper + Silero VAD adapter."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.languages import EN_FILLERS, get_language_spec, normalize_language_code, to_whisper_language
from app.ingest.runner import MediaRunner


@dataclass(frozen=True)
class TranscribedWord:
    text: str
    start_ms: int
    end_ms: int
    language: str
    confidence: float
    is_filler: bool = False
    media_asset_id: str | None = None


@dataclass(frozen=True)
class SilenceInterval:
    start_ms: int
    end_ms: int
    media_asset_id: str | None = None


@dataclass(frozen=True)
class STTResult:
    language: str
    words: list[TranscribedWord] = field(default_factory=list)
    silences: list[SilenceInterval] = field(default_factory=list)


class STTProvider(Protocol):
    async def transcribe(
        self,
        media_path: str,
        *,
        language_hint: str = "auto",
        tech_glossary: list[str] | None = None,
        model_override: str | None = None,
    ) -> STTResult: ...

    async def unload(self) -> None: ...


def build_initial_prompt(language_hint: str, tech_glossary: list[str] | None) -> str:
    """Build multilingual code-switching prompt biasing faster-whisper toward tech/domain terms."""
    terms = ", ".join(tech_glossary or ["FastAPI", "SQLite", "Docker", "NVENC", "DaVinci Resolve", "FPS"])
    if language_hint and language_hint.strip().lower() != "auto":
        spec = get_language_spec(language_hint)
        return f"{spec.stt_prompt_prefix}: {terms}."
    return f"Multilingual creator transcript (EN/PT-BR/ES/DE/ZH/FR/IT) preserving technical terms: {terms}."


_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


async def ffmpeg_silencedetect_fallback(
    media_path: str,
    runner: MediaRunner | None,
    *,
    language_hint: str = "auto",
) -> STTResult:
    """Zero-extra fallback detecting real silence intervals via FFmpeg silencedetect."""
    detected_lang = normalize_language_code(language_hint) if language_hint != "auto" else "en"
    if runner is None or not runner.capabilities().ffmpeg_available:
        return STTResult(language=detected_lang, words=[], silences=[])
    try:
        res = await runner.run_ffmpeg(
            ["-i", media_path, "-af", "silencedetect=noise=-35dB:d=0.6", "-f", "null", "-"],
            timeout_sec=120.0,
        )
    except RuntimeError:
        return STTResult(language=detected_lang, words=[], silences=[])

    silences: list[SilenceInterval] = []
    cur_start_ms: int | None = None
    for line in res.stderr.splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            cur_start_ms = int(float(m_start.group(1)) * 1000)
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end and cur_start_ms is not None:
            end_ms = int(float(m_end.group(1)) * 1000)
            if end_ms > cur_start_ms:
                silences.append(SilenceInterval(start_ms=cur_start_ms, end_ms=end_ms))
            cur_start_ms = None
    return STTResult(language=detected_lang, words=[], silences=silences)


class TranscribeFn(Protocol):
    async def __call__(
        self,
        media_path: str,
        *,
        language_hint: str = "auto",
        tech_glossary: list[str] | None = None,
        model_override: str | None = None,
    ) -> STTResult: ...


@dataclass
class STTProviderHandle:
    """Zero-method handle exposing closure-backed STT functions."""

    transcribe: TranscribeFn
    unload: Any
    unloaded: bool = False


def create_faster_whisper_stt_provider(
    model_size: str = "large-v3-turbo",
    fallback_model_size: str = "small",
    compute_type: str = "int8_float16",
    media_runner: MediaRunner | None = None,
) -> STTProviderHandle:
    """Create a local faster-whisper INT8 + Silero VAD provider (with FFmpeg silencedetect fallback)."""
    loaded_model_size: str | None = None
    model: Any | None = None

    def _run_whisper_sync(
        media_path: str,
        *,
        language_hint: str,
        tech_glossary: list[str] | None,
        model_override: str | None = None,
    ) -> STTResult:
        nonlocal loaded_model_size, model
        from faster_whisper import WhisperModel

        target_size = model_override or model_size
        if model is None or loaded_model_size != target_size:
            model = None
            for candidate_size in dict.fromkeys([target_size, fallback_model_size]):
                try:
                    model = WhisperModel(candidate_size, device="auto", compute_type=compute_type)
                    loaded_model_size = candidate_size
                    break
                except Exception:  # noqa: BLE001
                    try:
                        model = WhisperModel(candidate_size, device="cpu", compute_type="int8")
                        loaded_model_size = candidate_size
                        break
                    except Exception:  # noqa: BLE001
                        continue
            if model is None:
                fallback_lang = normalize_language_code(language_hint) if language_hint != "auto" else "en"
                return STTResult(language=fallback_lang, words=[], silences=[])

        prompt = build_initial_prompt(language_hint, tech_glossary)
        lang_arg = to_whisper_language(language_hint)
        try:
            segments, info = model.transcribe(
                media_path,
                language=lang_arg,
                initial_prompt=prompt,
                word_timestamps=True,
                vad_filter=True,
            )
            seg_list = list(segments)
        except Exception as exc:  # noqa: BLE001
            if "cublas" in str(exc).lower() or "cudnn" in str(exc).lower() or "cuda" in str(exc).lower():
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
                segments, info = model.transcribe(
                    media_path,
                    language=lang_arg,
                    initial_prompt=prompt,
                    word_timestamps=True,
                    vad_filter=True,
                )
                seg_list = list(segments)
            else:
                detected_fallback = normalize_language_code(language_hint) if language_hint != "auto" else "en"
                return STTResult(language=detected_fallback, words=[], silences=[])

        detected = normalize_language_code(getattr(info, "language", "en"))
        filler_set = get_language_spec(detected).filler_tokens | EN_FILLERS
        words: list[TranscribedWord] = []
        silences: list[SilenceInterval] = []
        prev_end = 0
        for seg in seg_list:
            for w in getattr(seg, "words", []) or []:
                s_ms = int(w.start * 1000)
                e_ms = int(w.end * 1000)
                if s_ms - prev_end >= 450:
                    silences.append(SilenceInterval(start_ms=prev_end, end_ms=s_ms))
                prev_end = max(prev_end, e_ms)
                tok = str(w.word).strip()
                if not tok:
                    continue
                words.append(
                    TranscribedWord(
                        text=tok,
                        start_ms=s_ms,
                        end_ms=e_ms,
                        language=detected,
                        confidence=float(getattr(w, "probability", 0.9)),
                        is_filler=tok.lower().strip(",.!?。，！？") in filler_set,
                    )
                )
        return STTResult(language=detected, words=words, silences=silences)

    async def transcribe(
        media_path: str,
        *,
        language_hint: str = "auto",
        tech_glossary: list[str] | None = None,
        model_override: str | None = None,
    ) -> STTResult:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return await ffmpeg_silencedetect_fallback(media_path, media_runner, language_hint=language_hint)

        return await asyncio.to_thread(
            _run_whisper_sync,
            media_path,
            language_hint=language_hint,
            tech_glossary=tech_glossary,
            model_override=model_override,
        )

    async def unload() -> None:
        nonlocal loaded_model_size, model
        model = None
        loaded_model_size = None
        handle.unloaded = True

    handle = STTProviderHandle(transcribe=transcribe, unload=unload)
    return handle
