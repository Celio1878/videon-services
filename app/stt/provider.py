"""Modular STTProvider protocol and faster-whisper + Silero VAD adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class TranscribedWord:
    text: str
    start_ms: int
    end_ms: int
    language: str
    confidence: float
    is_filler: bool = False


@dataclass(frozen=True)
class SilenceInterval:
    start_ms: int
    end_ms: int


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
    ) -> STTResult: ...

    async def unload(self) -> None: ...


_FILLER_TOKENS = {"um", "uh", "é", "tipo", "hã", "ahm", "like", "you know"}


def build_initial_prompt(language_hint: str, tech_glossary: list[str] | None) -> str:
    """Build bilingual code-switching prompt biasing faster-whisper toward tech/gaming terms."""
    terms = ", ".join(tech_glossary or ["FastAPI", "SQLite", "Docker", "NVENC", "DaVinci Resolve", "FPS"])
    if language_hint == "pt-BR":
        return f"Transcrição em português brasileiro com termos técnicos em inglês: {terms}."
    if language_hint == "en":
        return f"English technical and gaming commentary transcript: {terms}."
    return f"Bilingual Portuguese (pt-BR) and English technical/gaming transcript: {terms}."


class FasterWhisperSTTProvider:
    """Local faster-whisper INT8 + Silero VAD provider (requires `[ai]` optional extra)."""

    def __init__(self, model_size: str = "small", compute_type: str = "int8_float16") -> None:
        self._model_size = model_size
        self._compute_type = compute_type
        self._model: Any | None = None

    async def transcribe(
        self,
        media_path: str,
        *,
        language_hint: str = "auto",
        tech_glossary: list[str] | None = None,
    ) -> STTResult:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Install optional `[ai]` extra for faster-whisper transcription.") from exc

        if self._model is None:
            self._model = WhisperModel(self._model_size, device="auto", compute_type=self._compute_type)

        prompt = build_initial_prompt(language_hint, tech_glossary)
        lang_arg = None if language_hint == "auto" else ("pt" if language_hint == "pt-BR" else "en")
        segments, info = self._model.transcribe(
            media_path,
            language=lang_arg,
            initial_prompt=prompt,
            word_timestamps=True,
            vad_filter=True,
        )
        detected = "pt-BR" if getattr(info, "language", "en") == "pt" else "en"
        words: list[TranscribedWord] = []
        silences: list[SilenceInterval] = []
        prev_end = 0
        for seg in segments:
            for w in getattr(seg, "words", []) or []:
                s_ms = int(w.start * 1000)
                e_ms = int(w.end * 1000)
                if s_ms - prev_end >= 450:
                    silences.append(SilenceInterval(start_ms=prev_end, end_ms=s_ms))
                prev_end = max(prev_end, e_ms)
                tok = str(w.word).strip()
                words.append(
                    TranscribedWord(
                        text=tok,
                        start_ms=s_ms,
                        end_ms=e_ms,
                        language=detected,
                        confidence=float(getattr(w, "probability", 0.9)),
                        is_filler=tok.lower().strip(",.!?") in _FILLER_TOKENS,
                    )
                )
        return STTResult(language=detected, words=words, silences=silences)

    async def unload(self) -> None:
        self._model = None
