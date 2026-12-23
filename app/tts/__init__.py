"""Local-first multilingual TTS & cue-synced ADR/dubbing package (Kokoro-82M + MIT Piper)."""

from app.tts.dubbing import synthesize_synced_dub_track
from app.tts.providers import (
    KokoroDubProvider,
    PiperDubProvider,
    TTSRouter,
    probe_tts_language_readiness,
)

__all__ = [
    "KokoroDubProvider",
    "PiperDubProvider",
    "TTSRouter",
    "probe_tts_language_readiness",
    "synthesize_synced_dub_track",
]
