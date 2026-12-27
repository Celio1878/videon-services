"""Local-first multilingual TTS dubbing engine (Apache-2.0 Kokoro-82M + MIT Piper binary)."""

from app.tts.providers import (
    KokoroDubHandle,
    PiperDubHandle,
    TTSRouterHandle,
    create_kokoro_dub_provider,
    create_piper_dub_provider,
    create_tts_router,
    is_kokoro_installed,
    probe_tts_language_readiness,
)

__all__ = [
    "KokoroDubHandle",
    "PiperDubHandle",
    "TTSRouterHandle",
    "create_kokoro_dub_provider",
    "create_piper_dub_provider",
    "create_tts_router",
    "is_kokoro_installed",
    "probe_tts_language_readiness",
]
