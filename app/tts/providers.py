"""Isolated local TTS providers (Kokoro-82M + standalone MIT Piper binary) strictly under videon/services/data/."""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import io
import json
import wave
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.core.config import Settings
from app.core.languages import SUPPORTED_LANGUAGE_CODES, get_language_spec, normalize_language_code


def pcm_float_to_wav_bytes(samples: np.ndarray[Any, Any], sample_rate: int = 24000) -> bytes:
    """Encode mono float32 samples in [-1.0, 1.0] into 16-bit PCM WAV bytes."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def raw_pcm16_to_wav_bytes(pcm16_bytes: bytes, *, source_rate: int, target_rate: int = 24000) -> bytes:
    """Convert mono PCM16 bytes from source_rate to normalized target_rate WAV bytes."""
    arr = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if arr.size == 0 or source_rate == target_rate:
        return pcm_float_to_wav_bytes(arr, sample_rate=target_rate)
    out_len = max(1, int(round(arr.size * target_rate / source_rate)))
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return pcm_float_to_wav_bytes(np.interp(x_new, x_old, arr).astype(np.float32), sample_rate=target_rate)


class TTSProviderProtocol(Protocol):
    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> bytes: ...

    async def unload(self) -> None: ...


class KokoroDubProvider:
    """Apache-2.0 Kokoro-82M neural TTS provider covering EN/PT-BR/ES/ZH/FR/IT/JA."""

    def __init__(self, settings: Settings) -> None:
        self._cfg = settings
        self._pipelines: dict[str, Any] = {}
        self._shared_model: Any | None = None

    @staticmethod
    def is_installed() -> bool:
        return importlib.util.find_spec("kokoro") is not None and importlib.util.find_spec("torch") is not None

    @staticmethod
    def supports_language(language: str) -> bool:
        return get_language_spec(language).kokoro_lang_code is not None

    def _get_pipeline(self, lang_code: str) -> Any:
        if lang_code not in self._pipelines:
            import torch
            from kokoro import KPipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_arg = self._shared_model if self._shared_model is not None else True
            pipeline = KPipeline(
                lang_code=lang_code,
                repo_id="hexgrad/Kokoro-82M",
                model=model_arg,
                device=device,
            )
            if self._shared_model is None:
                self._shared_model = pipeline.model
            self._pipelines[lang_code] = pipeline
        return self._pipelines[lang_code]

    def _synthesize_sync(self, text: str, language: str, voice: str | None, speed: float) -> bytes:
        spec = get_language_spec(language)
        if not spec.kokoro_lang_code or not spec.kokoro_default_voice:
            raise RuntimeError(f"Kokoro-82M does not support language '{spec.code}'.")
        chosen_voice = voice or spec.kokoro_default_voice
        pipeline = self._get_pipeline(spec.kokoro_lang_code)
        segments: list[np.ndarray[Any, Any]] = []
        for _, _, audio in pipeline(text, voice=chosen_voice, speed=speed):
            if audio is None:
                continue
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            segments.append(arr.reshape(-1).astype(np.float32, copy=False))
        if not segments:
            raise RuntimeError(f"Kokoro-82M returned empty audio for: {text[:40]}")
        return pcm_float_to_wav_bytes(np.concatenate(segments, axis=0), sample_rate=24000)

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        return await asyncio.to_thread(self._synthesize_sync, text, language, voice, speed)

    async def unload(self) -> None:
        self._pipelines.clear()
        self._shared_model = None
        gc.collect()
        if importlib.util.find_spec("torch") is not None:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass


class PiperDubProvider:
    """MIT standalone Piper binary CPU TTS provider (German primary + 0-VRAM fallback for EN/PT/ES/ZH/FR/IT)."""

    def __init__(self, settings: Settings) -> None:
        self._cfg = settings

    @property
    def binary_path(self) -> Path:
        return (self._cfg.data_dir / "bin" / "piper" / "piper").resolve()

    def is_binary_ready(self) -> bool:
        return self.binary_path.is_file()

    def resolve_voice_model(self, language: str) -> Path | None:
        spec = get_language_spec(language)
        if not spec.piper_voice_relpath:
            return None
        snapshots_root = (self._cfg.hf_home / "hub" / "models--rhasspy--piper-voices" / "snapshots").resolve()
        if snapshots_root.is_dir():
            for snap in sorted(snapshots_root.iterdir(), reverse=True):
                candidate = snap / spec.piper_voice_relpath
                if candidate.is_file():
                    return candidate
        return None

    def is_language_ready(self, language: str) -> bool:
        return self.is_binary_ready() and self.resolve_voice_model(language) is not None

    @staticmethod
    def _voice_sample_rate(onnx_path: Path) -> int:
        config_path = Path(f"{onnx_path}.json")
        if config_path.is_file():
            data = json.loads(config_path.read_text(encoding="utf-8"))
            rate = data.get("audio", {}).get("sample_rate")
            if isinstance(rate, int) and rate > 0:
                return rate
        return 22050

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        _ = voice
        if not self.is_binary_ready():
            raise RuntimeError(
                f"MIT Piper binary not found at {self.binary_path}. "
                f"Run `uv run videon models --download --lang {normalize_language_code(language)}`."
            )
        onnx_path = self.resolve_voice_model(language)
        if onnx_path is None:
            raise RuntimeError(
                f"Piper voice for '{normalize_language_code(language)}' not found in {self._cfg.hf_home}. "
                f"Run `uv run videon models --download --lang {normalize_language_code(language)}`."
            )
        source_rate = self._voice_sample_rate(onnx_path)
        length_scale = max(0.5, min(2.0, 1.0 / max(0.5, speed)))
        proc = await asyncio.create_subprocess_exec(
            str(self.binary_path),
            "--model",
            str(onnx_path),
            "--length_scale",
            f"{length_scale:.2f}",
            "--output-raw",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate((text.strip() + "\n").encode("utf-8"))
        if proc.returncode != 0 or not stdout:
            raise RuntimeError(f"piper exited {proc.returncode}: {stderr.decode('utf-8', errors='replace')[:200]}")
        return raw_pcm16_to_wav_bytes(stdout, source_rate=source_rate, target_rate=24000)

    async def unload(self) -> None:
        return None


def probe_tts_language_readiness(settings: Settings) -> dict[str, str]:
    """Return `{lang_code: 'kokoro' | 'piper' | 'missing'}` without downloading anything."""
    kokoro_ok = KokoroDubProvider.is_installed()
    piper = PiperDubProvider(settings)
    result: dict[str, str] = {}
    for code in SUPPORTED_LANGUAGE_CODES:
        spec = get_language_spec(code)
        if code == "de":
            result[code] = "piper" if piper.is_language_ready(code) else "missing"
        elif spec.kokoro_lang_code and kokoro_ok:
            result[code] = "kokoro"
        elif spec.piper_voice_relpath and piper.is_language_ready(code):
            result[code] = "piper"
        else:
            result[code] = "missing"
    return result


class TTSRouter:
    """Routes dubbing requests to Kokoro-82M or MIT Piper and fails fast with actionable instructions."""

    def __init__(self, settings: Settings) -> None:
        self._cfg = settings
        self.kokoro = KokoroDubProvider(settings)
        self.piper = PiperDubProvider(settings)

    def readiness(self) -> dict[str, str]:
        return probe_tts_language_readiness(self._cfg)

    def resolve_engine(self, language: str) -> str:
        norm = normalize_language_code(language)
        status = self.readiness().get(norm, "missing")
        if status == "missing":
            if norm == "de":
                raise RuntimeError(
                    "Local TTS backend for German ('de') is not installed. "
                    "Run `uv run videon models --download --lang de`."
                )
            raise RuntimeError(
                f"Local TTS backend for '{norm}' is not installed. "
                f"Run `uv run videon models --download --lang {norm}` or `uv sync --extra tts`."
            )
        return status

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        engine = self.resolve_engine(language)
        if engine == "kokoro":
            return await self.kokoro.synthesize(text, language=language, voice=voice, speed=speed)
        return await self.piper.synthesize(text, language=language, voice=voice, speed=speed)

    async def unload(self) -> None:
        await self.kokoro.unload()
        await self.piper.unload()
