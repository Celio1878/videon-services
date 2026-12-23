"""Cue-synced multilingual dubbing track synthesizer with clamped 0.85x-1.35x tempo fitting."""

from __future__ import annotations

import io
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

from app.audio.mastering import build_atempo_filter
from app.graphics.renderer import resolve_cue_text
from app.ingest.runner import MediaRunner
from app.jobs.vram import RTX3070VRAMStageManager
from app.models.schema import CaptionCue


def _read_wav_mono_float32(wav_bytes: bytes) -> tuple[np.ndarray[Any, Any], int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, sr


def _resample_mono(samples: np.ndarray[Any, Any], *, src_rate: int, dst_rate: int) -> np.ndarray[Any, Any]:
    if samples.size == 0 or src_rate == dst_rate:
        return samples.astype(np.float32, copy=False)
    out_len = max(1, int(round(samples.size * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _apply_fades(samples: np.ndarray[Any, Any], *, sample_rate: int, fade_ms: float = 10.0) -> np.ndarray[Any, Any]:
    n = samples.size
    fade_len = min(n // 2, int(round(sample_rate * fade_ms / 1000.0)))
    if fade_len <= 1:
        return samples
    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, num=fade_len, dtype=np.float32)
    out[:fade_len] *= ramp
    out[-fade_len:] *= ramp[::-1]
    return out


async def _fit_cue_tempo(
    wav_bytes: bytes,
    *,
    speed: float,
    runner: MediaRunner | None,
) -> tuple[np.ndarray[Any, Any], int]:
    """Fit synthesized cue audio using FFmpeg pitch-preserving `atempo` (0.85x-1.35x)."""
    clamped = max(0.85, min(1.35, float(speed)))
    if abs(clamped - 1.0) < 0.02 or runner is None or not runner.capabilities().ffmpeg_available:
        samples, sr = _read_wav_mono_float32(wav_bytes)
        if abs(clamped - 1.0) >= 0.02 and samples.size > 0:
            out_len = max(1, int(round(samples.size / clamped)))
            x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)
        return samples, sr

    atempo_flt = build_atempo_filter(clamped)
    if not atempo_flt:
        return _read_wav_mono_float32(wav_bytes)

    with tempfile.TemporaryDirectory(prefix="videon_dub_fit_") as tmp:
        in_p = Path(tmp) / "in.wav"
        out_p = Path(tmp) / "out.wav"
        in_p.write_bytes(wav_bytes)
        try:
            await runner.run_ffmpeg(
                ["-i", str(in_p), "-af", atempo_flt, "-ar", "48000", "-ac", "1", str(out_p)],
                timeout_sec=30.0,
            )
            if out_p.is_file() and out_p.stat().st_size > 44:
                return _read_wav_mono_float32(out_p.read_bytes())
        except RuntimeError:
            pass
    return _read_wav_mono_float32(wav_bytes)


async def synthesize_synced_dub_track(
    *,
    vram: RTX3070VRAMStageManager,
    tts_router: Any,
    runner: MediaRunner | None,
    cues: list[CaptionCue],
    language: str,
    total_duration_ms: int,
    out_wav_path: Path,
    voice: str | None = None,
    target_sample_rate: int = 48000,
) -> Path:
    """Synthesize a timeline-synced 48 kHz stereo PCM16 WAV dub track for `language`."""
    # Fail fast before acquiring VRAM barrier or rendering video if backend is missing
    engine = tts_router.resolve_engine(language)
    est_vram = 0.6 if engine == "kokoro" else 0.0

    ordered_cues = sorted(
        [c for c in cues if resolve_cue_text(c, language).strip()],
        key=lambda c: (c.start_ms, c.end_ms),
    )

    placed_chunks: list[tuple[int, np.ndarray[Any, Any]]] = []
    cursor_ms = 0
    async with vram.stage("adr_dub_tts", estimated_vram_gb=est_vram, unload_cb=tts_router.unload):
        for idx, cue in enumerate(ordered_cues):
            text = resolve_cue_text(cue, language).strip()
            if not text:
                continue
            wav_bytes = await tts_router.synthesize(text, language=language, voice=voice, speed=1.0)
            raw_samples, raw_sr = _read_wav_mono_float32(wav_bytes)
            tts_ms = int(round((raw_samples.size / max(1, raw_sr)) * 1000.0))

            start_ms = max(cursor_ms, max(0, cue.start_ms))
            next_start_ms = (
                ordered_cues[idx + 1].start_ms
                if idx + 1 < len(ordered_cues)
                else max(total_duration_ms, cue.end_ms + 500)
            )
            slot_ms = max(200, next_start_ms - start_ms - 60)

            speed_ratio = 1.0
            if tts_ms > slot_ms and slot_ms >= 200:
                speed_ratio = min(1.35, max(0.85, tts_ms / float(slot_ms)))

            fitted_samples, fitted_sr = await _fit_cue_tempo(wav_bytes, speed=speed_ratio, runner=runner)
            resampled = _resample_mono(fitted_samples, src_rate=fitted_sr, dst_rate=target_sample_rate)
            faded = _apply_fades(resampled, sample_rate=target_sample_rate, fade_ms=10.0)
            placed_chunks.append((start_ms, faded))
            chunk_dur_ms = int(round((faded.size / max(1, target_sample_rate)) * 1000.0))
            cursor_ms = start_ms + chunk_dur_ms + 20

    final_dur_ms = max(total_duration_ms, cursor_ms, 500)
    total_samples = int(round(final_dur_ms * target_sample_rate / 1000.0))
    mix_mono = np.zeros(total_samples, dtype=np.float32)

    for start_ms, chunk in placed_chunks:
        pos = int(round(start_ms * target_sample_rate / 1000.0))
        end_pos = min(total_samples, pos + chunk.size)
        if end_pos > pos:
            mix_mono[pos:end_pos] += chunk[: end_pos - pos]

    clipped = np.clip(mix_mono, -1.0, 1.0)
    stereo_pcm16 = (np.column_stack([clipped, clipped]) * 32767.0).astype(np.int16)

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(target_sample_rate)
        wf.writeframes(stereo_pcm16.tobytes())
    return out_wav_path
