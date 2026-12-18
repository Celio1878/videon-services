"""Deterministic pure-NumPy FFT cross-correlation audio synchronization (< 10 ms accuracy)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt

from app.ingest.runner import MediaRunner


def compute_audio_lag_ms(
    reference: npt.NDArray[np.float32],
    target: npt.NDArray[np.float32],
    sample_rate: int = 16000,
    max_lag_seconds: float = 15.0,
) -> tuple[float, float]:
    """Compute signed lag (ms) to shift `target` so it aligns with `reference`, plus normalized confidence."""
    if reference.size < 16 or target.size < 16 or sample_rate <= 0:
        return 0.0, 0.0

    ref = reference.astype(np.float64) - np.mean(reference)
    tgt = target.astype(np.float64) - np.mean(target)

    ref_norm = float(np.linalg.norm(ref))
    tgt_norm = float(np.linalg.norm(tgt))
    if ref_norm == 0.0 or tgt_norm == 0.0:
        return 0.0, 0.0

    n = int(2 ** np.ceil(np.log2(ref.size + tgt.size - 1)))
    corr = np.fft.irfft(np.fft.rfft(ref, n=n) * np.conj(np.fft.rfft(tgt, n=n)), n=n)

    # Shift zero-lag to center
    max_shift = min(int(max_lag_seconds * sample_rate), max(ref.size, tgt.size) - 1)
    pos = corr[: max_shift + 1]
    neg = corr[-max_shift:] if max_shift > 0 else np.empty(0, dtype=np.float64)
    window = np.concatenate([neg, pos])
    lags = np.arange(-neg.size, pos.size)

    best_idx = int(np.argmax(window))
    best_lag_samples = int(lags[best_idx])
    confidence = float(np.clip(window[best_idx] / (ref_norm * tgt_norm), 0.0, 1.0))
    offset_ms = round((best_lag_samples / float(sample_rate)) * 1000.0, 3)
    return offset_ms, round(confidence, 4)


def read_mono_wav_float32(wav_path: Path) -> tuple[npt.NDArray[np.float32], int]:
    """Read a PCM16 WAV file into normalized float32 mono samples."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return arr, sr


async def extract_mono_wav_for_sync(
    source_path: Path,
    out_wav: Path,
    runner: MediaRunner,
    *,
    max_seconds: int = 120,
    sample_rate: int = 16000,
) -> Path | None:
    """Extract a temporary 16 kHz mono PCM16 WAV stream from any video/audio container for FFT sync."""
    args = [
        "-t",
        str(max_seconds),
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    try:
        await runner.run_ffmpeg(args, timeout_sec=120.0)
    except RuntimeError:
        return None
    if not out_wav.exists() or out_wav.stat().st_size <= 44:
        return None
    return out_wav
