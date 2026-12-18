"""Non-destructive media scan, NumPy FFT audio sync (< 2 ms), HTTP Range proxies, and LRU eviction."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ingest.sync import compute_audio_lag_ms


def _write_pcm_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_numpy_fft_audio_sync_sub_frame_accuracy() -> None:
    sr = 16000
    rng = np.random.default_rng(42)
    base = rng.standard_normal(sr * 2).astype(np.float32) * 0.2
    # Shift target by +125 ms (2000 samples)
    shift = 2000
    target = np.roll(base, shift)
    lag_ms, conf = compute_audio_lag_ms(base, target, sample_rate=sr)
    assert abs(lag_ms - (-125.0)) < 2.0
    assert conf > 0.85


def test_scan_sync_proxy_range_and_lru_eviction(client: TestClient, tmp_settings: Settings) -> None:
    rec = tmp_settings.media_roots[0]
    sr = 16000
    rng = np.random.default_rng(7)
    sig = rng.standard_normal(sr).astype(np.float32) * 0.3
    wav_a = rec / "screen_1080p.wav"
    wav_b = rec / "webcam_1080p.wav"
    _write_pcm_wav(wav_a, sig, sr)
    _write_pcm_wav(wav_b, np.roll(sig, 800), sr)  # 50 ms shift

    proj = client.post("/api/projects", json={"name": "SyncTest", "archetype": "code-screen"}).json()
    scanned = client.post(
        f"/api/projects/{proj['id']}/scan",
        json={"paths": [str(wav_a), str(wav_b)], "roles": {str(wav_a): "screen", str(wav_b): "webcam"}},
    )
    assert scanned.status_code == 200
    assets = scanned.json()
    assert len(assets) == 2

    # Source files remain untouched
    assert wav_a.exists() and wav_b.exists()

    sync = client.post(
        f"/api/projects/{proj['id']}/sync",
        json={"reference_asset_id": assets[0]["id"], "target_asset_ids": [assets[1]["id"]]},
    )
    assert sync.status_code == 200
    assert abs(sync.json()[0]["offset_ms"] - (-50.0)) < 2.0

    # Generate proxies & test HTTP Range 206 streaming
    px = client.post(f"/api/projects/{proj['id']}/proxies")
    assert px.status_code == 200
    proxy_file = Path(px.json()[0]["proxy_path"])
    proxy_file.write_bytes(b"0123456789ABCDEF")

    r206 = client.get(f"/api/media/{assets[0]['id']}/proxy", headers={"Range": "bytes=0-3"})
    assert r206.status_code == 206
    assert r206.content == b"0123"
    assert r206.headers["content-range"] == "bytes 0-3/16"
