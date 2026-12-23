"""Tests for the gym-workout recipe: active-set detection, multi-clip assembly, BGM mix, and gym_grit LUT."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.color.grading import ensure_cube_lut_file
from app.core.config import Settings
from app.ingest.runner import SubprocessFFmpegRunner
from app.llm.ollama import build_fallback_director_plan
from app.main import create_app
from app.stt.provider import SilenceInterval, STTResult
from app.vision.analyzer import OpenCVVisionAnalyzer, detect_active_sets_from_energy
from tests.fakes import FakeLLMProvider, FakeMediaRunner, FakeSTTProvider, FakeVisionAnalyzer


def test_detect_active_sets_separates_two_sets_with_rest_gap() -> None:
    samples: list[tuple[int, float, float, float]] = []
    for sec in range(40):
        t_ms = sec * 1000
        if 4 <= sec <= 12:
            samples.append((t_ms, 14.0, 0.35, 0.45))
        elif 24 <= sec <= 34:
            samples.append((t_ms, 18.0, 0.62, 0.42))
        else:
            samples.append((t_ms, 1.2, 0.50, 0.50))

    windows = detect_active_sets_from_energy(samples, duration_ms=40_000)
    assert len(windows) == 2
    assert windows[0].start_ms <= 5000 and windows[0].end_ms >= 12_000
    assert windows[1].start_ms <= 25_000 and windows[1].end_ms >= 34_000
    assert windows[0].subject_cx < 0.45
    assert windows[1].subject_cx > 0.55


def test_gym_grit_lut_and_fallback_plan(tmp_path: Path) -> None:
    lut_path = ensure_cube_lut_file(tmp_path / "luts", "gym_grit")
    assert lut_path.exists()
    assert "gym_grit" in lut_path.read_text(encoding="utf-8")

    plan = build_fallback_director_plan(archetype="gym-workout", duration_ms=45_000, language="en")
    assert "gym-workout" in plan.tags
    assert len(plan.chapters) >= 2
    assert plan.overlays[0].title == "SET 01"


def test_gym_workout_multiclip_bgm_pipeline_and_export(
    client: TestClient,
    fake_providers: tuple[FakeMediaRunner, FakeSTTProvider, FakeVisionAnalyzer, FakeLLMProvider],
    tmp_settings: Settings,
) -> None:
    runner, _stt, _vis, _llm = fake_providers
    clip1 = tmp_settings.media_roots[0] / "set_bench.mov"
    clip2 = tmp_settings.media_roots[0] / "set_incline.mov"
    bgm = tmp_settings.media_roots[0] / "workout_beat.mp3"
    clip1.write_bytes(b"fake-mov-1")
    clip2.write_bytes(b"fake-mov-2")
    bgm.write_bytes(b"fake-mp3-bgm")

    proj_res = client.post("/api/projects", json={"name": "Push Day", "archetype": "gym-workout"})
    assert proj_res.status_code == 201
    proj = proj_res.json()
    assert proj["postprod_config"]["lut_name"] == "gym_grit"
    assert proj["postprod_config"]["game_ducking_db"] == -12.0

    scan_res = client.post(
        f"/api/projects/{proj['id']}/scan",
        json={"paths": [str(clip1), str(clip2), str(bgm)]},
    )
    assert scan_res.status_code == 200
    assets = scan_res.json()
    assert len(assets) == 3
    bgm_asset = next(a for a in assets if a["source_path"].endswith(".mp3"))
    assert bgm_asset["role"] == "bgm"
    assert bgm_asset["width"] == 0

    prox_res = client.post(f"/api/projects/{proj['id']}/proxies")
    assert prox_res.status_code == 200
    prox_assets = prox_res.json()
    prox_bgm = next(a for a in prox_assets if a["id"] == bgm_asset["id"])
    assert prox_bgm["proxy_path"] is None
    assert prox_bgm["waveform_path"] is not None

    dir_res = client.post(
        f"/api/projects/{proj['id']}/direct",
        json={"archetype": "gym-workout", "language_hint": "auto"},
    )
    assert dir_res.status_code == 200
    assert dir_res.json()["status"] == "completed"

    tl = client.get(f"/api/projects/{proj['id']}/timeline").json()
    clip_asset_ids = {c["media_asset_id"] for c in tl["clips"]}
    assert clip1.name and clip2.name
    assert len(clip_asset_ids) == 2
    assert bgm_asset["id"] not in clip_asset_ids
    assert any(c["reason"] == "rest_gap" for c in tl["cuts"])
    assert any(o["title"] in ("SET 01", "SÉRIE 01") and o["kind"] == "lower-third" for o in tl["overlays"])

    shorts = client.get(f"/api/projects/{proj['id']}/shorts").json()
    assert len(shorts) >= 2
    assert all(s["layout_mode"] == "single-face" for s in shorts)
    kfs = json.loads(shorts[0]["crop_keyframes_json"])
    assert "asset_id" in kfs[0]

    exp_res = client.post(
        f"/api/projects/{proj['id']}/export",
        json={"preset": "1440p60", "include_shorts": True, "burn_captions": False},
    )
    assert exp_res.status_code == 200
    assert exp_res.json()["status"] == "completed"

    # Verify FFmpeg master command assembled both video inputs, looped BGM, gym_grit LUT, and concat
    master_cmd = next(cmd for cmd in runner.commands if "longform_1440p60.mp4" in cmd[-1])
    assert str(clip1) in master_cmd
    assert str(clip2) in master_cmd
    assert str(bgm) in master_cmd
    assert "-stream_loop" in master_cmd
    fc_idx = master_cmd.index("-filter_complex") + 1
    assert "concat=n=4:v=1:a=1" in master_cmd[fc_idx]
    assert "gym_grit.cube" in master_cmd[fc_idx]
    assert "amix=inputs=2" in master_cmd[fc_idx]


@pytest.mark.media
def test_real_ffmpeg_gym_multiclip_bgm_export(tmp_settings: Settings) -> None:
    runner = SubprocessFFmpegRunner()
    if not runner.capabilities().ffmpeg_available:
        pytest.skip("FFmpeg binary not installed")

    clip1 = tmp_settings.media_roots[0] / "gym_a.mp4"
    clip2 = tmp_settings.media_roots[0] / "gym_b.mp4"
    bgm = tmp_settings.media_roots[0] / "gym_bgm.wav"

    ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
    for clip, freq in ((clip1, 220), (clip2, 330)):
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=1280x720:rate=30:duration=4",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:sample_rate=48000:duration=4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(clip),
            ],
            check=True,
            capture_output=True,
        )
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=110:sample_rate=48000:duration=3",
            "-c:a",
            "pcm_s16le",
            str(bgm),
        ],
        check=True,
        capture_output=True,
    )

    class _SilentSTT:
        async def transcribe(self, media_path: str, **kwargs: object) -> STTResult:
            return STTResult(language="en", words=[], silences=[SilenceInterval(0, 500)])

        async def unload(self) -> None:
            return None

    app = create_app(
        tmp_settings,
        media_runner=runner,
        stt_provider=_SilentSTT(),  # type: ignore[arg-type]
        vision_analyzer=OpenCVVisionAnalyzer(media_runner=runner),
        llm_provider=FakeLLMProvider(),
    )
    with TestClient(app) as tc:
        proj = tc.post("/api/projects", json={"name": "Gym Real FFmpeg", "archetype": "gym-workout"}).json()
        tc.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(clip1), str(clip2), str(bgm)]})
        dir_res = tc.post(f"/api/projects/{proj['id']}/direct", json={"archetype": "gym-workout"})
        assert dir_res.status_code == 200 and dir_res.json()["status"] == "completed"

        exp_res = tc.post(
            f"/api/projects/{proj['id']}/export",
            json={"preset": "1440p60", "include_shorts": True, "burn_captions": False},
        )
        assert exp_res.status_code == 200
        job = exp_res.json()
        assert job["status"] == "completed", job.get("error_message")

        delivery = Path(job["result"]["delivery_dir"])
        master = delivery / "longform_1440p60.mp4"
        short1 = delivery / "shorts_9x16_60fps" / "short_1.mp4"
        assert master.exists() and master.stat().st_size > 10_000
        assert short1.exists() and short1.stat().st_size > 5_000
