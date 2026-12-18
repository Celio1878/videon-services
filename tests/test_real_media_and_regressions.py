"""Regression tests for quickstart config, portrait/EDL filtergraphs, Ollama JSON parsing, and real FFmpeg media."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.security import escape_ffmpeg_filter_path, sanitize_ffmpeg_command
from app.ingest.runner import FFmpegCapabilities, SubprocessFFmpegRunner
from app.llm.ollama import OllamaDirectorProvider, parse_director_plan_json
from app.recipes.director import subtract_cut_intervals
from app.render.compiler import ClipSegmentSpec, FFmpegFiltergraphBuilder, RenderSpec

SERVICE_ROOT = Path(__file__).resolve().parent.parent


def test_env_example_and_csv_json_media_roots_load_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(_env_file=SERVICE_ROOT / ".env.example")
    assert cfg.media_roots == [Path("./data/recordings")]

    monkeypatch.setenv("VIDEON_MEDIA_ROOTS", "./a, ./b")
    csv_cfg = Settings(_env_file=None)
    assert csv_cfg.media_roots == [Path("./a"), Path("./b")]

    monkeypatch.setenv("VIDEON_MEDIA_ROOTS", '["./x", "./y"]')
    json_cfg = Settings(_env_file=None)
    assert json_cfg.media_roots == [Path("./x"), Path("./y")]


def test_portrait_blurred_pillarbox_shorts_trim_and_audioless_compiler(tmp_path: Path) -> None:
    caps = FFmpegCapabilities(True, True, False, False, True, has_ass_filter=True)

    # Portrait 1080x1920 -> 1440p60 blurred pillarbox
    portrait_cmd = FFmpegFiltergraphBuilder.build_master_command(
        RenderSpec(
            input_path=tmp_path / "in.mov",
            output_path=tmp_path / "out_1440.mp4",
            source_width=1080,
            source_height=1920,
            preset="1440p60",
            has_audio=False,
        ),
        caps,
    )
    joined = " ".join(portrait_cmd)
    assert "-filter_complex" in portrait_cmd
    assert "boxblur=24:6" in joined
    assert "-an" in portrait_cmd
    assert "-af" not in portrait_cmd

    # 9:16 Short with trim & split-screen
    short_cmd = FFmpegFiltergraphBuilder.build_master_command(
        RenderSpec(
            input_path=tmp_path / "game.mp4",
            output_path=tmp_path / "short_1.mp4",
            source_width=1920,
            source_height=1080,
            preset="9x16_60fps",
            trim_start_ms=2500,
            trim_end_ms=17500,
            short_layout="split-screen",
        ),
        caps,
    )
    assert "-ss" in short_cmd and "2.500" in short_cmd
    assert "vstack=inputs=2" in " ".join(short_cmd)

    # Multi-clip EDL concat sanitization
    edl_cmd = FFmpegFiltergraphBuilder.build_master_command(
        RenderSpec(
            input_path=tmp_path / "src.mp4",
            output_path=tmp_path / "edl.mp4",
            clips=(ClipSegmentSpec(0, 2000, zoom_scale=1.15), ClipSegmentSpec(3000, 5000)),
        ),
        caps,
    )
    assert "-filter_complex" in edl_cmd and "concat=n=2:v=1:a=1" in " ".join(edl_cmd)
    assert escape_ffmpeg_filter_path(Path("/tmp/a:b/c'd.ass")).count("\\:") == 1
    assert sanitize_ffmpeg_command(["-i", "in.mp4", "-filter_complex", "[0:v]scale=1920:1080[v]"])[0] == "-i"


def test_subtract_cut_intervals_and_ollama_json_parsing() -> None:
    kept = subtract_cut_intervals(10_000, [(2000, 4000), (6000, 7500)])
    assert len(kept) == 3
    assert kept[0][0] == 0 and kept[-1][1] == 10_000

    raw = (
        "<think>planning</think>\n```json\n"
        '{"summary_en":"Hi","summary_pt":"Oi","shorts":[{"title_en":"Hook","title_pt":"Gancho","start_ms":-50,"end_ms":999999,"hook_score":1.5}]}'
        "\n```"
    )
    plan = parse_director_plan_json(raw, archetype="talking-head", duration_ms=5000, language="en")
    assert plan.summary_en == "Hi"
    assert plan.shorts[0].start_ms == 0
    assert plan.shorts[0].end_ms == 5000
    assert plan.shorts[0].hook_score == 1.0

    provider = OllamaDirectorProvider(Settings(_env_file=None))
    assert provider.select_model("talking-head", ["llama3.1:latest", "qwen3.5:9b"]) == "qwen3.5:9b"


def test_browse_assets_waveform_and_exports_endpoints(client: TestClient, tmp_settings: Settings) -> None:
    src = tmp_settings.media_roots[0] / "sample_clip.mp4"
    src.write_bytes(b"mp4-bytes")

    browse = client.get("/api/media/browse")
    assert browse.status_code == 200
    assert any(f["name"] == "sample_clip.mp4" for f in browse.json()["files"])

    proj = client.post("/api/projects", json={"name": "RoutesTest", "archetype": "talking-head"}).json()
    pid = proj["id"]
    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]})

    assets = client.get(f"/api/projects/{pid}/assets")
    assert assets.status_code == 200 and len(assets.json()) == 1
    aid = assets.json()[0]["id"]

    client.post(f"/api/projects/{pid}/proxies")
    wf = client.get(f"/api/media/{aid}/waveform")
    assert wf.status_code == 200 and "peaks" in wf.json()

    client.post(f"/api/projects/{pid}/direct", json={"archetype": "talking-head"})
    client.post(f"/api/projects/{pid}/export", json={"preset": "1440p60"})

    ex = client.get(f"/api/projects/{pid}/exports")
    assert ex.status_code == 200
    assert any(a["relpath"] == "project.otio" for a in ex.json()["artifacts"])

    dl = client.get(f"/api/projects/{pid}/exports/project.otio")
    assert dl.status_code == 200
    bad = client.get(f"/api/projects/{pid}/exports/../secret.txt")
    assert bad.status_code in (403, 404)


@pytest.mark.media
@pytest.mark.asyncio
async def test_live_ffmpeg_portrait_blurred_pillarbox_1440p60(tmp_path: Path) -> None:
    runner = SubprocessFFmpegRunner()
    caps = runner.capabilities()
    if not (caps.ffmpeg_available and caps.ffprobe_available and shutil.which(runner._ffmpeg)):
        pytest.skip("ffmpeg/ffprobe not installed")

    src_portrait = tmp_path / "portrait_src.mp4"
    out_master = tmp_path / "master_1440p60.mp4"
    await runner.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=1080x1920:rate=30:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_portrait),
        ]
    )
    cmd = FFmpegFiltergraphBuilder.build_master_command(
        RenderSpec(
            input_path=src_portrait,
            output_path=out_master,
            archetype="talking-head",
            preset="1440p60",
            source_width=1080,
            source_height=1920,
            has_audio=True,
        ),
        caps,
    )
    await runner.run_ffmpeg(cmd)
    probe = await runner.probe(str(out_master))
    vs = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert int(vs["width"]) == 2560 and int(vs["height"]) == 1440
    assert vs["avg_frame_rate"] == "60/1"
