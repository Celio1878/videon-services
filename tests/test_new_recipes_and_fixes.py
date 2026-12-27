"""Tests for VideOn's 3 new recipes (react, music, maintenance), Recipe Registry & 7 pipeline fixes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.audio.mastering import (
    AudioMasteringConfig,
    build_atempo_filter,
    build_bgm_mix_chains,
    build_master_audio_filter,
    build_music_master_filter,
)
from app.color.grading import LUT_PRESETS
from app.core.config import Settings
from app.core.db import create_db_engine, ensure_secure_dirs, init_db
from app.export.nle import export_fcpxml, export_mlt, export_otio
from app.extras.thumbnails import DEFAULT_THEME_BY_ARCHETYPE, THUMBNAIL_THEMES
from app.graphics.renderer import remap_cues_to_clips
from app.ingest.runner import FFmpegCapabilities, create_subprocess_ffmpeg_runner
from app.main import create_app
from app.models.dto import TimelineEditRequest
from app.models.schema import (
    CaptionCue,
    CutDecision,
    MediaAsset,
    OverlayElement,
    Project,
    TimelineClip,
    TimelineRevision,
)
from app.recipes.registry import RECIPE_REGISTRY, build_default_postprod_dict, get_recipe_spec
from app.render.compiler import ClipSegmentSpec, RenderSpec, build_clip_segment_command, build_master_command
from app.stt.provider import SilenceInterval, STTResult, TranscribedWord
from app.timeline.edl import apply_timeline_edit
from app.vision.analyzer import ActiveSetWindow, VisionAnalysisResult, detect_music_performance_bounds
from tests.fakes import (
    create_fake_llm_provider,
    create_fake_media_runner,
    create_fake_stt_provider,
    create_fake_vision_analyzer,
)


def _make_synthetic_clip(out_path: Path, *, color: str = "blue", freq: int = 440, duration_s: float = 2.0) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=640x360:r=30:d={duration_s}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq}:duration={duration_s}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_path


def test_recipe_registry_and_api_catalog(tmp_path: Path) -> None:
    expected = {
        "gaming",
        "code-screen",
        "talking-head",
        "idea-pitch",
        "gym-workout",
        "react",
        "music",
        "maintenance",
    }
    assert set(RECIPE_REGISTRY.keys()) == expected
    assert {"react_pop", "stage_warm", "bench_crisp"}.issubset(LUT_PRESETS.keys())
    assert {"react_pop", "stage_warm", "bench_crisp"}.issubset(THUMBNAIL_THEMES.keys())
    assert DEFAULT_THEME_BY_ARCHETYPE["react"] == "react_pop"
    assert DEFAULT_THEME_BY_ARCHETYPE["music"] == "stage_warm"
    assert DEFAULT_THEME_BY_ARCHETYPE["maintenance"] == "bench_crisp"

    # Music recipe must disable denoise by default
    music_defaults = build_default_postprod_dict("music")
    assert music_defaults["denoise_enabled"] is False
    assert music_defaults["lut_name"] == "stage_warm"
    assert get_recipe_spec("maintenance").scaler == "spline"
    assert get_recipe_spec("react").shorts_layout == "split-screen"

    media_root = tmp_path / "media"
    media_root.mkdir()
    cfg = Settings(
        data_dir=tmp_path / "data",
        media_roots=[media_root],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
        hf_home=tmp_path / "hf",
    )
    app = create_app(
        cfg,
        media_runner=create_fake_media_runner(),
        stt_provider=create_fake_stt_provider(),
        vision_analyzer=create_fake_vision_analyzer(),
        llm_provider=create_fake_llm_provider(),
    )
    client = TestClient(app)
    r_recipes = client.get("/api/recipes")
    assert r_recipes.status_code == 200
    ids = {item["id"] for item in r_recipes.json()}
    assert ids == expected

    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200
    assert set(r_ready.json()["supported_archetypes"]) == expected
    assert {"react_pop", "stage_warm", "bench_crisp"}.issubset(set(r_ready.json()["supported_luts"]))


def test_audio_mastering_music_workbench_chained_atempo_and_bgm_ducking() -> None:
    cfg = AudioMasteringConfig(denoise_enabled=True, lufs_target=-14.0, bgm_volume_db=-9.0, game_ducking_db=-12.0)

    # Music mastering NEVER includes afftdn and keeps 30Hz HPF + alimiter
    mus_flt = build_music_master_filter(cfg)
    assert "afftdn" not in mus_flt
    assert "highpass=f=30" in mus_flt
    assert "alimiter=" in mus_flt
    assert "LRA=13" in mus_flt

    # Workbench mastering tames fan hum
    wb_flt = build_master_audio_filter(cfg, "workbench_hybrid")
    assert "highpass=f=90" in wb_flt
    assert "afftdn" in wb_flt

    # Chained atempo for 3x and 4x timelapses
    assert build_atempo_filter(1.0) == ""
    assert build_atempo_filter(1.5) == "atempo=1.500"
    assert build_atempo_filter(3.0) == "atempo=2.000,atempo=1.500"
    assert build_atempo_filter(4.0) == "atempo=2.000,atempo=2.000"

    # Non-gym BGM mix respects bgm_volume_db and ducks under narration
    voice_chains = build_bgm_mix_chains(
        cfg, main_pad="[0:a]", bgm_pad="[1:a]", out_pad="[a_out]", audio_profile="voice", has_narration=True
    )
    joined_voice = ";".join(voice_chains)
    assert "volume=-9.0dB" in joined_voice
    assert "sidechaincompress" in joined_voice

    # Music backing-track blend avoids pumping sidechain compression
    music_chains = build_bgm_mix_chains(
        cfg, main_pad="[0:a]", bgm_pad="[1:a]", out_pad="[a_out]", audio_profile="music_instrument", has_narration=True
    )
    joined_music = ";".join(music_chains)
    assert "volume=-9.0dB" in joined_music
    assert "sidechaincompress" not in joined_music


def test_music_recipe_preserves_mid_song_rests_and_trims_lead_edges(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    media_root.mkdir()
    song = media_root / "guitar_take.mp4"
    song.write_bytes(b"fake-video")

    # Dead silence before 4s and after 26s, active playing in between
    samples = [(t * 1000, 0.1 if (t < 4 or t > 26) else 8.0, 0.5, 0.45) for t in range(30)]
    bounds = detect_music_performance_bounds(samples, 30_000)
    assert len(bounds) == 1
    assert bounds[0].start_ms == 2500
    assert bounds[0].end_ms == 27500

    async def _music_transcribe(
        media_path: str,
        *,
        language_hint: str = "auto",
        tech_glossary: list[str] | None = None,
        model_override: str | None = None,
    ) -> STTResult:
        _ = (media_path, language_hint, tech_glossary, model_override)
        return STTResult(
            language="en",
            words=[TranscribedWord("uh", 10_000, 10_400, "en", 0.9, is_filler=True)],
            silences=[SilenceInterval(12_000, 15_000)],
        )

    async def _music_analyze(
        media_path: str,
        *,
        archetype: str,
        workout_preset: str = "standard",
    ) -> VisionAnalysisResult:
        _ = (media_path, archetype, workout_preset)
        return VisionAnalysisResult(active_sets=bounds)

    cfg = Settings(
        data_dir=tmp_path / "data",
        media_roots=[media_root],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
        hf_home=tmp_path / "hf",
    )
    app = create_app(
        cfg,
        media_runner=create_fake_media_runner(),
        stt_provider=create_fake_stt_provider(transcribe_fn=_music_transcribe),
        vision_analyzer=create_fake_vision_analyzer(analyze_fn=_music_analyze),
        llm_provider=create_fake_llm_provider(),
    )
    client = TestClient(app)
    proj = client.post("/api/projects", json={"name": "GuitarSolo", "archetype": "music"}).json()
    assert proj["postprod_config"]["denoise_enabled"] is False
    assert proj["postprod_config"]["lut_name"] == "stage_warm"

    client.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(song)]})
    job = client.post(f"/api/projects/{proj['id']}/direct", json={"archetype": "music"}).json()
    assert job["status"] == "completed"

    tl = client.get(f"/api/projects/{proj['id']}/timeline").json()
    assert len(tl["clips"]) == 1
    assert tl["clips"][0]["source_in_ms"] == 2500
    assert tl["clips"][0]["source_out_ms"] == 27500
    # Strictly zero mid-song silence or filler cuts!
    reasons = {c["reason"] for c in tl["cuts"]}
    assert "silence" not in reasons
    assert "filler" not in reasons
    assert "lead_trim" in reasons


def test_maintenance_hybrid_timelapse_and_step_overlays(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    media_root.mkdir()
    bench = media_root / "pc_thermal_paste.mp4"
    bench.write_bytes(b"fake-video")

    async def _bench_transcribe(
        media_path: str,
        *,
        language_hint: str = "auto",
        tech_glossary: list[str] | None = None,
        model_override: str | None = None,
    ) -> STTResult:
        _ = (media_path, language_hint, tech_glossary, model_override)
        return STTResult(
            language="en",
            words=[
                TranscribedWord("First", 500, 900, "en", 0.95),
                TranscribedWord("unscrew", 1000, 1500, "en", 0.95),
            ],
            silences=[],
        )

    async def _bench_analyze(
        media_path: str,
        *,
        archetype: str,
        workout_preset: str = "standard",
    ) -> VisionAnalysisResult:
        _ = (media_path, archetype, workout_preset)
        return VisionAnalysisResult(
            active_sets=[
                ActiveSetWindow(start_ms=4000, end_ms=20000, peak_energy=9.5, subject_cx=0.45, subject_cy=0.55)
            ]
        )

    cfg = Settings(
        data_dir=tmp_path / "data",
        media_roots=[media_root],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
        hf_home=tmp_path / "hf",
    )
    app = create_app(
        cfg,
        media_runner=create_fake_media_runner(),
        stt_provider=create_fake_stt_provider(transcribe_fn=_bench_transcribe),
        vision_analyzer=create_fake_vision_analyzer(analyze_fn=_bench_analyze),
        llm_provider=create_fake_llm_provider(),
    )
    client = TestClient(app)
    proj = client.post("/api/projects", json={"name": "PCBuildRepair", "archetype": "maintenance"}).json()
    assert proj["postprod_config"]["lut_name"] == "bench_crisp"

    client.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(bench)]})
    job = client.post(f"/api/projects/{proj['id']}/direct", json={"archetype": "maintenance"}).json()
    assert job["status"] == "completed"

    tl = client.get(f"/api/projects/{proj['id']}/timeline").json()
    speeds = [c["speed"] for c in tl["clips"]]
    assert 1.0 in speeds
    assert any(s >= 2.0 for s in speeds)
    overlay_titles = [o["title"] for o in tl["overlays"]]
    assert any(t.startswith("STEP 01") for t in overlay_titles)


def test_subtitle_speed_sync_and_nle_speed_metadata(tmp_path: Path) -> None:
    clip1 = TimelineClip(
        revision_id="r1",
        media_asset_id="a1",
        source_in_ms=0,
        source_out_ms=6000,
        timeline_start_ms=0,
        speed=2.0,
        transition_type="crossfade",
    )
    cue = CaptionCue(
        project_id="p1",
        language="en",
        start_ms=2000,
        end_ms=4000,
        text="hello world",
        words_json=json.dumps([{"text": "hello", "start_ms": 2000, "end_ms": 3000}]),
    )
    remapped = remap_cues_to_clips([cue], [clip1])
    assert remapped[0].start_ms == 1000
    assert remapped[0].end_ms == 2000
    words = json.loads(remapped[0].words_json)
    assert words[0]["start_ms"] == 1000
    assert words[0]["end_ms"] == 1500

    proj = Project(id="p1", name="SpeedTest", archetype="maintenance")
    rev = TimelineRevision(id="r1", project_id="p1", target_fps=60)
    asset = MediaAsset(id="a1", project_id="p1", source_path=str(tmp_path / "src.mp4"), sha256_head="abc")
    otio_path = export_otio(
        project=proj,
        revision=rev,
        clips=[clip1],
        assets_by_id={"a1": asset},
        overlays=[OverlayElement(revision_id="r1", start_ms=0, end_ms=1000, title="STEP 01")],
        out_path=tmp_path / "project.otio",
    )
    otio_doc = json.loads(otio_path.read_text(encoding="utf-8"))
    otio_clip = otio_doc["tracks"]["children"][0]["children"][0]
    assert otio_clip["source_range"]["duration"]["value"] == 180  # 3s @ 60fps (6s / 2.0x)
    assert otio_clip["metadata"]["videon"]["speed"] == 2.0
    assert otio_clip["metadata"]["videon"]["transition_type"] == "crossfade"

    fcpxml_path = export_fcpxml(
        project=proj, revision=rev, clips=[clip1], assets_by_id={"a1": asset}, out_path=tmp_path / "p.fcpxml"
    )
    assert 'duration="180/60s"' in fcpxml_path.read_text(encoding="utf-8")

    mlt_path = export_mlt(
        project=proj, revision=rev, clips=[clip1], assets_by_id={"a1": asset}, out_path=tmp_path / "p.mlt"
    )
    assert 'out="179"' in mlt_path.read_text(encoding="utf-8")


def test_multi_clip_cut_isolation_and_recursive_browse(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    nested = media_root / "session_01" / "raw"
    nested.mkdir(parents=True)
    f1 = nested / "clip_a.mp4"
    f2 = nested / "clip_b.mp4"
    f1.write_bytes(b"a")
    f2.write_bytes(b"b")

    cfg = Settings(
        data_dir=tmp_path / "data",
        media_roots=[media_root],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
        hf_home=tmp_path / "hf",
    )
    ensure_secure_dirs(cfg)
    engine = create_db_engine(cfg)
    init_db(engine)

    with Session(engine) as session:
        p = Project(name="MultiClip", archetype="maintenance")
        session.add(p)
        session.flush()
        a1 = MediaAsset(project_id=p.id, source_path=str(f1), sha256_head="1", duration_ms=10_000)
        a2 = MediaAsset(project_id=p.id, source_path=str(f2), sha256_head="2", duration_ms=10_000)
        session.add(a1)
        session.add(a2)
        session.flush()
        rev = TimelineRevision(project_id=p.id, recipe_used="maintenance")
        session.add(rev)
        session.flush()
        p.active_revision_id = rev.id
        session.add(
            TimelineClip(
                revision_id=rev.id, media_asset_id=a1.id, source_in_ms=0, source_out_ms=10_000, timeline_start_ms=0
            )
        )
        session.add(
            TimelineClip(
                revision_id=rev.id, media_asset_id=a2.id, source_in_ms=0, source_out_ms=10_000, timeline_start_ms=10_000
            )
        )
        cut1 = CutDecision(
            revision_id=rev.id, media_asset_id=a1.id, reason="silence", start_ms=2000, end_ms=5000, accepted=False
        )
        session.add(cut1)
        session.commit()

        # Toggling cut scoped to a1 MUST NOT split a2!
        new_rev = apply_timeline_edit(
            session, p, TimelineEditRequest(action="toggle_cut", cut_id=cut1.id, accepted=True)
        )
        new_clips = list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        a1_clips = [c for c in new_clips if c.media_asset_id == a1.id]
        a2_clips = [c for c in new_clips if c.media_asset_id == a2.id]
        assert len(a1_clips) == 2
        assert len(a2_clips) == 1
        assert a2_clips[0].source_in_ms == 0
        assert a2_clips[0].source_out_ms == 10_000

    # Verify recursive /api/media/browse finds nested files
    app = create_app(
        cfg,
        media_runner=create_fake_media_runner(),
        stt_provider=create_fake_stt_provider(),
        vision_analyzer=create_fake_vision_analyzer(),
        llm_provider=create_fake_llm_provider(),
    )
    client = TestClient(app)
    browse = client.get("/api/media/browse")
    assert browse.status_code == 200
    relpaths = {item["relpath"] for item in browse.json()["files"]}
    assert "session_01/raw/clip_a.mp4" in relpaths
    assert "session_01/raw/clip_b.mp4" in relpaths


def test_shorts_hdr_tonemap_and_hevc_codec_parity(tmp_path: Path) -> None:
    caps = FFmpegCapabilities(
        ffmpeg_available=True,
        ffprobe_available=True,
        h264_nvenc=False,
        hevc_nvenc=False,
        dnxhr=True,
        has_ass_filter=True,
        has_hdr_tonemap=True,
        has_vidstab=False,
    )
    cmd = build_master_command(
        RenderSpec(
            input_path=tmp_path / "hdr.mov",
            output_path=tmp_path / "short_hevc.mp4",
            archetype="react",
            preset="9x16_60fps",
            video_codec="hevc",
            is_hdr=True,
            short_layout="split-screen",
            pip_source_path=tmp_path / "cam.mov",
            pip_offset_ms=250.0,
            pip_has_audio=True,
            audio_profile="react_dual",
        ),
        caps,
    )
    joined = " ".join(cmd)
    assert "libx265" in cmd
    assert "zscale=t=linear" in joined
    assert "vstack=inputs=2" in joined
    assert "sidechaincompress" in joined


@pytest.mark.asyncio
async def test_real_ffmpeg_react_pip_and_maintenance_4x_render(tmp_path: Path) -> None:
    runner = create_subprocess_ffmpeg_runner()
    caps = runner.capabilities()
    if not caps.ffmpeg_available:
        pytest.skip("FFmpeg binary unavailable")

    main_vid = _make_synthetic_clip(tmp_path / "reacted.mp4", color="navy", freq=330, duration_s=2.0)
    cam_vid = _make_synthetic_clip(tmp_path / "reactor_cam.mp4", color="orange", freq=660, duration_s=2.0)

    # 1. Real dual-cam PiP segment render (react)
    pip_out = tmp_path / "react_pip_seg.mp4"
    pip_cmd = build_clip_segment_command(
        ClipSegmentSpec(
            source_in_ms=0,
            source_out_ms=1500,
            source_path=main_vid,
            source_width=640,
            source_height=360,
            has_audio=True,
            pip_source_path=cam_vid,
            pip_corner="bottom-right",
            pip_has_audio=True,
        ),
        RenderSpec(
            input_path=main_vid,
            output_path=pip_out,
            archetype="react",
            preset="1080p60",
            audio_profile="react_dual",
        ),
        pip_out,
        caps,
    )
    await runner.run_ffmpeg(pip_cmd, timeout_sec=60.0)
    assert pip_out.exists() and pip_out.stat().st_size > 1000

    # 2. Real 4.0x chained atempo timelapse segment render (maintenance)
    tl_out = tmp_path / "maint_4x.mp4"
    tl_cmd = build_clip_segment_command(
        ClipSegmentSpec(
            source_in_ms=0,
            source_out_ms=2000,
            speed=4.0,
            source_path=main_vid,
            source_width=640,
            source_height=360,
            has_audio=True,
        ),
        RenderSpec(
            input_path=main_vid,
            output_path=tl_out,
            archetype="maintenance",
            preset="1080p60",
            audio_profile="workbench_hybrid",
        ),
        tl_out,
        caps,
    )
    await runner.run_ffmpeg(tl_cmd, timeout_sec=60.0)
    assert tl_out.exists() and tl_out.stat().st_size > 500
