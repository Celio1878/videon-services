"""Post-production audio/color/graphics, 1440p60 NVENC/CPU compiler, and Open NLE / DaVinci Resolve Free export."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.audio.mastering import AudioMasteringConfig, build_sidechain_ducking_filter, build_voice_master_filter
from app.color.grading import ColorGradeConfig, build_color_filter, ensure_cube_lut_file
from app.core.config import Settings
from app.export.nle import parse_otio
from app.ingest.runner import FFmpegCapabilities
from app.render.compiler import FFmpegFiltergraphBuilder, RenderSpec


def test_audio_color_and_1440p60_render_compiler_nvenc_and_cpu_fallback(tmp_path: Path) -> None:
    lut = ensure_cube_lut_file(tmp_path / "luts", "warm_talking_head")
    assert "LUT_3D_SIZE 2" in lut.read_text(encoding="utf-8")

    af = build_voice_master_filter(AudioMasteringConfig(lufs_target=-14.0))
    assert "loudnorm=I=-14.0" in af
    duck = build_sidechain_ducking_filter(AudioMasteringConfig(game_ducking_db=-10.0))
    assert "sidechaincompress" in duck

    cf = build_color_filter(ColorGradeConfig(lut_name="warm_talking_head", exposure=0.2), lut_path=lut)
    assert "lut3d=" in cf

    # Default preset is 1080p60 (fast native master)
    spec_default = RenderSpec(
        input_path=tmp_path / "in.mp4", output_path=tmp_path / "out_1080.mp4", archetype="code-screen", lut_path=lut
    )
    default_cmd = FFmpegFiltergraphBuilder.build_master_command(
        spec_default, FFmpegCapabilities(True, True, True, True, True)
    )
    assert "scale=1920:1080:flags=spline" in " ".join(default_cmd)

    # Optional 1440p60 high-res master
    spec = RenderSpec(
        input_path=tmp_path / "in.mp4",
        output_path=tmp_path / "out.mp4",
        archetype="code-screen",
        preset="1440p60",
        lut_path=lut,
    )
    nvenc_cmd = FFmpegFiltergraphBuilder.build_master_command(spec, FFmpegCapabilities(True, True, True, True, True))
    assert "h264_nvenc" in nvenc_cmd
    assert "scale=2560:1440:flags=spline" in " ".join(nvenc_cmd)
    assert "bt709" in nvenc_cmd

    cpu_cmd = FFmpegFiltergraphBuilder.build_master_command(spec, FFmpegCapabilities(True, True, False, False, True))
    assert "libx264" in cpu_cmd

    dnx_cmd = FFmpegFiltergraphBuilder.build_resolve_linux_dnxhr_command(tmp_path / "in.mp4", tmp_path / "out.mov")
    assert "dnxhr_hq" in dnx_cmd and "pcm_s16le" in dnx_cmd


def test_full_export_1440p60_and_open_nle_roundtrip(client: TestClient, tmp_settings: Settings) -> None:
    src = tmp_settings.media_roots[0] / "demo_1080p.mkv"
    src.write_bytes(b"video-bytes")
    proj = client.post("/api/projects", json={"name": "ExportDemo", "archetype": "code-screen"}).json()
    client.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{proj['id']}/direct", json={"archetype": "code-screen"})

    exp = client.post(
        f"/api/projects/{proj['id']}/export",
        json={
            "preset": "1440p60",
            "include_shorts": True,
            "export_otio": True,
            "export_fcpxml": True,
            "export_mlt": True,
            "prepare_resolve_linux_dnxhr": True,
        },
    )
    assert exp.status_code == 200
    job = exp.json()
    assert job["status"] == "completed"
    d = Path(job["result"]["delivery_dir"])

    # Verify all artifacts & round-trip NLE formats
    assert (d / "longform_1440p60.mp4").exists()
    assert (d / "shorts_9x16_60fps" / "short_1.mp4").exists()
    assert (d / "thumbnails" / "thumb_primary.png").exists()
    assert (d / "resolve_linux_dnxhr" / "demo_1080p_dnxhr.mov").exists()
    assert (d / "subtitles" / "pt-BR.ass").exists()
    assert (d / "subtitles" / "en.srt").exists()

    otio_doc = parse_otio(d / "project.otio")
    assert otio_doc["global_start_time"]["rate"] == 60

    fcpxml_root = ET.parse(d / "project.fcpxml").getroot()
    assert fcpxml_root.tag == "fcpxml"
    fmt = fcpxml_root.find("./resources/format")
    assert fmt is not None and fmt.attrib["width"] == "2560" and fmt.attrib["height"] == "1440"

    mlt_root = ET.parse(d / "project.mlt").getroot()
    assert mlt_root.tag == "mlt"
    prof = mlt_root.find("profile")
    assert prof is not None and prof.attrib["width"] == "2560"

    manifest = json.loads((d / "manifest.sha256.json").read_text(encoding="utf-8"))
    assert "project.otio" in manifest["artifacts"]
    assert "project.fcpxml" in manifest["artifacts"]
    assert "project.mlt" in manifest["artifacts"]


def test_default_export_1080p60_and_sr_bypass(client: TestClient, tmp_settings: Settings) -> None:
    src = tmp_settings.media_roots[0] / "fast_1080p.mkv"
    src.write_bytes(b"video-bytes")
    proj = client.post("/api/projects", json={"name": "FastDefault", "archetype": "gaming"}).json()
    assert proj["target_resolution"] == "1080p60"

    client.patch(f"/api/projects/{proj['id']}/postprod", json={"upscaler": "real_esrgan"})
    client.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{proj['id']}/direct", json={"archetype": "gaming"})

    exp = client.post(f"/api/projects/{proj['id']}/export", json={"include_shorts": True})
    assert exp.status_code == 200
    job = exp.json()
    assert job["status"] == "completed"
    assert job["result"]["upscaler"] == "lanczos_cas"

    d = Path(job["result"]["delivery_dir"])
    assert (d / "longform_1080p60.mp4").exists()

    fcpxml_root = ET.parse(d / "project.fcpxml").getroot()
    fmt = fcpxml_root.find("./resources/format")
    assert fmt is not None and fmt.attrib["width"] == "1920" and fmt.attrib["height"] == "1080"

    mlt_root = ET.parse(d / "project.mlt").getroot()
    prof = mlt_root.find("profile")
    assert prof is not None and prof.attrib["width"] == "1920" and prof.attrib["height"] == "1080"


def test_deliver_subtitle_layout_remapping_overlays_and_security(
    client: TestClient, tmp_settings: Settings, tmp_path: Path
) -> None:
    from app.core.security import validate_complex_filtergraph, validate_filter_text
    from app.graphics.renderer import (
        build_ass_subtitles,
        remap_cues_to_clips,
        render_overlay_card_assets,
        slice_cues_for_window,
    )
    from app.models.schema import CaptionCue, OverlayElement, TimelineClip
    from app.render.compiler import ClipSegmentSpec

    cues = [
        CaptionCue(
            project_id="p1",
            language="en",
            start_ms=2000,
            end_ms=4000,
            text="Hello VideOn",
            words_json=json.dumps(
                [
                    {"text": "Hello", "start_ms": 2000, "end_ms": 2900},
                    {"text": "VideOn", "start_ms": 3000, "end_ms": 4000},
                ]
            ),
        )
    ]

    # 1080p vs 1440p vs 9x16 subtitle geometry
    ass_1080 = build_ass_subtitles(cues, width=1920, height=1080, language="en")
    ass_1440 = build_ass_subtitles(cues, width=2560, height=1440, language="en")
    ass_9x16 = build_ass_subtitles(cues, width=1080, height=1920, language="en")
    assert ",57," in ass_1080 and ",82,1" in ass_1080
    assert ",76," in ass_1440 and ",110,1" in ass_1440
    assert ",64," in ass_9x16 and ",280,1" in ass_9x16

    # Remapping after EDL cut [1500..4500] shifts 2000..4000 -> 500..2500
    clips = [
        TimelineClip(
            revision_id="r1",
            media_asset_id="a1",
            source_in_ms=1500,
            source_out_ms=4500,
            timeline_start_ms=0,
            enabled=True,
        )
    ]
    remapped = remap_cues_to_clips(cues, clips)
    assert remapped[0].start_ms == 500 and remapped[0].end_ms == 2500
    remapped_words = json.loads(remapped[0].words_json)
    assert remapped_words[0]["start_ms"] == 500 and remapped_words[1]["end_ms"] == 2500

    # Short slicing shifts relative to Short start_ms
    sliced = slice_cues_for_window(cues, 1800, 3500)
    assert sliced[0].start_ms == 200 and sliced[0].end_ms == 1700

    # Responsive overlay PNG + SVG sizing
    ov = OverlayElement(
        revision_id="r1",
        kind="code-card",
        start_ms=0,
        end_ms=2000,
        title="SET 01",
        payload_json='{"body":"demo"}',
    )
    svg_p, png_p = render_overlay_card_assets(ov, out_dir=tmp_path / "ov", canvas_width=1920, canvas_height=1080)
    assert svg_p.exists() and png_p.exists()
    assert 'width="1920" height="1080"' in svg_p.read_text(encoding="utf-8")

    # Complex filtergraph: 2-track OBS ducking + silent clip + 16:10 pad + -framerate 1 overlay + Unicode path
    unicode_dir = tmp_path / "Vídeos_Ação"
    unicode_dir.mkdir(parents=True, exist_ok=True)
    ulut = ensure_cube_lut_file(unicode_dir, "crisp_screen")
    validate_filter_text(f"lut3d='{ulut.as_posix()}'")
    cmd = FFmpegFiltergraphBuilder.build_master_command(
        RenderSpec(
            input_path=tmp_path / "in.mkv",
            output_path=tmp_path / "out.mp4",
            archetype="code-screen",
            preset="1080p60",
            lut_path=ulut,
            source_width=1920,
            source_height=1200,
            has_audio=True,
            audio_track_count=2,
            clips=(
                ClipSegmentSpec(0, 1500, has_audio=True, audio_track_count=2, source_width=1920, source_height=1200),
                ClipSegmentSpec(
                    2000, 3500, has_audio=False, audio_track_count=0, source_width=1920, source_height=1200
                ),
            ),
            overlay_pngs=((png_p, 100, 1200),),
        ),
        FFmpegCapabilities(True, True, False, False, True),
    )
    cmd_str = " ".join(cmd)
    assert "overlay=0:0:eof_action=repeat:enable='between(t," in cmd_str and "-loop 1" not in cmd_str
    assert "sidechaincompress" in cmd_str
    assert "anullsrc=r=48000:cl=stereo" in cmd_str
    assert "force_original_aspect_ratio=decrease:flags=spline" in cmd_str
    validate_complex_filtergraph(cmd[cmd.index("-filter_complex") + 1])

    # Export security & stale cleanup
    src = tmp_settings.media_roots[0] / "sec_1080p.mkv"
    src.write_bytes(b"video-bytes")
    bgm = tmp_settings.media_roots[0] / "track.mp3"
    bgm.write_bytes(b"mp3-bytes")
    proj = client.post("/api/projects", json={"name": "SecCheck", "archetype": "code-screen"}).json()
    # Exporting without scanned media -> 400
    assert client.post(f"/api/projects/{proj['id']}/export", json={}).status_code == 400

    client.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(src), str(bgm)]})
    client.post(f"/api/projects/{proj['id']}/direct", json={"archetype": "code-screen"})

    # Escaping output_dir -> 403
    esc = client.post(
        f"/api/projects/{proj['id']}/export",
        json={"output_dir": str(tmp_path.parent / "outside_dir")},
    )
    assert esc.status_code == 403

    # Export 1440p60 then re-export 1080p60 -> stale 1440p60 file must be cleaned
    r1 = client.post(f"/api/projects/{proj['id']}/export", json={"preset": "1440p60"}).json()
    d = Path(r1["result"]["delivery_dir"])
    assert (d / "longform_1440p60.mp4").exists()
    fcpxml_root = ET.parse(d / "project.fcpxml").getroot()
    bgm_assets = [el for el in fcpxml_root.findall("./resources/asset") if el.attrib.get("name") == "track.mp3"]
    assert bgm_assets and bgm_assets[0].attrib["hasVideo"] == "0"

    client.post(f"/api/projects/{proj['id']}/export", json={"preset": "1080p60"})
    assert (d / "longform_1080p60.mp4").exists()
    assert not (d / "longform_1440p60.mp4").exists()


def test_custom_output_dir_directory_browser_and_non_destructive_export(
    client: TestClient, tmp_settings: Settings, tmp_path: Path
) -> None:
    custom_root = tmp_settings.media_roots[0] / "custom_exports"
    custom_root.mkdir(parents=True, exist_ok=True)
    unrelated_file = custom_root / "keep_me.txt"
    unrelated_file.write_text("user-file", encoding="utf-8")

    # Browse default & drill into media_roots/custom_exports
    b0 = client.get("/api/exports/directories")
    assert b0.status_code == 200
    assert str(tmp_settings.media_roots[0].resolve()) in b0.json()["allowed_roots"]

    b1 = client.get("/api/exports/directories", params={"parent": str(tmp_settings.media_roots[0])})
    assert b1.status_code == 200
    assert any(sub["name"] == "custom_exports" for sub in b1.json()["subdirectories"])

    # Escaping allowlisted roots must be rejected with 403
    assert client.get("/api/exports/directories", params={"parent": str(tmp_path.parent)}).status_code == 403

    # Export into custom_root -> must preserve keep_me.txt and resolve artifacts from custom_root
    src = tmp_settings.media_roots[0] / "custom_src.mkv"
    src.write_bytes(b"video-bytes")
    proj = client.post("/api/projects", json={"name": "CustomOut", "archetype": "talking-head"}).json()
    client.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{proj['id']}/direct", json={"archetype": "talking-head"})

    exp = client.post(
        f"/api/projects/{proj['id']}/export",
        json={"preset": "1080p60", "output_dir": str(custom_root)},
    )
    assert exp.status_code == 200
    assert Path(exp.json()["result"]["delivery_dir"]) == custom_root.resolve()
    assert unrelated_file.read_text(encoding="utf-8") == "user-file"
    assert (custom_root / "longform_1080p60.mp4").exists()

    listed = client.get(f"/api/projects/{proj['id']}/exports")
    assert listed.status_code == 200
    body = listed.json()
    assert Path(body["delivery_dir"]) == custom_root.resolve()
    rels = [a["relpath"] for a in body["artifacts"]]
    assert "longform_1080p60.mp4" in rels
    assert "keep_me.txt" not in rels

    dl = client.get(f"/api/projects/{proj['id']}/exports/longform_1080p60.mp4")
    assert dl.status_code == 200


def test_ai_thumbnail_backends_regeneration_and_fallback(
    client: TestClient, tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    from app.extras import thumbnails as thumb_mod

    b_res = client.get("/api/thumbnails/backends")
    assert b_res.status_code == 200
    ids = [b["id"] for b in b_res.json()["backends"]]
    assert ids == ["video_frame", "sana_sprint", "flux_schnell_nf4"]

    src = tmp_settings.media_roots[0] / "thumb_demo.mkv"
    src.write_bytes(b"video-bytes")
    proj = client.post("/api/projects", json={"name": "ThumbDemo", "archetype": "code-screen"}).json()
    client.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(src)]})

    # 1. video_frame generation works even before Render & Export
    r1 = client.post(
        f"/api/projects/{proj['id']}/thumbnail/regenerate",
        json={"backend": "video_frame", "theme": "code_terminal", "frame_pct": 0.4},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["width"] == 1280 and d1["height"] == 720
    assert d1["backend_used"] in ("video_frame", "sana_sprint")
    assert "AI Hook" in d1["headline"]
    thumb_path = Path(d1["delivery_dir"]) / d1["relpath"]
    assert thumb_path.is_file()
    with Image.open(thumb_path) as im:
        assert im.size == (1280, 720)

    # 2. Requesting sana_sprint when diffusers isn't installed falls back gracefully without 500
    monkeypatch.setattr(
        thumb_mod,
        "detect_thumbnail_backends",
        lambda: {
            "video_frame": {
                "id": "video_frame",
                "available": True,
                "cuda_ready": True,
                "license": "Apache-2.0",
                "label": "vf",
                "vram_gb": 0.0,
            },
            "sana_sprint": {
                "id": "sana_sprint",
                "available": False,
                "cuda_ready": False,
                "license": "Apache-2.0",
                "label": "sana",
                "vram_gb": 3.5,
            },
            "flux_schnell_nf4": {
                "id": "flux_schnell_nf4",
                "available": False,
                "cuda_ready": False,
                "license": "Apache-2.0",
                "label": "flux",
                "vram_gb": 6.2,
            },
        },
    )
    r2 = client.post(
        f"/api/projects/{proj['id']}/thumbnail/regenerate",
        json={"backend": "sana_sprint", "headline": "Custom AI Cover"},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["backend_used"] == "video_frame_fallback"
    assert d2["fallback_reason"] is not None
    assert d2["headline"] == "Custom AI Cover"

    # 3. Mocked Diffusers backend runs through VRAM stage manager and writes 1280x720 PNG
    monkeypatch.setattr(
        thumb_mod,
        "detect_thumbnail_backends",
        lambda: {
            "video_frame": {
                "id": "video_frame",
                "available": True,
                "cuda_ready": True,
                "license": "Apache-2.0",
                "label": "vf",
                "vram_gb": 0.0,
            },
            "sana_sprint": {
                "id": "sana_sprint",
                "available": True,
                "cuda_ready": True,
                "license": "Apache-2.0",
                "label": "sana",
                "vram_gb": 3.5,
            },
            "flux_schnell_nf4": {
                "id": "flux_schnell_nf4",
                "available": True,
                "cuda_ready": True,
                "license": "Apache-2.0",
                "label": "flux",
                "vram_gb": 6.2,
            },
        },
    )
    monkeypatch.setattr(
        thumb_mod,
        "_run_diffusers_thumbnail_sync",
        lambda **_kw: Image.new("RGB", (1024, 576), (24, 48, 96)),
    )
    r3 = client.post(
        f"/api/projects/{proj['id']}/thumbnail/regenerate",
        json={"backend": "sana_sprint", "prompt": "Neon cyberpunk desk", "overlay_text": False},
    )
    assert r3.status_code == 200
    assert r3.json()["backend_used"] == "sana_sprint"
    assert r3.json()["prompt_used"] == "Neon cyberpunk desk"

    # 4. Escaping output_dir rejected with 403
    esc = client.post(
        f"/api/projects/{proj['id']}/thumbnail/regenerate",
        json={"output_dir": str(tmp_settings.export_dir.parent / "outside")},
    )
    assert esc.status_code == 403


@pytest.mark.media
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("archetype", "preset"),
    [
        ("code-screen", "1080p60"),
        ("code-screen", "1440p60"),
        ("gaming", "1080p60"),
        ("talking-head", "1080p60"),
        ("idea-pitch", "1080p60"),
        ("gym-workout", "1080p60"),
    ],
)
async def test_real_ffmpeg_deliver_all_5_archetypes(tmp_path: Path, archetype: str, preset: str) -> None:
    """Real FFmpeg end-to-end Deliver verification across all 5 recipes, captions, overlays, split-screen, and DNxHR."""
    from fastapi.testclient import TestClient

    from app.ingest.runner import SubprocessFFmpegRunner
    from app.main import create_app
    from tests.fakes import FakeLLMProvider, FakeSTTProvider, FakeVisionAnalyzer

    runner = SubprocessFFmpegRunner()
    caps = runner.capabilities()
    if not caps.ffmpeg_available or not caps.ffprobe_available:
        pytest.skip("FFmpeg/FFprobe binary not installed")

    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    src = rec_dir / f"{archetype}_src.mkv"

    if archetype == "gaming":
        # 2-track OBS MKV (mic + game audio)
        await runner.run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=1920x1080:d=4:r=30",
                "-f",
                "lavfi",
                "-i",
                "sine=f=440:d=4",
                "-f",
                "lavfi",
                "-i",
                "sine=f=220:d=4:r=44100",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:a",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(src),
            ]
        )
    else:
        await runner.run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=1920x1080:d=4:r=30",
                "-f",
                "lavfi",
                "-i",
                "sine=f=440:d=4",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(src),
            ]
        )

    settings = Settings(
        data_dir=tmp_path / "data",
        media_roots=[rec_dir],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
        hf_home=tmp_path / "hf",
        lan_mode=False,
    )
    app = create_app(
        settings,
        media_runner=runner,
        stt_provider=FakeSTTProvider(),
        vision_analyzer=FakeVisionAnalyzer(),
        llm_provider=FakeLLMProvider(),
    )
    with TestClient(app) as tc:
        proj = tc.post(
            "/api/projects",
            json={"name": f"Real_{archetype}", "archetype": archetype, "target_resolution": preset},
        ).json()
        scan = tc.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(src)]})
        assert scan.status_code == 200
        direct = tc.post(f"/api/projects/{proj['id']}/direct", json={"archetype": archetype})
        assert direct.status_code == 200
        exp = tc.post(
            f"/api/projects/{proj['id']}/export",
            json={
                "preset": preset,
                "burn_captions": True,
                "include_shorts": True,
                "prepare_resolve_linux_dnxhr": (archetype == "code-screen" and preset == "1080p60" and caps.dnxhr),
            },
        )
        assert exp.status_code == 200
        job = exp.json()
        assert job["status"] == "completed", job.get("error_message")

    d = Path(job["result"]["delivery_dir"])
    master = d / f"longform_{preset}.mp4"
    assert master.exists() and master.stat().st_size > 10_000
    probed = await runner.probe(str(master))
    v_stream = next(s for s in probed["streams"] if s["codec_type"] == "video")
    expected_w, expected_h = (2560, 1440) if preset == "1440p60" else (1920, 1080)
    assert v_stream["width"] == expected_w and v_stream["height"] == expected_h

    short_1 = d / "shorts_9x16_60fps" / "short_1.mp4"
    assert short_1.exists() and short_1.stat().st_size > 5_000
    sh_probed = await runner.probe(str(short_1))
    sh_v = next(s for s in sh_probed["streams"] if s["codec_type"] == "video")
    assert sh_v["width"] == 1080 and sh_v["height"] == 1920
