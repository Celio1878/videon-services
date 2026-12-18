"""Post-production audio/color/graphics, 1440p60 NVENC/CPU compiler, and Open NLE / DaVinci Resolve Free export."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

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
    assert "scale=1920:1080:flags=spline36" in " ".join(default_cmd)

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
    assert "scale=2560:1440:flags=spline36" in " ".join(nvenc_cmd)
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
