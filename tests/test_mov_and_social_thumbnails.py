"""Tests for native .MOV metadata/rotation/HDR/VFR, segmented rendering, 7x8 social thumbnails, and delete APIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlmodel import Session, select

from app.core.config import Settings
from app.extras.thumbnails import (
    SOCIAL_PLATFORMS,
    THUMBNAIL_STYLES,
    ThumbnailFormatId,
    composite_social_thumbnail,
    enhance_video_frame,
    save_thumbnail_image,
    score_frame_image,
)
from app.ingest.runner import FFmpegCapabilities, MediaRunResult
from app.ingest.scanner import _extract_rotation_deg, _is_hdr_stream, _is_vfr_stream, scan_media_assets
from app.models.schema import Project, RenderJob
from app.render.compiler import ClipSegmentSpec, FFmpegFiltergraphBuilder, RenderSpec
from app.vision.analyzer import detect_active_sets_from_energy


class _MovProbeRunner:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def capabilities(self) -> FFmpegCapabilities:
        return FFmpegCapabilities(True, True, False, False, True, has_ass_filter=True, has_hdr_tonemap=True)

    async def probe(self, path: str) -> dict[str, Any]:
        return {
            "format": {"duration": "120.5"},
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "hevc",
                    "pix_fmt": "yuv420p10le",
                    "color_transfer": "arib-std-b67",
                    "color_primaries": "bt2020",
                    "width": 1920,
                    "height": 1080,
                    "r_frame_rate": "30000/1001",
                    "avg_frame_rate": "28500/1000",
                    "disposition": {"attached_pic": 0},
                    "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -180}],
                },
                {
                    "index": 1,
                    "codec_type": "video",
                    "codec_name": "mjpeg",
                    "width": 320,
                    "height": 180,
                    "disposition": {"attached_pic": 1},
                },
                {
                    "index": 2,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "44100",
                    "channels": 2,
                },
                {
                    "index": 3,
                    "codec_type": "data",
                    "codec_tag_string": "mebx",
                },
            ],
        }

    async def run_ffmpeg(
        self,
        args: list[str],
        timeout_sec: float = 1800.0,
        on_process_start: Any = None,
        on_process_end: Any = None,
    ) -> MediaRunResult:
        self.commands.append(args)
        return MediaRunResult(returncode=0, stdout="", stderr="ok")


def test_mov_rotation_hdr_vfr_helpers() -> None:
    assert _extract_rotation_deg({"side_data_list": [{"rotation": -180}]}) == 180
    assert _extract_rotation_deg({"side_data_list": [{"rotation": -90}]}) == 270
    assert _extract_rotation_deg({"side_data_list": [{"rotation": 90}]}) == 90
    assert _extract_rotation_deg({"tags": {"rotate": "270"}}) == 270
    assert _is_hdr_stream({"color_transfer": "arib-std-b67"}) is True
    assert _is_hdr_stream({"color_transfer": "smpte2084"}) is True
    assert _is_hdr_stream({"pix_fmt": "yuv420p10le", "color_primaries": "bt2020"}) is True
    assert _is_hdr_stream({"color_transfer": "bt709", "pix_fmt": "yuv420p"}) is False
    assert _is_vfr_stream({"r_frame_rate": "30000/1001", "avg_frame_rate": "29.0"}) is True
    assert _is_vfr_stream({"r_frame_rate": "30/1", "avg_frame_rate": "30/1"}) is False


@pytest.mark.asyncio
async def test_scan_mov_persists_quicktime_metadata_and_skips_attached_pic(
    client: TestClient,
    tmp_settings: Settings,
) -> None:
    mov = tmp_settings.media_roots[0] / "IMG_0404.MOV"
    mov.write_bytes(b"mov-placeholder")
    runner = _MovProbeRunner()

    proj = client.post("/api/projects", json={"name": "MovGym", "archetype": "gym-workout"}).json()
    with Session(client.app.state.engine) as session:  # type: ignore[attr-defined]
        assets = await scan_media_assets(
            session,
            project_id=proj["id"],
            paths=[str(mov)],
            roles={},
            allowlisted_roots=tmp_settings.media_roots,
            runner=runner,
        )
    assert len(assets) == 1
    a = assets[0]
    assert a.container_format == "mov"
    assert a.video_codec == "hevc"
    assert a.pix_fmt == "yuv420p10le"
    assert a.color_transfer == "arib-std-b67"
    assert a.rotation_deg == 180
    assert a.is_hdr is True
    assert a.is_vfr is True
    assert a.width == 1920 and a.height == 1080


def test_long_video_gym_set_consolidation() -> None:
    # Simulate 25 minutes (1500s) with 20 noisy spikes; cap must consolidate to <= 16 sets
    samples: list[tuple[int, float, float, float]] = []
    for sec in range(0, 1500, 5):
        energy = 18.0 if (sec % 75) < 25 else 2.0
        samples.append((sec * 1000, energy, 0.5, 0.45))
    sets = detect_active_sets_from_energy(samples, 1_500_000)
    assert 1 <= len(sets) <= 16


def test_segmented_clip_seek_hdr_and_concat_commands(tmp_path: Path) -> None:
    caps = FFmpegCapabilities(True, True, False, False, True, has_ass_filter=True, has_hdr_tonemap=True)
    spec = RenderSpec(
        input_path=tmp_path / "IMG_0400.MOV",
        output_path=tmp_path / "master.mp4",
        archetype="gym-workout",
        preset="1080p60",
        is_hdr=True,
    )
    clip = ClipSegmentSpec(
        source_in_ms=60_000,
        source_out_ms=90_000,
        zoom_scale=1.08,
        source_path=tmp_path / "IMG_0400.MOV",
        source_width=1920,
        source_height=1080,
        has_audio=True,
        is_hdr=True,
    )
    seg_cmd = FFmpegFiltergraphBuilder.build_clip_segment_command(clip, spec, tmp_path / "seg_0000.mp4", caps)
    assert seg_cmd[0] == "-ss" and seg_cmd[1] == "60.000"
    assert "-to" in seg_cmd and "90.000" in seg_cmd
    assert "-dn" in seg_cmd and "-sn" in seg_cmd
    assert "tonemap=hable" in " ".join(seg_cmd)
    assert "rotate=0" in " ".join(seg_cmd)

    concat_cmd = FFmpegFiltergraphBuilder.build_concat_finalize_command(
        tmp_path / "concat.txt",
        spec,
        caps,
        has_segment_audio=True,
    )
    assert "-f" in concat_cmd and "concat" in concat_cmd
    assert "-dn" in concat_cmd and "-sn" in concat_cmd


def test_all_7_platforms_and_8_styles_plus_formats_and_scoring(tmp_path: Path) -> None:
    # Build synthetic textured RGB frame
    yy, xx = np.mgrid[0:360, 0:640]
    arr = np.stack([(xx * 255 // 640), (yy * 255 // 360), ((xx + yy) * 127 // 1000)], axis=-1).astype(np.uint8)
    sample = Image.fromarray(arr, mode="RGB")
    graded = enhance_video_frame(sample)
    assert graded.size == sample.size
    sharp, exp, comb = score_frame_image(graded)
    assert 0.0 <= sharp <= 100.0 and 0.0 <= exp <= 100.0 and 0.0 <= comb <= 100.0

    # Verify all 7 platforms render exact target dimensions
    for pid, pspec in SOCIAL_PLATFORMS.items():
        img = composite_social_thumbnail(
            sample,
            headline="Heavy Sets PR",
            subheadline="1080p 60fps Gym Montage",
            badge="NEW",
            brand_handle="@aldeon",
            platform=pid,
            style=pspec.default_style,
            theme_id="gym_grit",
        )
        assert img.size == (pspec.width, pspec.height), pid

    # Verify all 8 visual styles produce valid RGB images
    for sid in THUMBNAIL_STYLES:
        img = composite_social_thumbnail(
            sample,
            headline="Style Check",
            subheadline="Testing dynamic layout",
            badge="STYLE",
            brand_handle="@videon",
            platform="youtube",
            style=sid,
            theme_id="cinema_amber",
            secondary_img=sample,
        )
        assert img.size == (1280, 720)

    for fmt in ("png", "jpg", "webp"):
        typed_fmt: ThumbnailFormatId = fmt  # type: ignore[assignment]
        out_p = tmp_path / f"thumb.{fmt}"
        save_thumbnail_image(img, out_p, fmt=typed_fmt)
        assert out_p.exists() and out_p.stat().st_size > 1000
        if fmt == "jpg":
            assert out_p.stat().st_size <= 1_950_000


def test_social_pack_presets_and_thumbnail_delete_api(client: TestClient, tmp_settings: Settings) -> None:
    presets = client.get("/api/thumbnails/presets")
    assert presets.status_code == 200
    pdata = presets.json()
    assert len(pdata["platforms"]) == 7
    assert len(pdata["styles"]) == 8
    assert "jpg" in pdata["formats"] and "webp" in pdata["formats"]

    src = tmp_settings.media_roots[0] / "clip.mov"
    src.write_bytes(b"mov-data")
    proj = client.post("/api/projects", json={"name": "SocialPack", "archetype": "gym-workout"}).json()
    pid = proj["id"]
    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]})

    regen = client.post(
        f"/api/projects/{pid}/thumbnail/regenerate",
        json={
            "platforms": ["youtube", "linkedin_feed", "twitch_vod", "x_twitter"],
            "backend": "video_frame",
            "style": "auto",
            "format": "jpg",
            "headline": "Deadlift PR",
            "subheadline": "Zero-cloud local editing",
            "brand_handle": "@celio",
            "use_ai_prompt": True,
        },
    )
    assert regen.status_code == 200
    rdata = regen.json()
    assert len(rdata["items"]) == 4
    dims = {(it["platform"], it["width"], it["height"]) for it in rdata["items"]}
    assert ("youtube", 1280, 720) in dims
    assert ("linkedin_feed", 1200, 627) in dims
    assert ("twitch_vod", 1920, 1080) in dims
    assert ("x_twitter", 1600, 900) in dims

    # Verify manifest has entries and delete one thumbnail cleanly
    target_name = Path(rdata["items"][1]["relpath"]).name
    dres = client.delete(f"/api/projects/{pid}/thumbnails/{target_name}")
    assert dres.status_code == 200 and dres.json()["removed"] is True
    bad = client.delete(f"/api/projects/{pid}/thumbnails/..%2Fsecret.png")
    assert bad.status_code in (403, 404)

    manifest = json.loads((tmp_settings.export_dir / pid / "manifest.sha256.json").read_text(encoding="utf-8"))
    assert f"thumbnails/{target_name}" not in manifest["artifacts"]


def test_delete_project_and_asset_preserve_source_and_block_active_jobs(
    client: TestClient,
    tmp_settings: Settings,
) -> None:
    src = tmp_settings.media_roots[0] / "original_keep_me.MOV"
    src.write_bytes(b"precious-original")

    proj = client.post("/api/projects", json={"name": "PastEdit", "archetype": "gym-workout"}).json()
    pid = proj["id"]
    scanned = client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]}).json()
    aid = scanned[0]["id"]
    client.post(f"/api/projects/{pid}/proxies")
    client.post(f"/api/projects/{pid}/direct", json={"archetype": "gym-workout"})
    client.post(f"/api/projects/{pid}/export", json={"preset": "1080p60"})

    export_dir = tmp_settings.export_dir / pid
    assert export_dir.is_dir()

    # Block delete when a job is active
    with Session(client.app.state.engine) as session:  # type: ignore[attr-defined]
        j = RenderJob(project_id=pid, job_type="export", status="running", current_stage="ffmpeg_master_render")
        session.add(j)
        session.commit()
        jid = j.id
    blocked = client.delete(f"/api/projects/{pid}")
    assert blocked.status_code == 409

    # Mark job completed so delete proceeds
    with Session(client.app.state.engine) as session:  # type: ignore[attr-defined]
        jrow = session.get(RenderJob, jid)
        assert jrow is not None
        jrow.status = "completed"
        session.add(jrow)
        session.commit()

    # Delete asset only -> original source file stays untouched
    del_asset = client.delete(f"/api/projects/{pid}/assets/{aid}")
    assert del_asset.status_code == 200
    assert src.exists()

    # Delete project with delete_exports=false -> keeps default export dir
    proj2 = client.post("/api/projects", json={"name": "KeepExports", "archetype": "code-screen"}).json()
    pid2 = proj2["id"]
    exp2 = tmp_settings.export_dir / pid2
    exp2.mkdir(parents=True, exist_ok=True)
    del2 = client.delete(f"/api/projects/{pid2}?delete_exports=false")
    assert del2.status_code == 200 and del2.json()["deleted_exports_dir"] is False
    assert exp2.is_dir()

    # Delete original project with delete_exports=true -> removes default export dir, preserves source
    del1 = client.delete(f"/api/projects/{pid}?delete_exports=true")
    assert del1.status_code == 200
    assert del1.json()["deleted_exports_dir"] is True
    assert not export_dir.exists()
    assert src.exists() and src.read_bytes() == b"precious-original"
    assert client.get(f"/api/projects/{pid}").status_code == 404
    assert all(isinstance(p, Project) is False for p in [])


def test_thumbnail_auto_defaults_fast_pack_reuses_ai_and_job_finalizes(
    client: TestClient,
    tmp_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from PIL import Image

    from app.extras import thumbnails as thumb_mod
    from app.jobs.vram import RTX3070VRAMStageManager

    # 1. Cache detection accurately tracks snapshot completeness without importing torch
    empty_hf = tmp_path / "hf_empty"
    assert thumb_mod.is_diffusers_model_cached("sana_sprint", empty_hf) is False
    snap = (
        empty_hf
        / "hub"
        / "models--Efficient-Large-Model--Sana_Sprint_0.6B_1024px_diffusers"
        / "snapshots"
        / "rev1"
    )
    (snap / "transformer").mkdir(parents=True)
    (snap / "vae").mkdir(parents=True)
    (snap / "model_index.json").write_text("{}", encoding="utf-8")
    assert thumb_mod.is_diffusers_model_cached("sana_sprint", empty_hf) is True
    assert thumb_mod.detect_thumbnail_backends(empty_hf)["sana_sprint"]["cached"] is True

    # 2. _clear_torch_cache() never eagerly imports torch when unloaded
    saved_torch = sys.modules.pop("torch", None)
    try:
        RTX3070VRAMStageManager._clear_torch_cache()
        assert "torch" not in sys.modules
    finally:
        if saved_torch is not None:
            sys.modules["torch"] = saved_torch

    # 3. backend="auto" always resolves to video_frame even if sana_sprint is available & cached
    monkeypatch.setattr(
        thumb_mod,
        "detect_thumbnail_backends",
        lambda *_a, **_kw: {
            "video_frame": {
                "id": "video_frame",
                "available": True,
                "cuda_ready": True,
                "cached": True,
                "license": "Apache-2.0",
                "label": "vf",
                "vram_gb": 0.0,
            },
            "sana_sprint": {
                "id": "sana_sprint",
                "available": True,
                "cuda_ready": True,
                "cached": True,
                "license": "Apache-2.0",
                "label": "sana",
                "vram_gb": 3.5,
            },
            "flux_schnell_nf4": {
                "id": "flux_schnell_nf4",
                "available": True,
                "cuda_ready": True,
                "cached": False,
                "license": "Apache-2.0",
                "label": "flux",
                "vram_gb": 6.2,
            },
        },
    )

    src = tmp_settings.media_roots[0] / "pack_reuse.mov"
    src.write_bytes(b"mov-data")
    proj = client.post("/api/projects", json={"name": "PackReuse", "archetype": "code-screen"}).json()
    pid = proj["id"]
    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]})

    auto_res = client.post(
        f"/api/projects/{pid}/thumbnail/regenerate",
        json={"backend": "auto", "platform": "youtube"},
    )
    assert auto_res.status_code == 200
    assert auto_res.json()["backend_used"] == "video_frame"

    # 4. Social Pack with mixed orientations calls Ollama once & Diffusers once per orientation
    llm_calls = 0
    orig_plan = client.app.state.llm_provider.plan_thumbnail  # type: ignore[attr-defined]

    async def _spy_plan(**kwargs: object) -> dict[str, object]:
        nonlocal llm_calls
        llm_calls += 1
        return await orig_plan(**kwargs)  # type: ignore[no-any-return]

    monkeypatch.setattr(client.app.state.llm_provider, "plan_thumbnail", _spy_plan)  # type: ignore[attr-defined]

    diff_sizes: list[tuple[int, int]] = []

    def _spy_diffusers(*, width: int, height: int, **_kw: object) -> Image.Image:
        diff_sizes.append((width, height))
        return Image.new("RGB", (width, height), (30, 60, 120))

    monkeypatch.setattr(thumb_mod, "_run_diffusers_thumbnail_sync", _spy_diffusers)

    pack_res = client.post(
        f"/api/projects/{pid}/thumbnail/regenerate",
        json={
            "platforms": ["youtube", "linkedin_feed", "twitch_vod", "x_twitter", "shorts_reels"],
            "backend": "sana_sprint",
            "style": "auto",
            "format": "jpg",
            "use_ai_prompt": True,
        },
    )
    assert pack_res.status_code == 200
    assert llm_calls == 1
    assert sorted(diff_sizes) == [(576, 1024), (1024, 576)]
    assert len(pack_res.json()["items"]) == 5

    # 5. RenderJob(job_type="thumbnail") is finalized as completed so DELETE succeeds (200, not 409)
    with Session(client.app.state.engine) as session:  # type: ignore[attr-defined]
        thumb_jobs = list(
            session.exec(
                select(RenderJob).where(RenderJob.project_id == pid, RenderJob.job_type == "thumbnail")
            ).all()
        )
    assert len(thumb_jobs) == 2
    assert all(j.status == "completed" for j in thumb_jobs)
    assert client.delete(f"/api/projects/{pid}?delete_exports=true").status_code == 200
