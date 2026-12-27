"""Tests for NLE EDL cuts/clips/overlays, Shorts CRUD, Ollama multimodal vision, finishing & NVENC diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.audio.mastering import (
    AudioMasteringConfig,
    build_atempo_filter,
    build_gym_sfx_bed_filter,
    build_voice_master_filter,
)
from app.core.config import Settings
from app.ingest.runner import FFmpegCapabilities
from app.llm.ollama import create_ollama_director_provider
from app.render.compiler import (
    ClipSegmentSpec,
    RenderSpec,
    build_clip_segment_command,
    build_concat_finalize_command,
    build_vidstab_detect_command,
)


def test_toggle_cut_and_word_restore_genuinely_rebuild_clips(client: TestClient, tmp_settings: Settings) -> None:
    src = tmp_settings.media_roots[0] / "talk.mp4"
    src.write_bytes(b"mp4-bytes")
    proj = client.post("/api/projects", json={"name": "RealCuts", "archetype": "talking-head"}).json()
    pid = proj["id"]
    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{pid}/direct", json={"archetype": "talking-head"})

    tl0 = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(tl0["cuts"]) >= 1
    assert len(tl0["clips"]) >= 2

    # Toggle all accepted cuts (silence + filler) OFF -> clips must merge back to 1 full clip
    assert any(c["accepted"] for c in tl0["cuts"])
    for _ in range(10):
        cur_tl = client.get(f"/api/projects/{pid}/timeline").json()
        nxt = next((c for c in cur_tl["cuts"] if c["accepted"]), None)
        if nxt is None:
            break
        r_off = client.post(
            f"/api/projects/{pid}/timeline/edit",
            json={"action": "toggle_cut", "cut_id": nxt["id"], "accepted": False},
        )
        assert r_off.status_code == 200
    tl1 = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(tl1["clips"]) == 1

    # Toggle the silence cut back ON -> clips must split again; then OFF -> merge back
    silence_cut = next(c for c in tl1["cuts"] if c["reason"] == "silence")
    r_on = client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={"action": "toggle_cut", "cut_id": silence_cut["id"], "accepted": True},
    )
    assert r_on.status_code == 200
    tl_re_split = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(tl_re_split["clips"]) >= 2

    silence_cut_2 = next(c for c in tl_re_split["cuts"] if c["reason"] == "silence")
    client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={"action": "toggle_cut", "cut_id": silence_cut_2["id"], "accepted": False},
    )
    tl1 = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(tl1["clips"]) == 1

    # Delete a word -> clip splits around it; restore word -> merges back!
    word = tl1["words"][3]
    client.post(f"/api/projects/{pid}/timeline/edit", json={"action": "delete_words", "word_ids": [word["id"]]})
    tl2 = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(tl2["clips"]) >= 2

    client.post(f"/api/projects/{pid}/timeline/edit", json={"action": "restore_words", "word_ids": [word["id"]]})
    tl3 = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(tl3["clips"]) == 1


def test_nle_clip_actions_overlays_and_shorts_crud(client: TestClient, tmp_settings: Settings) -> None:
    src = tmp_settings.media_roots[0] / "demo.mp4"
    src.write_bytes(b"mp4-bytes")
    proj = client.post("/api/projects", json={"name": "NleOps", "archetype": "code-screen"}).json()
    pid = proj["id"]
    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{pid}/direct", json={"archetype": "code-screen"})

    tl = client.get(f"/api/projects/{pid}/timeline").json()
    c0 = tl["clips"][0]

    # Split clip
    mid = (c0["source_in_ms"] + c0["source_out_ms"]) // 2
    assert (
        client.post(
            f"/api/projects/{pid}/timeline/edit",
            json={"action": "split_clip", "clip_id": c0["id"], "split_at_ms": mid},
        ).status_code
        == 200
    )
    tl_split = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(tl_split["clips"]) == 2
    first_id, _second_id = tl_split["clips"][0]["id"], tl_split["clips"][1]["id"]

    # Trim, speed, transition, reorder
    assert (
        client.post(
            f"/api/projects/{pid}/timeline/edit",
            json={"action": "trim_clip", "clip_id": first_id, "source_in_ms": 500, "source_out_ms": 6000},
        ).status_code
        == 200
    )
    tl_trim = client.get(f"/api/projects/{pid}/timeline").json()
    c_first = tl_trim["clips"][0]["id"]
    assert tl_trim["clips"][0]["source_in_ms"] == 500 and tl_trim["clips"][0]["source_out_ms"] == 6000

    client.post(f"/api/projects/{pid}/timeline/edit", json={"action": "set_speed", "clip_id": c_first, "speed": 1.5})
    tl_spd = client.get(f"/api/projects/{pid}/timeline").json()
    assert tl_spd["clips"][0]["speed"] == 1.5

    c_second = tl_spd["clips"][1]["id"]
    client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={"action": "set_transition", "clip_id": c_second, "transition_type": "fadeblack", "crossfade_ms": 350},
    )
    tl_tr = client.get(f"/api/projects/{pid}/timeline").json()
    assert tl_tr["clips"][1]["transition_type"] == "fadeblack"

    client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={"action": "reorder_clip", "clip_id": tl_tr["clips"][1]["id"], "direction": "left"},
    )
    tl_re = client.get(f"/api/projects/{pid}/timeline").json()
    assert tl_re["clips"][0]["transition_type"] == "fadeblack"

    # Delete one clip succeeds; deleting the last remaining clip returns 400
    assert (
        client.post(
            f"/api/projects/{pid}/timeline/edit",
            json={"action": "delete_clip", "clip_id": tl_re["clips"][1]["id"]},
        ).status_code
        == 200
    )
    tl_one = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(tl_one["clips"]) == 1
    assert (
        client.post(
            f"/api/projects/{pid}/timeline/edit",
            json={"action": "delete_clip", "clip_id": tl_one["clips"][0]["id"]},
        ).status_code
        == 400
    )

    # Add & delete custom overlay
    client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={
            "action": "add_overlay",
            "overlay_kind": "chapter",
            "overlay_title": "Key Benchmark",
            "overlay_body": "1080p60 NVENC",
            "overlay_start_ms": 1000,
            "overlay_end_ms": 4000,
        },
    )
    tl_ov = client.get(f"/api/projects/{pid}/timeline").json()
    added_ov = next(o for o in tl_ov["overlays"] if o["title"] == "Key Benchmark")
    client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={"action": "delete_overlay", "overlay_id": added_ov["id"]},
    )
    tl_ov2 = client.get(f"/api/projects/{pid}/timeline").json()
    assert all(o["title"] != "Key Benchmark" for o in tl_ov2["overlays"])

    # Custom Short CRUD
    created_sh = client.post(
        f"/api/projects/{pid}/shorts",
        json={"title": "Custom Hook", "start_ms": 1000, "end_ms": 16000, "layout_mode": "single-face"},
    )
    assert created_sh.status_code == 201
    sh_id = created_sh.json()["id"]
    patched = client.patch(f"/api/shorts/{sh_id}", json={"title": "Renamed Hook", "start_ms": 2000, "end_ms": 12000})
    assert patched.status_code == 200 and patched.json()["title"] == "Renamed Hook"
    assert client.delete(f"/api/shorts/{sh_id}").status_code == 200


def test_audio_denoise_speed_xfade_vidstab_and_hevc_filters(tmp_path: Path) -> None:
    af_on = build_voice_master_filter(AudioMasteringConfig(denoise_enabled=True))
    af_off = build_voice_master_filter(AudioMasteringConfig(denoise_enabled=False))
    assert "afftdn=" in af_on and "adeclick" in af_on
    assert "afftdn=" not in af_off
    assert "adeclick" in build_gym_sfx_bed_filter(AudioMasteringConfig(denoise_enabled=True))
    assert build_atempo_filter(1.0) == ""
    assert build_atempo_filter(1.5) == "atempo=1.500"

    caps = FFmpegCapabilities(True, True, False, False, True, has_ass_filter=True, has_vidstab=True)
    spec = RenderSpec(
        input_path=tmp_path / "in.mov",
        output_path=tmp_path / "out.mp4",
        archetype="gym-workout",
        video_codec="hevc",
        intro_outro_fade_sec=0.5,
        stabilize_video="mild",
        vidstab_trf_path=tmp_path / "transforms.trf",
    )
    clip = ClipSegmentSpec(0, 4000, speed=1.5, transition_type="fadeblack", crossfade_ms=350)
    seg_cmd = build_clip_segment_command(clip, spec, tmp_path / "s0.mp4", caps)
    joined_seg = " ".join(seg_cmd)
    assert "setpts=PTS/1.500" in joined_seg
    assert "atempo=1.500" in joined_seg
    assert "afade=" in joined_seg
    assert "libx265" in joined_seg

    concat_cmd = build_concat_finalize_command(
        tmp_path / "concat.txt",
        spec,
        caps,
        has_segment_audio=True,
        segment_inputs=[
            (tmp_path / "s0.mp4", 2.66, "cut", 20),
            (tmp_path / "s1.mp4", 3.0, "fadeblack", 350),
        ],
    )
    joined_c = " ".join(concat_cmd)
    assert "xfade=transition=fadeblack" in joined_c
    assert "acrossfade=" in joined_c
    assert "vidstabtransform=" in joined_c
    assert "fade=t=in:st=0:d=0.50" in joined_c

    det_cmd = build_vidstab_detect_command(tmp_path / "in.mov", tmp_path / "transforms.trf")
    assert "vidstabdetect=" in " ".join(det_cmd)


@pytest.mark.asyncio
async def test_ollama_multimodal_vision_attaches_images_only_when_supported(tmp_path: Path) -> None:
    captured_payloads: list[dict[str, object]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]})
        if req.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "vision"]})
        if req.url.path == "/api/generate":
            body = json.loads(req.content.decode("utf-8"))
            captured_payloads.append(body)
            return httpx.Response(
                200,
                json={"response": json.dumps({"summary_en": "Bench press", "summary_pt": "Supino"})},
            )
        return httpx.Response(404)

    img_path = tmp_path / "kf.jpg"
    Image.new("RGB", (64, 64), (240, 120, 40)).save(img_path, format="JPEG")
    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:11434") as http_client:
        provider = create_ollama_director_provider(Settings(_env_file=None), client=http_client)
        assert await provider.model_supports_vision("qwen3.5:9b") is True
        plan = await provider.plan_edit(
            archetype="gym-workout",
            transcript_text="[gym]",
            duration_ms=10_000,
            language="en",
            keyframe_paths=[img_path],
        )
    assert plan.summary_en == "Bench press"
    assert len(captured_payloads) == 1
    assert "images" in captured_payloads[0]
    assert len(captured_payloads[0]["images"]) == 1  # type: ignore[arg-type]


def test_health_ready_exposes_honest_capabilities_and_nvenc_detail(client: TestClient) -> None:
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    data = resp.json()
    assert "has_vidstab" in data["ffmpeg"]
    assert "nvenc_detail" in data["ffmpeg"]
    assert "ffmpeg_denoise" in data["capabilities"]
    assert "yunet" in data["capabilities"]
    assert "real_esrgan" in data["capabilities"]
