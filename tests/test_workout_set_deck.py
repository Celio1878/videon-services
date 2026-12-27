"""Workout Set Deck: phase identification, clip-linked overlays, batch helpers, HUD cards & new endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.core.languages import (
    format_workout_phase_title,
    is_auto_generated_phase_title,
    is_generic_camera_stem,
    sanitize_workout_exercise_stem,
)
from app.graphics.renderer import format_workout_overlay_body, render_overlay_card_assets
from app.models.schema import OverlayElement
from app.vision.analyzer import classify_workout_segment_heuristic, resolve_workout_tuning


def _edit(client: TestClient, pid: str, **payload: Any) -> dict[str, Any]:
    res = client.post(f"/api/projects/{pid}/timeline/edit", json=payload)
    assert res.status_code == 200, res.text
    return res.json()


def _timeline(client: TestClient, pid: str) -> dict[str, Any]:
    return client.get(f"/api/projects/{pid}/timeline").json()


def _overlay_for(tl: dict[str, Any], clip_id: str) -> dict[str, Any]:
    return next(o for o in tl["overlays"] if o["clip_id"] == clip_id)


def _workout(ov: dict[str, Any]) -> dict[str, Any]:
    return json.loads(ov["payload_json"])["workout"]


def _make_workout_project(client: TestClient, tmp_settings: Settings) -> tuple[str, dict[str, str]]:
    root = tmp_settings.media_roots[0]
    names = ["stretch_mobility.mov", "bench_press.mov", "plate_setup.mov"]
    for n in names:
        (root / n).write_bytes(b"fake-mov")
    pid = client.post("/api/projects", json={"name": "Push Day", "archetype": "gym-workout"}).json()["id"]
    assets = client.post(f"/api/projects/{pid}/scan", json={"paths": [str(root / n) for n in names]}).json()
    by_stem = {Path(a["source_path"]).stem: a["id"] for a in assets}
    client.post(f"/api/projects/{pid}/proxies")
    job = client.post(
        f"/api/projects/{pid}/direct",
        json={"archetype": "gym-workout", "skip_stt": True, "workout_preset": "explosive_1rm"},
    ).json()
    assert job["status"] == "completed", job.get("error_message")
    return pid, by_stem


def test_phase_language_helpers_and_heuristics() -> None:
    assert is_generic_camera_stem("IMG_4821")
    assert is_generic_camera_stem("VID_20261226_101500")
    assert not is_generic_camera_stem("incline_press")
    assert sanitize_workout_exercise_stem("IMG_4821", "stretching", "pt-BR") == "Mobilidade / Alongamento"
    assert "Img" not in sanitize_workout_exercise_stem("DSC_0012", "working_set", "en")

    assert format_workout_phase_title("working_set", 3, 5, "en") == "SET 03"
    assert format_workout_phase_title("pr_set", 4, 5, "pt-BR") == "SÉRIE 04"
    assert format_workout_phase_title("working_set", 1, 1, "zh") == "第 01 组"
    assert format_workout_phase_title("stretching", 1, 1, "en") == "STRETCHING"
    assert format_workout_phase_title("warmup", 2, 3, "pt-BR") == "AQUECIMENTO 02"
    assert is_auto_generated_phase_title("SET 02")
    assert is_auto_generated_phase_title("AQUECIMENTO 01")
    assert not is_auto_generated_phase_title("DROP SET")

    stretch = classify_workout_segment_heuristic(
        index=0,
        total_segments=2,
        duration_ms=9000,
        peak_energy=5.0,
        max_session_energy=10.0,
        median_session_energy=8.0,
        source_stem="IMG_4821_stretch",
    )
    assert stretch["phase"] == "stretching"
    early = classify_workout_segment_heuristic(
        index=0,
        total_segments=4,
        duration_ms=12000,
        peak_energy=3.0,
        max_session_energy=10.0,
        median_session_energy=8.0,
        source_stem="IMG_4821",
    )
    assert early["phase"] in ("stretching", "warmup")
    assert "Img" not in early["exercise"]
    assert resolve_workout_tuning("explosive_1rm").min_set_ms < resolve_workout_tuning("isometric_slow").min_set_ms

    # Ensure word-token matching never misclassifies substring collisions like "pr" in "press"
    for normal_stem in ("bench_press", "leg_press", "overhead_press", "progressive_overload"):
        res = classify_workout_segment_heuristic(
            index=0,
            total_segments=1,
            duration_ms=10000,
            peak_energy=10.0,
            max_session_energy=10.0,
            median_session_energy=10.0,
            source_stem=normal_stem,
        )
        assert res["phase"] == "working_set", f"{normal_stem} -> {res['phase']}"
    for pr_stem in ("squat_pr_140kg", "deadlift_1rm"):
        res = classify_workout_segment_heuristic(
            index=0,
            total_segments=1,
            duration_ms=6000,
            peak_energy=10.0,
            max_session_energy=10.0,
            median_session_energy=10.0,
            source_stem=pr_stem,
        )
        assert res["phase"] == "pr_set", f"{pr_stem} -> {res['phase']}"


def test_hud_card_renders_phase_color_and_pr_badge(tmp_path: Path) -> None:
    payload = {
        "body": "x",
        "workout": {"phase": "stretching", "exercise": "Band Mobility", "weight": "", "reps": "", "rpe": ""},
    }
    ov = OverlayElement(
        revision_id="r",
        start_ms=0,
        end_ms=3000,
        title="STRETCHING",
        payload_json=json.dumps(payload),
    )
    svg_path, png_path = render_overlay_card_assets(ov, out_dir=tmp_path, canvas_width=1920, canvas_height=1080)
    assert "#22D3EE" in svg_path.read_text(encoding="utf-8")
    assert Image.open(png_path).size == (1920, 1080)

    pr_payload = {
        "workout": {"phase": "pr_set", "exercise": "Squat", "weight": "140kg", "reps": "1", "rpe": "10", "is_pr": True}
    }
    pr_ov = OverlayElement(
        revision_id="r",
        start_ms=0,
        end_ms=3000,
        title="SET 01",
        payload_json=json.dumps(pr_payload),
    )
    svg2, _ = render_overlay_card_assets(pr_ov, out_dir=tmp_path / "pr", canvas_width=1920, canvas_height=1080)
    svg_text = svg2.read_text(encoding="utf-8")
    assert "#F43F5E" in svg_text and ">PR<" in svg_text
    assert format_workout_overlay_body(pr_payload["workout"]) == "Squat · 140kg × 1 · RPE 10"


def test_workout_director_identifies_phases_skips_setup_and_numbers_sets(
    client: TestClient, tmp_settings: Settings
) -> None:
    pid, _ = _make_workout_project(client, tmp_settings)
    tl = _timeline(client, pid)
    assert tl["words"] == []  # skip_stt => zero Whisper words

    phases: dict[str, list[dict[str, Any]]] = {}
    for clip in tl["clips"]:
        ov = _overlay_for(tl, clip["id"])
        phases.setdefault(_workout(ov)["phase"], []).append({"clip": clip, "ov": ov})

    assert len(phases["stretching"]) == 2
    assert len(phases["working_set"]) == 2
    assert len(phases["setup_rest"]) == 2
    assert all(not x["clip"]["enabled"] for x in phases["setup_rest"])
    assert all(x["clip"]["enabled"] for x in phases["stretching"] + phases["working_set"])

    assert [x["ov"]["title"] for x in phases["stretching"]] == ["STRETCHING 01", "STRETCHING 02"]
    # SET numbering starts at the first real working set; stretching never inflates it
    assert [x["ov"]["title"] for x in phases["working_set"]] == ["SET 01", "SET 02"]
    assert all(x["ov"]["auto_number"] for x in phases["working_set"])
    assert "Stretch Mobility" in phases["stretching"][0]["clip"]["label"]


def test_phase_change_rename_batch_duplicate_merge_insert_and_renumber(
    client: TestClient, tmp_settings: Settings
) -> None:
    pid, by_stem = _make_workout_project(client, tmp_settings)
    tl = _timeline(client, pid)
    bench = [c for c in tl["clips"] if c["media_asset_id"] == by_stem["bench_press"]]
    assert len(bench) == 2

    # Reclassify first bench set to warm-up with custom exercise + load
    ov1 = _overlay_for(tl, bench[0]["id"])
    _edit(
        client,
        pid,
        action="update_overlay",
        overlay_id=ov1["id"],
        workout_meta={"phase": "warmup", "exercise": "Empty Bar Bench", "weight": "20kg", "reps": "10", "rpe": "4"},
    )
    tl = _timeline(client, pid)
    bench = [c for c in tl["clips"] if c["media_asset_id"] == by_stem["bench_press"]]
    titles = {c["id"]: _overlay_for(tl, c["id"])["title"] for c in bench}
    assert sorted(titles.values()) == ["SET 01", "WARM-UP"]
    warm_ov = next(o for o in tl["overlays"] if _workout(o)["exercise"] == "Empty Bar Bench")
    assert "20kg × 10" in json.loads(warm_ov["payload_json"])["body"]

    # Custom badge text disables auto-numbering for that card only
    _edit(client, pid, action="update_overlay", overlay_id=warm_ov["id"], overlay_title="FEEDER SET")
    tl = _timeline(client, pid)
    assert any(o["title"] == "FEEDER SET" and not o["auto_number"] for o in tl["overlays"])
    _edit(client, pid, action="renumber_overlays")
    tl = _timeline(client, pid)
    assert not any(o["title"] == "FEEDER SET" for o in tl["overlays"])

    # Batch: stretching + warm-up at 2x, then skip, then include again
    _edit(client, pid, action="batch_workout_phase", target_phases=["stretching", "warmup"], speed=2.0)
    tl = _timeline(client, pid)
    fast = [c for c in tl["clips"] if _workout(_overlay_for(tl, c["id"]))["phase"] in ("stretching", "warmup")]
    assert fast and all(c["speed"] == 2.0 for c in fast)
    _edit(client, pid, action="batch_workout_phase", target_phases=["stretching", "warmup"], enabled=False)
    tl = _timeline(client, pid)
    assert all(
        not c["enabled"]
        for c in tl["clips"]
        if _workout(_overlay_for(tl, c["id"]))["phase"] in ("stretching", "warmup")
    )
    _edit(client, pid, action="batch_workout_phase", target_phases=["stretching", "warmup"], enabled=True)

    # 0.5x PR replay duplicates the clip and its linked HUD card
    tl = _timeline(client, pid)
    working = next(
        c for c in tl["clips"] if _workout(_overlay_for(tl, c["id"]))["phase"] == "working_set" and c["enabled"]
    )
    before = len(tl["clips"])
    _edit(client, pid, action="duplicate_clip", clip_id=working["id"], speed=0.5)
    tl = _timeline(client, pid)
    assert len(tl["clips"]) == before + 1
    replay = next(c for c in tl["clips"] if c["speed"] == 0.5)
    assert _workout(_overlay_for(tl, replay["id"]))["is_pr"] is True

    # Merge the two adjacent stretching segments of the same file back together
    stretch = [c for c in tl["clips"] if c["media_asset_id"] == by_stem["stretch_mobility"]]
    stretch.sort(key=lambda c: c["timeline_start_ms"])
    _edit(client, pid, action="merge_clips", clip_id=stretch[0]["id"], target_clip_id=stretch[1]["id"])
    tl = _timeline(client, pid)
    assert len([c for c in tl["clips"] if c["media_asset_id"] == by_stem["stretch_mobility"]]) == 1

    # Add a missed set from an asset
    before = len(tl["clips"])
    _edit(
        client,
        pid,
        action="insert_clip",
        media_asset_id=by_stem["bench_press"],
        source_in_ms=1000,
        source_out_ms=6000,
        workout_meta={"phase": "pr_set", "exercise": "Bench Single", "weight": "100kg", "reps": "1", "rpe": "10"},
    )
    tl = _timeline(client, pid)
    assert len(tl["clips"]) == before + 1
    added = next(c for c in tl["clips"] if c["label"] == "Bench Single")
    assert _workout(_overlay_for(tl, added["id"]))["is_pr"] is True

    # Removing a clip removes its linked overlay and renumbers remaining working sets
    _edit(client, pid, action="delete_clip", clip_id=added["id"])
    tl = _timeline(client, pid)
    assert not any(o["clip_id"] == added["id"] for o in tl["overlays"])


def test_surgical_cut_toggle_preserves_slow_replay(client: TestClient, tmp_settings: Settings) -> None:
    pid, by_stem = _make_workout_project(client, tmp_settings)
    tl = _timeline(client, pid)
    working = next(
        c for c in tl["clips"] if _workout(_overlay_for(tl, c["id"]))["phase"] == "working_set" and c["enabled"]
    )
    _edit(client, pid, action="set_speed", clip_id=working["id"], speed=0.5)
    tl = _timeline(client, pid)
    cuts = [c for c in tl["cuts"] if c["reason"] == "rest_gap" and c["media_asset_id"] == by_stem["bench_press"]]
    assert cuts
    cut = cuts[0]
    _edit(client, pid, action="toggle_cut", cut_id=cut["id"], accepted=False)
    tl_mid = _timeline(client, pid)
    cut_on_new_rev = next(
        c
        for c in tl_mid["cuts"]
        if c["reason"] == "rest_gap"
        and c["media_asset_id"] == by_stem["bench_press"]
        and c["start_ms"] == cut["start_ms"]
    )
    _edit(client, pid, action="toggle_cut", cut_id=cut_on_new_rev["id"], accepted=True)
    tl = _timeline(client, pid)
    assert any(c["speed"] == 0.5 and c["media_asset_id"] == working["media_asset_id"] for c in tl["clips"])
    assert all(o["clip_id"] is None or any(c["id"] == o["clip_id"] for c in tl["clips"]) for o in tl["overlays"])


def test_project_asset_patch_thumbnail_identify_otio_and_shorts_asset(
    client: TestClient, tmp_settings: Settings
) -> None:
    pid, by_stem = _make_workout_project(client, tmp_settings)

    renamed = client.patch(f"/api/projects/{pid}", json={"name": "Leg Day", "target_resolution": "1440p60"})
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Leg Day" and renamed.json()["target_resolution"] == "1440p60"
    assert "summary_en" in renamed.json()["director_metadata"]

    role = client.patch(f"/api/projects/{pid}/assets/{by_stem['bench_press']}", json={"role": "screen"})
    assert role.status_code == 200 and role.json()["role"] == "screen"

    tl = _timeline(client, pid)
    clip = tl["clips"][0]
    thumb = client.get(f"/api/projects/{pid}/clips/{clip['id']}/thumbnail")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"

    ident = client.post(f"/api/projects/{pid}/clips/{clip['id']}/identify")
    assert ident.status_code == 200
    ident_tl = ident.json()
    new_clip_id = ident_tl["clips"][0]["id"]
    assert any(o["clip_id"] == new_clip_id for o in ident_tl["overlays"])

    otio = client.get(f"/api/projects/{pid}/otio")
    assert otio.status_code == 200
    doc = otio.json()
    assert doc["OTIO_SCHEMA"] == "Timeline.1"
    assert doc["metadata"]["videon"]["archetype"] == "gym-workout"
    names = [c["name"] for c in doc["tracks"]["children"][0]["children"]]
    assert names and not any("IMG_" in n for n in names)

    short = client.post(
        f"/api/projects/{pid}/shorts",
        json={"title": "S", "start_ms": 0, "end_ms": 5000, "media_asset_id": by_stem["stretch_mobility"]},
    ).json()
    upd = client.patch(f"/api/shorts/{short['id']}", json={"media_asset_id": by_stem["bench_press"]})
    assert json.loads(upd.json()["crop_keyframes_json"])[0]["asset_id"] == by_stem["bench_press"]

    delete = client.delete(f"/api/projects/{pid}")
    assert delete.status_code == 200
    assert not (tmp_settings.scratch_dir / "clip_thumbs" / pid).exists()
