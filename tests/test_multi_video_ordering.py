"""Tests for natural sorting, recorded_at extraction, asset reordering, and clip_id_map."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.ordering import extract_recorded_at_ms, natural_sort_key


def _make_clip(path: Path, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"videodata")
    os.utime(path, (mtime, mtime))
    return path


def test_natural_sort_key_and_recorded_at_extraction(tmp_path: Path) -> None:
    names = ["crucifixo_10.mp4", "crucifixo_2.mp4", "crucifixo_1.mp4", "crucifixo_3.mp4"]
    assert sorted(names, key=natural_sort_key) == [
        "crucifixo_1.mp4",
        "crucifixo_2.mp4",
        "crucifixo_3.mp4",
        "crucifixo_10.mp4",
    ]
    f = _make_clip(tmp_path / "c1.mov", mtime=1_700_000_000)
    probe = {"format": {"tags": {"creation_time": "2026-12-20T15:30:00Z"}}}
    assert extract_recorded_at_ms(probe, f) == 1_797_780_600_000
    assert extract_recorded_at_ms({}, f) == 1_700_000_000_000


def test_asset_scan_order_and_reorder_endpoint(client: TestClient, tmp_path: Path) -> None:
    d = tmp_path / "gym"
    c3 = _make_clip(d / "crucifixo_3.mp4", mtime=1_700_000_300)
    c1 = _make_clip(d / "crucifixo_1.mp4", mtime=1_700_000_100)
    c10 = _make_clip(d / "crucifixo_10.mp4", mtime=1_700_001_000)
    c2 = _make_clip(d / "crucifixo_2.mp4", mtime=1_700_000_200)
    assert client.post("/api/media/roots", json={"path": str(d)}).status_code == 201
    pid = client.post("/api/projects", json={"name": "GymOrder", "archetype": "gym-workout"}).json()["id"]

    assert client.post(f"/api/projects/{pid}/scan", json={"paths": [str(c3), str(c1)]}).status_code == 200
    assert client.post(f"/api/projects/{pid}/scan", json={"paths": [str(c10), str(c2)]}).status_code == 200
    assets = client.get(f"/api/projects/{pid}/assets").json()
    assert [Path(a["source_path"]).name for a in assets] == [
        "crucifixo_3.mp4",
        "crucifixo_1.mp4",
        "crucifixo_10.mp4",
        "crucifixo_2.mp4",
    ]
    assert [a["order_index"] for a in assets] == [0, 1, 2, 3]

    sorted_name = client.patch(f"/api/projects/{pid}/assets/reorder", json={"sort_by": "name"}).json()
    assert [Path(a["source_path"]).name for a in sorted_name] == [
        "crucifixo_1.mp4",
        "crucifixo_2.mp4",
        "crucifixo_3.mp4",
        "crucifixo_10.mp4",
    ]
    rev_ids = [a["id"] for a in reversed(sorted_name)]
    custom = client.patch(f"/api/projects/{pid}/assets/reorder", json={"asset_ids": rev_ids}).json()
    assert [a["id"] for a in custom] == rev_ids
    assert [a["order_index"] for a in custom] == [0, 1, 2, 3]


def test_reorder_clip_returns_selection_map_and_sort_clips_works(client: TestClient, tmp_path: Path) -> None:
    d = tmp_path / "workout"
    f1 = _make_clip(d / "crucifixo_1.mp4", mtime=1_700_000_100)
    f2 = _make_clip(d / "crucifixo_2.mp4", mtime=1_700_000_200)
    f3 = _make_clip(d / "crucifixo_3.mp4", mtime=1_700_000_300)
    assert client.post("/api/media/roots", json={"path": str(d)}).status_code == 201
    pid = client.post("/api/projects", json={"name": "PeitoTest", "archetype": "gym-workout"}).json()["id"]
    assert client.post(f"/api/projects/{pid}/scan", json={"paths": [str(f2), str(f3), str(f1)]}).status_code == 200
    res_dir = client.post(f"/api/projects/{pid}/direct", json={"archetype": "gym-workout", "skip_stt": True})
    assert res_dir.status_code == 200

    clips = client.get(f"/api/projects/{pid}/timeline").json()["clips"]
    target_id = clips[1]["id"]
    r_edit = client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={"action": "reorder_clip", "clip_id": target_id, "direction": "left"},
    ).json()
    mapped = r_edit["clip_id_map"][target_id]
    assert r_edit["selected_clip_id"] == mapped
    assert client.get(f"/api/projects/{pid}/timeline").json()["clips"][0]["id"] == mapped

    r_sort = client.post(f"/api/projects/{pid}/timeline/edit", json={"action": "sort_clips", "sort_by": "source_name"})
    assert r_sort.status_code == 200
    otio = client.get(f"/api/projects/{pid}/otio").json()
    otio_urls = [Path(c["media_reference"]["target_url"]).name for c in otio["tracks"]["children"][0]["children"]]
    assert otio_urls == sorted(otio_urls, key=natural_sort_key)
