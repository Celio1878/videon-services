"""Tests for atomic reorder_clips, disabled-clip order stability, undo, and NLE export order."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient


def _make_clip(path: Path, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"videodata")
    os.utime(path, (mtime, mtime))
    return path


def _setup_project(client: TestClient, tmp_path: Path) -> tuple[str, list[dict[str, object]], dict[str, str]]:
    d = tmp_path / "export_order"
    files = [_make_clip(d / f"crucifixo_{i}.mp4", 1_700_000_000 + i * 100) for i in (1, 2, 3)]
    assert client.post("/api/media/roots", json={"path": str(d)}).status_code == 201
    pid = str(client.post("/api/projects", json={"name": "ExportOrder", "archetype": "gym-workout"}).json()["id"])
    assert client.post(f"/api/projects/{pid}/scan", json={"paths": [str(f) for f in files]}).status_code == 200
    assert client.post(f"/api/projects/{pid}/direct", json={"archetype": "gym-workout", "skip_stt": True}).is_success
    clips: list[dict[str, object]] = client.get(f"/api/projects/{pid}/timeline").json()["clips"]
    assets = {a["id"]: Path(a["source_path"]).name for a in client.get(f"/api/projects/{pid}/assets").json()}
    return pid, clips, assets


def test_atomic_reorder_clips_disabled_stability_and_undo(client: TestClient, tmp_path: Path) -> None:
    pid, clips, assets = _setup_project(client, tmp_path)
    original_names = [assets[str(c["media_asset_id"])] for c in clips]
    reversed_ids = [str(c["id"]) for c in reversed(clips)]

    r_re = client.post(f"/api/projects/{pid}/timeline/edit", json={"action": "reorder_clips", "clip_ids": reversed_ids})
    assert r_re.status_code == 200
    re_clips = client.get(f"/api/projects/{pid}/timeline").json()["clips"]
    assert [c["order_index"] for c in re_clips] == list(range(len(re_clips)))
    assert [assets[c["media_asset_id"]] for c in re_clips] == list(reversed(original_names))

    mid_id = re_clips[1]["id"]
    r_skip = client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={"action": "toggle_clip", "clip_id": mid_id, "enabled": False},
    )
    assert r_skip.status_code == 200
    after_skip = client.get(f"/api/projects/{pid}/timeline").json()["clips"]
    assert [assets[c["media_asset_id"]] for c in after_skip] == list(reversed(original_names))
    assert [c["order_index"] for c in after_skip] == list(range(len(after_skip)))

    assert client.post(f"/api/projects/{pid}/timeline/undo").status_code == 200
    assert client.post(f"/api/projects/{pid}/timeline/undo").status_code == 200
    undone = client.get(f"/api/projects/{pid}/timeline").json()["clips"]
    assert [assets[c["media_asset_id"]] for c in undone] == original_names


def test_export_otio_fcpxml_mlt_preserve_reordered_sequence(client: TestClient, tmp_path: Path) -> None:
    pid, clips, assets = _setup_project(client, tmp_path)
    desired_ids = [str(c["id"]) for c in reversed(clips)]
    r_re = client.post(f"/api/projects/{pid}/timeline/edit", json={"action": "reorder_clips", "clip_ids": desired_ids})
    assert r_re.status_code == 200
    expected_names = [assets[str(c["media_asset_id"])] for c in reversed(clips)]

    exp = client.post(
        f"/api/projects/{pid}/export",
        json={
            "preset": "1080p60",
            "include_shorts": False,
            "export_otio": True,
            "export_fcpxml": True,
            "export_mlt": True,
        },
    )
    assert exp.status_code == 200
    delivery_dir = Path(exp.json()["result"]["delivery_dir"])

    otio_doc = json.loads((delivery_dir / "project.otio").read_text(encoding="utf-8"))
    otio_names = [Path(c["media_reference"]["target_url"]).name for c in otio_doc["tracks"]["children"][0]["children"]]
    assert otio_names == expected_names

    fcp_root = ET.fromstring((delivery_dir / "project.fcpxml").read_text(encoding="utf-8"))
    res_map = {el.attrib["id"]: el.attrib["name"] for el in fcp_root.findall("./resources/asset")}
    fcp_names = [res_map[el.attrib["ref"]] for el in fcp_root.findall(".//spine/asset-clip")]
    assert fcp_names == expected_names

    mlt_root = ET.fromstring((delivery_dir / "project.mlt").read_text(encoding="utf-8"))
    prod_map = {
        p.attrib["id"]: Path(p.findtext("property[@name='resource']") or "").name
        for p in mlt_root.findall("./producer")
    }
    mlt_names = [prod_map[e.attrib["producer"]] for e in mlt_root.findall("./playlist/entry")]
    assert mlt_names == expected_names
