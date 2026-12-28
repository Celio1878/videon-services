"""Tests for local computer media explorer, deep search, SavedFolder persistence, thumbnails & --lan lockdown."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ingest import explorer as media_explorer
from app.main import create_app


def _make_file(path: Path, size: int = 128, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_saved_media_folders_crud_and_scan_authorization(client: TestClient, tmp_path: Path) -> None:
    ext_dir = tmp_path / "external_gym_clips"
    clip = _make_file(ext_dir / "squat_day.mp4", size=512)
    pid = client.post("/api/projects", json={"name": "Gym", "archetype": "gym-workout"}).json()["id"]

    # Un-authorized direct scan MUST remain 403
    r_denied = client.post(f"/api/projects/{pid}/scan", json={"paths": [str(clip)]})
    assert r_denied.status_code == 403

    # Pin folder into SQLite SavedFolder
    r_add = client.post("/api/media/roots", json={"path": str(ext_dir), "label": "Gym Clips"})
    assert r_add.status_code == 201
    folder_id = r_add.json()["id"]
    assert r_add.json()["label"] == "Gym Clips"

    # Quick places include the saved folder
    places = client.get("/api/media/places").json()["places"]
    assert any(p["kind"] == "saved" and p["folder_id"] == folder_id for p in places)

    # Scan now succeeds
    r_scan = client.post(f"/api/projects/{pid}/scan", json={"paths": [str(clip)]})
    assert r_scan.status_code == 200
    assert len(r_scan.json()) == 1

    # Unpin removes authorization again
    r_del = client.delete(f"/api/media/roots/{folder_id}")
    assert r_del.status_code == 200
    r_denied_again = client.post(f"/api/projects/{pid}/scan", json={"paths": [str(clip)]})
    assert r_denied_again.status_code == 403


def test_explore_sorting_filtering_and_forbidden_paths(client: TestClient, tmp_path: Path) -> None:
    folder = tmp_path / "browse_test"
    _make_file(folder / "zeta.mp4", size=100, mtime=1_700_000_200)
    _make_file(folder / "alpha.mov", size=500, mtime=1_700_000_100)
    _make_file(folder / "beat.mp3", size=300, mtime=1_700_000_300)
    _make_file(folder / "notes.txt", size=50)
    _make_file(folder / "node_modules" / "hidden.mp4", size=100)
    _make_file(folder / ".hidden_dir" / "secret.mp4", size=100)
    (folder / "sub_clips").mkdir()

    # Default sort=name (natural), kind=all
    res = client.get("/api/media/explore", params={"path": str(folder)}).json()
    assert [f["name"] for f in res["files"]] == ["alpha.mov", "beat.mp3", "zeta.mp4"]
    assert [d["name"] for d in res["subdirectories"]] == ["sub_clips"]
    assert res["breadcrumbs"]

    # Explicit sort=newest and sort=oldest
    res_new = client.get("/api/media/explore", params={"path": str(folder), "sort": "newest"}).json()
    assert [f["name"] for f in res_new["files"]] == ["beat.mp3", "zeta.mp4", "alpha.mov"]
    res_old = client.get("/api/media/explore", params={"path": str(folder), "sort": "oldest"}).json()
    assert [f["name"] for f in res_old["files"]] == ["alpha.mov", "zeta.mp4", "beat.mp3"]

    # Sort by name, filter video
    res_vid = client.get(
        "/api/media/explore", params={"path": str(folder), "sort": "name", "media_kind": "video"}
    ).json()
    assert [f["name"] for f in res_vid["files"]] == ["alpha.mov", "zeta.mp4"]

    # Sort by size
    res_sz = client.get("/api/media/explore", params={"path": str(folder), "sort": "size"}).json()
    assert [f["name"] for f in res_sz["files"]] == ["alpha.mov", "beat.mp3", "zeta.mp4"]

    # Forbidden system paths and traversal rejected
    assert client.get("/api/media/explore", params={"path": "/etc"}).status_code == 403
    assert client.get("/api/media/explore", params={"path": str(folder / ".." / "etc")}).status_code == 403


def test_deep_search_pruning_multitoken_and_truncation(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "pc_drive"
    _make_file(root / "gym" / "2026" / "squat_pr_day.mov", size=200)
    _make_file(root / "gym" / "bench_press.mp4", size=200)
    _make_file(root / "node_modules" / "squat_fake.mp4", size=200)
    _make_file(root / ".git" / "squat_git.mp4", size=200)

    # Multi-token search inside folder
    res = client.get("/api/media/search", params={"scope": "folder", "path": str(root), "q": "gym squat"}).json()
    assert [f["name"] for f in res["files"]] == ["squat_pr_day.mov"]
    assert res["truncated"] is False

    # Computer scope uses extra_computer_roots via sync helper directly for truncation test
    for i in range(5):
        _make_file(root / "bulk" / f"clip_{i}.mp4", size=100)
    trunc = media_explorer._search_media_sync(
        query="clip_",
        scope="computer",
        search_roots=[root],
        effective_roots=[],
        scratch_dir=tmp_path / "scratch",
        media_kind="video",
        sort_by="newest",
        max_depth=6,
        max_results=3,
        timeout_sec=4.0,
    )
    assert len(trunc["files"]) == 3
    assert trunc["truncated"] is True


def test_preview_thumbnail_caching_and_guards(client: TestClient, tmp_path: Path, tmp_settings: Settings) -> None:
    vid = _make_file(tmp_path / "sample.mp4", size=256)
    aud = _make_file(tmp_path / "track.mp3", size=256)
    txt = _make_file(tmp_path / "readme.txt", size=32)

    r_vid = client.get("/api/media/preview-thumb", params={"path": str(vid)})
    assert r_vid.status_code == 200
    assert r_vid.headers["content-type"] == "image/jpeg"
    assert len(r_vid.content) > 100

    r_aud = client.get("/api/media/preview-thumb", params={"path": str(aud)})
    assert r_aud.status_code == 200
    assert r_aud.headers["content-type"] == "image/jpeg"

    # Cached files exist in scratch/browse_thumbs
    cache_files = list((tmp_settings.scratch_dir / "browse_thumbs").glob("*.jpg"))
    assert len(cache_files) == 2

    # Non-media and system paths rejected
    assert client.get("/api/media/preview-thumb", params={"path": str(txt)}).status_code == 403
    assert client.get("/api/media/preview-thumb", params={"path": "/etc/passwd"}).status_code == 403


def test_native_picker_auto_authorizes_media_and_exports(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media_dir = tmp_path / "picked_videos"
    picked_file = _make_file(media_dir / "deadlift.mov", size=400)
    export_dir = tmp_path / "picked_exports"
    export_dir.mkdir()

    async def _fake_dialog(mode: str, initial_dir: str | None = None) -> dict[str, Any]:
        _ = initial_dir
        if mode == "files":
            return {"available": True, "cancelled": False, "paths": [str(picked_file)], "backend": "zenity"}
        return {"available": True, "cancelled": False, "paths": [str(export_dir)], "backend": "zenity"}

    monkeypatch.setattr(media_explorer, "pick_native_dialog", _fake_dialog)

    # Pick files -> auto-authorizes parent dir
    r_pick = client.post("/api/media/pick-native", json={"mode": "files", "auto_authorize": True})
    assert r_pick.status_code == 200
    body = r_pick.json()
    assert len(body["files"]) == 1
    assert str(media_dir.resolve()) in body["authorized_roots"]

    # Picked file can be scanned immediately
    pid = client.post("/api/projects", json={"name": "Picked", "archetype": "gym-workout"}).json()["id"]
    assert client.post(f"/api/projects/{pid}/scan", json={"paths": [str(picked_file)]}).status_code == 200

    # Pick export folder -> auto-authorizes export dir
    r_exp = client.post("/api/exports/pick-native", json={"mode": "folder", "auto_authorize": True})
    assert r_exp.status_code == 200
    assert r_exp.json()["folder_path"] == str(export_dir.resolve())
    b_exp = client.get("/api/exports/directories", params={"parent": str(export_dir)})
    assert b_exp.status_code == 200
    assert b_exp.json()["is_authorized"] is True


def test_export_directory_explore_and_pinning(client: TestClient, tmp_path: Path) -> None:
    outside = tmp_path / "custom_out"
    outside.mkdir()

    # Default explore=false MUST return 403
    assert client.get("/api/exports/directories", params={"parent": str(outside)}).status_code == 403

    # explore=true lets localhost inspect and marks is_authorized=False
    r_ex = client.get("/api/exports/directories", params={"parent": str(outside), "explore": "true"})
    assert r_ex.status_code == 200
    assert r_ex.json()["is_authorized"] is False

    # Pinning authorizes it
    r_pin = client.post("/api/exports/roots", json={"path": str(outside), "label": "Custom Out"})
    assert r_pin.status_code == 201
    r_ok = client.get("/api/exports/directories", params={"parent": str(outside)})
    assert r_ok.status_code == 200
    assert r_ok.json()["is_authorized"] is True


def test_lan_mode_locks_down_computer_explorer_and_picker(tmp_path: Path) -> None:
    rec = tmp_path / "rec"
    rec.mkdir()
    outside = tmp_path / "outside"
    _make_file(outside / "private.mp4", size=100)
    settings = Settings(
        data_dir=tmp_path / "data",
        media_roots=[rec],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
        lan_mode=True,
        lan_hmac_secret="test-secret-key-for-lan-lockdown-1234",
        db_url=f"sqlite:///{tmp_path / 'lan.db'}",
    )
    app = create_app(settings=settings)
    with TestClient(app) as tc:
        code = tc.post("/api/pairing/start").json()["pairing_code"]
        token = tc.post("/api/pairing/complete", json={"pairing_code": code, "device_name": "Pad"}).json()[
            "device_token"
        ]
        hdr = {"X-VideOn-Device": token}
        assert tc.get("/api/media/explore", params={"path": str(outside)}, headers=hdr).status_code == 403
        assert tc.get("/api/media/search", params={"scope": "computer", "q": ""}, headers=hdr).status_code == 403
        assert tc.post("/api/media/roots", json={"path": str(outside)}, headers=hdr).status_code == 403
        assert tc.post("/api/media/pick-native", json={"mode": "files"}, headers=hdr).status_code == 403
        assert tc.post("/api/exports/roots", json={"path": str(outside)}, headers=hdr).status_code == 403
        assert tc.post("/api/exports/pick-native", json={"mode": "folder"}, headers=hdr).status_code == 403
        assert (
            tc.get("/api/media/preview-thumb", params={"path": str(outside / "private.mp4")}, headers=hdr).status_code
            == 403
        )
