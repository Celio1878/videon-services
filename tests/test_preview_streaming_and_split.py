"""Regression tests for FileResponse proxy streaming, atomic proxies, thumbnails, and EDL rollback."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings

_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def _setup(client: TestClient, cfg: Settings, name: str = "set_01.mp4") -> tuple[str, str]:
    src = cfg.media_roots[0] / name
    src.write_bytes(_MP4)
    pid = client.post("/api/projects", json={"name": "Fix", "archetype": "gym-workout"}).json()["id"]
    aid = client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)], "roles": {str(src): "main"}}).json()[0][
        "id"
    ]
    return str(pid), str(aid)


def test_proxy_head_range_suffix_and_empty_guard(client: TestClient, tmp_settings: Settings) -> None:
    pid, aid = _setup(client, tmp_settings)
    proxy_file = Path(client.post(f"/api/projects/{pid}/proxies").json()[0]["proxy_path"])
    proxy_file.write_bytes(b"0123456789ABCDEF")

    rh = client.head(f"/api/media/{aid}/proxy")
    assert rh.status_code == 200 and rh.headers["accept-ranges"] == "bytes"
    assert "etag" in rh.headers and "max-age=" in rh.headers["cache-control"]
    assert client.get(f"/api/media/{aid}/proxy", headers={"Range": "bytes=0-3"}).content == b"0123"
    rs = client.get(f"/api/media/{aid}/proxy", headers={"Range": "bytes=-4"})
    assert rs.status_code == 206 and rs.content == b"CDEF"
    assert client.get(f"/api/media/{aid}/proxy", headers={"Range": "bytes=abc"}).status_code in (400, 416)

    proxy_file.write_bytes(b"")
    assert client.get(f"/api/media/{aid}/proxy").status_code == 404
    assert client.get(f"/api/projects/{pid}/assets").json()[0]["proxy_path"] is None


def test_proxy_skip_valid_and_single_asset_rebuild(client: TestClient, tmp_settings: Settings) -> None:
    pid, aid_a = _setup(client, tmp_settings, "a.mp4")
    src_b = tmp_settings.media_roots[0] / "b.mp4"
    src_b.write_bytes(_MP4)
    aid_b = client.post(
        f"/api/projects/{pid}/scan", json={"paths": [str(src_b)], "roles": {str(src_b): "main"}}
    ).json()[0]["id"]
    p_a = Path(next(a["proxy_path"] for a in client.post(f"/api/projects/{pid}/proxies").json() if a["id"] == aid_a))
    p_a.write_bytes(b"KEEP_EXISTING_A")

    client.post(f"/api/projects/{pid}/proxies")
    assert p_a.read_bytes() == b"KEEP_EXISTING_A"
    client.post(f"/api/projects/{pid}/proxies?asset_id={aid_b}&force=true")
    assert p_a.read_bytes() == b"KEEP_EXISTING_A"
    client.post(f"/api/projects/{pid}/proxies?asset_id={aid_a}&force=true")
    assert p_a.read_bytes() != b"KEEP_EXISTING_A"


def test_stable_asset_thumbnail_immutable_cache(client: TestClient, tmp_settings: Settings) -> None:
    pid, aid = _setup(client, tmp_settings)
    r = client.get(f"/api/projects/{pid}/assets/{aid}/thumbnail?at_ms=5250")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert "immutable" in r.headers["cache-control"]


def test_failed_split_rolls_back_and_resets_transition(client: TestClient, tmp_settings: Settings) -> None:
    pid, _ = _setup(client, tmp_settings)
    assert client.post(f"/api/projects/{pid}/direct", json={"archetype": "gym-workout"}).status_code == 200
    before = client.get(f"/api/projects/{pid}/timeline").json()
    rev_before, c0 = before["revision"]["id"], before["clips"][0]
    url = f"/api/projects/{pid}/timeline/edit"

    assert (
        client.post(
            url, json={"action": "split_clip", "clip_id": c0["id"], "split_at_ms": c0["source_in_ms"] + 50}
        ).status_code
        == 400
    )
    assert client.post(url, json={"action": "split_clip", "clip_id": c0["id"]}).status_code == 400
    after_fail = client.get(f"/api/projects/{pid}/timeline").json()
    assert after_fail["revision"]["id"] == rev_before and after_fail["clips"][0]["id"] == c0["id"]

    client.post(
        url, json={"action": "set_transition", "clip_id": c0["id"], "transition_type": "crossfade", "crossfade_ms": 300}
    )
    t_tr = client.get(f"/api/projects/{pid}/timeline").json()
    c_tr = t_tr["clips"][0]
    mid = (c_tr["source_in_ms"] + c_tr["source_out_ms"]) // 2
    assert client.post(url, json={"action": "split_clip", "clip_id": c_tr["id"], "split_at_ms": mid}).status_code == 200
    after_ok = client.get(f"/api/projects/{pid}/timeline").json()
    assert len(after_ok["clips"]) == len(t_tr["clips"]) + 1
    assert after_ok["clips"][1]["transition_type"] == "cut" and after_ok["clips"][1]["crossfade_ms"] == 0
