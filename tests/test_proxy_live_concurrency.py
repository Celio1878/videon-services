"""Live Uvicorn TCP concurrency test: 20 rapid Range-abort + split/cut_range + re-read cycles."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from app.core.config import Settings
from app.main import create_app
from tests.fakes import (
    create_fake_llm_provider,
    create_fake_media_runner,
    create_fake_stt_provider,
    create_fake_vision_analyzer,
)

_PROXY_SIZE = 6 * 1024 * 1024
_MAX_OPEN_CHUNK = 4 * 1024 * 1024


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _seed_project(base_url: str, cfg: Settings) -> tuple[str, str, str]:
    src = cfg.media_roots[0] / "workout_long.mp4"
    src.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    with httpx.Client(base_url=base_url, timeout=10.0, trust_env=False) as client:
        pid = client.post("/api/projects", json={"name": "Live", "archetype": "gym-workout"}).json()["id"]
        scan_body = {"paths": [str(src)], "roles": {str(src): "main"}}
        aid = client.post(f"/api/projects/{pid}/scan", json=scan_body).json()[0]["id"]
        proxy_path = Path(client.post(f"/api/projects/{pid}/proxies").json()[0]["proxy_path"])
        proxy_path.write_bytes(b"V" * _PROXY_SIZE)
        assert client.post(f"/api/projects/{pid}/direct", json={"archetype": "gym-workout"}).status_code == 200
        clip_id = client.get(f"/api/projects/{pid}/timeline").json()["clips"][0]["id"]
    return str(pid), str(aid), str(clip_id)


async def _run_abort_and_edit_cycles(base_url: str, pid: str, aid: str, clip_id: str) -> None:
    proxy_url = f"/api/media/{aid}/proxy"
    edit_url = f"/api/projects/{pid}/timeline/edit"
    current_clip_id = clip_id

    async with httpx.AsyncClient(base_url=base_url, timeout=2.0, trust_env=False) as client:
        for i in range(20):
            offset = (i * 128 * 1024) % (_PROXY_SIZE - 512 * 1024)
            expected_end = min(_PROXY_SIZE - 1, offset + _MAX_OPEN_CHUNK - 1)
            t0 = time.monotonic()

            async with client.stream("GET", proxy_url, headers={"Range": f"bytes={offset}-"}) as stream:
                assert stream.status_code == 206
                assert stream.headers["cache-control"] == "private, no-cache"
                assert stream.headers["x-content-type-options"] == "nosniff"
                assert stream.headers["content-range"] == f"bytes {offset}-{expected_end}/{_PROXY_SIZE}"
                chunk_iter = stream.aiter_bytes(chunk_size=16 * 1024)
                first = await anext(chunk_iter)
                assert len(first) > 0

            # Concurrently fire an EDL edit and immediate post-abort Range re-read.
            tl = (await client.get(f"/api/projects/{pid}/timeline")).json()
            target = next((c for c in tl["clips"] if c["id"] == current_clip_id), tl["clips"][0])
            span = target["source_out_ms"] - target["source_in_ms"]
            edit_payload: dict[str, object] | None = None
            if span >= 1200:
                if i % 2 == 0:
                    mid = target["source_in_ms"] + span // 2
                    edit_payload = {"action": "split_clip", "clip_id": target["id"], "split_at_ms": mid}
                else:
                    cs = target["source_in_ms"] + span // 3
                    ce = target["source_in_ms"] + (2 * span) // 3
                    edit_payload = {
                        "action": "cut_range",
                        "clip_id": target["id"],
                        "cut_start_ms": cs,
                        "cut_end_ms": ce,
                    }

            if edit_payload is not None:
                edit_res, reread = await asyncio.gather(
                    client.post(edit_url, json=edit_payload),
                    client.get(proxy_url, headers={"Range": f"bytes={offset}-"}),
                )
                assert edit_res.status_code == 200
                new_tl = (await client.get(f"/api/projects/{pid}/timeline")).json()
                current_clip_id = max(new_tl["clips"], key=lambda c: c["source_out_ms"] - c["source_in_ms"])["id"]
            else:
                reread = await client.get(proxy_url, headers={"Range": f"bytes={offset}-"})

            assert reread.status_code == 206
            assert reread.headers["content-range"] == f"bytes {offset}-{expected_end}/{_PROXY_SIZE}"
            assert time.monotonic() - t0 < 2.0


def test_live_uvicorn_range_abort_and_concurrent_split(tmp_settings: Settings) -> None:
    port = _free_port()
    app = create_app(
        tmp_settings,
        media_runner=create_fake_media_runner(),
        stt_provider=create_fake_stt_provider(),
        vision_analyzer=create_fake_vision_analyzer(),
        llm_provider=create_fake_llm_provider(),
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        pid, aid, clip_id = _seed_project(base_url, tmp_settings)
        asyncio.run(_run_abort_and_edit_cycles(base_url, pid, aid, clip_id))
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
