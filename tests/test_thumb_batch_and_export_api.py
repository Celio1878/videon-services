"""API tests for backdrop reuse, multi-language batch regen, set-primary & export preservation."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.extras import thumbnails as thumb_mod


def test_backdrop_reuse_multilang_batch_set_primary_and_export_preserves_custom(
    client: TestClient,
    tmp_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diff_calls = 0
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
                "available": False,
                "cuda_ready": False,
                "cached": False,
                "license": "Apache-2.0",
                "label": "flux",
                "vram_gb": 6.2,
            },
        },
    )

    def _spy_diff(**kw: object) -> Image.Image:
        nonlocal diff_calls
        diff_calls += 1
        return Image.new("RGB", (int(kw["width"]), int(kw["height"])), (120, 20, 40))  # type: ignore[arg-type]

    monkeypatch.setattr(thumb_mod, "_run_diffusers_thumbnail_sync", _spy_diff)

    src = tmp_settings.media_roots[0] / "demo_pt.mov"
    src.write_bytes(b"mov")
    proj = client.post(
        "/api/projects", json={"name": "EstudioPT", "archetype": "code-screen", "primary_language": "pt-BR"}
    ).json()
    pid = proj["id"]
    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{pid}/direct", json={"archetype": "code-screen"})

    bd = client.post(
        f"/api/projects/{pid}/thumbnail/backdrop",
        json={"backend": "sana_sprint", "prompt": "dark studio", "orientation": "landscape"},
    )
    assert bd.status_code == 200 and diff_calls == 1
    bd_id = bd.json()["backdrop_id"]
    assert client.get(f"/api/projects/{pid}/thumbnail/backdrops/{bd_id}").status_code == 200
    assert client.get(f"/api/projects/{pid}/thumbnail/backdrops/..%2Fbad").status_code in (403, 404)

    reg = client.post(
        f"/api/projects/{pid}/thumbnail/regenerate",
        json={
            "platform": "youtube",
            "style": "youtube_bold_impact",
            "format": "png",
            "language": "pt-BR",
            "languages": ["pt-BR", "en"],
            "backdrop_id": bd_id,
            "headline": "Meu Título",
            "subheadline": "Subtítulo",
        },
    )
    assert reg.status_code == 200 and diff_calls == 1
    names = {Path(it["relpath"]).name for it in reg.json()["items"]}
    assert "thumb_youtube_youtube_bold_impact_pt-BR.png" in names
    assert "thumb_youtube_youtube_bold_impact_en.png" in names

    sp = client.post(f"/api/projects/{pid}/thumbnails/thumb_youtube_youtube_bold_impact_en.png/set-primary")
    assert sp.status_code == 200
    prim_path = tmp_settings.export_dir / pid / "thumbnails" / "thumb_primary.png"
    before_bytes = prim_path.read_bytes()
    exp = client.post(f"/api/projects/{pid}/export", json={"preset": "1080p60", "include_shorts": False})
    assert exp.status_code == 200
    assert prim_path.read_bytes() == before_bytes
