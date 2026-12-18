"""4 Archetype Edit Recipes, bilingual STT/captions, transcript EDL undo/redo, and 9:16 Shorts."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.stt.provider import build_initial_prompt


@pytest.mark.parametrize("archetype", ["gaming", "code-screen", "talking-head", "idea-pitch", "gym-workout"])
def test_all_5_archetypes_direct_pipeline_and_edl_undo_redo(
    client: TestClient, tmp_settings: Settings, archetype: str
) -> None:
    src = tmp_settings.media_roots[0] / f"{archetype}_1080p.mkv"
    src.write_bytes(b"fake-mkv-header")

    proj = client.post("/api/projects", json={"name": f"Proj {archetype}", "archetype": archetype}).json()
    client.post(f"/api/projects/{proj['id']}/scan", json={"paths": [str(src)]})

    res = client.post(f"/api/projects/{proj['id']}/direct", json={"archetype": archetype, "language_hint": "auto"})
    assert res.status_code == 200
    job = res.json()
    assert job["status"] == "completed"
    assert job["peak_vram_gb"] < 6.8
    assert job["result"]["metadata"]["archetype"] == archetype
    assert "WEBVTT" in job["result"]["metadata"]["subtitles"]["en"]["vtt"]

    # Inspect timeline & words
    tl = client.get(f"/api/projects/{proj['id']}/timeline").json()
    assert tl["revision"]["target_fps"] == 60
    assert len(tl["clips"]) >= 1
    assert len(tl["words"]) >= 3
    rev_initial = tl["revision"]["id"]

    # Delete a word -> new revision
    word_id = tl["words"][0]["id"]
    ed = client.post(
        f"/api/projects/{proj['id']}/timeline/edit",
        json={"action": "delete_words", "word_ids": [word_id]},
    )
    assert ed.status_code == 200
    assert ed.json()["revision_id"] != rev_initial

    # Undo & Redo
    un = client.post(f"/api/projects/{proj['id']}/timeline/undo")
    assert un.status_code == 200
    assert un.json()["revision_id"] == rev_initial

    re_ = client.post(f"/api/projects/{proj['id']}/timeline/redo")
    assert re_.status_code == 200
    assert re_.json()["revision_id"] == ed.json()["revision_id"]

    # Shorts workbench
    shorts = client.get(f"/api/projects/{proj['id']}/shorts").json()
    assert len(shorts) >= 1
    patched = client.patch(f"/api/shorts/{shorts[0]['id']}", json={"approved": True}).json()
    assert patched["approved"] is True


def test_bilingual_stt_prompt_bias() -> None:
    p = build_initial_prompt("pt-BR", ["FastAPI", "NVENC"])
    assert "português brasileiro" in p
    assert "FastAPI" in p and "NVENC" in p
