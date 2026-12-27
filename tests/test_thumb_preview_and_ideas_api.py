"""API tests for multi-clip candidates, AI copy ideas, batch translation & fast WebP preview."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.core.config import Settings
from app.models.schema import RenderJob


def test_thumbnail_ideas_translate_preview_and_multiclip_candidates(
    client: TestClient,
    tmp_settings: Settings,
) -> None:
    c1 = tmp_settings.media_roots[0] / "supino_reto.mov"
    c2 = tmp_settings.media_roots[0] / "agachamento.mov"
    c1.write_bytes(b"mov1")
    c2.write_bytes(b"mov2")
    proj = client.post(
        "/api/projects",
        json={"name": "TreinoPerna", "archetype": "gym-workout", "primary_language": "pt-BR"},
    ).json()
    pid = proj["id"]
    scanned = client.post(f"/api/projects/{pid}/scan", json={"paths": [str(c1), str(c2)]}).json()
    a1_id = scanned[0]["id"]

    cand = client.get(f"/api/projects/{pid}/thumbnail/candidates?asset_id=all")
    assert cand.status_code == 200 and "candidates" in cand.json()
    assert client.get(f"/api/projects/{pid}/thumbnail/candidates?asset_id={a1_id}").status_code == 200

    ideas = client.post(
        f"/api/projects/{pid}/thumbnail/ideas",
        json={"language": "auto", "platform": "youtube", "count": 4},
    )
    assert ideas.status_code == 200
    assert ideas.json()["resolved_language"] == "pt-BR"
    assert len(ideas.json()["ideas"]) == 4

    tr = client.post(
        f"/api/projects/{pid}/thumbnail/translate-copy",
        json={
            "source_language": "pt-BR",
            "target_languages": ["en", "es"],
            "headline": "Treino Intenso",
            "subheadline": "Sem pausas",
            "badge": "TREINO",
        },
    )
    assert tr.status_code == 200
    assert set(tr.json()["translations"].keys()) == {"en", "es"}

    with Session(client.app.state.engine) as session:  # type: ignore[attr-defined]
        jobs_before = len(list(session.exec(select(RenderJob).where(RenderJob.project_id == pid)).all()))
    prev = client.post(
        f"/api/projects/{pid}/thumbnail/preview",
        json={
            "platform": "shorts_reels",
            "style": "magazine_cover",
            "headline": "Série Máxima",
            "language": "auto",
            "text_position": "center",
            "text_align": "center",
            "scrim_strength": 1.3,
        },
    )
    assert prev.status_code == 200
    assert prev.headers["content-type"].startswith("image/webp")
    assert prev.headers["x-resolved-language"] == "pt-BR"
    with Session(client.app.state.engine) as session:  # type: ignore[attr-defined]
        jobs_after = len(list(session.exec(select(RenderJob).where(RenderJob.project_id == pid)).all()))
    assert jobs_after == jobs_before
