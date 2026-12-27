"""Custom primary markers, manifest hashing, and job finalization for thumbnails."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Request
from sqlmodel import Session

from app.api.thumbnail_ctx import ThumbProjectCtx, load_thumbnail_project_context, resolve_asset_for_thumb
from app.models.schema import RenderJob

CUSTOM_PRIMARY_MARKER = ".custom_primary.json"


def has_custom_primary(delivery_dir: Path) -> bool:
    return (delivery_dir / "thumbnails" / CUSTOM_PRIMARY_MARKER).is_file()


def mark_custom_primary(delivery_dir: Path, source_name: str, language: str) -> None:
    thumbs_dir = delivery_dir / "thumbnails"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    payload = {"source": source_name, "language": language, "updated_at": datetime.now(tz=UTC).isoformat()}
    (thumbs_dir / CUSTOM_PRIMARY_MARKER).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def update_manifest_files(delivery_dir: Path, updated_files: list[Path]) -> None:
    manifest_path = delivery_dir / "manifest.sha256.json"
    data: dict[str, Any] = {"artifacts": {}}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("artifacts"), dict):
                data = loaded
        except Exception:  # noqa: BLE001
            pass
    for fp in updated_files:
        if not fp.is_file():
            continue
        h = hashlib.sha256()
        with fp.open("rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        rel = fp.relative_to(delivery_dir).as_posix()
        data["artifacts"][rel] = {"sha256": h.hexdigest(), "size_bytes": fp.stat().st_size}
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


async def finalize_thumb_job(
    request: Request,
    job_id: str,
    project_id: str,
    status: str,
    stage: str,
    progress: float,
    *,
    result: dict[str, Any] | None = None,
    error_message: str | None = None,
) -> None:
    with Session(request.app.state.engine) as session:
        jrow = session.get(RenderJob, job_id)
        if jrow is not None:
            jrow.status, jrow.current_stage = status, stage
            jrow.progress_pct, jrow.updated_at = progress, datetime.now(tz=UTC)
            if result is not None:
                jrow.result_json = json.dumps(result)
            if error_message is not None:
                jrow.error_message = error_message
            session.add(jrow)
            session.commit()
    ev: dict[str, Any] = {
        "job_id": job_id,
        "project_id": project_id,
        "job_type": "thumbnail",
        "stage": stage,
        "phase": "completed",
        "progress_pct": progress,
        "status": status,
    }
    if error_message is not None:
        ev["error"] = error_message
    await request.app.state.job_bus.publish(ev)


__all__ = [
    "CUSTOM_PRIMARY_MARKER",
    "ThumbProjectCtx",
    "finalize_thumb_job",
    "has_custom_primary",
    "load_thumbnail_project_context",
    "mark_custom_primary",
    "resolve_asset_for_thumb",
    "update_manifest_files",
]
