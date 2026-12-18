"""SQLite WAL engine, integrity checks, and crash-safe online backup/restore."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from sqlmodel import SQLModel, create_engine

from app.core.config import Settings


def ensure_secure_dirs(settings: Settings) -> None:
    """Ensure local data, scratch, export, and recording directories exist with restrictive permissions."""
    for d in (settings.data_dir, settings.scratch_dir, settings.export_dir):
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except OSError:
            pass
    for root in settings.media_roots:
        if not root.exists():
            try:
                root.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass


def create_db_engine(settings: Settings) -> Engine:
    """Create SQLAlchemy engine with SQLite WAL, foreign keys, and busy timeout pragmas."""
    url = settings.database_url
    connect_args: dict[str, Any] = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, echo=False)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create tables if not already migrated."""
    from app.models import schema as _schema  # noqa: F401

    SQLModel.metadata.create_all(engine)


def check_db_integrity(engine: Engine) -> tuple[bool, str]:
    """Run SQLite PRAGMA integrity_check and return status + detail."""
    try:
        with engine.connect() as conn:
            res = conn.execute(text("PRAGMA integrity_check")).scalar()
            ok = str(res).lower() == "ok"
            return ok, str(res)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def backup_database(db_path: Path, dest_dir: Path) -> Path:
    """Create an online SQLite backup, verify PRAGMA integrity_check, and write SHA-256 manifest."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_path = dest_dir / f"videon_backup_{ts}.db"

    with sqlite3.connect(db_path) as src, sqlite3.connect(backup_path) as dst:
        src.backup(dst)
        check = dst.execute("PRAGMA integrity_check").fetchone()
        if not check or str(check[0]).lower() != "ok":
            raise RuntimeError(f"Backup integrity check failed: {check}")

    digest = _sha256_file(backup_path)
    manifest = {
        "file": backup_path.name,
        "sha256": digest,
        "created_at": ts,
        "integrity_check": "ok",
    }
    manifest_path = backup_path.with_suffix(".sha256.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return backup_path


def restore_database(backup_path: Path, target_db_path: Path) -> None:
    """Verify SHA-256 manifest (when present) and integrity_check before restoring SQLite DB."""
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup not found: {backup_path}")
    manifest_path = backup_path.with_suffix(".sha256.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("sha256")
        actual = _sha256_file(backup_path)
        if expected != actual:
            raise ValueError("Backup SHA-256 checksum mismatch")

    with sqlite3.connect(backup_path) as src:
        check = src.execute("PRAGMA integrity_check").fetchone()
        if not check or str(check[0]).lower() != "ok":
            raise ValueError(f"Corrupted backup database: {check}")
        target_db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(target_db_path) as dst:
            src.backup(dst)
