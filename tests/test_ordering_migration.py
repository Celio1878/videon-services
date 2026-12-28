"""Alembic 0008 upgrade, non-destructive backfill, and downgrade smoke test."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import text

from alembic import command
from app.core.config import Settings, get_settings
from app.core.db import create_db_engine, init_db


def test_alembic_0008_upgrade_backfill_and_downgrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIDEON_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    db_file = tmp_path / "videon.db"
    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))

    try:
        command.upgrade(cfg, "0007_saved_folders")

        with sqlite3.connect(db_file) as conn:
            conn.execute(
                "INSERT INTO project (id, name, archetype, primary_language, target_languages_json, "
                "director_metadata_json, target_resolution, redo_stack_json, postprod_config_json, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("p1", "Demo", "gym-workout", "auto", "[]", "{}", "1080p60", "[]", "{}", "2026-01-01", "2026-01-01"),
            )
            for aid, name, ts in (
                ("a1", "/tmp/c2.mp4", "2026-01-01 00:00:01"),
                ("a2", "/tmp/c1.mp4", "2026-01-01 00:00:02"),
            ):
                conn.execute(
                    "INSERT INTO mediaasset (id, project_id, role, source_path, sha256_head, container_format, "
                    "video_codec, pix_fmt, color_transfer, rotation_deg, is_hdr, is_vfr, width, height, fps, "
                    "duration_ms, sync_offset_ms, created_at) "
                    "VALUES (?, ?, 'main', ?, 'abc', 'mp4', 'h264', 'yuv420p', 'bt709', "
                    "0, 0, 0, 1920, 1080, 60, 1000, 0, ?)",
                    (aid, "p1", name, ts),
                )
            conn.commit()

        command.upgrade(cfg, "0008_media_and_clip_ordering")
        with sqlite3.connect(db_file) as conn:
            rows = conn.execute(
                "SELECT id, order_index, recorded_at_ms FROM mediaasset ORDER BY order_index"
            ).fetchall()
            assert rows == [("a1", 0, 0), ("a2", 1, 0)]

        command.downgrade(cfg, "0007_saved_folders")
        with sqlite3.connect(db_file) as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(mediaasset)").fetchall()}
            assert "order_index" not in cols
    finally:
        get_settings.cache_clear()


def test_init_db_adds_and_backfills_ordering_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIDEON_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))
    try:
        command.upgrade(cfg, "0007_saved_folders")
        settings = Settings(data_dir=tmp_path, scratch_dir=tmp_path / "s", export_dir=tmp_path / "e")
        engine = create_db_engine(settings)
        init_db(engine)
        with engine.connect() as conn:
            cols_a = {str(r[1]) for r in conn.execute(text("PRAGMA table_info(mediaasset)")).fetchall()}
            cols_c = {str(r[1]) for r in conn.execute(text("PRAGMA table_info(timelineclip)")).fetchall()}
            assert {"order_index", "recorded_at_ms"} <= cols_a
            assert "order_index" in cols_c
    finally:
        get_settings.cache_clear()
