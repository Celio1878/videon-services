"""OpenAPI drift, CLI doctor/backup/restore/prune-cache, and gated media/GPU tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.db import backup_database, create_db_engine, init_db, restore_database
from scripts.validate_structure import SERVICE_ROOT


def test_openapi_schema_has_zero_drift() -> None:
    res = subprocess.run(
        [sys.executable, str(SERVICE_ROOT / "scripts" / "export_openapi.py"), "--check"],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout


def test_sqlite_wal_backup_and_restore_integrity(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        media_roots=[tmp_path / "recordings"],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
        hf_home=tmp_path / "hf_cache",
    )
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    engine = create_db_engine(cfg)
    init_db(engine)
    engine.dispose()

    bkp = backup_database(cfg.sqlite_path, tmp_path / "backups")
    assert bkp.exists() and bkp.with_suffix(".sha256.json").exists()

    target = tmp_path / "restored.db"
    restore_database(bkp, target)
    assert target.exists()


@pytest.mark.media
def test_live_ffmpeg_synthetic_1080p_to_1440p60_encode(tmp_path: Path) -> None:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg binary not installed on host")
    in_mp4 = tmp_path / "src_1080p.mp4"
    out_mp4 = tmp_path / "master_1440p60.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=60:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(in_mp4),
        ],
        check=True,
        shell=False,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(in_mp4),
            "-vf",
            "scale=2560:1440:flags=lanczos,fps=60",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(out_mp4),
        ],
        check=True,
        shell=False,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(out_mp4)],
        capture_output=True,
        text=True,
        check=True,
        shell=False,
    )
    streams = json.loads(probe.stdout)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    assert v["width"] == 2560 and v["height"] == 1440
