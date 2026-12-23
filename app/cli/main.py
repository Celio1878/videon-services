"""VideOn CLI entry point."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import httpx
import typer
import uvicorn
from sqlmodel import Session

from app.core.config import get_settings
from app.core.db import backup_database, check_db_integrity, create_db_engine, ensure_secure_dirs, restore_database
from app.extras.thumbnails import detect_thumbnail_backends, download_thumbnail_model
from app.ingest.proxy import ScratchCacheManager
from app.ingest.runner import SubprocessFFmpegRunner
from app.main import create_app
from app.tts.models import check_models_status, download_piper_models
from app.tts.providers import probe_tts_language_readiness

cli = typer.Typer(name="videon", help="VideOn Local-First AI Video Editing & Post-Production Studio CLI.")


@cli.command()
def doctor(json_out: bool = typer.Option(False, "--json", help="Emit JSON diagnostics.")) -> None:
    """Verify local FFmpeg/NVENC, Ollama /api/tags, SQLite WAL, and scratch disk readiness."""
    cfg = get_settings()
    ensure_secure_dirs(cfg)
    caps = SubprocessFFmpegRunner().capabilities()
    ollama_models: list[str] = []
    ollama_ok = False
    try:
        r = httpx.get(f"{cfg.ollama_base_url}/api/tags", timeout=3.0)
        if r.status_code == 200:
            ollama_models = [str(m.get("name", "")) for m in r.json().get("models", [])]
            ollama_ok = True
    except Exception:  # noqa: BLE001
        pass

    engine = create_db_engine(cfg)
    db_ok, db_detail = check_db_integrity(engine)
    disk_free_gb = round(shutil.disk_usage(cfg.scratch_dir).free / (1024**3), 2)
    report = {
        "service": "videon-services",
        "sqlite": {"ok": db_ok, "detail": db_detail},
        "ffmpeg": {
            "available": caps.ffmpeg_available,
            "ffprobe": caps.ffprobe_available,
            "h264_nvenc": caps.h264_nvenc,
            "hevc_nvenc": caps.hevc_nvenc,
            "dnxhr": caps.dnxhr,
            "has_hdr_tonemap": caps.has_hdr_tonemap,
            "has_vidstab": caps.has_vidstab,
            "nvenc_detail": caps.nvenc_detail,
        },
        "ollama": {"available": ollama_ok, "models": ollama_models},
        "scratch_free_gb": disk_free_gb,
        "media_roots": [str(r) for r in cfg.media_roots],
        "tts_languages": probe_tts_language_readiness(cfg),
    }
    if json_out:
        typer.echo(json.dumps(report, indent=2))
    else:
        typer.echo(f"VideOn Doctor — SQLite: {db_ok} | FFmpeg: {caps.ffmpeg_available} | Ollama: {ollama_ok}")


@cli.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8030, "--port"),
    lan: bool = typer.Option(False, "--lan", help="Bind 0.0.0.0 and enforce X-VideOn-Device HMAC pairing."),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload server when code changes."),
) -> None:
    """Start the local VideOn FastAPI server."""
    cfg = get_settings()
    if lan:
        cfg.lan_mode = True
        host = "0.0.0.0"
    cfg.host = host
    cfg.port = port
    if reload:
        os.environ["VIDEON_HOST"] = host
        os.environ["VIDEON_PORT"] = str(port)
        os.environ["VIDEON_LAN_MODE"] = "true" if lan else "false"
        uvicorn.run("app.main:create_app", factory=True, host=host, port=port, reload=True)
        return
    app = create_app(cfg)
    uvicorn.run(app, host=host, port=port)


@cli.command()
def backup(dest_dir: Path = typer.Option(Path("./data/backups"), "--dest")) -> None:
    """Create a crash-safe SQLite WAL backup with integrity_check and SHA-256 manifest."""
    cfg = get_settings()
    out = backup_database(cfg.sqlite_path, dest_dir)
    typer.echo(f"Backup written: {out}")


@cli.command()
def restore(backup_path: Path = typer.Argument(..., help="Path to backup .db file")) -> None:
    """Verify SHA-256 manifest and integrity_check before restoring SQLite DB."""
    cfg = get_settings()
    restore_database(backup_path, cfg.sqlite_path)
    typer.echo(f"Restored database to: {cfg.sqlite_path}")


@cli.command("prune-cache")
def prune_cache(max_gb: float = typer.Option(20.0, "--max-gb")) -> None:
    """Evict LRU scratch proxy/waveform files above quota."""
    cfg = get_settings()
    engine = create_db_engine(cfg)
    mgr = ScratchCacheManager(cfg.scratch_dir, max_gb=max_gb)
    with Session(engine) as session:
        evicted = mgr.prune_lru(session)
    typer.echo(f"Evicted {evicted} scratch cache entries.")


@cli.command()
def models(
    check: bool = typer.Option(False, "--check", help="Inspect installed TTS & thumbnail models."),
    download: bool = typer.Option(False, "--download", help="Download MIT Piper voices or AI thumbnail models."),
    lang: str = typer.Option("all", "--lang", help="Comma-separated language codes or 'all'."),
    thumbnail: str | None = typer.Option(
        None,
        "--thumbnail",
        help="Optional AI thumbnail model to pre-download: sana_sprint or flux_schnell_nf4.",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Inspect or download isolated local TTS and AI thumbnail models."""
    cfg = get_settings()
    if download:
        if thumbnail is not None:
            if thumbnail not in ("sana_sprint", "flux_schnell_nf4"):
                typer.echo(
                    f"Unsupported thumbnail model '{thumbnail}'. Choose 'sana_sprint' or 'flux_schnell_nf4'.",
                    err=True,
                )
                raise typer.Exit(code=1)
            dl_result = download_thumbnail_model(thumbnail, cfg.hf_home)  # type: ignore[arg-type]
            if json_out:
                typer.echo(json.dumps(dl_result, indent=2))
            else:
                typer.echo(
                    f"Thumbnail model '{thumbnail}' cached: {dl_result['cached']} ({dl_result['snapshot_dir']})"
                )
            return
        targets = [part.strip() for part in lang.split(",") if part.strip()]
        result = download_piper_models(cfg, targets)
        if json_out:
            typer.echo(json.dumps(result, indent=2))
        else:
            typer.echo(f"Piper binary ready: {result['piper_binary']}")
            typer.echo(f"TTS readiness: {result['tts_languages']}")
        return
    _ = check
    status = check_models_status(cfg)
    status["thumbnail_backends"] = detect_thumbnail_backends(cfg.hf_home)
    if json_out:
        typer.echo(json.dumps(status, indent=2))
    else:
        thumb_summary = {
            k: ("cached" if v.get("cached") else "not cached")
            for k, v in status["thumbnail_backends"].items()
            if k != "video_frame"
        }
        typer.echo(
            f"Kokoro-82M: {status['kokoro_installed']} | Piper binary: {status['piper_binary_ready']} | "
            f"Languages: {status['tts_languages']} | Thumbnails: {thumb_summary}"
        )
