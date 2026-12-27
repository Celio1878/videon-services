"""Model status inspector and SHA-256 verified MIT Piper downloader for VideOn."""

from __future__ import annotations

import hashlib
import os
import tarfile
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings
from app.core.languages import SUPPORTED_LANGUAGE_CODES, get_language_spec, normalize_language_code
from app.tts.providers import create_piper_dub_provider, is_kokoro_installed, probe_tts_language_readiness

# Archived MIT standalone Piper binary (NOT piper-tts>=1.3 which is GPL-3.0).
PIPER_BINARY_TAG = "2023.11.14-2"
PIPER_BINARY_URL = f"https://github.com/rhasspy/piper/releases/download/{PIPER_BINARY_TAG}/piper_linux_x86_64.tar.gz"
PIPER_BINARY_SHA256 = "a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992"


def verify_sha256(path: Path, expected_hex: str) -> bool:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected_hex.lower()


def _safe_extract_tar_gz(archive: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target_path = (dest_resolved / member.name).resolve()
            if not (target_path == dest_resolved or str(target_path).startswith(f"{dest_resolved}{os.sep}")):
                raise RuntimeError(f"Unsafe tar entry outside target directory: {member.name}")
            if member.issym() or member.islnk():
                link_target = (target_path.parent / member.linkname).resolve()
                if not str(link_target).startswith(f"{dest_resolved}{os.sep}"):
                    raise RuntimeError(f"Unsafe tar symlink: {member.name} -> {member.linkname}")
        tar.extractall(dest_resolved, filter="data")


def download_piper_binary(target_dir: Path) -> Path:
    """Download, SHA-256 verify, and extract the MIT standalone Piper binary into videon/services/data/bin."""
    target_dir.mkdir(parents=True, exist_ok=True)
    piper_bin = target_dir / "piper" / "piper"
    archive = target_dir / "piper_linux_x86_64.tar.gz"
    if not archive.exists() or not verify_sha256(archive, PIPER_BINARY_SHA256):
        with httpx.stream("GET", PIPER_BINARY_URL, follow_redirects=True, timeout=60.0) as resp:
            resp.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in resp.iter_bytes():
                    handle.write(chunk)
        if not verify_sha256(archive, PIPER_BINARY_SHA256):
            archive.unlink(missing_ok=True)
            raise RuntimeError("SHA-256 verification failed for Piper standalone binary")
    if not piper_bin.is_file():
        _safe_extract_tar_gz(archive, target_dir)
    if not piper_bin.is_file():
        raise RuntimeError(f"Expected extracted Piper binary missing at {piper_bin}")
    return piper_bin


def check_models_status(settings: Settings) -> dict[str, Any]:
    """Return isolated local AI & TTS readiness inside videon/services/data/."""
    piper = create_piper_dub_provider(settings)
    return {
        "data_dir": str(settings.data_dir),
        "hf_home": str(settings.hf_home),
        "kokoro_installed": is_kokoro_installed(),
        "piper_binary_ready": piper.is_binary_ready(),
        "piper_binary_path": str(piper.binary_path),
        "tts_languages": probe_tts_language_readiness(settings),
        "supported_languages": list(SUPPORTED_LANGUAGE_CODES),
    }


def download_piper_models(settings: Settings, languages: list[str] | None = None) -> dict[str, Any]:
    """Download MIT Piper binary + requested `rhasspy/piper-voices` ONNX models into VideOn's isolated data dir."""
    requested = (
        list(SUPPORTED_LANGUAGE_CODES)
        if not languages or "all" in languages
        else [normalize_language_code(lang) for lang in languages]
    )
    piper_bin = download_piper_binary(settings.data_dir / "bin")

    allow_patterns: list[str] = []
    unique_requested = list(dict.fromkeys(requested))
    for code in unique_requested:
        spec = get_language_spec(code)
        if spec.piper_voice_relpath:
            allow_patterns.append(f"{spec.piper_voice_relpath}*")

    downloaded_voices: list[str] = []
    if allow_patterns:
        from huggingface_hub import snapshot_download

        settings.hf_home.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(settings.hf_home.resolve())
        snapshot_download(
            repo_id="rhasspy/piper-voices",
            cache_dir=str(settings.hf_home / "hub"),
            allow_patterns=allow_patterns,
        )
        downloaded_voices = allow_patterns

    piper = create_piper_dub_provider(settings)
    missing_after = [
        code
        for code in unique_requested
        if get_language_spec(code).piper_voice_relpath and piper.resolve_voice_model(code) is None
    ]
    if missing_after:
        raise RuntimeError(
            f"Piper voice download matched 0 files for: {', '.join(missing_after)}. Check piper_voice_relpath."
        )

    return {
        "piper_binary": str(piper_bin),
        "downloaded_patterns": downloaded_voices,
        "tts_languages": probe_tts_language_readiness(settings),
    }
