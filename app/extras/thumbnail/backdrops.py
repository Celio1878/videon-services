"""Anti-text Diffusers prompt sanitization, frame caching, and reusable AI backdrop store."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from PIL import Image

from app.extras.enhancers import extract_video_frame_for_thumbnail
from app.ingest.runner import MediaRunner

_TEXT_INDUCING_TERMS_RE = re.compile(
    r"\b(?:youtube|thumbnail|magazine\s+cover|cover\s+art|headline|subheadline|badge|"
    r"caption|typography|title\s+card|text\s+overlay|watermark|logo|letters|words)\b",
    re.IGNORECASE,
)


def sanitize_diffusers_scene_prompt(raw_prompt: str) -> str:
    """Strip text-inducing keywords and enforce a clean, zero-text photographic backdrop."""
    cleaned = _TEXT_INDUCING_TERMS_RE.sub("", raw_prompt or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:-")
    if not cleaned:
        cleaned = "dramatic cinematic studio lighting environment"
    return f"{cleaned}, clean photographic background scene, zero text, no letters, no words, no watermark"


def _safe_segment(raw: str, fallback: str = "item") -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]", "", (raw or "").strip())
    return clean[:64] or fallback


async def get_or_extract_cached_frame(
    *,
    scratch_dir: Path,
    project_id: str,
    asset_id: str,
    source_path: Path,
    duration_sec: float,
    frame_pct: float,
    runner: MediaRunner,
    is_hdr: bool = False,
) -> Path | None:
    """Return a cached extracted video frame JPEG keyed by (asset_id, frame_pct)."""
    if not source_path.is_file():
        return None
    cache_dir = (scratch_dir / "thumb_frames" / _safe_segment(project_id, "proj")).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    pct_int = max(0, min(95, int(round(frame_pct * 100))))
    target = (cache_dir / f"{_safe_segment(asset_id, 'main')}_{pct_int:02d}.jpg").resolve()
    if not target.is_relative_to(cache_dir):
        return None
    if target.is_file() and target.stat().st_size > 100:
        return target
    ts = max(0.1, max(1.0, duration_sec) * max(0.0, min(0.95, frame_pct)))
    return await extract_video_frame_for_thumbnail(source_path, target, runner, timestamp_sec=ts, is_hdr=is_hdr)


def save_cached_backdrop(
    scratch_dir: Path,
    project_id: str,
    img: Image.Image,
    *,
    backend: str,
    orientation: str,
) -> tuple[str, Path]:
    """Persist a generated Diffusers backdrop JPEG under scratch/thumb_backdrops/{project_id}."""
    base_dir = (scratch_dir / "thumb_backdrops" / _safe_segment(project_id, "proj")).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    backdrop_id = f"{_safe_segment(backend, 'ai')}_{_safe_segment(orientation, 'land')}_{uuid.uuid4().hex[:8]}"
    target = (base_dir / f"{backdrop_id}.jpg").resolve()
    if not target.is_relative_to(base_dir):
        raise ValueError("Invalid backdrop cache path")
    img.convert("RGB").save(target, format="JPEG", quality=92, optimize=True)
    return backdrop_id, target


def resolve_cached_backdrop_path(scratch_dir: Path, project_id: str, backdrop_id: str) -> Path | None:
    """Resolve a path-confined backdrop JPEG path if present."""
    if not backdrop_id or "/" in backdrop_id or "\\" in backdrop_id or ".." in backdrop_id:
        return None
    base_dir = (scratch_dir / "thumb_backdrops" / _safe_segment(project_id, "proj")).resolve()
    clean_id = _safe_segment(backdrop_id, "")
    if not clean_id:
        return None
    target = (base_dir / f"{clean_id}.jpg").resolve()
    if not target.is_relative_to(base_dir) or not target.is_file():
        return None
    return target


def load_cached_backdrop(scratch_dir: Path, project_id: str, backdrop_id: str) -> Image.Image | None:
    """Load a cached Diffusers backdrop image as RGB PIL Image, or None if missing."""
    path = resolve_cached_backdrop_path(scratch_dir, project_id, backdrop_id)
    if path is None:
        return None
    with Image.open(path) as raw:
        return raw.convert("RGB")
