"""Multi-clip smart keyframe sampling and scoring for Thumbnail Studio."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from app.core.languages import humanize_media_stem
from app.extras.enhancers import extract_video_frame_for_thumbnail
from app.ingest.runner import MediaRunner


@dataclass(frozen=True, slots=True)
class ClipFrameSource:
    asset_id: str
    source_path: Path
    duration_ms: int
    is_hdr: bool = False
    label: str = ""


@dataclass(frozen=True, slots=True)
class ScoredKeyframe:
    id: str
    filename: str
    path: Path
    frame_pct: float
    timestamp_sec: float
    sharpness_score: float
    exposure_score: float
    combined_score: float
    label: str
    asset_id: str
    asset_label: str


def _pcts_for_count(n: int) -> list[float]:
    return [0.12, 0.28, 0.44, 0.60, 0.76, 0.88] if n == 1 else ([0.20, 0.50, 0.78] if n <= 3 else [0.25, 0.65])


async def extract_multiclip_keyframes(
    sources: Sequence[ClipFrameSource],
    *,
    out_dir: Path,
    runner: MediaRunner,
    score_fn: Callable[[Image.Image], tuple[float, float, float]],
    asset_filter: str | None = None,
    max_candidates: int = 9,
) -> list[ScoredKeyframe]:
    out_dir.mkdir(parents=True, exist_ok=True)
    active = [s for s in sources if s.source_path.is_file() and asset_filter in (None, "", "all", s.asset_id)]
    if not active:
        return []
    pcts = _pcts_for_count(len(active))
    scored: list[ScoredKeyframe] = []
    for idx, src in enumerate(active):
        dur_s = max(1.0, src.duration_ms / 1000.0)
        clip_label = src.label.strip() or humanize_media_stem(src.source_path.stem)
        tag = src.asset_id[:8] if src.asset_id else f"c{idx}"
        for p_idx, pct in enumerate(pcts):
            ts = max(0.1, dur_s * pct)
            raw_jpg = out_dir / f"_raw_{tag}_{p_idx}.jpg"
            ext = await extract_video_frame_for_thumbnail(
                src.source_path, raw_jpg, runner, timestamp_sec=ts, is_hdr=src.is_hdr
            )
            if ext is None:
                continue
            try:
                with Image.open(ext) as im:
                    rgb = im.convert("RGB")
                    sharp, exp, comb = score_fn(rgb)
                    fname = f"cand_{tag}_{p_idx:02d}_{int(round(pct * 100)):02d}.jpg"
                    dest = out_dir / fname
                    ImageOps.fit(rgb, (320, 180), method=Image.Resampling.LANCZOS).save(
                        dest, "JPEG", quality=82, optimize=True
                    )
                lbl = f"{clip_label[:18]} · {int(round(pct * 100))}% ({ts:.1f}s)"
                scored.append(
                    ScoredKeyframe(
                        fname[:-4],
                        fname,
                        dest,
                        round(pct, 3),
                        round(ts, 1),
                        sharp,
                        exp,
                        comb,
                        lbl,
                        src.asset_id,
                        clip_label,
                    )
                )
            finally:
                if ext.exists():
                    ext.unlink()
    scored.sort(key=lambda c: c.combined_score, reverse=True)
    kept = scored[:max_candidates]
    kept_names = {k.filename for k in kept}
    for extra in out_dir.glob("cand_*.jpg"):
        if extra.name not in kept_names:
            extra.unlink()
    return kept
