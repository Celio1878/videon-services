"""Pure timeline clip reordering and batch sorting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from sqlmodel import Session, select

from app.core.ordering import natural_sort_key
from app.models.schema import MediaAsset, TimelineClip

ClipSortMode = Literal["asset_order", "source_name", "recorded_at"]


def apply_reorder_clips(
    ordered: list[TimelineClip],
    raw_clip_ids: list[str],
    clip_id_map: dict[str, str],
) -> list[TimelineClip]:
    """Reorder clips according to raw_clip_ids (mapped across revision clone), appending omitted clips."""
    if not raw_clip_ids:
        raise ValueError("clip_ids must not be empty for reorder_clips")
    by_id = {c.id: c for c in ordered}
    seen: set[str] = set()
    next_order: list[TimelineClip] = []
    for raw_id in raw_clip_ids:
        mapped = clip_id_map.get(raw_id, raw_id)
        if mapped in by_id and mapped not in seen:
            seen.add(mapped)
            next_order.append(by_id[mapped])
    if not next_order:
        raise ValueError("None of the provided clip_ids matched clips in the active revision")
    for clip in ordered:
        if clip.id not in seen:
            next_order.append(clip)
    return next_order


def apply_sort_clips(
    session: Session,
    project_id: str,
    ordered: list[TimelineClip],
    sort_by: ClipSortMode,
) -> list[TimelineClip]:
    """Stably sort timeline clips by asset order, natural source filename, or recorded_at_ms."""
    assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
    by_asset = {a.id: a for a in assets}

    def _key(clip: TimelineClip) -> tuple[object, ...]:
        asset = by_asset.get(clip.media_asset_id)
        if asset is None:
            return (1, 0, clip.source_in_ms, int(getattr(clip, "order_index", 0)))
        name_key = natural_sort_key(Path(asset.source_path).name)
        if sort_by == "source_name":
            return (0, name_key, clip.source_in_ms, int(getattr(clip, "order_index", 0)))
        if sort_by == "recorded_at":
            return (
                0,
                int(getattr(asset, "recorded_at_ms", 0)),
                name_key,
                clip.source_in_ms,
                int(getattr(clip, "order_index", 0)),
            )
        return (
            0,
            int(getattr(asset, "order_index", 0)),
            clip.source_in_ms,
            int(getattr(clip, "order_index", 0)),
        )

    return sorted(ordered, key=_key)
