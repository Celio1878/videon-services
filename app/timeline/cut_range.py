"""Atomic `cut_range` EDL edit: removes an unwanted middle range or trims flush to clip edges."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from sqlmodel import Session, select

from app.models.schema import OverlayElement, Project, TimelineClip

_MIN_SEG_MS = 350


def clone_linked_overlay(
    session: Session,
    *,
    rev_id: str,
    project: Project,
    src_ov: OverlayElement,
    right_clip: TimelineClip,
    parse_payload: Callable[[OverlayElement], dict[str, Any]],
    parse_tr_map: Callable[[OverlayElement], dict[str, Any]],
    create_workout_overlay: Callable[..., OverlayElement],
) -> None:
    """Clone a workout or maintenance clip-linked overlay onto a split right-hand clip."""
    if project.archetype == "gym-workout":
        raw_w = parse_payload(src_ov).get("workout")
        w: dict[str, Any] = raw_w if isinstance(raw_w, dict) else {}
        ov = create_workout_overlay(
            session,
            rev_id=rev_id,
            project=project,
            clip=right_clip,
            exercise=str(w.get("exercise") or right_clip.label or "Exercise"),
            phase=str(w.get("phase") or "working_set"),
            weight=str(w.get("weight") or ""),
            reps=str(w.get("reps") or ""),
            rpe=str(w.get("rpe") or ""),
            is_pr=bool(w.get("is_pr", False)),
            ai_source="manual",
        )
        src_tr = parse_tr_map(src_ov)
        if src_tr:
            merged = parse_tr_map(ov)
            for lang_k, entry in src_tr.items():
                if isinstance(entry, dict) and entry.get("body"):
                    merged[lang_k] = {**dict(merged.get(lang_k) or {}), "body": entry["body"]}
            ov.translations_json = json.dumps(merged, ensure_ascii=False)
            session.add(ov)
    elif project.archetype == "maintenance":
        offset = getattr(src_ov, "clip_offset_ms", 300)
        session.add(
            OverlayElement(
                revision_id=rev_id,
                kind=src_ov.kind,
                start_ms=right_clip.timeline_start_ms + (offset or 300),
                end_ms=right_clip.timeline_start_ms + 3800,
                title=src_ov.title,
                payload_json=src_ov.payload_json,
                clip_id=right_clip.id,
                clip_offset_ms=offset,
                translations_json=getattr(src_ov, "translations_json", "{}") or "{}",
                auto_number=bool(getattr(src_ov, "auto_number", True)),
            )
        )


def apply_cut_range_edit(
    session: Session,
    *,
    rev_id: str,
    project: Project,
    target_clip: TimelineClip,
    cut_start_ms: int | None,
    cut_end_ms: int | None,
    order_clips: Callable[[list[TimelineClip]], list[TimelineClip]],
    repack_starts: Callable[..., None],
    sync_overlays: Callable[[Session, str, Project], None],
    parse_payload: Callable[[OverlayElement], dict[str, Any]],
    parse_tr_map: Callable[[OverlayElement], dict[str, Any]],
    create_workout_overlay: Callable[..., OverlayElement],
) -> None:
    """Remove `[cut_start_ms, cut_end_ms]` from `target_clip` in a single atomic revision."""
    if cut_start_ms is None or cut_end_ms is None or cut_end_ms <= cut_start_ms:
        raise ValueError("cut_range requires cut_start_ms and cut_end_ms with cut_end_ms > cut_start_ms")
    cs, ce = max(target_clip.source_in_ms, cut_start_ms), min(target_clip.source_out_ms, cut_end_ms)
    if ce <= cs:
        raise ValueError("cut_range does not overlap clip bounds")
    left_dur, right_dur = cs - target_clip.source_in_ms, target_clip.source_out_ms - ce
    if left_dur < _MIN_SEG_MS and right_dur < _MIN_SEG_MS:
        raise ValueError("cut_range leaves less than 350ms; delete the clip instead")
    if left_dur < _MIN_SEG_MS or right_dur < _MIN_SEG_MS:
        if left_dur < _MIN_SEG_MS:
            target_clip.source_in_ms = ce
        else:
            target_clip.source_out_ms = cs
        session.add(target_clip)
        session.flush()
        repack_starts(session, rev_id)
        sync_overlays(session, rev_id, project)
        return
    right_clip = TimelineClip(
        revision_id=rev_id,
        media_asset_id=target_clip.media_asset_id,
        track_name=target_clip.track_name,
        source_in_ms=ce,
        source_out_ms=target_clip.source_out_ms,
        timeline_start_ms=target_clip.timeline_start_ms + 1,
        zoom_scale=target_clip.zoom_scale,
        zoom_center_x=target_clip.zoom_center_x,
        zoom_center_y=target_clip.zoom_center_y,
        pip_corner=target_clip.pip_corner,
        speed=target_clip.speed,
        transition_type="cut",
        crossfade_ms=0,
        label=target_clip.label,
        enabled=target_clip.enabled,
    )
    target_clip.source_out_ms = cs
    session.add(target_clip)
    session.add(right_clip)
    session.flush()
    ordered = order_clips(list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev_id)).all()))
    idx = next((i for i, c in enumerate(ordered) if c.id == target_clip.id), len(ordered) - 1)
    ordered = [c for c in ordered if c.id != right_clip.id]
    ordered.insert(idx + 1, right_clip)
    repack_starts(session, rev_id, ordered_clips=ordered)
    q = select(OverlayElement).where(OverlayElement.revision_id == rev_id, OverlayElement.clip_id == target_clip.id)
    src_ov = session.exec(q).first()
    if src_ov is not None:
        clone_linked_overlay(
            session,
            rev_id=rev_id,
            project=project,
            src_ov=src_ov,
            right_clip=right_clip,
            parse_payload=parse_payload,
            parse_tr_map=parse_tr_map,
            create_workout_overlay=create_workout_overlay,
        )
    sync_overlays(session, rev_id, project)
