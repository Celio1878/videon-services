"""Transcript-driven EDL editing engine with surgical cuts, clip-linked overlays, workout actions & undo/redo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from app.core.languages import (
    format_step_title,
    format_workout_phase_title,
    humanize_media_stem,
    is_auto_generated_phase_title,
    normalize_language_code,
    sanitize_workout_exercise_stem,
)
from app.core.ordering import order_timeline_clips
from app.graphics.renderer import format_workout_overlay_body
from app.models.dto import TimelineEditRequest
from app.models.schema import (
    CutDecision,
    MediaAsset,
    OverlayElement,
    Project,
    TimelineClip,
    TimelineRevision,
    TranscriptWord,
)
from app.timeline.cut_range import apply_cut_range_edit
from app.timeline.ordering import apply_reorder_clips, apply_sort_clips


def _subtract_intervals(
    duration_ms: int,
    cut_ranges: list[tuple[int, int]],
    *,
    min_clip_ms: int = 350,
    pad_ms: int = 40,
) -> list[tuple[int, int]]:
    dur = max(1, duration_ms)
    if not cut_ranges:
        return [(0, dur)]
    padded: list[tuple[int, int]] = []
    for raw_s, raw_e in cut_ranges:
        s = max(0, raw_s + pad_ms)
        e = min(dur, raw_e - pad_ms)
        if e - s >= 120:
            padded.append((s, e))
    if not padded:
        return [(0, dur)]
    padded.sort()
    merged: list[tuple[int, int]] = [padded[0]]
    for s, e in padded[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    kept: list[tuple[int, int]] = []
    cursor = 0
    for cs, ce in merged:
        if cs - cursor >= min_clip_ms:
            kept.append((cursor, cs))
        cursor = max(cursor, ce)
    if dur - cursor >= min_clip_ms:
        kept.append((cursor, dur))
    return kept or [(0, dur)]


def _repack_timeline_starts(session: Session, rev_id: str, *, ordered_clips: list[TimelineClip] | None = None) -> None:
    clips = (
        ordered_clips
        if ordered_clips is not None
        else order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev_id)).all())
        )
    )
    t_cursor = 0
    for idx, c in enumerate(clips):
        c.order_index = idx
        c.timeline_start_ms = t_cursor
        if c.enabled:
            eff_dur = max(100, int(round(max(1, c.source_out_ms - c.source_in_ms) / max(0.25, c.speed))))
            t_cursor += eff_dur
        session.add(c)
    session.flush()


def _parse_payload(ov: OverlayElement) -> dict[str, Any]:
    try:
        parsed = json.loads(ov.payload_json or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _parse_tr_map(ov: OverlayElement) -> dict[str, dict[str, str]]:
    try:
        parsed = json.loads(getattr(ov, "translations_json", "{}") or "{}")
        if not isinstance(parsed, dict):
            return {}
        return {str(k): v for k, v in parsed.items() if isinstance(v, dict)}
    except Exception:  # noqa: BLE001
        return {}


def _phase_bucket(phase: str) -> str:
    return "set" if phase in ("working_set", "pr_set") else phase


def _primary_overlay_lang(project: Project) -> str:
    return (
        normalize_language_code(project.primary_language)
        if project.primary_language and project.primary_language != "auto"
        else "en"
    )


def _sync_clip_linked_overlays(
    session: Session,
    rev_id: str,
    project: Project,
    *,
    force_renumber: bool = False,
) -> None:
    """Keep clip-linked overlays time-aligned with their clips and sequentially numbered across 7 languages."""
    clips = order_timeline_clips(
        list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev_id)).all())
    )
    clips_by_id = {c.id: c for c in clips}
    overlays = list(session.exec(select(OverlayElement).where(OverlayElement.revision_id == rev_id)).all())

    ov_by_clip: dict[str, list[OverlayElement]] = {}
    for ov in overlays:
        if ov.clip_id:
            if ov.clip_id not in clips_by_id:
                session.delete(ov)
                continue
            ov_by_clip.setdefault(ov.clip_id, []).append(ov)
    session.flush()

    primary_lang = _primary_overlay_lang(project)
    target_langs: list[str] = []
    try:
        raw_t = json.loads(getattr(project, "target_languages_json", "[]") or "[]")
        if isinstance(raw_t, list):
            target_langs = [normalize_language_code(x) for x in raw_t if isinstance(x, str)]
    except Exception:  # noqa: BLE001
        target_langs = []

    if project.archetype == "gym-workout":
        phase_totals: dict[str, int] = {}
        for clip in clips:
            if not clip.enabled:
                continue
            for ov in ov_by_clip.get(clip.id, []):
                w_meta = _parse_payload(ov).get("workout")
                ph = str(w_meta.get("phase") or "working_set") if isinstance(w_meta, dict) else "working_set"
                b = _phase_bucket(ph)
                phase_totals[b] = phase_totals.get(b, 0) + 1

        phase_seen: dict[str, int] = {}
        for clip in clips:
            eff_dur = max(100, int(round(max(1, clip.source_out_ms - clip.source_in_ms) / max(0.25, clip.speed))))
            for ov in ov_by_clip.get(clip.id, []):
                offset = min(max(0, ov.clip_offset_ms if ov.clip_offset_ms is not None else 300), max(0, eff_dur - 500))
                ov.start_ms = clip.timeline_start_ms + offset
                ov.end_ms = min(clip.timeline_start_ms + eff_dur, max(ov.start_ms + 500, ov.start_ms + 3500))
                payload = _parse_payload(ov)
                raw_w = payload.get("workout")
                w_meta_ov: dict[str, Any] = raw_w if isinstance(raw_w, dict) else {}
                ph = str(w_meta_ov.get("phase") or "working_set")
                b = _phase_bucket(ph)
                if clip.enabled:
                    phase_seen[b] = phase_seen.get(b, 0) + 1
                    p_idx = phase_seen[b]
                    p_total = phase_totals.get(b, 1)
                else:
                    p_idx = 1
                    p_total = 1
                if ov.auto_number or force_renumber:
                    ov.auto_number = True
                    ov.title = format_workout_phase_title(ph, p_idx, p_total, primary_lang)
                    tr_map = _parse_tr_map(ov)
                    body_val = str(payload.get("body") or "")
                    all_langs = list(dict.fromkeys([primary_lang, *target_langs, *tr_map.keys()]))
                    for tl in all_langs:
                        entry = dict(tr_map.get(tl) or {})
                        entry["title"] = format_workout_phase_title(ph, p_idx, p_total, tl)
                        entry.setdefault("body", body_val)
                        tr_map[tl] = entry
                    ov.translations_json = json.dumps(tr_map, ensure_ascii=False)
                session.add(ov)
    elif project.archetype == "maintenance":
        step_idx = 0
        for clip in clips:
            eff_dur = max(100, int(round(max(1, clip.source_out_ms - clip.source_in_ms) / max(0.25, clip.speed))))
            for ov in ov_by_clip.get(clip.id, []):
                offset = min(max(0, ov.clip_offset_ms if ov.clip_offset_ms is not None else 300), max(0, eff_dur - 500))
                ov.start_ms = clip.timeline_start_ms + offset
                ov.end_ms = min(clip.timeline_start_ms + eff_dur, max(ov.start_ms + 500, ov.start_ms + 3500))
                if clip.enabled:
                    step_idx += 1
                    if ov.auto_number or force_renumber:
                        ov.auto_number = True
                        ov.title = format_step_title(step_idx, primary_lang)
                        tr_map = _parse_tr_map(ov)
                        body_val = str(_parse_payload(ov).get("body") or "")
                        all_langs = list(dict.fromkeys([primary_lang, *target_langs, *tr_map.keys()]))
                        for tl in all_langs:
                            entry = dict(tr_map.get(tl) or {})
                            entry["title"] = format_step_title(step_idx, tl)
                            entry.setdefault("body", body_val)
                            tr_map[tl] = entry
                        ov.translations_json = json.dumps(tr_map, ensure_ascii=False)
                session.add(ov)
    else:
        for clip in clips:
            eff_dur = max(100, int(round(max(1, clip.source_out_ms - clip.source_in_ms) / max(0.25, clip.speed))))
            for ov in ov_by_clip.get(clip.id, []):
                offset = min(max(0, ov.clip_offset_ms if ov.clip_offset_ms is not None else 300), max(0, eff_dur - 500))
                ov.start_ms = clip.timeline_start_ms + offset
                ov.end_ms = min(clip.timeline_start_ms + eff_dur, max(ov.start_ms + 500, ov.start_ms + 3500))
                session.add(ov)
    session.flush()


def _resolve_cut_asset_id(session: Session, rev_id: str, cut_asset_id: str | None) -> str | None:
    if cut_asset_id:
        return cut_asset_id
    first_clip = order_timeline_clips(
        list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev_id)).all())
    )
    return first_clip[0].media_asset_id if first_clip else None


def _carve_interval_from_clips(
    session: Session,
    *,
    rev_id: str,
    asset_id: str,
    cut_start_ms: int,
    cut_end_ms: int,
    pad_ms: int = 40,
) -> None:
    """Surgically remove `[cut_start_ms, cut_end_ms]` from overlapping clips of `asset_id` without touching siblings."""
    s = max(0, cut_start_ms + pad_ms)
    e = cut_end_ms - pad_ms
    if e - s < 120:
        return

    ordered = order_timeline_clips(
        list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev_id)).all())
    )
    new_order: list[TimelineClip] = []
    enabled_total = sum(1 for c in ordered if c.enabled)
    for clip in ordered:
        if clip.media_asset_id != asset_id or clip.source_out_ms <= s or clip.source_in_ms >= e:
            new_order.append(clip)
            continue

        # Fully covered
        if s <= clip.source_in_ms and e >= clip.source_out_ms:
            if clip.enabled and enabled_total <= 1:
                new_order.append(clip)
                continue
            if clip.enabled:
                enabled_total -= 1
            session.delete(clip)
            continue

        # Interior split
        if clip.source_in_ms + 350 <= s and e + 350 <= clip.source_out_ms:
            right_clip = TimelineClip(
                revision_id=rev_id,
                media_asset_id=clip.media_asset_id,
                track_name=clip.track_name,
                source_in_ms=e,
                source_out_ms=clip.source_out_ms,
                timeline_start_ms=clip.timeline_start_ms + 1,
                zoom_scale=clip.zoom_scale,
                zoom_center_x=clip.zoom_center_x,
                zoom_center_y=clip.zoom_center_y,
                pip_corner=clip.pip_corner,
                speed=clip.speed,
                transition_type=clip.transition_type,
                crossfade_ms=clip.crossfade_ms,
                label=clip.label,
                enabled=clip.enabled,
            )
            clip.source_out_ms = s
            session.add(clip)
            session.add(right_clip)
            session.flush()
            new_order.extend([clip, right_clip])
            continue

        # Left trim
        if s <= clip.source_in_ms < e < clip.source_out_ms:
            if clip.source_out_ms - e >= 350:
                clip.source_in_ms = e
                session.add(clip)
                new_order.append(clip)
            elif clip.enabled and enabled_total <= 1:
                new_order.append(clip)
            else:
                if clip.enabled:
                    enabled_total -= 1
                session.delete(clip)
            continue

        # Right trim
        if clip.source_in_ms < s < clip.source_out_ms <= e:
            if s - clip.source_in_ms >= 350:
                clip.source_out_ms = s
                session.add(clip)
                new_order.append(clip)
            elif clip.enabled and enabled_total <= 1:
                new_order.append(clip)
            else:
                if clip.enabled:
                    enabled_total -= 1
                session.delete(clip)
            continue

        new_order.append(clip)

    session.flush()
    _repack_timeline_starts(session, rev_id, ordered_clips=new_order)


def _subtract_span_list(base: tuple[int, int], blocked: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not blocked:
        return [base]
    cur = [base]
    for bs, be in sorted(blocked):
        nxt: list[tuple[int, int]] = []
        for s, e in cur:
            if be <= s or bs >= e:
                nxt.append((s, e))
                continue
            if bs > s:
                nxt.append((s, bs))
            if be < e:
                nxt.append((be, e))
        cur = nxt
    return cur


def _restore_interval_into_clips(
    session: Session,
    *,
    rev_id: str,
    project: Project,
    asset_id: str,
    restore_start_ms: int,
    restore_end_ms: int,
) -> None:
    """Restore `[restore_start_ms, restore_end_ms]` as 1.0x span, merging only into untouched 1.0x neighbors."""
    asset = session.get(MediaAsset, asset_id)
    dur_ms = asset.duration_ms if (asset and asset.duration_ms > 0) else max(restore_end_ms, 30_000)
    base_span = (max(0, restore_start_ms), min(dur_ms, restore_end_ms))
    if base_span[1] - base_span[0] < 80:
        return

    # Collect still-active cuts & deleted words on this asset
    blocked: list[tuple[int, int]] = []
    for c in session.exec(
        select(CutDecision).where(CutDecision.revision_id == rev_id, CutDecision.accepted == True)  # noqa: E712
    ).all():
        if _resolve_cut_asset_id(session, rev_id, c.media_asset_id) == asset_id:
            blocked.append((c.start_ms, c.end_ms))
    for w in session.exec(
        select(TranscriptWord).where(
            TranscriptWord.project_id == project.id,
            TranscriptWord.media_asset_id == asset_id,
            TranscriptWord.deleted == True,  # noqa: E712
        )
    ).all():
        blocked.append((w.start_ms, w.end_ms))

    ordered = order_timeline_clips(
        list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev_id)).all())
    )
    for clip in ordered:
        if clip.media_asset_id == asset_id:
            blocked.append((clip.source_in_ms, clip.source_out_ms))

    uncovered = [sp for sp in _subtract_span_list(base_span, blocked) if sp[1] - sp[0] >= 80]
    if not uncovered:
        return

    default_label = humanize_media_stem(Path(asset.source_path).stem)[:100] if asset else "Restored Clip"
    for r_in, r_out in uncovered:
        merged_done = False
        # Merge only into an enabled 1.0x neighbor on the same asset within 120ms
        for _idx_c, clip in enumerate(ordered):
            if clip.media_asset_id != asset_id or not clip.enabled or abs(clip.speed - 1.0) >= 0.01:
                continue
            if abs(clip.source_out_ms - r_in) <= 120:
                clip.source_out_ms = max(clip.source_out_ms, r_out)
                session.add(clip)
                merged_done = True
                break
            if abs(clip.source_in_ms - r_out) <= 120:
                clip.source_in_ms = min(clip.source_in_ms, r_in)
                session.add(clip)
                merged_done = True
                break
        if not merged_done:
            if r_out - r_in < 350:
                continue
            restored = TimelineClip(
                revision_id=rev_id,
                media_asset_id=asset_id,
                track_name="V1",
                source_in_ms=r_in,
                source_out_ms=r_out,
                timeline_start_ms=0,
                zoom_scale=1.0,
                speed=1.0,
                transition_type="cut",
                crossfade_ms=20,
                label=default_label,
                enabled=True,
            )
            session.add(restored)
            session.flush()
            insert_pos = len(ordered)
            for idx_c, existing_clip in enumerate(ordered):
                if existing_clip.media_asset_id == asset_id and existing_clip.source_in_ms > r_in:
                    insert_pos = idx_c
                    break
            ordered.insert(insert_pos, restored)

    session.flush()
    # Coalesce adjacent touching enabled 1.0x clips on the same asset (e.g., after restoring a cut between them)
    coalesced: list[TimelineClip] = []
    for clip in ordered:
        if (
            coalesced
            and coalesced[-1].media_asset_id == clip.media_asset_id
            and coalesced[-1].enabled
            and clip.enabled
            and abs(coalesced[-1].speed - 1.0) < 0.01
            and abs(clip.speed - 1.0) < 0.01
            and abs(coalesced[-1].source_out_ms - clip.source_in_ms) <= 120
        ):
            coalesced[-1].source_out_ms = max(coalesced[-1].source_out_ms, clip.source_out_ms)
            session.add(coalesced[-1])
            session.delete(clip)
            continue
        coalesced.append(clip)
    session.flush()
    _repack_timeline_starts(session, rev_id, ordered_clips=coalesced)


def _clone_revision_with_maps(
    session: Session,
    *,
    project: Project,
    source_rev_id: str,
    summary: str,
) -> tuple[TimelineRevision, dict[str, str], dict[str, str], dict[str, str]]:
    """Create an immutable child TimelineRevision copying clips, cuts, and overlays + old->new ID maps."""
    src_rev = session.get(TimelineRevision, source_rev_id)
    if not src_rev:
        raise KeyError(f"Revision not found: {source_rev_id}")

    new_rev = TimelineRevision(
        project_id=project.id,
        parent_revision_id=src_rev.id,
        summary=summary,
        recipe_used=src_rev.recipe_used,
        target_fps=src_rev.target_fps,
    )
    session.add(new_rev)
    session.flush()

    clip_id_map: dict[str, str] = {}
    for idx_clip, clip in enumerate(
        order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == src_rev.id)).all())
        )
    ):
        cloned_clip = TimelineClip(
            revision_id=new_rev.id,
            media_asset_id=clip.media_asset_id,
            track_name=clip.track_name,
            source_in_ms=clip.source_in_ms,
            source_out_ms=clip.source_out_ms,
            timeline_start_ms=clip.timeline_start_ms,
            order_index=idx_clip,
            zoom_scale=clip.zoom_scale,
            zoom_center_x=clip.zoom_center_x,
            zoom_center_y=clip.zoom_center_y,
            pip_corner=clip.pip_corner,
            speed=getattr(clip, "speed", 1.0),
            transition_type=getattr(clip, "transition_type", "cut"),
            crossfade_ms=clip.crossfade_ms,
            label=getattr(clip, "label", ""),
            enabled=clip.enabled,
        )
        session.add(cloned_clip)
        clip_id_map[clip.id] = cloned_clip.id

    cut_id_map: dict[str, str] = {}
    for cut in session.exec(select(CutDecision).where(CutDecision.revision_id == src_rev.id)).all():
        cloned_cut = CutDecision(
            revision_id=new_rev.id,
            media_asset_id=getattr(cut, "media_asset_id", None),
            reason=cut.reason,
            start_ms=cut.start_ms,
            end_ms=cut.end_ms,
            accepted=cut.accepted,
            confidence=cut.confidence,
        )
        session.add(cloned_cut)
        cut_id_map[cut.id] = cloned_cut.id

    overlay_id_map: dict[str, str] = {}
    for ov in session.exec(select(OverlayElement).where(OverlayElement.revision_id == src_rev.id)).all():
        old_cid = getattr(ov, "clip_id", None)
        cloned_ov = OverlayElement(
            revision_id=new_rev.id,
            kind=ov.kind,
            start_ms=ov.start_ms,
            end_ms=ov.end_ms,
            title=ov.title,
            payload_json=ov.payload_json,
            translations_json=getattr(ov, "translations_json", "{}") or "{}",
            clip_id=clip_id_map.get(old_cid, old_cid) if old_cid else None,
            clip_offset_ms=getattr(ov, "clip_offset_ms", None),
            auto_number=bool(getattr(ov, "auto_number", False)),
            rendered_png_path=ov.rendered_png_path,
        )
        session.add(cloned_ov)
        overlay_id_map[ov.id] = cloned_ov.id

    project.active_revision_id = new_rev.id
    project.redo_stack_json = "[]"
    session.add(project)
    session.flush()
    return new_rev, clip_id_map, cut_id_map, overlay_id_map


def clone_revision(
    session: Session,
    *,
    project: Project,
    source_rev_id: str,
    summary: str,
) -> TimelineRevision:
    """Create an immutable child TimelineRevision copying clips, cuts, and overlays."""
    new_rev, _clip_map, _cut_map, _ov_map = _clone_revision_with_maps(
        session,
        project=project,
        source_rev_id=source_rev_id,
        summary=summary,
    )
    return new_rev


def _create_linked_workout_overlay(
    session: Session,
    *,
    rev_id: str,
    project: Project,
    clip: TimelineClip,
    exercise: str,
    phase: str = "working_set",
    weight: str = "",
    reps: str = "",
    rpe: str = "",
    is_pr: bool = False,
    ai_source: str = "manual",
    confidence: float = 1.0,
) -> OverlayElement:
    primary_lang = _primary_overlay_lang(project)
    workout_dict = {
        "phase": phase,
        "exercise": exercise[:100],
        "weight": weight[:32],
        "reps": reps[:32],
        "rpe": rpe[:16],
        "is_pr": is_pr or phase == "pr_set",
        "confidence": confidence,
        "ai_source": ai_source,
    }
    body_txt = format_workout_overlay_body(workout_dict, fallback_body=exercise)
    ov = OverlayElement(
        revision_id=rev_id,
        kind="lower-third",
        start_ms=clip.timeline_start_ms + 300,
        end_ms=clip.timeline_start_ms + 3800,
        title=format_workout_phase_title(phase, 1, 1, primary_lang),
        payload_json=json.dumps({"body": body_txt, "workout": workout_dict}, ensure_ascii=False),
        translations_json=json.dumps(
            {primary_lang: {"title": format_workout_phase_title(phase, 1, 1, primary_lang), "body": body_txt}},
            ensure_ascii=False,
        ),
        clip_id=clip.id,
        clip_offset_ms=300,
        auto_number=True,
    )
    session.add(ov)
    session.flush()
    return ov


def apply_timeline_edit(session: Session, project: Project, req: TimelineEditRequest) -> TimelineRevision:
    """Apply a transcript, cut, clip, workout set, transition, speed, or overlay edit non-destructively."""
    new_rev, _clip_map, _selected_id = apply_timeline_edit_with_meta(session, project, req)
    return new_rev


def apply_timeline_edit_with_meta(
    session: Session,
    project: Project,
    req: TimelineEditRequest,
) -> tuple[TimelineRevision, dict[str, str], str | None]:
    """Apply an edit and return (new_revision, clip_id_map, selected_clip_id)."""
    if not project.active_revision_id:
        raise ValueError("Project has no active timeline revision yet.")

    new_rev, clip_id_map, cut_id_map, overlay_id_map = _clone_revision_with_maps(
        session,
        project=project,
        source_rev_id=project.active_revision_id,
        summary=f"Edit: {req.action}",
    )
    try:
        selected_clip_id = _execute_timeline_edit_action(
            session,
            project=project,
            new_rev=new_rev,
            clip_id_map=clip_id_map,
            cut_id_map=cut_id_map,
            overlay_id_map=overlay_id_map,
            req=req,
        )
    except Exception:
        session.rollback()
        raise
    session.commit()
    session.refresh(new_rev)
    return new_rev, clip_id_map, selected_clip_id


def _execute_timeline_edit_action(
    session: Session,
    *,
    project: Project,
    new_rev: TimelineRevision,
    clip_id_map: dict[str, str],
    cut_id_map: dict[str, str],
    overlay_id_map: dict[str, str],
    req: TimelineEditRequest,
) -> str | None:
    selected_clip_id: str | None = clip_id_map.get(req.clip_id, req.clip_id) if req.clip_id else None

    if req.action in ("delete_words", "restore_words"):
        mark_deleted = req.action == "delete_words"
        words = list(
            session.exec(
                select(TranscriptWord).where(
                    TranscriptWord.project_id == project.id,
                    TranscriptWord.id.in_(req.word_ids),  # type: ignore[attr-defined]
                )
            ).all()
        )
        for w in words:
            w.deleted = mark_deleted
            session.add(w)
        session.flush()
        for w in words:
            if mark_deleted:
                _carve_interval_from_clips(
                    session,
                    rev_id=new_rev.id,
                    asset_id=w.media_asset_id,
                    cut_start_ms=w.start_ms,
                    cut_end_ms=w.end_ms,
                )
            else:
                _restore_interval_into_clips(
                    session,
                    rev_id=new_rev.id,
                    project=project,
                    asset_id=w.media_asset_id,
                    restore_start_ms=w.start_ms,
                    restore_end_ms=w.end_ms,
                )
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "toggle_cut" and req.cut_id:
        target_cut_id = cut_id_map.get(req.cut_id, req.cut_id)
        target_cut = session.get(CutDecision, target_cut_id)
        if not target_cut or target_cut.revision_id != new_rev.id:
            raise ValueError(f"Cut decision not found: {req.cut_id}")
        next_accepted = bool(req.accepted) if req.accepted is not None else not target_cut.accepted
        target_cut.accepted = next_accepted
        session.add(target_cut)
        session.flush()
        asset_id = _resolve_cut_asset_id(session, new_rev.id, target_cut.media_asset_id)
        if asset_id:
            if next_accepted:
                _carve_interval_from_clips(
                    session,
                    rev_id=new_rev.id,
                    asset_id=asset_id,
                    cut_start_ms=target_cut.start_ms,
                    cut_end_ms=target_cut.end_ms,
                )
            else:
                _restore_interval_into_clips(
                    session,
                    rev_id=new_rev.id,
                    project=project,
                    asset_id=asset_id,
                    restore_start_ms=target_cut.start_ms,
                    restore_end_ms=target_cut.end_ms,
                )
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "set_zoom" and req.clip_id:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        if req.zoom_scale is not None:
            target_clip.zoom_scale = req.zoom_scale
        if req.zoom_center_x is not None:
            target_clip.zoom_center_x = req.zoom_center_x
        if req.zoom_center_y is not None:
            target_clip.zoom_center_y = req.zoom_center_y
        session.add(target_clip)

    elif req.action == "set_clip_label" and req.clip_id:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        target_clip.label = (req.clip_label or "").strip()[:100]
        session.add(target_clip)

    elif req.action == "split_clip":
        if not req.clip_id or req.split_at_ms is None:
            raise ValueError("split_clip requires clip_id and split_at_ms")
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        split_pt = req.split_at_ms
        if not (target_clip.source_in_ms + 350 <= split_pt <= target_clip.source_out_ms - 350):
            raise ValueError("split_at_ms must leave at least 350ms on both sides of the clip")
        right_clip = TimelineClip(
            revision_id=new_rev.id,
            media_asset_id=target_clip.media_asset_id,
            track_name=target_clip.track_name,
            source_in_ms=split_pt,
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
        target_clip.source_out_ms = split_pt
        session.add(target_clip)
        session.add(right_clip)
        session.flush()
        ordered = order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        )
        idx = next((i for i, c in enumerate(ordered) if c.id == target_clip.id), len(ordered) - 1)
        ordered = [c for c in ordered if c.id != right_clip.id]
        ordered.insert(idx + 1, right_clip)
        _repack_timeline_starts(session, new_rev.id, ordered_clips=ordered)

        src_ov = session.exec(
            select(OverlayElement).where(
                OverlayElement.revision_id == new_rev.id,
                OverlayElement.clip_id == target_clip.id,
            )
        ).first()
        if src_ov is not None and project.archetype == "gym-workout":
            p_obj = _parse_payload(src_ov)
            raw_split_w = p_obj.get("workout")
            w_obj: dict[str, Any] = raw_split_w if isinstance(raw_split_w, dict) else {}
            new_ov = _create_linked_workout_overlay(
                session,
                rev_id=new_rev.id,
                project=project,
                clip=right_clip,
                exercise=str(w_obj.get("exercise") or right_clip.label or "Exercise"),
                phase=str(w_obj.get("phase") or "working_set"),
                weight=str(w_obj.get("weight") or ""),
                reps=str(w_obj.get("reps") or ""),
                rpe=str(w_obj.get("rpe") or ""),
                is_pr=bool(w_obj.get("is_pr", False)),
                ai_source="manual",
            )
            src_tr = _parse_tr_map(src_ov)
            if src_tr:
                merged_tr = _parse_tr_map(new_ov)
                for lang_key, entry in src_tr.items():
                    if isinstance(entry, dict) and entry.get("body"):
                        merged_entry = dict(merged_tr.get(lang_key) or {})
                        merged_entry["body"] = entry["body"]
                        merged_tr[lang_key] = merged_entry
                new_ov.translations_json = json.dumps(merged_tr, ensure_ascii=False)
                session.add(new_ov)
        elif src_ov is not None and project.archetype == "maintenance":
            session.add(
                OverlayElement(
                    revision_id=new_rev.id,
                    kind=src_ov.kind,
                    start_ms=right_clip.timeline_start_ms + (src_ov.clip_offset_ms or 300),
                    end_ms=right_clip.timeline_start_ms + 3800,
                    title=src_ov.title,
                    payload_json=src_ov.payload_json,
                    translations_json=getattr(src_ov, "translations_json", "{}") or "{}",
                    clip_id=right_clip.id,
                    clip_offset_ms=getattr(src_ov, "clip_offset_ms", 300),
                    auto_number=bool(getattr(src_ov, "auto_number", True)),
                )
            )
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "cut_range":
        if not req.clip_id:
            raise ValueError("cut_range requires clip_id")
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        apply_cut_range_edit(
            session,
            rev_id=new_rev.id,
            project=project,
            target_clip=target_clip,
            cut_start_ms=req.cut_start_ms,
            cut_end_ms=req.cut_end_ms,
            order_clips=order_timeline_clips,
            repack_starts=_repack_timeline_starts,
            sync_overlays=_sync_clip_linked_overlays,
            parse_payload=_parse_payload,
            parse_tr_map=_parse_tr_map,
            create_workout_overlay=_create_linked_workout_overlay,
        )

    elif req.action == "trim_clip" and req.clip_id:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        asset = session.get(MediaAsset, target_clip.media_asset_id)
        max_ms = asset.duration_ms if (asset and asset.duration_ms > 0) else max(target_clip.source_out_ms, 30_000)
        new_in = max(0, req.source_in_ms if req.source_in_ms is not None else target_clip.source_in_ms)
        new_out = min(max_ms, req.source_out_ms if req.source_out_ms is not None else target_clip.source_out_ms)
        if new_out - new_in < 350:
            raise ValueError("Clip must remain at least 350ms long after trimming")
        target_clip.source_in_ms = new_in
        target_clip.source_out_ms = new_out
        session.add(target_clip)
        session.flush()
        _repack_timeline_starts(session, new_rev.id)
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "insert_clip" and req.media_asset_id:
        asset = session.get(MediaAsset, req.media_asset_id)
        if not asset or asset.project_id != project.id:
            raise ValueError(f"Media asset not found: {req.media_asset_id}")
        max_ms = asset.duration_ms if asset.duration_ms > 0 else 30_000
        s_in = max(0, min(req.source_in_ms or 0, max(0, max_ms - 350)))
        s_out = min(max_ms, max(s_in + 350, req.source_out_ms if req.source_out_ms is not None else max_ms))
        speed_val = max(0.5, min(4.0, float(req.speed or 1.0)))
        phase = req.workout_meta.phase if req.workout_meta else "working_set"
        label = (
            (req.clip_label or "").strip()
            or (req.workout_meta.exercise.strip() if req.workout_meta and req.workout_meta.exercise.strip() else "")
            or sanitize_workout_exercise_stem(Path(asset.source_path).stem, phase, _primary_overlay_lang(project))
        )[:100]
        ordered = order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        )
        new_clip = TimelineClip(
            revision_id=new_rev.id,
            media_asset_id=asset.id,
            track_name="V1",
            source_in_ms=s_in,
            source_out_ms=s_out,
            timeline_start_ms=0,
            zoom_scale=req.zoom_scale or 1.05,
            speed=speed_val,
            transition_type=req.transition_type or "cut",
            crossfade_ms=20,
            label=label,
            enabled=True,
        )
        session.add(new_clip)
        session.flush()

        after_id = clip_id_map.get(req.after_clip_id, req.after_clip_id) if req.after_clip_id else None
        if after_id:
            pos = next((i + 1 for i, c in enumerate(ordered) if c.id == after_id), len(ordered))
            ordered.insert(pos, new_clip)
        else:
            ordered.append(new_clip)
        _repack_timeline_starts(session, new_rev.id, ordered_clips=ordered)
        selected_clip_id = new_clip.id

        if project.archetype == "gym-workout":
            wm = req.workout_meta
            _create_linked_workout_overlay(
                session,
                rev_id=new_rev.id,
                project=project,
                clip=new_clip,
                exercise=label,
                phase=wm.phase if wm else "working_set",
                weight=wm.weight if wm else "",
                reps=wm.reps if wm else "",
                rpe=wm.rpe if wm else "",
                is_pr=wm.is_pr if wm else False,
            )
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "duplicate_clip" and req.clip_id:
        src_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        src_clip = session.get(TimelineClip, src_clip_id)
        if not src_clip or src_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        ordered = order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        )
        spd = max(0.5, min(4.0, float(req.speed if req.speed is not None else src_clip.speed)))
        dup_label = f"{src_clip.label} ({spd:g}x)"[:100] if abs(spd - src_clip.speed) >= 0.01 else src_clip.label
        dup_clip = TimelineClip(
            revision_id=new_rev.id,
            media_asset_id=src_clip.media_asset_id,
            track_name=src_clip.track_name,
            source_in_ms=src_clip.source_in_ms,
            source_out_ms=src_clip.source_out_ms,
            timeline_start_ms=0,
            zoom_scale=src_clip.zoom_scale,
            zoom_center_x=src_clip.zoom_center_x,
            zoom_center_y=src_clip.zoom_center_y,
            pip_corner=src_clip.pip_corner,
            speed=spd,
            transition_type="crossfade" if spd < 0.99 else src_clip.transition_type,
            crossfade_ms=250 if spd < 0.99 else src_clip.crossfade_ms,
            label=dup_label,
            enabled=True,
        )
        session.add(dup_clip)
        session.flush()
        idx = next((i for i, c in enumerate(ordered) if c.id == src_clip.id), len(ordered) - 1)
        ordered.insert(idx + 1, dup_clip)
        _repack_timeline_starts(session, new_rev.id, ordered_clips=ordered)
        selected_clip_id = dup_clip.id

        src_ov = session.exec(
            select(OverlayElement).where(
                OverlayElement.revision_id == new_rev.id,
                OverlayElement.clip_id == src_clip.id,
            )
        ).first()
        if src_ov is not None:
            p_obj = _parse_payload(src_ov)
            raw_dup_w = p_obj.get("workout")
            w_obj_dup: dict[str, Any] = raw_dup_w if isinstance(raw_dup_w, dict) else {}
            is_slow_replay = project.archetype == "gym-workout" and spd < 0.95
            _create_linked_workout_overlay(
                session,
                rev_id=new_rev.id,
                project=project,
                clip=dup_clip,
                exercise=str(w_obj_dup.get("exercise") or dup_clip.label or "Replay"),
                phase="pr_set" if is_slow_replay else str(w_obj_dup.get("phase") or "working_set"),
                weight=str(w_obj_dup.get("weight") or ""),
                reps=str(w_obj_dup.get("reps") or ""),
                rpe=str(w_obj_dup.get("rpe") or ""),
                is_pr=True if is_slow_replay else bool(w_obj_dup.get("is_pr", False)),
                ai_source="manual",
            )
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "merge_clips" and req.clip_id:
        first_id = clip_id_map.get(req.clip_id, req.clip_id)
        ordered = order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        )
        idx = next((i for i, c in enumerate(ordered) if c.id == first_id), -1)
        if idx < 0:
            raise ValueError(f"Clip not found: {req.clip_id}")
        second_id = clip_id_map.get(req.target_clip_id, req.target_clip_id) if req.target_clip_id else None
        if second_id:
            second_clip = session.get(TimelineClip, second_id)
        elif idx + 1 < len(ordered):
            second_clip = ordered[idx + 1]
        else:
            raise ValueError("No adjacent clip to merge with")
        first_clip = ordered[idx]
        if not second_clip or second_clip.id == first_clip.id or second_clip.revision_id != new_rev.id:
            raise ValueError("Target clip for merge not found")
        if first_clip.media_asset_id != second_clip.media_asset_id:
            raise ValueError("Only clips from the same source video file can be merged")
        first_clip.source_in_ms = min(first_clip.source_in_ms, second_clip.source_in_ms)
        first_clip.source_out_ms = max(first_clip.source_out_ms, second_clip.source_out_ms)
        first_clip.enabled = first_clip.enabled or second_clip.enabled
        session.add(first_clip)
        session.delete(second_clip)
        session.flush()
        remaining = [c for c in ordered if c.id != second_clip.id]
        _repack_timeline_starts(session, new_rev.id, ordered_clips=remaining)
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "reorder_clips":
        ordered = order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        )
        reordered = apply_reorder_clips(ordered, req.clip_ids, clip_id_map)
        _repack_timeline_starts(session, new_rev.id, ordered_clips=reordered)
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "sort_clips":
        ordered = order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        )
        reordered = apply_sort_clips(session, project.id, ordered, req.sort_by or "asset_order")
        _repack_timeline_starts(session, new_rev.id, ordered_clips=reordered)
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "reorder_clip" and req.clip_id and req.direction:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        ordered = order_timeline_clips(
            list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        )
        idx = next((i for i, c in enumerate(ordered) if c.id == target_clip_id), -1)
        if idx < 0:
            raise ValueError(f"Clip not found: {req.clip_id}")
        swap_idx = idx - 1 if req.direction == "left" else idx + 1
        if 0 <= swap_idx < len(ordered):
            ordered[idx], ordered[swap_idx] = ordered[swap_idx], ordered[idx]
            _repack_timeline_starts(session, new_rev.id, ordered_clips=ordered)
            _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "toggle_clip" and req.clip_id:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        next_enabled = bool(req.enabled) if req.enabled is not None else not target_clip.enabled
        if not next_enabled:
            other_enabled = [
                c
                for c in session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all()
                if c.enabled and c.id != target_clip.id
            ]
            if not other_enabled:
                raise ValueError("Cannot disable the last remaining enabled clip")
        target_clip.enabled = next_enabled
        session.add(target_clip)
        session.flush()
        _repack_timeline_starts(session, new_rev.id)
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "delete_clip" and req.clip_id:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        remaining = [
            c
            for c in session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all()
            if c.id != target_clip.id and c.enabled
        ]
        if not remaining:
            raise ValueError("Cannot delete the last remaining enabled clip")
        session.delete(target_clip)
        session.flush()
        _repack_timeline_starts(session, new_rev.id)
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "set_speed" and req.clip_id and req.speed is not None:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        target_clip.speed = max(0.5, min(4.0, float(req.speed)))
        session.add(target_clip)
        session.flush()
        _repack_timeline_starts(session, new_rev.id)
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "set_transition" and req.clip_id and req.transition_type is not None:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        target_clip.transition_type = req.transition_type
        if req.crossfade_ms is not None:
            target_clip.crossfade_ms = max(0, min(1000, int(req.crossfade_ms)))
        elif req.transition_type != "cut" and target_clip.crossfade_ms < 150:
            target_clip.crossfade_ms = 350
        session.add(target_clip)

    elif req.action == "renumber_overlays":
        for ov in session.exec(select(OverlayElement).where(OverlayElement.revision_id == new_rev.id)).all():
            if ov.clip_id:
                ov.auto_number = True
                session.add(ov)
        session.flush()
        _sync_clip_linked_overlays(session, new_rev.id, project, force_renumber=True)

    elif req.action == "batch_workout_phase":
        target_phases = set(req.target_phases or ["stretching", "warmup"])
        all_clips = list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all())
        all_ovs = list(session.exec(select(OverlayElement).where(OverlayElement.revision_id == new_rev.id)).all())
        matching_clip_ids: set[str] = set()
        for ov in all_ovs:
            if not ov.clip_id:
                continue
            w_meta = _parse_payload(ov).get("workout")
            ph = str(w_meta.get("phase") or "") if isinstance(w_meta, dict) else ""
            if ph in target_phases:
                matching_clip_ids.add(ov.clip_id)
        if matching_clip_ids:
            if req.enabled is False:
                staying_enabled = [c for c in all_clips if c.enabled and c.id not in matching_clip_ids]
                if not staying_enabled:
                    raise ValueError("Cannot skip all clips; at least one clip must remain enabled")
            for c in all_clips:
                if c.id not in matching_clip_ids:
                    continue
                if req.speed is not None:
                    c.speed = max(0.5, min(4.0, float(req.speed)))
                if req.enabled is not None:
                    c.enabled = req.enabled
                session.add(c)
            session.flush()
            _repack_timeline_starts(session, new_rev.id)
            _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "add_overlay":
        title = (req.overlay_title or "").strip()
        if not title:
            raise ValueError("overlay_title is required")
        ov_start = max(0, int(req.overlay_start_ms or 0))
        ov_end = max(ov_start + 500, int(req.overlay_end_ms or (ov_start + 3500)))
        mapped_clip_id = clip_id_map.get(req.clip_id, req.clip_id) if req.clip_id else None
        payload_obj: dict[str, Any] = {"body": (req.overlay_body or "").strip()[:240]}
        if req.workout_meta is not None:
            wm_dict = req.workout_meta.model_dump()
            wm_dict["is_pr"] = bool(wm_dict.get("is_pr")) or wm_dict.get("phase") == "pr_set"
            payload_obj["workout"] = wm_dict
            payload_obj["body"] = format_workout_overlay_body(wm_dict, fallback_body=payload_obj["body"])
        session.add(
            OverlayElement(
                revision_id=new_rev.id,
                kind=req.overlay_kind or "lower-third",
                start_ms=ov_start,
                end_ms=ov_end,
                title=title[:100],
                payload_json=json.dumps(payload_obj, ensure_ascii=False),
                clip_id=mapped_clip_id,
                clip_offset_ms=req.clip_offset_ms if mapped_clip_id else None,
                auto_number=False,
            )
        )
        session.flush()
        if mapped_clip_id:
            _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "update_overlay" and req.overlay_id:
        target_ov_id = overlay_id_map.get(req.overlay_id, req.overlay_id)
        target_ov = session.get(OverlayElement, target_ov_id)
        if not target_ov or target_ov.revision_id != new_rev.id:
            raise ValueError(f"Overlay not found: {req.overlay_id}")
        if req.overlay_kind is not None:
            target_ov.kind = req.overlay_kind
        if req.overlay_start_ms is not None:
            target_ov.start_ms = max(0, int(req.overlay_start_ms))
        if req.overlay_end_ms is not None:
            target_ov.end_ms = max(target_ov.start_ms + 500, int(req.overlay_end_ms))
        elif target_ov.end_ms < target_ov.start_ms + 500:
            target_ov.end_ms = target_ov.start_ms + 500

        payload_obj = _parse_payload(target_ov)
        if req.workout_meta is not None:
            raw_prev_w = payload_obj.get("workout")
            prev_w: dict[str, Any] = raw_prev_w if isinstance(raw_prev_w, dict) else {}
            prev_phase = str(prev_w.get("phase") or "")
            wm_dict = req.workout_meta.model_dump()
            wm_dict["is_pr"] = bool(wm_dict.get("is_pr")) or wm_dict.get("phase") == "pr_set"
            if wm_dict.get("ai_source") in ("", "heuristic", "vision_llm") and req.overlay_title is None:
                # Preserve existing ai_source only when caller didn't override
                wm_dict["ai_source"] = str(wm_dict.get("ai_source") or prev_w.get("ai_source") or "manual")
            payload_obj["workout"] = wm_dict
            payload_obj["body"] = format_workout_overlay_body(
                wm_dict,
                fallback_body=(
                    req.overlay_body.strip()[:240] if req.overlay_body is not None else str(payload_obj.get("body", ""))
                ),
            )
            target_ov.payload_json = json.dumps(payload_obj, ensure_ascii=False)
            # Sync clip label & auto-enable if user reclassifies an auto-skipped setup_rest clip to an active phase
            if target_ov.clip_id:
                linked_clip = session.get(TimelineClip, target_ov.clip_id)
                if linked_clip is not None:
                    if wm_dict.get("exercise"):
                        linked_clip.label = str(wm_dict["exercise"])[:100]
                    if prev_phase == "setup_rest" and wm_dict["phase"] != "setup_rest" and req.enabled is None:
                        linked_clip.enabled = True
                    session.add(linked_clip)

        ov_lang = (req.overlay_language or "").strip()
        if ov_lang and ov_lang != "auto":
            tr_map = _parse_tr_map(target_ov)
            existing_entry = tr_map.get(ov_lang) or {}
            next_title = (
                req.overlay_title.strip()[:100]
                if req.overlay_title is not None
                else str(existing_entry.get("title", target_ov.title))
            )
            next_body = (
                req.overlay_body.strip()[:240]
                if req.overlay_body is not None
                else str(existing_entry.get("body", payload_obj.get("body", "")))
            )
            tr_map[ov_lang] = {"title": next_title, "body": next_body}
            target_ov.translations_json = json.dumps(tr_map, ensure_ascii=False)
            if req.overlay_language == project.primary_language:
                target_ov.title = next_title
                payload_obj["body"] = next_body
                target_ov.payload_json = json.dumps(payload_obj, ensure_ascii=False)
            if req.overlay_title is not None and not is_auto_generated_phase_title(next_title):
                target_ov.auto_number = False
        else:
            if req.overlay_title is not None and req.overlay_title.strip():
                next_t = req.overlay_title.strip()[:100]
                target_ov.title = next_t
                if not is_auto_generated_phase_title(next_t):
                    target_ov.auto_number = False
            if req.overlay_body is not None and req.workout_meta is None:
                payload_obj["body"] = req.overlay_body.strip()[:240]
                target_ov.payload_json = json.dumps(payload_obj, ensure_ascii=False)

        session.add(target_ov)
        session.flush()
        _repack_timeline_starts(session, new_rev.id)
        _sync_clip_linked_overlays(session, new_rev.id, project)

    elif req.action == "delete_overlay" and req.overlay_id:
        target_ov_id = overlay_id_map.get(req.overlay_id, req.overlay_id)
        target_ov = session.get(OverlayElement, target_ov_id)
        if not target_ov or target_ov.revision_id != new_rev.id:
            raise ValueError(f"Overlay not found: {req.overlay_id}")
        session.delete(target_ov)

    return selected_clip_id


def undo_revision(session: Session, project: Project) -> TimelineRevision:
    """Move active_revision_id back to parent_revision_id and push current to redo stack."""
    if not project.active_revision_id:
        raise ValueError("No active revision to undo.")
    curr = session.get(TimelineRevision, project.active_revision_id)
    if not curr or not curr.parent_revision_id:
        raise ValueError("Already at initial revision; nothing to undo.")
    redo_stack: list[str] = json.loads(project.redo_stack_json or "[]")
    redo_stack.append(curr.id)
    project.redo_stack_json = json.dumps(redo_stack)
    project.active_revision_id = curr.parent_revision_id
    session.add(project)
    session.commit()
    parent = session.get(TimelineRevision, curr.parent_revision_id)
    assert parent is not None
    return parent


def redo_revision(session: Session, project: Project) -> TimelineRevision:
    """Pop revision from redo stack and restore it as active_revision_id."""
    redo_stack: list[str] = json.loads(project.redo_stack_json or "[]")
    if not redo_stack:
        raise ValueError("Nothing to redo.")
    target_id = redo_stack.pop()
    project.redo_stack_json = json.dumps(redo_stack)
    project.active_revision_id = target_id
    session.add(project)
    session.commit()
    rev = session.get(TimelineRevision, target_id)
    assert rev is not None
    return rev
