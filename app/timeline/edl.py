"""Transcript-driven EDL editing engine with real cut rebuilds, clip edits, speed, transitions & undo/redo."""

from __future__ import annotations

import json

from sqlmodel import Session, select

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
        else sorted(
            session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev_id)).all(),
            key=lambda c: (c.timeline_start_ms, c.source_in_ms, c.id),
        )
    )
    t_cursor = 0
    for c in clips:
        c.timeline_start_ms = t_cursor
        if c.enabled:
            eff_dur = max(100, int(round(max(1, c.source_out_ms - c.source_in_ms) / max(0.25, c.speed))))
            t_cursor += eff_dur
        session.add(c)
    session.flush()


def _rebuild_clips_from_cuts_and_words(
    session: Session,
    *,
    rev: TimelineRevision,
    project: Project,
) -> None:
    """Recompute kept TimelineClips from BOTH accepted CutDecisions and deleted TranscriptWords."""
    accepted_cuts = list(
        session.exec(
            select(CutDecision).where(CutDecision.revision_id == rev.id, CutDecision.accepted == True)  # noqa: E712
        ).all()
    )
    deleted_words = list(
        session.exec(
            select(TranscriptWord).where(
                TranscriptWord.project_id == project.id,
                TranscriptWord.deleted == True,  # noqa: E712
            )
        ).all()
    )
    excised_by_asset: dict[str, list[tuple[int, int]]] = {}
    unscoped_cuts: list[tuple[int, int]] = []
    for c in accepted_cuts:
        c_aid = getattr(c, "media_asset_id", None)
        if c_aid:
            excised_by_asset.setdefault(c_aid, []).append((c.start_ms, c.end_ms))
        else:
            unscoped_cuts.append((c.start_ms, c.end_ms))
    for w in deleted_words:
        excised_by_asset.setdefault(w.media_asset_id, []).append((w.start_ms, w.end_ms))

    existing_clips = list(session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev.id)).all())
    assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project.id)).all())
    video_assets = [a for a in assets if a.role != "bgm"] or assets
    if not video_assets:
        return

    # Preserve zoom/speed/transition preferences per asset
    pref_by_asset: dict[str, TimelineClip] = {}
    for ec in existing_clips:
        pref_by_asset.setdefault(ec.media_asset_id, ec)

    # Determine which assets participate (preserve multi-clip scope or primary asset)
    active_asset_ids = list(dict.fromkeys(ec.media_asset_id for ec in existing_clips))
    target_assets = [a for a in video_assets if a.id in active_asset_ids] if active_asset_ids else [video_assets[0]]
    if not target_assets:
        target_assets = [video_assets[0]]

    for old_clip in existing_clips:
        session.delete(old_clip)
    session.flush()

    t_cursor = 0
    for asset_idx, asset in enumerate(target_assets):
        dur_ms = asset.duration_ms if asset.duration_ms > 0 else 30_000
        # Legacy unscoped cuts (media_asset_id IS NULL) apply only to the primary asset so sibling clips stay intact
        local_cuts = list(excised_by_asset.get(asset.id, []))
        if asset_idx == 0 and unscoped_cuts:
            local_cuts.extend(unscoped_cuts)
        spans = _subtract_intervals(dur_ms, local_cuts, min_clip_ms=350, pad_ms=40)
        pref = pref_by_asset.get(asset.id)
        for s_in, s_out in spans:
            speed = pref.speed if pref else 1.0
            session.add(
                TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=asset.id,
                    track_name=pref.track_name if pref else "V1",
                    source_in_ms=s_in,
                    source_out_ms=s_out,
                    timeline_start_ms=t_cursor,
                    zoom_scale=pref.zoom_scale if pref else 1.0,
                    zoom_center_x=pref.zoom_center_x if pref else 0.5,
                    zoom_center_y=pref.zoom_center_y if pref else 0.5,
                    pip_corner=pref.pip_corner if pref else "bottom-right",
                    speed=speed,
                    transition_type=pref.transition_type if pref else "cut",
                    crossfade_ms=max(15, min(500, pref.crossfade_ms if pref else 20)),
                    enabled=True,
                )
            )
            t_cursor += max(100, int(round((s_out - s_in) / max(0.25, speed))))
    session.flush()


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
    for clip in sorted(
        session.exec(select(TimelineClip).where(TimelineClip.revision_id == src_rev.id)).all(),
        key=lambda c: (c.timeline_start_ms, c.source_in_ms, c.id),
    ):
        cloned_clip = TimelineClip(
            revision_id=new_rev.id,
            media_asset_id=clip.media_asset_id,
            track_name=clip.track_name,
            source_in_ms=clip.source_in_ms,
            source_out_ms=clip.source_out_ms,
            timeline_start_ms=clip.timeline_start_ms,
            zoom_scale=clip.zoom_scale,
            zoom_center_x=clip.zoom_center_x,
            zoom_center_y=clip.zoom_center_y,
            pip_corner=clip.pip_corner,
            speed=getattr(clip, "speed", 1.0),
            transition_type=getattr(clip, "transition_type", "cut"),
            crossfade_ms=clip.crossfade_ms,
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
        cloned_ov = OverlayElement(
            revision_id=new_rev.id,
            kind=ov.kind,
            start_ms=ov.start_ms,
            end_ms=ov.end_ms,
            title=ov.title,
            payload_json=ov.payload_json,
            translations_json=getattr(ov, "translations_json", "{}") or "{}",
            rendered_png_path=ov.rendered_png_path,
        )
        session.add(cloned_ov)
        overlay_id_map[ov.id] = cloned_ov.id

    project.active_revision_id = new_rev.id
    project.redo_stack_json = "[]"
    session.add(project)
    session.commit()
    session.refresh(new_rev)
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


def apply_timeline_edit(session: Session, project: Project, req: TimelineEditRequest) -> TimelineRevision:
    """Apply a transcript, cut, clip, transition, speed, or overlay edit non-destructively."""
    if not project.active_revision_id:
        raise ValueError("Project has no active timeline revision yet.")

    new_rev, clip_id_map, cut_id_map, overlay_id_map = _clone_revision_with_maps(
        session,
        project=project,
        source_rev_id=project.active_revision_id,
        summary=f"Edit: {req.action}",
    )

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
        if words:
            _rebuild_clips_from_cuts_and_words(session, rev=new_rev, project=project)

    elif req.action == "toggle_cut" and req.cut_id:
        target_cut_id = cut_id_map.get(req.cut_id, req.cut_id)
        target_cut = session.get(CutDecision, target_cut_id)
        if not target_cut or target_cut.revision_id != new_rev.id:
            raise ValueError(f"Cut decision not found: {req.cut_id}")
        target_cut.accepted = bool(req.accepted) if req.accepted is not None else not target_cut.accepted
        session.add(target_cut)
        session.flush()
        _rebuild_clips_from_cuts_and_words(session, rev=new_rev, project=project)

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

    elif req.action == "split_clip" and req.clip_id and req.split_at_ms is not None:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        split_pt = req.split_at_ms
        # Accept source-time split inside (in+350, out-350)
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
            transition_type=target_clip.transition_type,
            crossfade_ms=target_clip.crossfade_ms,
            enabled=target_clip.enabled,
        )
        target_clip.source_out_ms = split_pt
        session.add(target_clip)
        session.add(right_clip)
        session.flush()
        _repack_timeline_starts(session, new_rev.id)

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

    elif req.action == "reorder_clip" and req.clip_id and req.direction:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        ordered = sorted(
            session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all(),
            key=lambda c: (c.timeline_start_ms, c.source_in_ms, c.id),
        )
        idx = next((i for i, c in enumerate(ordered) if c.id == target_clip_id), -1)
        if idx < 0:
            raise ValueError(f"Clip not found: {req.clip_id}")
        swap_idx = idx - 1 if req.direction == "left" else idx + 1
        if 0 <= swap_idx < len(ordered):
            ordered[idx], ordered[swap_idx] = ordered[swap_idx], ordered[idx]
            _repack_timeline_starts(session, new_rev.id, ordered_clips=ordered)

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

    elif req.action == "set_speed" and req.clip_id and req.speed is not None:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if not target_clip or target_clip.revision_id != new_rev.id:
            raise ValueError(f"Clip not found: {req.clip_id}")
        target_clip.speed = max(0.5, min(4.0, float(req.speed)))
        session.add(target_clip)
        session.flush()
        _repack_timeline_starts(session, new_rev.id)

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

    elif req.action == "add_overlay":
        title = (req.overlay_title or "").strip()
        if not title:
            raise ValueError("overlay_title is required")
        ov_start = max(0, int(req.overlay_start_ms or 0))
        ov_end = max(ov_start + 500, int(req.overlay_end_ms or (ov_start + 3500)))
        session.add(
            OverlayElement(
                revision_id=new_rev.id,
                kind=req.overlay_kind or "lower-third",
                start_ms=ov_start,
                end_ms=ov_end,
                title=title[:100],
                payload_json=json.dumps({"body": (req.overlay_body or "").strip()[:240]}),
            )
        )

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

        ov_lang = (req.overlay_language or "").strip()
        if ov_lang and ov_lang != "auto":
            try:
                tr_map = json.loads(getattr(target_ov, "translations_json", "{}") or "{}")
                if not isinstance(tr_map, dict):
                    tr_map = {}
            except Exception:  # noqa: BLE001
                tr_map = {}
            raw_entry = tr_map.get(ov_lang)
            existing_entry = raw_entry if isinstance(raw_entry, dict) else {}
            next_title = (
                req.overlay_title.strip()[:100]
                if req.overlay_title is not None
                else str(existing_entry.get("title", target_ov.title))
            )
            next_body = (
                req.overlay_body.strip()[:240]
                if req.overlay_body is not None
                else str(existing_entry.get("body", json.loads(target_ov.payload_json or "{}").get("body", "")))
            )
            tr_map[ov_lang] = {"title": next_title, "body": next_body}
            target_ov.translations_json = json.dumps(tr_map, ensure_ascii=False)
            # If editing matches the project's primary language, also update the base title/body
            if req.overlay_language == project.primary_language:
                target_ov.title = next_title
                payload_obj = json.loads(target_ov.payload_json or "{}")
                payload_obj["body"] = next_body
                target_ov.payload_json = json.dumps(payload_obj, ensure_ascii=False)
        else:
            if req.overlay_title is not None and req.overlay_title.strip():
                target_ov.title = req.overlay_title.strip()[:100]
            if req.overlay_body is not None:
                payload_obj = json.loads(target_ov.payload_json or "{}")
                payload_obj["body"] = req.overlay_body.strip()[:240]
                target_ov.payload_json = json.dumps(payload_obj, ensure_ascii=False)
        session.add(target_ov)

    elif req.action == "delete_overlay" and req.overlay_id:
        target_ov_id = overlay_id_map.get(req.overlay_id, req.overlay_id)
        target_ov = session.get(OverlayElement, target_ov_id)
        if not target_ov or target_ov.revision_id != new_rev.id:
            raise ValueError(f"Overlay not found: {req.overlay_id}")
        session.delete(target_ov)

    session.commit()
    session.refresh(new_rev)
    return new_rev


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
