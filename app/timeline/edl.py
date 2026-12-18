"""Transcript-driven EDL editing engine with 15-30 ms anti-click crossfades and undo/redo."""

from __future__ import annotations

import json

from sqlmodel import Session, select

from app.models.dto import TimelineEditRequest
from app.models.schema import (
    CutDecision,
    OverlayElement,
    Project,
    TimelineClip,
    TimelineRevision,
    TranscriptWord,
)


def _clone_revision_with_maps(
    session: Session,
    *,
    project: Project,
    source_rev_id: str,
    summary: str,
) -> tuple[TimelineRevision, dict[str, str], dict[str, str]]:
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
    for clip in session.exec(select(TimelineClip).where(TimelineClip.revision_id == src_rev.id)).all():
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
            crossfade_ms=clip.crossfade_ms,
            enabled=clip.enabled,
        )
        session.add(cloned_clip)
        clip_id_map[clip.id] = cloned_clip.id

    cut_id_map: dict[str, str] = {}
    for cut in session.exec(select(CutDecision).where(CutDecision.revision_id == src_rev.id)).all():
        cloned_cut = CutDecision(
            revision_id=new_rev.id,
            reason=cut.reason,
            start_ms=cut.start_ms,
            end_ms=cut.end_ms,
            accepted=cut.accepted,
            confidence=cut.confidence,
        )
        session.add(cloned_cut)
        cut_id_map[cut.id] = cloned_cut.id

    for ov in session.exec(select(OverlayElement).where(OverlayElement.revision_id == src_rev.id)).all():
        session.add(
            OverlayElement(
                revision_id=new_rev.id,
                kind=ov.kind,
                start_ms=ov.start_ms,
                end_ms=ov.end_ms,
                title=ov.title,
                payload_json=ov.payload_json,
                rendered_png_path=ov.rendered_png_path,
            )
        )

    project.active_revision_id = new_rev.id
    project.redo_stack_json = "[]"
    session.add(project)
    session.commit()
    session.refresh(new_rev)
    return new_rev, clip_id_map, cut_id_map


def clone_revision(
    session: Session,
    *,
    project: Project,
    source_rev_id: str,
    summary: str,
) -> TimelineRevision:
    """Create an immutable child TimelineRevision copying clips, cuts, and overlays."""
    new_rev, _clip_map, _cut_map = _clone_revision_with_maps(
        session,
        project=project,
        source_rev_id=source_rev_id,
        summary=summary,
    )
    return new_rev


def apply_timeline_edit(session: Session, project: Project, req: TimelineEditRequest) -> TimelineRevision:
    """Apply a transcript or timeline edit non-destructively, returning the new active revision."""
    if not project.active_revision_id:
        raise ValueError("Project has no active timeline revision yet.")

    new_rev, clip_id_map, cut_id_map = _clone_revision_with_maps(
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
        # Recompute enabled/split clips from remaining non-deleted intervals
        if words:
            deleted_ranges = [(w.start_ms, w.end_ms) for w in words if mark_deleted]
            existing_clips = list(
                session.exec(select(TimelineClip).where(TimelineClip.revision_id == new_rev.id)).all()
            )
            if mark_deleted:
                t_cursor = 0
                for clip in existing_clips:
                    if not clip.enabled:
                        continue
                    segments: list[tuple[int, int]] = [(clip.source_in_ms, clip.source_out_ms)]
                    for del_s, del_e in deleted_ranges:
                        next_segs: list[tuple[int, int]] = []
                        for s_in, s_out in segments:
                            if del_e <= s_in or del_s >= s_out:
                                next_segs.append((s_in, s_out))
                            else:
                                if del_s - s_in >= 200:
                                    next_segs.append((s_in, del_s))
                                if s_out - del_e >= 200:
                                    next_segs.append((del_e, s_out))
                        segments = next_segs
                    if len(segments) == 1 and segments[0] == (clip.source_in_ms, clip.source_out_ms):
                        clip.timeline_start_ms = t_cursor
                        clip.crossfade_ms = max(15, min(30, clip.crossfade_ms))
                        session.add(clip)
                        t_cursor += max(0, clip.source_out_ms - clip.source_in_ms)
                    else:
                        session.delete(clip)
                        for s_in, s_out in segments:
                            session.add(
                                TimelineClip(
                                    revision_id=new_rev.id,
                                    media_asset_id=clip.media_asset_id,
                                    track_name=clip.track_name,
                                    source_in_ms=s_in,
                                    source_out_ms=s_out,
                                    timeline_start_ms=t_cursor,
                                    zoom_scale=clip.zoom_scale,
                                    zoom_center_x=clip.zoom_center_x,
                                    zoom_center_y=clip.zoom_center_y,
                                    pip_corner=clip.pip_corner,
                                    crossfade_ms=max(15, min(30, clip.crossfade_ms)),
                                    enabled=True,
                                )
                            )
                            t_cursor += max(0, s_out - s_in)
            else:
                for clip in existing_clips:
                    clip.enabled = True
                    clip.crossfade_ms = max(15, min(30, clip.crossfade_ms))
                    session.add(clip)

    elif req.action == "toggle_cut" and req.cut_id:
        target_cut_id = cut_id_map.get(req.cut_id, req.cut_id)
        target_cut = session.get(CutDecision, target_cut_id)
        if target_cut and target_cut.revision_id == new_rev.id:
            target_cut.accepted = bool(req.accepted) if req.accepted is not None else not target_cut.accepted
            session.add(target_cut)

    elif req.action == "set_zoom" and req.clip_id:
        target_clip_id = clip_id_map.get(req.clip_id, req.clip_id)
        target_clip = session.get(TimelineClip, target_clip_id)
        if target_clip and target_clip.revision_id == new_rev.id:
            if req.zoom_scale is not None:
                target_clip.zoom_scale = req.zoom_scale
            if req.zoom_center_x is not None:
                target_clip.zoom_center_x = req.zoom_center_x
            if req.zoom_center_y is not None:
                target_clip.zoom_center_y = req.zoom_center_y
            session.add(target_clip)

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
