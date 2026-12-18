"""5 Archetype Edit Recipes (gaming, code-screen, talking-head, idea-pitch, gym-workout) + Shorts + Subtitles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from app.llm.ollama import DirectorPlan
from app.models.schema import (
    CaptionCue,
    CutDecision,
    MediaAsset,
    OverlayElement,
    Project,
    ShortCandidate,
    TimelineClip,
    TimelineRevision,
    TranscriptWord,
)
from app.stt.provider import STTResult
from app.vision.analyzer import ActiveSetWindow, VisionAnalysisResult, choose_pip_corner


def _format_srt_time(ms: int) -> str:
    h, rem = divmod(max(ms, 0), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def _format_vtt_time(ms: int) -> str:
    return _format_srt_time(ms).replace(",", ".")


def build_subtitle_files(cues: list[CaptionCue]) -> dict[str, dict[str, str]]:
    """Generate synced `.srt` and `.vtt` subtitle strings for `pt-BR` and `en`."""
    out: dict[str, dict[str, str]] = {"pt-BR": {"srt": "", "vtt": ""}, "en": {"srt": "", "vtt": ""}}
    for lang in ("pt-BR", "en"):
        srt_lines: list[str] = []
        vtt_lines: list[str] = ["WEBVTT", ""]
        for idx, cue in enumerate(cues, start=1):
            text = cue.text if lang == cue.language else (cue.translated_text or cue.text)
            srt_lines.extend(
                [str(idx), f"{_format_srt_time(cue.start_ms)} --> {_format_srt_time(cue.end_ms)}", text, ""]
            )
            vtt_lines.extend([f"{_format_vtt_time(cue.start_ms)} --> {_format_vtt_time(cue.end_ms)}", text, ""])
        out[lang]["srt"] = "\n".join(srt_lines)
        out[lang]["vtt"] = "\n".join(vtt_lines)
    return out


def subtract_cut_intervals(
    duration_ms: int,
    cut_ranges: list[tuple[int, int]],
    *,
    min_clip_ms: int = 350,
    pad_ms: int = 80,
) -> list[tuple[int, int]]:
    """Subtract accepted cut intervals from `[0, duration_ms]` to produce kept clip ranges."""
    dur = max(1, duration_ms)
    if not cut_ranges:
        return [(0, dur)]

    padded: list[tuple[int, int]] = []
    for raw_s, raw_e in cut_ranges:
        s = max(0, raw_s + pad_ms)
        e = min(dur, raw_e - pad_ms)
        if e - s >= 200:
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
    for c_start, c_end in merged:
        if c_start - cursor >= min_clip_ms:
            kept.append((cursor, c_start))
        cursor = max(cursor, c_end)
    if dur - cursor >= min_clip_ms:
        kept.append((cursor, dur))

    return kept or [(0, dur)]


def build_archetype_rough_cut(
    session: Session,
    *,
    project: Project,
    assets: list[MediaAsset],
    stt: STTResult,
    vision: VisionAnalysisResult,
    plan: DirectorPlan,
    vision_by_asset_id: dict[str, VisionAnalysisResult] | None = None,
) -> tuple[TimelineRevision, dict[str, Any]]:
    """Assemble an editable TimelineRevision, TranscriptWords, CaptionCues, Overlays, and 9:16 Shorts."""
    video_assets = [a for a in assets if a.role != "bgm"] or assets
    primary_asset = next((a for a in video_assets if a.role in ("main", "screen")), video_assets[0])
    duration_ms = primary_asset.duration_ms if primary_asset.duration_ms > 0 else 30_000

    rev = TimelineRevision(
        project_id=project.id,
        parent_revision_id=project.active_revision_id,
        summary=f"AI Director rough cut ({project.archetype}, {project.target_resolution})",
        recipe_used=project.archetype,
        target_fps=60,
    )
    session.add(rev)
    session.flush()

    # Clear prior project-scoped TranscriptWords, CaptionCues, and ShortCandidates on re-run
    for old_word in session.exec(select(TranscriptWord).where(TranscriptWord.project_id == project.id)).all():
        session.delete(old_word)
    for old_cue in session.exec(select(CaptionCue).where(CaptionCue.project_id == project.id)).all():
        session.delete(old_cue)
    for old_short in session.exec(select(ShortCandidate).where(ShortCandidate.project_id == project.id)).all():
        session.delete(old_short)
    session.flush()

    # 1. Persist TranscriptWords
    for idx, w in enumerate(stt.words):
        session.add(
            TranscriptWord(
                project_id=project.id,
                media_asset_id=primary_asset.id,
                word_index=idx,
                text=w.text,
                language=w.language,
                start_ms=w.start_ms,
                end_ms=w.end_ms,
                confidence=w.confidence,
                is_filler=w.is_filler,
            )
        )

    # 2. CutDecisions (silences + fillers + archetype highlights)
    cuts: list[CutDecision] = []
    for sil in stt.silences:
        if sil.end_ms - sil.start_ms >= 500:
            cuts.append(
                CutDecision(
                    revision_id=rev.id,
                    reason="silence",
                    start_ms=sil.start_ms,
                    end_ms=sil.end_ms,
                    accepted=True,
                    confidence=0.92,
                )
            )
    for w in stt.words:
        if w.is_filler:
            cuts.append(
                CutDecision(
                    revision_id=rev.id,
                    reason="filler",
                    start_ms=w.start_ms,
                    end_ms=w.end_ms,
                    accepted=project.archetype in ("talking-head", "idea-pitch"),
                    confidence=0.86,
                )
            )
    for c in cuts:
        session.add(c)

    # 3. Build non-destructive TimelineClips tailored to the 5 archetypes
    accepted_cut_ranges = [(c.start_ms, c.end_ms) for c in cuts if c.accepted]
    gym_assembled_sets: list[tuple[int, MediaAsset, int, int, int, ActiveSetWindow]] = []
    t_assembled_ms = duration_ms
    if project.archetype == "gym-workout":
        t_cursor = 0
        set_counter = 0
        for asset in video_assets:
            a_dur = asset.duration_ms if asset.duration_ms > 0 else 30_000
            a_vis = (vision_by_asset_id or {}).get(asset.id) or (
                vision if asset.id == primary_asset.id else VisionAnalysisResult()
            )
            raw_windows = list(a_vis.active_sets)
            if not raw_windows:
                lead = min(1500, a_dur // 8) if a_dur >= 6000 else 0
                tail = min(1000, a_dur // 10) if a_dur >= 6000 else 0
                raw_windows = [
                    ActiveSetWindow(
                        start_ms=lead,
                        end_ms=max(lead + 1000, a_dur - tail),
                        peak_energy=10.0,
                        subject_cx=0.5,
                        subject_cy=0.45,
                    )
                ]

            # Pad 1.5s lead-in and 1.0s rack-out, then merge overlapping intervals within the same clip
            padded: list[tuple[int, int, ActiveSetWindow]] = []
            for win in raw_windows:
                if win.start_ms >= a_dur:
                    continue
                s_in = max(0, win.start_ms - 1500)
                s_out = min(a_dur, win.end_ms + 1000)
                if s_out - s_in < 350 and a_dur >= 350:
                    continue
                if padded and s_in <= padded[-1][1]:
                    prev_in, prev_out, prev_w = padded[-1]
                    best_w = win if win.peak_energy > prev_w.peak_energy else prev_w
                    padded[-1] = (prev_in, max(prev_out, s_out), best_w)
                else:
                    padded.append((s_in, s_out, win))
            if not padded:
                padded = [(0, a_dur, ActiveSetWindow(0, a_dur, 10.0, 0.5, 0.45))]

            # Record excised walk-in / rest gaps / walk-out as accepted CutDecisions
            gap_cursor = 0
            for s_in, s_out, _w in padded:
                if s_in - gap_cursor >= 1000:
                    session.add(
                        CutDecision(
                            revision_id=rev.id,
                            reason="rest_gap",
                            start_ms=gap_cursor,
                            end_ms=s_in,
                            accepted=True,
                            confidence=0.89,
                        )
                    )
                gap_cursor = max(gap_cursor, s_out)
            if a_dur - gap_cursor >= 1000:
                session.add(
                    CutDecision(
                        revision_id=rev.id,
                        reason="rest_gap",
                        start_ms=gap_cursor,
                        end_ms=a_dur,
                        accepted=True,
                        confidence=0.89,
                    )
                )

            for s_in, s_out, win in padded:
                set_counter += 1
                zoom = 1.10 if win.peak_energy >= 12.0 else (1.08 if set_counter % 2 == 1 else 1.06)
                session.add(
                    TimelineClip(
                        revision_id=rev.id,
                        media_asset_id=asset.id,
                        track_name="V1",
                        source_in_ms=s_in,
                        source_out_ms=s_out,
                        timeline_start_ms=t_cursor,
                        zoom_scale=zoom,
                        zoom_center_x=win.subject_cx,
                        zoom_center_y=win.subject_cy,
                        crossfade_ms=20,
                    )
                )
                gym_assembled_sets.append((set_counter, asset, s_in, s_out, t_cursor, win))
                t_cursor += max(0, s_out - s_in)
        t_assembled_ms = max(1000, t_cursor)
    elif project.archetype == "code-screen" and vision.code_rois:
        t_cursor = 0
        for roi in vision.code_rois:
            s_in = max(0, min(roi.start_ms, duration_ms - 100))
            s_out = max(s_in + 100, min(roi.end_ms, duration_ms))
            if s_out - s_in < 350 and duration_ms >= 350:
                continue
            pip_corner = choose_pip_corner(roi.center_x, roi.center_y)
            session.add(
                TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=primary_asset.id,
                    track_name="V1",
                    source_in_ms=s_in,
                    source_out_ms=s_out,
                    timeline_start_ms=t_cursor,
                    zoom_scale=roi.zoom,
                    zoom_center_x=roi.center_x,
                    zoom_center_y=roi.center_y,
                    pip_corner=pip_corner,
                    crossfade_ms=20,
                )
            )
            t_cursor += max(0, s_out - s_in)
        if t_cursor == 0:
            session.add(
                TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=primary_asset.id,
                    track_name="V1",
                    source_in_ms=0,
                    source_out_ms=duration_ms,
                    timeline_start_ms=0,
                    zoom_scale=1.15,
                    pip_corner="bottom-right",
                    crossfade_ms=20,
                )
            )
    elif project.archetype == "gaming" and vision.motion_peaks_ms:
        t_cursor = 0
        for peak in vision.motion_peaks_ms:
            s_in = max(0, peak - 4000)
            s_out = min(duration_ms, peak + 6000)
            if s_out - s_in < 350:
                continue
            session.add(
                TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=primary_asset.id,
                    track_name="V1",
                    source_in_ms=s_in,
                    source_out_ms=s_out,
                    timeline_start_ms=t_cursor,
                    zoom_scale=1.08,
                    pip_corner="top-left",
                    crossfade_ms=20,
                )
            )
            t_cursor += s_out - s_in
        if t_cursor == 0:
            for s_in, s_out in subtract_cut_intervals(duration_ms, accepted_cut_ranges):
                session.add(
                    TimelineClip(
                        revision_id=rev.id,
                        media_asset_id=primary_asset.id,
                        track_name="V1",
                        source_in_ms=s_in,
                        source_out_ms=s_out,
                        timeline_start_ms=t_cursor,
                        zoom_scale=1.08,
                        pip_corner="top-left",
                        crossfade_ms=20,
                    )
                )
                t_cursor += max(0, s_out - s_in)
    else:
        # talking-head / idea-pitch: excise accepted silence/filler cuts and apply emphasis punch-ins
        kept_spans = subtract_cut_intervals(duration_ms, accepted_cut_ranges)
        if len(kept_spans) == 1 and duration_ms >= 2000:
            s0, e0 = kept_spans[0]
            mid = (s0 + e0) // 2
            kept_spans = [(s0, mid), (mid, e0)]
        t_cursor = 0
        for idx, (s_in, s_out) in enumerate(kept_spans):
            zoom = 1.0 if idx % 2 == 0 else (1.12 if project.archetype == "talking-head" else 1.05)
            session.add(
                TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=primary_asset.id,
                    track_name="V1",
                    source_in_ms=s_in,
                    source_out_ms=s_out,
                    timeline_start_ms=t_cursor,
                    zoom_scale=zoom,
                    crossfade_ms=20,
                )
            )
            t_cursor += max(0, s_out - s_in)

    # 4. CaptionCues grouped in chunks of up to 6 words with bilingual translation
    chunk_size = 6
    cues: list[CaptionCue] = []
    for i in range(0, len(stt.words), chunk_size):
        grp = stt.words[i : i + chunk_size]
        if not grp:
            continue
        txt = " ".join(w.text for w in grp)
        translated = plan.translated_cues_pt_to_en.get(
            txt, f"[EN] {txt}" if grp[0].language == "pt-BR" else f"[PT] {txt}"
        )
        cue = CaptionCue(
            project_id=project.id,
            language=grp[0].language,
            start_ms=grp[0].start_ms,
            end_ms=grp[-1].end_ms,
            text=txt,
            translated_text=translated,
            words_json=json.dumps([{"text": w.text, "start_ms": w.start_ms, "end_ms": w.end_ms} for w in grp]),
        )
        session.add(cue)
        cues.append(cue)

    # 5. Overlays (code cards, Mermaid diagrams, lower-thirds, chapters)
    if project.archetype == "gym-workout" and gym_assembled_sets:
        for set_idx, asset, s_in, s_out, t_start, _win in gym_assembled_sets:
            clip_dur = max(1000, s_out - s_in)
            ov_s = t_start + 300
            ov_e = min(t_start + 3800, t_start + max(800, clip_dur - 200))
            session.add(
                OverlayElement(
                    revision_id=rev.id,
                    kind="lower-third",
                    start_ms=ov_s,
                    end_ms=max(ov_s + 500, ov_e),
                    title=f"SET {set_idx:02d}",
                    payload_json=json.dumps({"body": Path(asset.source_path).stem}),
                )
            )
    else:
        for ov in plan.overlays:
            ov_s = max(0, min(ov.start_ms, max(0, t_assembled_ms - 500)))
            ov_e = max(ov_s + 500, min(ov.end_ms, t_assembled_ms))
            session.add(
                OverlayElement(
                    revision_id=rev.id,
                    kind=ov.kind,
                    start_ms=ov_s,
                    end_ms=ov_e,
                    title=ov.title,
                    payload_json=json.dumps({"body": ov.body}),
                )
            )

    # 6. 9:16 Shorts Candidates (split-screen for gaming/code-screen, single-face otherwise)
    layout_mode = "split-screen" if project.archetype in ("gaming", "code-screen") else "single-face"
    crop_json = json.dumps([{"time_ms": k.time_ms, "cx": k.center_x, "cy": k.center_y} for k in vision.face_track])
    if project.archetype == "gym-workout" and gym_assembled_sets:
        ranked_sets = sorted(gym_assembled_sets, key=lambda item: item[5].peak_energy, reverse=True)[:3]
        for rank, (set_idx, asset, s_in, s_out, _t_start, win) in enumerate(ranked_sets):
            clip_dur = max(1000, s_out - s_in)
            target_len = min(45_000, max(min(15_000, clip_dur), clip_dur))
            mid = (s_in + s_out) // 2
            sh_s = max(s_in, mid - target_len // 2)
            sh_e = min(s_out, sh_s + target_len)
            sh_crop = json.dumps(
                [
                    {
                        "time_ms": sh_s,
                        "cx": round(win.subject_cx, 4),
                        "cy": round(win.subject_cy, 4),
                        "asset_id": asset.id,
                    }
                ]
            )
            session.add(
                ShortCandidate(
                    project_id=project.id,
                    title=f"Set {set_idx:02d} Highlight ({Path(asset.source_path).stem})",
                    hook_score=round(min(0.98, 0.92 - 0.04 * rank), 2),
                    start_ms=sh_s,
                    end_ms=max(sh_s + 500, sh_e),
                    layout_mode="single-face",
                    crop_keyframes_json=sh_crop,
                    approved=True,
                )
            )
    else:
        shorts_to_add = plan.shorts or []
        if not shorts_to_add:
            peak_center = vision.motion_peaks_ms[0] if vision.motion_peaks_ms else duration_ms // 2
            s_start = max(0, min(peak_center - 15_000, max(0, duration_ms - 1000)))
            s_end = min(duration_ms, s_start + 30_000)
            session.add(
                ShortCandidate(
                    project_id=project.id,
                    title=f"{project.name} Highlight",
                    hook_score=0.84,
                    start_ms=s_start,
                    end_ms=max(s_start + 500, s_end),
                    layout_mode=layout_mode,
                    crop_keyframes_json=crop_json,
                    approved=True,
                )
            )
        for sh in shorts_to_add:
            sh_s = max(0, min(sh.start_ms, max(0, duration_ms - 500)))
            sh_e = max(sh_s + 500, min(sh.end_ms, duration_ms))
            session.add(
                ShortCandidate(
                    project_id=project.id,
                    title=sh.title_en,
                    hook_score=sh.hook_score,
                    start_ms=sh_s,
                    end_ms=sh_e,
                    layout_mode=layout_mode,
                    crop_keyframes_json=crop_json,
                    approved=True,
                )
            )

    subtitles_payload = build_subtitle_files(cues)
    archetype_val = project.archetype
    project.active_revision_id = rev.id
    session.add(project)
    session.commit()
    session.refresh(rev)

    # Clear unused select import warning if any
    _ = session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev.id)).all()

    metadata = {
        "archetype": archetype_val,
        "summary_en": plan.summary_en,
        "summary_pt": plan.summary_pt,
        "seo_titles_en": plan.seo_titles_en,
        "seo_titles_pt": plan.seo_titles_pt,
        "tags": plan.tags,
        "chapters": [c.model_dump() for c in plan.chapters],
        "subtitles": subtitles_payload,
    }
    return rev, metadata
