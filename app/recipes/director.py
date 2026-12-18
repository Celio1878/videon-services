"""4 Archetype Edit Recipes (`gaming`, `code-screen`, `talking-head`, `idea-pitch`) + Shorts + Bilingual Subtitles."""

from __future__ import annotations

import json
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
from app.vision.analyzer import VisionAnalysisResult, choose_pip_corner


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


def build_archetype_rough_cut(
    session: Session,
    *,
    project: Project,
    assets: list[MediaAsset],
    stt: STTResult,
    vision: VisionAnalysisResult,
    plan: DirectorPlan,
) -> tuple[TimelineRevision, dict[str, Any]]:
    """Assemble an editable TimelineRevision, TranscriptWords, CaptionCues, Overlays, and 9:16 Shorts."""
    primary_asset = next((a for a in assets if a.role in ("main", "screen")), assets[0])
    duration_ms = max(primary_asset.duration_ms, 30_000)

    rev = TimelineRevision(
        project_id=project.id,
        parent_revision_id=project.active_revision_id,
        summary=f"AI Director rough cut ({project.archetype}, 1440p60)",
        recipe_used=project.archetype,
        target_fps=60,
    )
    session.add(rev)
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

    # 3. Build non-destructive TimelineClips tailored to the 4 archetypes
    if project.archetype == "code-screen" and vision.code_rois:
        t_cursor = 0
        for roi in vision.code_rois:
            pip_corner = choose_pip_corner(roi.center_x, roi.center_y)
            session.add(
                TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=primary_asset.id,
                    track_name="V1",
                    source_in_ms=roi.start_ms,
                    source_out_ms=roi.end_ms,
                    timeline_start_ms=t_cursor,
                    zoom_scale=roi.zoom,
                    zoom_center_x=roi.center_x,
                    zoom_center_y=roi.center_y,
                    pip_corner=pip_corner,
                    crossfade_ms=20,
                )
            )
            t_cursor += max(0, roi.end_ms - roi.start_ms)
    elif project.archetype == "gaming" and vision.motion_peaks_ms:
        t_cursor = 0
        for peak in vision.motion_peaks_ms:
            s_in = max(0, peak - 4000)
            s_out = min(duration_ms, peak + 6000)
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
    else:
        # talking-head / idea-pitch: punch-in zooms on emphasis boundaries
        mid = duration_ms // 2
        session.add(
            TimelineClip(
                revision_id=rev.id,
                media_asset_id=primary_asset.id,
                track_name="V1",
                source_in_ms=0,
                source_out_ms=mid,
                timeline_start_ms=0,
                zoom_scale=1.0,
                crossfade_ms=20,
            )
        )
        session.add(
            TimelineClip(
                revision_id=rev.id,
                media_asset_id=primary_asset.id,
                track_name="V1",
                source_in_ms=mid,
                source_out_ms=duration_ms,
                timeline_start_ms=mid,
                zoom_scale=1.12 if project.archetype == "talking-head" else 1.05,
                crossfade_ms=20,
            )
        )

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
    for ov in plan.overlays:
        session.add(
            OverlayElement(
                revision_id=rev.id,
                kind=ov.kind,
                start_ms=ov.start_ms,
                end_ms=ov.end_ms,
                title=ov.title,
                payload_json=json.dumps({"body": ov.body}),
            )
        )

    # 6. 9:16 Shorts Candidates (split-screen for gaming/code-screen, single-face otherwise)
    layout_mode = "split-screen" if project.archetype in ("gaming", "code-screen") else "single-face"
    crop_json = json.dumps([{"time_ms": k.time_ms, "cx": k.center_x, "cy": k.center_y} for k in vision.face_track])
    shorts_to_add = plan.shorts or []
    for sh in shorts_to_add:
        session.add(
            ShortCandidate(
                project_id=project.id,
                title=sh.title_en,
                hook_score=sh.hook_score,
                start_ms=sh.start_ms,
                end_ms=sh.end_ms,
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
