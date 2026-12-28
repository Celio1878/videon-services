"""8 Archetype Edit Recipes + Shorts + Subtitles (Registry-Driven)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from app.core.languages import (
    format_step_title,
    format_workout_phase_title,
    get_language_spec,
    humanize_media_stem,
    is_cjk_language,
    normalize_language_code,
    sanitize_workout_exercise_stem,
)
from app.core.ordering import order_project_assets
from app.graphics.renderer import format_workout_overlay_body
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
from app.recipes.registry import get_recipe_spec
from app.stt.provider import STTResult
from app.vision.analyzer import (
    ActiveSetWindow,
    VisionAnalysisResult,
    choose_pip_corner,
    classify_workout_segment_heuristic,
)


def _format_srt_time(ms: int) -> str:
    h, rem = divmod(max(ms, 0), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def _format_vtt_time(ms: int) -> str:
    return _format_srt_time(ms).replace(",", ".")


def _resolve_cue_text_for_lang(cue: CaptionCue, lang: str) -> str:
    if lang == cue.language:
        return cue.text
    raw_map = getattr(cue, "translations_json", "{}") or "{}"
    try:
        parsed = json.loads(raw_map)
        if isinstance(parsed, dict) and isinstance(parsed.get(lang), str) and parsed[lang].strip():
            return str(parsed[lang])
    except Exception:  # noqa: BLE001
        pass
    if cue.translated_text and lang in ("en", "pt-BR"):
        return cue.translated_text
    return cue.text


def build_subtitle_files(
    cues: list[CaptionCue],
    languages: list[str] | None = None,
) -> dict[str, dict[str, str]]:
    """Generate synced `.srt` and `.vtt` subtitle strings for source + all translated/requested languages."""
    lang_set: list[str] = []
    for base in ("pt-BR", "en"):
        if base not in lang_set:
            lang_set.append(base)
    for cue in cues:
        if cue.language and cue.language not in lang_set:
            lang_set.append(cue.language)
        try:
            tr_map = json.loads(getattr(cue, "translations_json", "{}") or "{}")
            if isinstance(tr_map, dict):
                for code in tr_map:
                    if isinstance(code, str) and code and code not in lang_set:
                        lang_set.append(code)
        except Exception:  # noqa: BLE001
            pass
    for extra in languages or []:
        norm = normalize_language_code(extra)
        if norm not in lang_set:
            lang_set.append(norm)

    out: dict[str, dict[str, str]] = {lang: {"srt": "", "vtt": ""} for lang in lang_set}
    for lang in lang_set:
        srt_lines: list[str] = []
        vtt_lines: list[str] = ["WEBVTT", ""]
        for idx, cue in enumerate(cues, start=1):
            text = _resolve_cue_text_for_lang(cue, lang)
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


def _merge_spans(spans: list[tuple[int, int]], *, merge_gap_ms: int = 0) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + merge_gap_ms:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _build_maintenance_segments_for_asset(
    *,
    asset: MediaAsset,
    asset_words: list[Any],
    active_sets: list[ActiveSetWindow],
) -> tuple[list[tuple[int, int, float, float, float, float, str]], list[tuple[int, int]]]:
    """Partition a maintenance asset into 1.0x spoken, 2x-3x bench-timelapse, and excised rest_gap spans.

    Returns (segments, rest_gaps) where each segment is:
        (source_in_ms, source_out_ms, speed, zoom, cx, cy, transition_type)
    """
    a_dur = asset.duration_ms if asset.duration_ms > 0 else 30_000
    speech_raw = [(max(0, w.start_ms - 250), min(a_dur, w.end_ms + 250)) for w in asset_words if w.end_ms > w.start_ms]
    speech_spans = _merge_spans(speech_raw, merge_gap_ms=1800)

    def _overlaps_active(s: int, e: int) -> ActiveSetWindow | None:
        best: ActiveSetWindow | None = None
        best_ov = 0
        for win in active_sets:
            ov = min(e, win.end_ms) - max(s, win.start_ms)
            if ov > best_ov:
                best_ov = ov
                best = win
        return best if best_ov >= 2000 else None

    segments: list[tuple[int, int, float, float, float, float, str]] = []
    rest_gaps: list[tuple[int, int]] = []

    if not speech_spans:
        if not active_sets:
            return [(0, a_dur, 1.0, 1.0, 0.5, 0.5, "cut")], []
        cursor = 0
        for win in active_sets:
            s_in = max(0, min(win.start_ms, a_dur))
            s_out = min(a_dur, max(s_in, win.end_ms))
            if s_in - cursor >= 1500:
                rest_gaps.append((cursor, s_in))
            dur = s_out - s_in
            if dur >= 350:
                spd = 1.0 if dur < 6000 else (2.0 if dur < 12000 else 3.0)
                tr = "crossfade" if segments else "cut"
                segments.append((s_in, s_out, spd, 1.12, win.subject_cx, win.subject_cy, tr))
            cursor = max(cursor, s_out)
        if a_dur - cursor >= 1500:
            rest_gaps.append((cursor, a_dur))
        return segments or [(0, a_dur, 1.0, 1.0, 0.5, 0.5, "cut")], rest_gaps

    cursor = 0
    for sp_s, sp_e in speech_spans:
        # Handle gap before this spoken segment
        if sp_s - cursor >= 1500:
            gap_win = _overlaps_active(cursor, sp_s)
            gap_dur = sp_s - cursor
            if gap_win is not None and gap_dur >= 6000:
                spd = 2.0 if gap_dur < 12000 else 3.0
                tr = "crossfade" if segments else "cut"
                segments.append((cursor, sp_s, spd, 1.12, gap_win.subject_cx, gap_win.subject_cy, tr))
            elif gap_dur >= 1500:
                rest_gaps.append((cursor, sp_s))
        if sp_e - sp_s >= 350:
            tr = "crossfade" if (segments and segments[-1][2] > 1.05) else "cut"
            segments.append((sp_s, sp_e, 1.0, 1.0, 0.5, 0.5, tr))
        cursor = max(cursor, sp_e)

    if a_dur - cursor >= 1500:
        tail_win = _overlaps_active(cursor, a_dur)
        tail_dur = a_dur - cursor
        if tail_win is not None and tail_dur >= 6000:
            spd = 2.0 if tail_dur < 12000 else 3.0
            segments.append((cursor, a_dur, spd, 1.12, tail_win.subject_cx, tail_win.subject_cy, "crossfade"))
        else:
            rest_gaps.append((cursor, a_dur))

    return segments or [(0, a_dur, 1.0, 1.0, 0.5, 0.5, "cut")], rest_gaps


def collect_workout_candidate_windows(
    *,
    video_assets: list[MediaAsset],
    primary_asset: MediaAsset,
    vision: VisionAnalysisResult,
    vision_by_asset_id: dict[str, VisionAnalysisResult] | None = None,
    workout_lead_in_ms: int = 1500,
    workout_rack_out_ms: int = 1000,
) -> list[tuple[MediaAsset, int, int, ActiveSetWindow, list[tuple[int, int]]]]:
    """Compute padded workout active-set windows and rest gaps per video asset."""
    out: list[tuple[MediaAsset, int, int, ActiveSetWindow, list[tuple[int, int]]]] = []
    for asset in video_assets:
        a_dur = asset.duration_ms if asset.duration_ms > 0 else 30_000
        a_vis = (vision_by_asset_id or {}).get(asset.id) or (
            vision if asset.id == primary_asset.id else VisionAnalysisResult()
        )
        raw_windows = list(a_vis.active_sets)
        if not raw_windows:
            lead = min(workout_lead_in_ms, a_dur // 8) if a_dur >= 6000 else 0
            tail = min(workout_rack_out_ms, a_dur // 10) if a_dur >= 6000 else 0
            raw_windows = [
                ActiveSetWindow(
                    start_ms=lead,
                    end_ms=max(lead + 1000, a_dur - tail),
                    peak_energy=10.0,
                    subject_cx=0.5,
                    subject_cy=0.45,
                )
            ]

        padded: list[tuple[int, int, ActiveSetWindow]] = []
        for win in raw_windows:
            if win.start_ms >= a_dur:
                continue
            s_in = max(0, win.start_ms - workout_lead_in_ms)
            s_out = min(a_dur, win.end_ms + workout_rack_out_ms)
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

        gaps: list[tuple[int, int]] = []
        gap_cursor = 0
        for s_in, s_out, _w in padded:
            if s_in - gap_cursor >= 1000:
                gaps.append((gap_cursor, s_in))
            gap_cursor = max(gap_cursor, s_out)
        if a_dur - gap_cursor >= 1000:
            gaps.append((gap_cursor, a_dur))

        for idx_p, (s_in, s_out, win) in enumerate(padded):
            out.append((asset, s_in, s_out, win, gaps if idx_p == 0 else []))
    return out


def build_archetype_rough_cut(
    session: Session,
    *,
    project: Project,
    assets: list[MediaAsset],
    stt: STTResult,
    vision: VisionAnalysisResult,
    plan: DirectorPlan,
    vision_by_asset_id: dict[str, VisionAnalysisResult] | None = None,
    workout_lead_in_ms: int = 1500,
    workout_rack_out_ms: int = 1000,
    workout_identifications: list[Any] | None = None,
) -> tuple[TimelineRevision, dict[str, Any]]:
    """Assemble an editable TimelineRevision, TranscriptWords, CaptionCues, Overlays, and 9:16 Shorts."""
    assets = order_project_assets(assets)
    spec = get_recipe_spec(project.archetype)
    video_assets = [a for a in assets if a.role != "bgm"] or assets
    non_webcam_assets = [a for a in video_assets if a.role != "webcam"] or video_assets
    primary_asset = next((a for a in non_webcam_assets if a.role in ("screen", "main")), non_webcam_assets[0])
    duration_ms = primary_asset.duration_ms if primary_asset.duration_ms > 0 else 30_000

    # For dual-cam PiP recipes, webcam stays overlaid rather than concatenated onto V1
    timeline_assets = non_webcam_assets if (spec.supports_dual_cam_pip and len(non_webcam_assets) > 0) else video_assets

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

    # 1. Persist TranscriptWords with true per-asset ownership
    for idx, w in enumerate(stt.words):
        session.add(
            TranscriptWord(
                project_id=project.id,
                media_asset_id=w.media_asset_id or primary_asset.id,
                word_index=idx,
                text=w.text,
                language=w.language,
                start_ms=w.start_ms,
                end_ms=w.end_ms,
                confidence=w.confidence,
                is_filler=w.is_filler,
            )
        )

    # 2. CutDecisions (recipe-aware; music skips mid-song silences & fillers completely)
    cuts: list[CutDecision] = []
    if spec.silence_cut_min_ms is not None:
        for sil in stt.silences:
            if sil.end_ms - sil.start_ms >= spec.silence_cut_min_ms:
                cuts.append(
                    CutDecision(
                        revision_id=rev.id,
                        media_asset_id=sil.media_asset_id or primary_asset.id,
                        reason="silence",
                        start_ms=sil.start_ms,
                        end_ms=sil.end_ms,
                        accepted=True,
                        confidence=0.92,
                    )
                )
    if spec.cut_fillers:
        for w in stt.words:
            if w.is_filler:
                cuts.append(
                    CutDecision(
                        revision_id=rev.id,
                        media_asset_id=w.media_asset_id or primary_asset.id,
                        reason="filler",
                        start_ms=w.start_ms,
                        end_ms=w.end_ms,
                        accepted=True,
                        confidence=0.86,
                    )
                )
    for c in cuts:
        session.add(c)

    # 3. Build non-destructive TimelineClips tailored to all 8 archetypes
    primary_cut_ranges = [
        (c.start_ms, c.end_ms)
        for c in cuts
        if c.accepted and (c.media_asset_id is None or c.media_asset_id == primary_asset.id)
    ]
    gym_assembled_sets: list[tuple[int, MediaAsset, int, int, int, ActiveSetWindow, TimelineClip, dict[str, Any]]] = []
    maintenance_steps: list[tuple[int, MediaAsset, int, int, int, float, TimelineClip]] = []
    t_assembled_ms = duration_ms

    primary_ov_lang = (
        normalize_language_code(project.primary_language)
        if project.primary_language and project.primary_language != "auto"
        else normalize_language_code(stt.language)
    )

    if project.archetype == "gym-workout":
        candidates = collect_workout_candidate_windows(
            video_assets=video_assets,
            primary_asset=primary_asset,
            vision=vision,
            vision_by_asset_id=vision_by_asset_id,
            workout_lead_in_ms=workout_lead_in_ms,
            workout_rack_out_ms=workout_rack_out_ms,
        )
        energies = [c[3].peak_energy for c in candidates]
        max_e = max(energies) if energies else 0.0
        sorted_e = sorted(energies)
        med_e = sorted_e[len(sorted_e) // 2] if sorted_e else 0.0

        # Resolve per-segment phase & exercise identification
        ident_map: dict[int, dict[str, Any]] = {}
        if workout_identifications:
            for item in workout_identifications:
                idx_val = int(getattr(item, "index", -1) if not isinstance(item, dict) else item.get("index", -1))
                if idx_val >= 0:
                    ident_map[idx_val] = {
                        "phase": str(
                            getattr(item, "phase", "working_set")
                            if not isinstance(item, dict)
                            else item.get("phase", "working_set")
                        ),
                        "exercise": str(
                            getattr(item, "exercise", "") if not isinstance(item, dict) else item.get("exercise", "")
                        ),
                        "confidence": float(
                            getattr(item, "confidence", 0.85)
                            if not isinstance(item, dict)
                            else item.get("confidence", 0.85)
                        ),
                        "ai_source": str(
                            getattr(item, "ai_source", "vision_llm")
                            if not isinstance(item, dict)
                            else item.get("ai_source", "vision_llm")
                        ),
                    }

        resolved_metas: list[dict[str, Any]] = []
        for idx_c, (asset, s_in, s_out, win, _gaps) in enumerate(candidates):
            if idx_c in ident_map:
                m = dict(ident_map[idx_c])
            else:
                m = classify_workout_segment_heuristic(
                    index=idx_c,
                    total_segments=len(candidates),
                    duration_ms=max(0, s_out - s_in),
                    peak_energy=win.peak_energy,
                    max_session_energy=max_e,
                    median_session_energy=med_e,
                    source_stem=Path(asset.source_path).stem,
                    language=primary_ov_lang,
                )
            if not m.get("exercise"):
                m["exercise"] = sanitize_workout_exercise_stem(
                    Path(asset.source_path).stem,
                    phase=str(m.get("phase") or "working_set"),
                    language=primary_ov_lang,
                )
            resolved_metas.append(m)

        # Safety guard: if every segment was flagged setup_rest, keep highest-energy clip enabled
        enabled_flags = [m["phase"] != "setup_rest" for m in resolved_metas]
        if resolved_metas and not any(enabled_flags):
            best_idx = max(range(len(candidates)), key=lambda i: candidates[i][3].peak_energy)
            enabled_flags[best_idx] = True

        t_cursor = 0
        for idx_c, (asset, s_in, s_out, win, gaps) in enumerate(candidates):
            for g_s, g_e in gaps:
                session.add(
                    CutDecision(
                        revision_id=rev.id,
                        media_asset_id=asset.id,
                        reason="rest_gap",
                        start_ms=g_s,
                        end_ms=g_e,
                        accepted=True,
                        confidence=0.89,
                    )
                )
            meta_seg = resolved_metas[idx_c]
            is_enabled = enabled_flags[idx_c]
            zoom = 1.10 if win.peak_energy >= 12.0 else (1.08 if idx_c % 2 == 0 else 1.06)
            clip_obj = TimelineClip(
                revision_id=rev.id,
                media_asset_id=asset.id,
                track_name="V1",
                source_in_ms=s_in,
                source_out_ms=s_out,
                timeline_start_ms=t_cursor,
                order_index=idx_c,
                zoom_scale=zoom,
                zoom_center_x=win.subject_cx,
                zoom_center_y=win.subject_cy,
                crossfade_ms=20,
                label=str(meta_seg["exercise"])[:100],
                enabled=is_enabled,
            )
            session.add(clip_obj)
            session.flush()
            gym_assembled_sets.append((idx_c + 1, asset, s_in, s_out, t_cursor, win, clip_obj, meta_seg))
            if is_enabled:
                t_cursor += max(0, s_out - s_in)
        t_assembled_ms = max(1000, t_cursor)

    elif project.archetype == "music":
        # Performance-safe: trim only dead lead-in / lead-out setup, NEVER chop mid-song rests!
        t_cursor = 0
        for idx, asset in enumerate(timeline_assets):
            a_dur = asset.duration_ms if asset.duration_ms > 0 else 30_000
            a_vis = (vision_by_asset_id or {}).get(asset.id) or (
                vision if asset.id == primary_asset.id else VisionAnalysisResult()
            )
            if a_vis.active_sets:
                s_in = max(0, min(a_vis.active_sets[0].start_ms, max(0, a_dur - 1000)))
                s_out = min(a_dur, max(s_in + 1000, a_vis.active_sets[-1].end_ms))
            else:
                s_in, s_out = 0, a_dur
            if s_in >= 1500:
                session.add(
                    CutDecision(
                        revision_id=rev.id,
                        media_asset_id=asset.id,
                        reason="lead_trim",
                        start_ms=0,
                        end_ms=s_in,
                        accepted=True,
                        confidence=0.88,
                    )
                )
            if a_dur - s_out >= 1500:
                session.add(
                    CutDecision(
                        revision_id=rev.id,
                        media_asset_id=asset.id,
                        reason="lead_trim",
                        start_ms=s_out,
                        end_ms=a_dur,
                        accepted=True,
                        confidence=0.88,
                    )
                )
            session.add(
                TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=asset.id,
                    track_name="V1",
                    source_in_ms=s_in,
                    source_out_ms=s_out,
                    timeline_start_ms=t_cursor,
                    order_index=idx,
                    zoom_scale=1.03,
                    speed=1.0,
                    transition_type="crossfade" if idx > 0 else "cut",
                    crossfade_ms=350 if idx > 0 else 20,
                )
            )
            t_cursor += max(0, s_out - s_in)
        t_assembled_ms = max(1000, t_cursor)

    elif project.archetype == "maintenance":
        # Hybrid tutorial: 1.0x spoken steps + 2x-3x auto-timelapse on long non-speaking active bench work
        t_cursor = 0
        step_counter = 0
        for asset in timeline_assets:
            a_vis = (vision_by_asset_id or {}).get(asset.id) or (
                vision if asset.id == primary_asset.id else VisionAnalysisResult()
            )
            asset_words = [w for w in stt.words if (w.media_asset_id or primary_asset.id) == asset.id]
            segs, gaps = _build_maintenance_segments_for_asset(
                asset=asset,
                asset_words=asset_words,
                active_sets=a_vis.active_sets,
            )
            for g_s, g_e in gaps:
                session.add(
                    CutDecision(
                        revision_id=rev.id,
                        media_asset_id=asset.id,
                        reason="rest_gap",
                        start_ms=g_s,
                        end_ms=g_e,
                        accepted=True,
                        confidence=0.86,
                    )
                )
            for s_in, s_out, spd, zoom, cx, cy, tr_type in segs:
                step_counter += 1
                step_clip = TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=asset.id,
                    track_name="V1",
                    source_in_ms=s_in,
                    source_out_ms=s_out,
                    timeline_start_ms=t_cursor,
                    order_index=step_counter - 1,
                    zoom_scale=zoom,
                    zoom_center_x=cx,
                    zoom_center_y=cy,
                    pip_corner="bottom-right",
                    speed=spd,
                    transition_type=tr_type,
                    crossfade_ms=300 if tr_type == "crossfade" else 20,
                    label=humanize_media_stem(Path(asset.source_path).stem)[:100],
                )
                session.add(step_clip)
                session.flush()
                maintenance_steps.append((step_counter, asset, s_in, s_out, t_cursor, spd, step_clip))
                t_cursor += max(100, int(round(max(1, s_out - s_in) / max(0.25, spd))))
        t_assembled_ms = max(1000, t_cursor)

    elif project.archetype == "code-screen" and vision.code_rois:
        t_cursor = 0
        for idx_roi, roi in enumerate(vision.code_rois):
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
                    order_index=idx_roi,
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
        for idx_peak, peak in enumerate(vision.motion_peaks_ms):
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
                    order_index=idx_peak,
                    zoom_scale=1.08,
                    pip_corner="top-left",
                    crossfade_ms=20,
                )
            )
            t_cursor += s_out - s_in
        if t_cursor == 0:
            for idx_k, (s_in, s_out) in enumerate(subtract_cut_intervals(duration_ms, primary_cut_ranges)):
                session.add(
                    TimelineClip(
                        revision_id=rev.id,
                        media_asset_id=primary_asset.id,
                        track_name="V1",
                        source_in_ms=s_in,
                        source_out_ms=s_out,
                        timeline_start_ms=t_cursor,
                        order_index=idx_k,
                        zoom_scale=1.08,
                        pip_corner="top-left",
                        crossfade_ms=20,
                    )
                )
                t_cursor += max(0, s_out - s_in)

    else:
        # talking-head / idea-pitch / react: excise accepted silence/filler cuts and apply emphasis punch-ins
        kept_spans = subtract_cut_intervals(duration_ms, primary_cut_ranges)
        if len(kept_spans) == 1 and duration_ms >= 2000:
            s0, e0 = kept_spans[0]
            mid = (s0 + e0) // 2
            kept_spans = [(s0, mid), (mid, e0)]
        t_cursor = 0
        for idx, (s_in, s_out) in enumerate(kept_spans):
            if project.archetype == "react":
                zoom = 1.0 if idx % 2 == 0 else 1.06
            elif project.archetype == "talking-head":
                zoom = 1.0 if idx % 2 == 0 else 1.12
            else:
                zoom = 1.0 if idx % 2 == 0 else 1.05
            session.add(
                TimelineClip(
                    revision_id=rev.id,
                    media_asset_id=primary_asset.id,
                    track_name="V1",
                    source_in_ms=s_in,
                    source_out_ms=s_out,
                    timeline_start_ms=t_cursor,
                    order_index=idx,
                    zoom_scale=zoom,
                    pip_corner="bottom-right",
                    crossfade_ms=20,
                )
            )
            t_cursor += max(0, s_out - s_in)
        t_assembled_ms = max(1000, t_cursor)

    # 4. CaptionCues (script-aware grouping: CJK joins without spaces by ~16 chars, Latin by 6 words)
    source_lang = normalize_language_code(stt.language)
    try:
        raw_targets = json.loads(getattr(project, "target_languages_json", "[]") or "[]")
        target_langs = [normalize_language_code(x) for x in raw_targets if isinstance(x, str)]
    except Exception:  # noqa: BLE001
        target_langs = []

    cues: list[CaptionCue] = []
    word_groups: list[list[Any]] = []
    cur_grp: list[Any] = []
    cur_cjk_chars = 0
    for w in stt.words:
        w_is_cjk = is_cjk_language(w.language)
        if not cur_grp:
            cur_grp.append(w)
            cur_cjk_chars = len(w.text)
            continue
        if w_is_cjk:
            if cur_cjk_chars + len(w.text) > 16:
                word_groups.append(cur_grp)
                cur_grp = [w]
                cur_cjk_chars = len(w.text)
            else:
                cur_grp.append(w)
                cur_cjk_chars += len(w.text)
        else:
            if len(cur_grp) >= 6:
                word_groups.append(cur_grp)
                cur_grp = [w]
            else:
                cur_grp.append(w)
    if cur_grp:
        word_groups.append(cur_grp)

    for grp in word_groups:
        if not grp:
            continue
        g_lang = normalize_language_code(grp[0].language)
        txt = "".join(w.text for w in grp) if is_cjk_language(g_lang) else " ".join(w.text for w in grp)
        tr_dict: dict[str, str] = {}
        for tr_lang, mapping in (getattr(plan, "translated_cues", None) or {}).items():
            if txt in mapping:
                tr_dict[tr_lang] = mapping[txt]
        legacy_tr = (
            plan.translated_cues_pt_to_en.get(txt)
            or tr_dict.get("en" if g_lang == "pt-BR" else "pt-BR")
            or (f"[EN] {txt}" if g_lang == "pt-BR" else f"[PT] {txt}")
        )
        cue = CaptionCue(
            project_id=project.id,
            language=g_lang,
            start_ms=grp[0].start_ms,
            end_ms=grp[-1].end_ms,
            text=txt,
            translated_text=legacy_tr,
            translations_json=json.dumps(tr_dict, ensure_ascii=False),
            words_json=json.dumps(
                [{"text": w.text, "start_ms": w.start_ms, "end_ms": w.end_ms} for w in grp],
                ensure_ascii=False,
            ),
        )
        session.add(cue)
        cues.append(cue)

    # 5. Overlays (clip-linked workout phase cards, STEP cards, minimal music title card, code/chapter cards)
    primary_ov_lang = (
        normalize_language_code(project.primary_language)
        if project.primary_language and project.primary_language != "auto"
        else source_lang
    )
    if project.archetype == "gym-workout" and gym_assembled_sets:
        # Working sets & PR sets share one sequential SET 01..N counter; stretching/warm-ups/cooldowns count separately
        def _phase_bucket(ph: str) -> str:
            return "set" if ph in ("working_set", "pr_set") else ph

        phase_totals: dict[str, int] = {}
        for _idx, _a, _si, _so, _ts, _w, c_obj, m_seg in gym_assembled_sets:
            if not c_obj.enabled:
                continue
            b = _phase_bucket(str(m_seg["phase"]))
            phase_totals[b] = phase_totals.get(b, 0) + 1

        phase_seen: dict[str, int] = {}
        for _idx, _asset, s_in, s_out, t_start, _win, clip_obj, meta_seg in gym_assembled_sets:
            ph = str(meta_seg["phase"])
            b = _phase_bucket(ph)
            if clip_obj.enabled:
                phase_seen[b] = phase_seen.get(b, 0) + 1
                p_idx = phase_seen[b]
                p_total = phase_totals.get(b, 1)
            else:
                p_idx = 1
                p_total = 1
            clip_dur = max(1000, s_out - s_in)
            ov_s = t_start + 300
            ov_e = min(t_start + 3800, t_start + max(800, clip_dur - 200))
            workout_dict = {
                "phase": ph,
                "exercise": str(meta_seg["exercise"])[:100],
                "weight": "",
                "reps": "",
                "rpe": "",
                "is_pr": ph == "pr_set",
                "confidence": float(meta_seg.get("confidence", 0.85)),
                "ai_source": str(meta_seg.get("ai_source", "heuristic")),
            }
            body_text = format_workout_overlay_body(workout_dict, fallback_body=str(meta_seg["exercise"]))
            ov_translations = {
                tl: {"title": format_workout_phase_title(ph, p_idx, p_total, tl), "body": body_text}
                for tl in dict.fromkeys([primary_ov_lang, *target_langs])
            }
            session.add(
                OverlayElement(
                    revision_id=rev.id,
                    kind="lower-third",
                    start_ms=ov_s,
                    end_ms=max(ov_s + 500, ov_e),
                    title=format_workout_phase_title(ph, p_idx, p_total, primary_ov_lang),
                    payload_json=json.dumps({"body": body_text, "workout": workout_dict}, ensure_ascii=False),
                    translations_json=json.dumps(ov_translations, ensure_ascii=False),
                    clip_id=clip_obj.id,
                    clip_offset_ms=300,
                    auto_number=True,
                )
            )
    elif project.archetype == "maintenance" and maintenance_steps:
        for step_idx, asset, s_in, s_out, t_start, spd, step_clip in maintenance_steps[:12]:
            eff_dur = max(1000, int(round((s_out - s_in) / max(0.25, spd))))
            ov_s = t_start + 300
            ov_e = min(t_start + 3800, t_start + max(800, eff_dur - 200))
            chap = plan.chapters[step_idx - 1] if step_idx - 1 < len(plan.chapters) else None
            clean_stem = humanize_media_stem(Path(asset.source_path).stem)
            label = (
                f"{chap.title_en}"
                if chap and chap.title_en
                else (
                    f"{get_language_spec(primary_ov_lang).timelapse_label} {spd:.0f}x · {clean_stem}"
                    if spd > 1.05
                    else clean_stem
                )
            )
            ov_translations = {
                tl: {
                    "title": format_step_title(step_idx, tl),
                    "body": (
                        f"{get_language_spec(tl).timelapse_label} {spd:.0f}x · {clean_stem}"
                        if (spd > 1.05 and not (chap and chap.title_en))
                        else label[:100]
                    ),
                }
                for tl in dict.fromkeys([primary_ov_lang, *target_langs])
            }
            session.add(
                OverlayElement(
                    revision_id=rev.id,
                    kind="lower-third",
                    start_ms=ov_s,
                    end_ms=max(ov_s + 500, ov_e),
                    title=format_step_title(step_idx, primary_ov_lang),
                    payload_json=json.dumps({"body": label[:100]}, ensure_ascii=False),
                    translations_json=json.dumps(ov_translations, ensure_ascii=False),
                    clip_id=step_clip.id,
                    clip_offset_ms=300,
                    auto_number=True,
                )
            )
    elif project.archetype == "music":
        # Non-intrusive intro title card only (keep performance frame clean during solos/chorus)
        ov_e = min(t_assembled_ms, 4000)
        ov_translations = {
            tl: {"title": project.name[:60], "body": get_language_spec(tl).live_session_label}
            for tl in dict.fromkeys([primary_ov_lang, *target_langs])
        }
        session.add(
            OverlayElement(
                revision_id=rev.id,
                kind="lower-third",
                start_ms=min(500, max(0, ov_e - 500)),
                end_ms=max(500, ov_e),
                title=project.name[:60],
                payload_json=json.dumps(
                    {"body": get_language_spec(primary_ov_lang).live_session_label},
                    ensure_ascii=False,
                ),
                translations_json=json.dumps(ov_translations, ensure_ascii=False),
            )
        )
    else:
        for ov_idx, ov in enumerate(plan.overlays):
            ov_s = max(0, min(ov.start_ms, max(0, t_assembled_ms - 500)))
            ov_e = max(ov_s + 500, min(ov.end_ms, t_assembled_ms))
            ov_tr: dict[str, dict[str, str]] = {}
            for tl_code, loc_copy in (getattr(plan, "localized", None) or {}).items():
                match_ov = next((x for x in loc_copy.overlays if x.index == ov_idx), None)
                if match_ov is not None:
                    ov_tr[tl_code] = {"title": match_ov.title, "body": match_ov.body}
            session.add(
                OverlayElement(
                    revision_id=rev.id,
                    kind=ov.kind,
                    start_ms=ov_s,
                    end_ms=ov_e,
                    title=ov.title,
                    payload_json=json.dumps({"body": ov.body}, ensure_ascii=False),
                    translations_json=json.dumps(ov_tr, ensure_ascii=False),
                )
            )

    # 6. 9:16 Shorts Candidates (split-screen for gaming/code-screen/react, single-face otherwise)
    layout_mode = spec.shorts_layout
    crop_json = json.dumps([{"time_ms": k.time_ms, "cx": k.center_x, "cy": k.center_y} for k in vision.face_track])
    if project.archetype == "gym-workout" and gym_assembled_sets:
        # Prefer enabled PR / working sets for 9:16 Shorts highlights
        enabled_sets = [item for item in gym_assembled_sets if item[6].enabled and item[7]["phase"] != "setup_rest"]
        pool = enabled_sets or gym_assembled_sets
        ranked_sets = sorted(
            pool,
            key=lambda item: (
                2 if item[7]["phase"] == "pr_set" else (1 if item[7]["phase"] == "working_set" else 0),
                item[5].peak_energy,
            ),
            reverse=True,
        )[:3]
        for rank, (_set_idx, asset, s_in, s_out, _t_start, win, _clip_obj, meta_seg) in enumerate(ranked_sets):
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
                    title=f"{meta_seg['exercise']} Highlight"[:120],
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

    subtitles_payload = build_subtitle_files(cues, languages=[source_lang, *target_langs])
    archetype_val = project.archetype
    metadata = {
        "archetype": archetype_val,
        "source_language": source_lang,
        "summary_en": plan.summary_en,
        "summary_pt": plan.summary_pt,
        "seo_titles_en": plan.seo_titles_en,
        "seo_titles_pt": plan.seo_titles_pt,
        "tags": plan.tags,
        "chapters": [c.model_dump() for c in plan.chapters],
        "localized": {k: v.model_dump() for k, v in (getattr(plan, "localized", None) or {}).items()},
        "subtitles": subtitles_payload,
    }
    project.active_revision_id = rev.id
    project.director_metadata_json = json.dumps(
        {k: v for k, v in metadata.items() if k != "subtitles"},
        ensure_ascii=False,
    )
    session.add(project)
    session.commit()
    session.refresh(rev)

    _ = session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev.id)).all()

    return rev, metadata
