"""VisionAnalyzer protocol, EMA/Kalman face crop smoother, and OpenCV/PySceneDetect/RapidOCR adapter."""

from __future__ import annotations

import asyncio
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from app.core.languages import sanitize_workout_exercise_stem
from app.ingest.runner import MediaRunner


@dataclass(frozen=True)
class WorkoutVisionTuning:
    min_set_ms: int = 3500
    merge_gap_ms: int = 6000
    spread_factor: float = 0.35


WORKOUT_TUNING_PRESETS: dict[str, WorkoutVisionTuning] = {
    "standard": WorkoutVisionTuning(min_set_ms=3500, merge_gap_ms=6000, spread_factor=0.35),
    "explosive_1rm": WorkoutVisionTuning(min_set_ms=1800, merge_gap_ms=4500, spread_factor=0.25),
    "isometric_slow": WorkoutVisionTuning(min_set_ms=4500, merge_gap_ms=10000, spread_factor=0.18),
}


def resolve_workout_tuning(preset: str = "standard") -> WorkoutVisionTuning:
    return WORKOUT_TUNING_PRESETS.get(preset, WORKOUT_TUNING_PRESETS["standard"])


def _matches_phase(
    tokens: set[str],
    norm: str,
    *,
    exact: tuple[str, ...] = (),
    prefixes: tuple[str, ...] = (),
    phrases: tuple[str, ...] = (),
) -> bool:
    if any(t in exact for t in tokens):
        return True
    if any(any(t.startswith(p) for t in tokens) for p in prefixes):
        return True
    padded = f" {norm} "
    return any(f" {ph} " in padded for ph in phrases)


def classify_workout_segment_heuristic(
    *,
    index: int,
    total_segments: int,
    duration_ms: int,
    peak_energy: float,
    max_session_energy: float,
    median_session_energy: float,
    source_stem: str,
    language: str = "en",
) -> dict[str, Any]:
    """Deterministic 0-LLM classifier for workout segments (phase + sanitized exercise label)."""
    low_stem = (source_stem or "").lower()
    raw_tokens = re.findall(r"[a-z0-9]+", low_stem)
    tokens = set(raw_tokens)
    norm = " ".join(raw_tokens)
    phase = "working_set"
    confidence = 0.72

    if _matches_phase(
        tokens,
        norm,
        exact=("foam", "yoga"),
        prefixes=("stretch", "mobil", "along"),
        phrases=("hip opener", "band pull"),
    ):
        phase = "stretching"
        confidence = 0.90
    elif _matches_phase(
        tokens,
        norm,
        exact=("prep", "feeder"),
        prefixes=("warm", "aquec"),
        phrases=("empty bar", "barbell warmup", "warm up"),
    ):
        phase = "warmup"
        confidence = 0.88
    elif _matches_phase(
        tokens,
        norm,
        exact=("cool", "volta", "recovery", "decompression"),
        prefixes=("cooldown", "desaquec"),
        phrases=("cool down",),
    ):
        phase = "cooldown"
        confidence = 0.88
    elif _matches_phase(
        tokens,
        norm,
        exact=("setup", "plate", "plates", "load", "loading", "rest", "walk", "camera"),
        prefixes=("preparo", "descanso"),
        phrases=("plate load", "walk in", "walk out"),
    ):
        phase = "setup_rest"
        confidence = 0.84
    elif _matches_phase(
        tokens,
        norm,
        exact=("pr", "1rm", "max", "record", "recorde"),
        phrases=("heavy single", "personal record"),
    ):
        phase = "pr_set"
        confidence = 0.86
    elif total_segments >= 2 and max_session_energy > 0.0:
        if median_session_energy > 0.0 and peak_energy < 0.22 * median_session_energy and duration_ms < 10_000:
            phase = "setup_rest"
            confidence = 0.68
        elif total_segments >= 3 and index == 0 and peak_energy < 0.58 * max_session_energy and duration_ms >= 8_000:
            phase = "stretching" if peak_energy < 0.42 * max_session_energy else "warmup"
            confidence = 0.64
        elif total_segments >= 3 and index == 1 and peak_energy < 0.62 * max_session_energy and duration_ms >= 6_000:
            phase = "warmup"
            confidence = 0.62

    exercise = sanitize_workout_exercise_stem(source_stem, phase=phase, language=language)
    return {
        "phase": phase,
        "exercise": exercise,
        "confidence": confidence,
        "ai_source": "heuristic",
    }


@dataclass(frozen=True)
class CropKeyframe:
    time_ms: int
    center_x: float
    center_y: float
    zoom: float = 1.0


@dataclass(frozen=True)
class CodeROIBox:
    start_ms: int
    end_ms: int
    center_x: float
    center_y: float
    zoom: float
    pip_corner: str = "bottom-right"


@dataclass(frozen=True)
class ActiveSetWindow:
    start_ms: int
    end_ms: int
    peak_energy: float
    subject_cx: float = 0.5
    subject_cy: float = 0.45


@dataclass(frozen=True)
class VisionAnalysisResult:
    shot_boundaries_ms: list[int] = field(default_factory=list)
    motion_peaks_ms: list[int] = field(default_factory=list)
    face_track: list[CropKeyframe] = field(default_factory=list)
    code_rois: list[CodeROIBox] = field(default_factory=list)
    active_sets: list[ActiveSetWindow] = field(default_factory=list)


def _compute_motion_centroid(diff: npt.NDArray[Any]) -> tuple[float, float]:
    """Compute intensity-weighted (cx, cy) centroid of active frame-diff pixels in [0, 1]."""
    h, w = diff.shape[:2]
    if h <= 0 or w <= 0:
        return (0.5, 0.45)
    mask = diff > 18
    if int(np.count_nonzero(mask)) <= 20:
        return (0.5, 0.45)
    weights = np.where(mask, diff.astype(np.float32), 0.0)
    total = float(np.sum(weights))
    if total <= 1e-6:
        return (0.5, 0.45)
    ys, xs = np.nonzero(mask)
    w_vals = weights[ys, xs]
    cx = float(np.sum(xs * w_vals) / total) / float(w)
    cy = float(np.sum(ys * w_vals) / total) / float(h)
    return (round(min(max(cx, 0.15), 0.85), 4), round(min(max(cy, 0.15), 0.85), 4))


def detect_active_sets_from_energy(
    samples: list[tuple[int, float, float, float]],
    duration_ms: int,
    *,
    min_set_ms: int = 3500,
    merge_gap_ms: int = 6000,
    spread_factor: float = 0.35,
) -> list[ActiveSetWindow]:
    """Separate sustained lifting sets from static walk-in, rest gaps, and walk-out dead time."""
    dur = max(1000, duration_ms)
    if not samples:
        return [ActiveSetWindow(start_ms=0, end_ms=dur, peak_energy=1.0, subject_cx=0.5, subject_cy=0.45)]

    times = np.array([s[0] for s in samples], dtype=np.int64)
    energies = np.array([s[1] for s in samples], dtype=np.float32)
    cxs = np.array([s[2] for s in samples], dtype=np.float32)
    cys = np.array([s[3] for s in samples], dtype=np.float32)

    # Long-video consolidation (5+ min recordings): reduce micro-fragmentation into clean sets
    if duration_ms > 300_000:
        min_set_ms = max(min_set_ms, 5000)
        merge_gap_ms = max(merge_gap_ms, 9000)
        smooth_target_ms = 4000.0
    else:
        smooth_target_ms = 3000.0

    avg_step_ms = max(250, int((times[-1] - times[0]) / max(1, len(times) - 1))) if len(times) > 1 else 1000
    win_n = max(1, min(len(energies), int(round(smooth_target_ms / avg_step_ms))))
    if win_n > 1:
        kernel = np.ones(win_n, dtype=np.float32) / float(win_n)
        smooth = np.convolve(energies, kernel, mode="same")
    else:
        smooth = energies

    p25 = float(np.percentile(smooth, 25))
    p85 = float(np.percentile(smooth, 85))
    spread = p85 - p25

    if spread < 0.35:
        trim_in = min(1500, int(dur * 0.1)) if dur >= 8000 else 0
        trim_out = max(trim_in + 1000, dur - min(1000, int(dur * 0.08))) if dur >= 8000 else dur
        total_e = float(np.sum(energies))
        cx = float(np.sum(cxs * energies) / total_e) if total_e > 1e-6 else 0.5
        cy = float(np.sum(cys * energies) / total_e) if total_e > 1e-6 else 0.45
        return [
            ActiveSetWindow(
                start_ms=trim_in,
                end_ms=trim_out,
                peak_energy=round(float(np.max(energies)), 3),
                subject_cx=round(min(max(cx, 0.15), 0.85), 4),
                subject_cy=round(min(max(cy, 0.15), 0.85), 4),
            )
        ]

    thresh = max(p25 + spread_factor * spread, float(np.mean(smooth)) * 0.85)
    raw_spans: list[tuple[int, int]] = []
    in_set = False
    seg_start = 0
    for idx, val in enumerate(smooth):
        if val >= thresh and not in_set:
            in_set = True
            seg_start = idx
        elif val < thresh and in_set:
            in_set = False
            raw_spans.append((seg_start, max(seg_start, idx - 1)))
    if in_set:
        raw_spans.append((seg_start, len(smooth) - 1))

    # Merge spans separated by < merge_gap_ms (brief intra-set rest pauses)
    merged_idx: list[tuple[int, int]] = []
    for s_i, e_i in raw_spans:
        if not merged_idx:
            merged_idx.append((s_i, e_i))
            continue
        prev_s, prev_e = merged_idx[-1]
        if int(times[s_i]) - int(times[prev_e]) <= merge_gap_ms:
            merged_idx[-1] = (prev_s, e_i)
        else:
            merged_idx.append((s_i, e_i))

    # Cap excessive noisy sets (> 16 per single clip) by merging the smallest gap pairs
    while len(merged_idx) > 16:
        best_gap_pos = min(
            range(len(merged_idx) - 1),
            key=lambda i: int(times[merged_idx[i + 1][0]]) - int(times[merged_idx[i][1]]),
        )
        left_s, _left_e = merged_idx[best_gap_pos]
        _right_s, right_e = merged_idx[best_gap_pos + 1]
        merged_idx[best_gap_pos : best_gap_pos + 2] = [(left_s, right_e)]

    windows: list[ActiveSetWindow] = []
    for s_i, e_i in merged_idx:
        s_ms = int(times[s_i])
        e_ms = min(dur, int(times[e_i]) + avg_step_ms)
        if e_ms - s_ms < min_set_ms:
            continue
        sl_e = energies[s_i : e_i + 1]
        w_sum = float(np.sum(sl_e))
        cx = float(np.sum(cxs[s_i : e_i + 1] * sl_e) / w_sum) if w_sum > 1e-6 else 0.5
        cy = float(np.sum(cys[s_i : e_i + 1] * sl_e) / w_sum) if w_sum > 1e-6 else 0.45
        windows.append(
            ActiveSetWindow(
                start_ms=s_ms,
                end_ms=e_ms,
                peak_energy=round(float(np.max(sl_e)), 3),
                subject_cx=round(min(max(cx, 0.15), 0.85), 4),
                subject_cy=round(min(max(cy, 0.15), 0.85), 4),
            )
        )

    if not windows:
        peak_idx = int(np.argmax(smooth))
        peak_t = int(times[peak_idx])
        s_ms = max(0, peak_t - 10_000)
        e_ms = min(dur, max(s_ms + 1000, peak_t + 10_000))
        return [
            ActiveSetWindow(
                start_ms=s_ms,
                end_ms=e_ms,
                peak_energy=round(float(energies[peak_idx]), 3),
                subject_cx=round(float(cxs[peak_idx]), 4),
                subject_cy=round(float(cys[peak_idx]), 4),
            )
        ]
    return windows


def detect_music_performance_bounds(
    samples: list[tuple[int, float, float, float]],
    duration_ms: int,
    *,
    pad_ms: int = 1500,
) -> list[ActiveSetWindow]:
    """Return a single continuous performance window trimming only dead lead-in / lead-out setup."""
    dur = max(1000, duration_ms)
    if not samples:
        return [ActiveSetWindow(start_ms=0, end_ms=dur, peak_energy=1.0, subject_cx=0.5, subject_cy=0.45)]

    times = np.array([s[0] for s in samples], dtype=np.int64)
    energies = np.array([s[1] for s in samples], dtype=np.float32)
    cxs = np.array([s[2] for s in samples], dtype=np.float32)
    cys = np.array([s[3] for s in samples], dtype=np.float32)

    p20 = float(np.percentile(energies, 20))
    p80 = float(np.percentile(energies, 80))
    spread = p80 - p20
    if spread < 0.25:
        total_e = float(np.sum(energies))
        cx = float(np.sum(cxs * energies) / total_e) if total_e > 1e-6 else 0.5
        cy = float(np.sum(cys * energies) / total_e) if total_e > 1e-6 else 0.45
        return [
            ActiveSetWindow(
                start_ms=0,
                end_ms=dur,
                peak_energy=round(float(np.max(energies)), 3),
                subject_cx=round(min(max(cx, 0.15), 0.85), 4),
                subject_cy=round(min(max(cy, 0.15), 0.85), 4),
            )
        ]

    thresh = p20 + 0.2 * spread
    active_idx = np.nonzero(energies >= thresh)[0]
    if active_idx.size == 0:
        return [ActiveSetWindow(start_ms=0, end_ms=dur, peak_energy=float(np.max(energies)))]

    first_ms = int(times[int(active_idx[0])])
    last_ms = int(times[int(active_idx[-1])])
    s_ms = max(0, first_ms - pad_ms)
    e_ms = min(dur, max(s_ms + 1000, last_ms + pad_ms))
    sl_e = energies[int(active_idx[0]) : int(active_idx[-1]) + 1]
    w_sum = float(np.sum(sl_e))
    cx = float(np.sum(cxs[int(active_idx[0]) : int(active_idx[-1]) + 1] * sl_e) / w_sum) if w_sum > 1e-6 else 0.5
    cy = float(np.sum(cys[int(active_idx[0]) : int(active_idx[-1]) + 1] * sl_e) / w_sum) if w_sum > 1e-6 else 0.45
    return [
        ActiveSetWindow(
            start_ms=s_ms,
            end_ms=e_ms,
            peak_energy=round(float(np.max(sl_e)), 3),
            subject_cx=round(min(max(cx, 0.15), 0.85), 4),
            subject_cy=round(min(max(cy, 0.15), 0.85), 4),
        )
    ]


def smooth_crop_track(points: list[CropKeyframe], alpha: float = 0.25) -> list[CropKeyframe]:
    """Apply exponential moving average damping so 9:16 face crops never jitter frame-to-frame."""
    if not points:
        return []
    smoothed: list[CropKeyframe] = [points[0]]
    cx, cy, z = points[0].center_x, points[0].center_y, points[0].zoom
    for pt in points[1:]:
        cx = alpha * pt.center_x + (1.0 - alpha) * cx
        cy = alpha * pt.center_y + (1.0 - alpha) * cy
        z = alpha * pt.zoom + (1.0 - alpha) * z
        smoothed.append(
            CropKeyframe(
                time_ms=pt.time_ms,
                center_x=round(min(max(cx, 0.0), 1.0), 4),
                center_y=round(min(max(cy, 0.0), 1.0), 4),
                zoom=round(z, 3),
            )
        )
    return smoothed


def choose_pip_corner(roi_x: float, roi_y: float) -> str:
    """Place webcam PiP in the opposite quadrant from active IDE/terminal code."""
    horiz = "left" if roi_x >= 0.5 else "right"
    vert = "top" if roi_y >= 0.5 else "bottom"
    return f"{vert}-{horiz}"


class VisionAnalyzer(Protocol):
    async def analyze(
        self,
        media_path: str,
        *,
        archetype: str,
        workout_preset: str = "standard",
    ) -> VisionAnalysisResult: ...
    async def unload(self) -> None: ...


_SCDET_TIME_RE = re.compile(r"lavfi\.scd\.time:\s*([0-9.]+)")


async def ffmpeg_scdet_fallback(media_path: str, runner: MediaRunner | None) -> VisionAnalysisResult:
    """Zero-extra fallback detecting real shot boundaries via FFmpeg scdet."""
    if runner is None or not runner.capabilities().ffmpeg_available:
        return VisionAnalysisResult()
    try:
        res = await runner.run_ffmpeg(
            ["-i", media_path, "-vf", "scdet=t=10.0", "-f", "null", "-"],
            timeout_sec=120.0,
        )
    except RuntimeError:
        return VisionAnalysisResult()

    shots = [0]
    for line in res.stderr.splitlines():
        m = _SCDET_TIME_RE.search(line)
        if m:
            ms = int(float(m.group(1)) * 1000)
            if ms > shots[-1] + 500:
                shots.append(ms)
    return VisionAnalysisResult(shot_boundaries_ms=shots, motion_peaks_ms=shots[1:4])


async def ffmpeg_gym_motion_fallback(
    media_path: str,
    runner: MediaRunner | None,
    *,
    archetype: str = "gym-workout",
    workout_preset: str = "standard",
) -> VisionAnalysisResult:
    """Zero-extra fallback extracting 1fps grayscale frames via FFmpeg for motion/set/performance detection."""
    if runner is None or not runner.capabilities().ffmpeg_available:
        return VisionAnalysisResult()
    w, h = 160, 90
    frame_bytes = w * h
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_path = Path(tmpdir) / "frames.gray"
        try:
            await runner.run_ffmpeg(
                ["-i", media_path, "-vf", f"fps=1,scale={w}:{h},format=gray", "-f", "rawvideo", str(raw_path)],
                timeout_sec=120.0,
            )
        except RuntimeError:
            return await ffmpeg_scdet_fallback(media_path, runner)
        if not raw_path.exists():
            return await ffmpeg_scdet_fallback(media_path, runner)
        raw_bytes = raw_path.read_bytes()

    n_frames = len(raw_bytes) // frame_bytes
    if n_frames < 2:
        return await ffmpeg_scdet_fallback(media_path, runner)

    frames = np.frombuffer(raw_bytes[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, h, w))
    samples: list[tuple[int, float, float, float]] = []
    track: list[CropKeyframe] = []
    for idx in range(1, n_frames):
        diff = np.abs(frames[idx].astype(np.int16) - frames[idx - 1].astype(np.int16)).astype(np.uint8)
        score = float(np.mean(diff))
        cx, cy = _compute_motion_centroid(diff)
        t_ms = idx * 1000
        samples.append((t_ms, score, cx, cy))
        track.append(CropKeyframe(time_ms=t_ms, center_x=cx, center_y=cy, zoom=1.04))

    duration_ms = n_frames * 1000
    if archetype == "music":
        active_sets = detect_music_performance_bounds(samples, duration_ms)
    elif archetype == "maintenance":
        active_sets = detect_active_sets_from_energy(samples, duration_ms, min_set_ms=4000, merge_gap_ms=4000)
    else:
        tuning = resolve_workout_tuning(workout_preset)
        active_sets = detect_active_sets_from_energy(
            samples,
            duration_ms,
            min_set_ms=tuning.min_set_ms,
            merge_gap_ms=tuning.merge_gap_ms,
            spread_factor=tuning.spread_factor,
        )
    motion_peaks = [int((w_s.start_ms + w_s.end_ms) // 2) for w_s in active_sets]
    return VisionAnalysisResult(
        shot_boundaries_ms=[0, *[w_s.start_ms for w_s in active_sets if w_s.start_ms > 0]],
        motion_peaks_ms=motion_peaks,
        face_track=smooth_crop_track(track, alpha=0.2),
        active_sets=active_sets,
    )


def _apply_orientation_if_needed(frame: Any, orient_meta_deg: int, auto_enabled: bool) -> Any:
    """Rotate frame explicitly when OpenCV build does not auto-apply QuickTime Display Matrix rotation."""
    if auto_enabled or orient_meta_deg not in (90, 180, 270):
        return frame
    import cv2

    if orient_meta_deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if orient_meta_deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)


class AnalyzeFn(Protocol):
    async def __call__(
        self,
        media_path: str,
        *,
        archetype: str,
        workout_preset: str = "standard",
    ) -> VisionAnalysisResult: ...


@dataclass
class VisionAnalyzerHandle:
    """Zero-method handle exposing closure-backed OpenCV vision analysis functions."""

    analyze: AnalyzeFn
    unload: Any
    unloaded: bool = False


def create_opencv_vision_analyzer(
    media_runner: MediaRunner | None = None,
    *,
    models_dir: Path | None = None,
) -> VisionAnalyzerHandle:
    """Create an open-source OpenCV YuNet/Haar + HSV histogram scene-cut + FFmpeg scdet analyzer handle."""

    def _find_yunet_model() -> Path | None:
        candidates = [
            *([] if models_dir is None else [models_dir / "face_detection_yunet_2023mar.onnx"]),
            Path("./data/models/face_detection_yunet_2023mar.onnx"),
        ]
        return next((p for p in candidates if p.is_file()), None)

    def _analyze_sync(
        media_path: str,
        *,
        archetype: str,
        workout_preset: str = "standard",
    ) -> VisionAnalysisResult:
        import cv2

        cap = cv2.VideoCapture(media_path)
        if not cap.isOpened():
            return VisionAnalysisResult()
        try:
            orient_prop = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
            orient_meta_prop = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
            if orient_prop is not None:
                cap.set(orient_prop, 1)
            auto_enabled = bool(orient_prop is not None and float(cap.get(orient_prop) or 0.0) >= 0.5)
            orient_meta_deg = (
                int(round(float(cap.get(orient_meta_prop) or 0.0))) % 360 if orient_meta_prop is not None else 0
            )

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps < 1.0 or fps > 240.0:
                fps = 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_ms = int((total_frames / max(fps, 1.0)) * 1000) if total_frames > 0 else 0

            # Sample ~2 fps; raise cap for long gym-workout, maintenance, and music recordings
            max_samples = 900 if archetype == "gym-workout" else 600 if archetype in ("maintenance", "music") else 240
            target_step = max(1, int(round(fps / 2.0)))
            if total_frames > 0:
                target_step = max(target_step, total_frames // max_samples)

            yunet_path = _find_yunet_model()
            yunet_detector = None
            if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
                try:
                    yunet_detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 180), 0.75, 0.3, 10)
                except Exception:  # noqa: BLE001
                    yunet_detector = None

            cv2_data = getattr(cv2, "data", None)
            haarcascades = getattr(cv2_data, "haarcascades", "") if cv2_data is not None else ""
            cascade_path = f"{haarcascades}haarcascade_frontalface_default.xml" if haarcascades else ""
            face_cascade = cv2.CascadeClassifier(cascade_path) if (yunet_detector is None and cascade_path) else None

            prev_gray: npt.NDArray[Any] | None = None
            prev_hist: npt.NDArray[Any] | None = None
            diffs: list[tuple[int, float]] = []
            hist_dists: list[tuple[int, float]] = []
            motion_samples: list[tuple[int, float, float, float]] = []
            raw_faces: list[CropKeyframe] = []
            motion_track: list[CropKeyframe] = []
            diff_accum: npt.NDArray[np.float32] | None = None

            frame_idx = 0
            while True:
                ok = cap.grab()
                if not ok:
                    break
                if frame_idx % target_step == 0:
                    ret, frame = cap.retrieve()
                    if not ret or frame is None:
                        break
                    frame = _apply_orientation_if_needed(frame, orient_meta_deg, auto_enabled)
                    t_ms = int((frame_idx / fps) * 1000)
                    small = cv2.resize(frame, (320, 180))
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)

                    if prev_gray is not None:
                        diff = cv2.absdiff(gray, prev_gray)
                        score = float(np.mean(diff))
                        diffs.append((t_ms, score))
                        if prev_hist is not None:
                            hdist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                            hist_dists.append((t_ms, hdist))
                        cx_m, cy_m = _compute_motion_centroid(diff)
                        motion_samples.append((t_ms, score, cx_m, cy_m))
                        motion_track.append(CropKeyframe(time_ms=t_ms, center_x=cx_m, center_y=cy_m, zoom=1.04))
                        diff_f = diff.astype(np.float32)
                        diff_accum = diff_f if diff_accum is None else (diff_accum + diff_f)
                    prev_gray = gray
                    prev_hist = hist

                    if yunet_detector is not None:
                        _ok_det, faces_y = yunet_detector.detect(small)
                        if faces_y is not None and len(faces_y) > 0:
                            best = max(faces_y, key=lambda f: float(f[2]) * float(f[3]))
                            x, y, w, h = float(best[0]), float(best[1]), float(best[2]), float(best[3])
                            raw_faces.append(
                                CropKeyframe(
                                    time_ms=t_ms,
                                    center_x=round(min(max((x + w / 2.0) / 320.0, 0.0), 1.0), 4),
                                    center_y=round(min(max((y + h / 2.0) / 180.0, 0.0), 1.0), 4),
                                    zoom=1.05,
                                )
                            )
                    elif face_cascade is not None and not face_cascade.empty():
                        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(24, 24))
                        if len(faces) > 0:
                            x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
                            raw_faces.append(
                                CropKeyframe(
                                    time_ms=t_ms,
                                    center_x=round((x + w / 2.0) / 320.0, 4),
                                    center_y=round((y + h / 2.0) / 180.0, 4),
                                    zoom=1.05,
                                )
                            )
                frame_idx += 1
        finally:
            cap.release()

        if duration_ms <= 0 and diffs:
            duration_ms = diffs[-1][0]

        shot_boundaries_ms: list[int] = [0]
        motion_peaks_ms: list[int] = []
        if hist_dists:
            # HSV Bhattacharyya distance catches real scene cuts while ignoring lighting flicker
            for t_ms, hdist in hist_dists:
                if hdist >= 0.42 and t_ms - shot_boundaries_ms[-1] >= 1500:
                    shot_boundaries_ms.append(t_ms)
        if diffs:
            vals = np.array([d[1] for d in diffs], dtype=np.float32)
            thresh = float(np.mean(vals) + 2.0 * np.std(vals))
            if len(shot_boundaries_ms) <= 1:
                for t_ms, sc in diffs:
                    if sc >= thresh and t_ms - shot_boundaries_ms[-1] >= 1500:
                        shot_boundaries_ms.append(t_ms)
            # Top motion peaks spaced >= 4s apart
            for t_ms, _sc in sorted(diffs, key=lambda item: item[1], reverse=True):
                if all(abs(t_ms - p) >= 4000 for p in motion_peaks_ms):
                    motion_peaks_ms.append(t_ms)
                if len(motion_peaks_ms) >= 5:
                    break
            motion_peaks_ms.sort()

        active_sets: list[ActiveSetWindow] = []
        if archetype == "gym-workout":
            tuning = resolve_workout_tuning(workout_preset)
            active_sets = detect_active_sets_from_energy(
                motion_samples,
                duration_ms,
                min_set_ms=tuning.min_set_ms,
                merge_gap_ms=tuning.merge_gap_ms,
                spread_factor=tuning.spread_factor,
            )
            if active_sets:
                motion_peaks_ms = [int((w_s.start_ms + w_s.end_ms) // 2) for w_s in active_sets]
            if len(raw_faces) < 3 and motion_track:
                raw_faces = motion_track
        elif archetype == "maintenance":
            active_sets = detect_active_sets_from_energy(
                motion_samples, duration_ms, min_set_ms=4000, merge_gap_ms=4000
            )
            if len(raw_faces) < 3 and motion_track:
                raw_faces = motion_track
        elif archetype == "music":
            active_sets = detect_music_performance_bounds(motion_samples, duration_ms)
            if len(raw_faces) < 3 and motion_track:
                raw_faces = motion_track

        if not raw_faces:
            raw_faces = [
                CropKeyframe(time_ms=0, center_x=0.5, center_y=0.38, zoom=1.0),
                CropKeyframe(time_ms=max(500, duration_ms // 2), center_x=0.5, center_y=0.38, zoom=1.04),
            ]

        code_rois: list[CodeROIBox] = []
        if archetype == "code-screen":
            cx, cy = 0.45, 0.48
            if diff_accum is not None and float(np.max(diff_accum)) > 0.0:
                y_idx, x_idx = np.unravel_index(int(np.argmax(diff_accum)), diff_accum.shape)
                cx = round(min(max(float(x_idx) / 320.0, 0.2), 0.8), 4)
                cy = round(min(max(float(y_idx) / 180.0, 0.2), 0.8), 4)
            end_ms = max(1000, duration_ms)
            code_rois.append(
                CodeROIBox(
                    start_ms=0,
                    end_ms=end_ms,
                    center_x=cx,
                    center_y=cy,
                    zoom=1.35,
                    pip_corner=choose_pip_corner(cx, cy),
                )
            )

        return VisionAnalysisResult(
            shot_boundaries_ms=shot_boundaries_ms,
            motion_peaks_ms=motion_peaks_ms,
            face_track=smooth_crop_track(raw_faces),
            code_rois=code_rois,
            active_sets=active_sets,
        )

    async def analyze(
        media_path: str,
        *,
        archetype: str,
        workout_preset: str = "standard",
    ) -> VisionAnalysisResult:
        try:
            import cv2  # noqa: F401
        except ImportError:
            if archetype in ("gym-workout", "maintenance", "music"):
                return await ffmpeg_gym_motion_fallback(
                    media_path,
                    media_runner,
                    archetype=archetype,
                    workout_preset=workout_preset,
                )
            return await ffmpeg_scdet_fallback(media_path, media_runner)

        return await asyncio.to_thread(
            _analyze_sync,
            media_path,
            archetype=archetype,
            workout_preset=workout_preset,
        )

    async def unload() -> None:
        handle.unloaded = True

    handle = VisionAnalyzerHandle(analyze=analyze, unload=unload)
    return handle
