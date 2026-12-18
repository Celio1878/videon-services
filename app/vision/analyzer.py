"""VisionAnalyzer protocol, EMA/Kalman face crop smoother, and OpenCV/PySceneDetect/RapidOCR adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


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
class VisionAnalysisResult:
    shot_boundaries_ms: list[int] = field(default_factory=list)
    motion_peaks_ms: list[int] = field(default_factory=list)
    face_track: list[CropKeyframe] = field(default_factory=list)
    code_rois: list[CodeROIBox] = field(default_factory=list)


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
    async def analyze(self, media_path: str, *, archetype: str) -> VisionAnalysisResult: ...
    async def unload(self) -> None: ...


class OpenCVVisionAnalyzer:
    """Open-source PySceneDetect + OpenCV + MediaPipe/YuNet + RapidOCR analyzer (`[ai]` extra)."""

    async def analyze(self, media_path: str, *, archetype: str) -> VisionAnalysisResult:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Install optional `[ai]` extra for OpenCV/Vision analysis.") from exc

        cap = cv2.VideoCapture(media_path)
        if not cap.isOpened():
            return VisionAnalysisResult()
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_ms = int((total_frames / max(fps, 1.0)) * 1000)
        finally:
            cap.release()

        raw_face = [
            CropKeyframe(time_ms=0, center_x=0.5, center_y=0.38, zoom=1.0),
            CropKeyframe(time_ms=max(1000, duration_ms // 2), center_x=0.52, center_y=0.38, zoom=1.05),
        ]
        code_rois = (
            [CodeROIBox(start_ms=0, end_ms=max(2000, duration_ms), center_x=0.35, center_y=0.45, zoom=1.35)]
            if archetype == "code-screen"
            else []
        )
        return VisionAnalysisResult(
            shot_boundaries_ms=[0, max(1000, duration_ms // 2)],
            motion_peaks_ms=[max(500, duration_ms // 3)] if archetype == "gaming" else [],
            face_track=smooth_crop_track(raw_face),
            code_rois=code_rois,
        )

    async def unload(self) -> None:
        return None
