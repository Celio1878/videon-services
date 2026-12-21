"""Deterministic fake providers for CPU-only CI and unit tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.ingest.runner import FFmpegCapabilities, MediaRunResult
from app.llm.ollama import DirectorChapter, DirectorOverlaySuggestion, DirectorPlan, DirectorShortHook
from app.stt.provider import SilenceInterval, STTResult, TranscribedWord
from app.vision.analyzer import ActiveSetWindow, CodeROIBox, CropKeyframe, VisionAnalysisResult, smooth_crop_track


class FakeMediaRunner:
    """Records FFmpeg calls and returns deterministic ffprobe metadata."""

    def __init__(self, *, nvenc: bool = True, ffmpeg_available: bool = True) -> None:
        self.nvenc = nvenc
        self.ffmpeg_available = ffmpeg_available
        self.commands: list[list[str]] = []

    def capabilities(self) -> FFmpegCapabilities:
        return FFmpegCapabilities(
            ffmpeg_available=self.ffmpeg_available,
            ffprobe_available=self.ffmpeg_available,
            h264_nvenc=self.nvenc,
            hevc_nvenc=self.nvenc,
            dnxhr=self.ffmpeg_available,
        )

    async def probe(self, path: str) -> dict[str, Any]:
        if path.lower().endswith((".mp3", ".flac", ".m4a")):
            return {
                "format": {"duration": "45.0"},
                "streams": [
                    {
                        "index": 0,
                        "codec_type": "audio",
                        "codec_name": "mp3",
                        "sample_rate": "48000",
                        "channels": 2,
                        "tags": {"title": "bgm"},
                    }
                ],
            }
        return {
            "format": {"duration": "32.0"},
            "streams": [
                {"index": 0, "codec_type": "video", "width": 1920, "height": 1080, "r_frame_rate": "60/1"},
                {
                    "index": 1,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2,
                    "tags": {"title": "mic"},
                },
                {
                    "index": 2,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2,
                    "tags": {"title": "game"},
                },
            ],
        }

    async def run_ffmpeg(
        self,
        args: list[str],
        timeout_sec: float = 1800.0,
        on_process_start: Callable[[Any], None] | None = None,
        on_process_end: Callable[[Any], None] | None = None,
    ) -> MediaRunResult:
        self.commands.append(args)
        return MediaRunResult(returncode=0, stdout="", stderr="ok")


class FakeSTTProvider:
    def __init__(self) -> None:
        self.unloaded = False

    async def transcribe(
        self,
        media_path: str,
        *,
        language_hint: str = "auto",
        tech_glossary: list[str] | None = None,
        model_override: str | None = None,
    ) -> STTResult:
        return STTResult(
            language="pt-BR" if language_hint in ("auto", "pt-BR") else "en",
            words=[
                TranscribedWord("Hoje", 0, 400, "pt-BR", 0.98),
                TranscribedWord("vamos", 420, 820, "pt-BR", 0.97),
                TranscribedWord("um", 850, 1050, "pt-BR", 0.91, is_filler=True),
                TranscribedWord("testar", 1700, 2100, "pt-BR", 0.96),
                TranscribedWord("FastAPI", 2150, 2750, "pt-BR", 0.95),
                TranscribedWord("com", 2800, 3050, "pt-BR", 0.96),
                TranscribedWord("NVENC", 3100, 3700, "pt-BR", 0.94),
            ],
            silences=[SilenceInterval(1050, 1700)],
        )

    async def plan_thumbnail(
        self,
        *,
        archetype: str,
        project_name: str,
        transcript_text: str,
        user_prompt: str,
        language: str,
        platform: str = "youtube",
        style: str = "auto",
        frame_image_path: Any | None = None,
    ) -> dict[str, Any]:
        return {
            "headline": f"{project_name} // AI Hook",
            "subheadline": f"{archetype} · {platform} ({style})",
            "badge": f"VIDEON // {archetype.upper()}"[:24],
            "visual_prompt": user_prompt.strip() or f"Cinematic dark studio backdrop for {archetype}, no text",
            "frame_pct": 0.35,
        }

    async def unload(self) -> None:
        self.unloaded = True


class FakeVisionAnalyzer:
    def __init__(self) -> None:
        self.unloaded = False

    async def analyze(self, media_path: str, *, archetype: str) -> VisionAnalysisResult:
        raw_face = [
            CropKeyframe(0, 0.5, 0.35, 1.0),
            CropKeyframe(5000, 0.58, 0.36, 1.05),
            CropKeyframe(10000, 0.48, 0.34, 1.0),
        ]
        return VisionAnalysisResult(
            shot_boundaries_ms=[0, 15000],
            motion_peaks_ms=[8000, 22000] if archetype == "gaming" else [],
            face_track=smooth_crop_track(raw_face),
            code_rois=[CodeROIBox(0, 16000, 0.32, 0.42, 1.35)] if archetype == "code-screen" else [],
            active_sets=[
                ActiveSetWindow(4000, 14000, 14.5, 0.42, 0.48),
                ActiveSetWindow(20000, 29000, 18.2, 0.56, 0.46),
            ]
            if archetype == "gym-workout"
            else [],
        )

    async def plan_thumbnail(
        self,
        *,
        archetype: str,
        project_name: str,
        transcript_text: str,
        user_prompt: str,
        language: str,
        platform: str = "youtube",
        style: str = "auto",
        frame_image_path: Any | None = None,
    ) -> dict[str, Any]:
        return {
            "headline": f"{project_name} // AI Hook",
            "subheadline": f"{archetype} · {platform} ({style})",
            "badge": f"VIDEON // {archetype.upper()}"[:24],
            "visual_prompt": user_prompt.strip() or f"Cinematic dark studio backdrop for {archetype}, no text",
            "frame_pct": 0.35,
        }

    async def unload(self) -> None:
        self.unloaded = True


class FakeLLMProvider:
    def __init__(self) -> None:
        self.unloaded = False

    async def list_models(self) -> list[str]:
        return ["qwe3.5-fast", "qwen3.5", "qwen3-coder", "llama3.1"]

    async def plan_edit(
        self,
        *,
        archetype: str,
        transcript_text: str,
        duration_ms: int,
        language: str,
        keyframe_paths: list[Any] | None = None,
    ) -> DirectorPlan:
        return DirectorPlan(
            summary_en=f"Edited {archetype} session at 1440p 60fps.",
            summary_pt=f"Sessão {archetype} editada em 1440p 60fps.",
            seo_titles_en=["Building Local AI Video Studio in 1440p 60fps"],
            seo_titles_pt=["Construindo Estúdio de Vídeo com IA Local em 1440p 60fps"],
            tags=["videon", archetype, "1440p60", "local-ai"],
            chapters=[DirectorChapter(start_ms=0, title_en="Intro & Setup", title_pt="Introdução e Setup")],
            shorts=[
                DirectorShortHook(
                    title_en="FastAPI + NVENC Hook",
                    title_pt="Gancho FastAPI + NVENC",
                    start_ms=0,
                    end_ms=30000,
                    hook_score=0.92,
                )
            ],
            overlays=[
                DirectorOverlaySuggestion(
                    kind="code-card" if archetype == "code-screen" else "lower-third",
                    start_ms=500,
                    end_ms=4000,
                    title="VideOn Local AI",
                    body="uvicorn app.main:create_app --port 8030",
                )
            ],
        )

    async def plan_thumbnail(
        self,
        *,
        archetype: str,
        project_name: str,
        transcript_text: str,
        user_prompt: str,
        language: str,
        platform: str = "youtube",
        style: str = "auto",
        frame_image_path: Any | None = None,
    ) -> dict[str, Any]:
        return {
            "headline": f"{project_name} // AI Hook",
            "subheadline": f"{archetype} · {platform} ({style})",
            "badge": f"VIDEON // {archetype.upper()}"[:24],
            "visual_prompt": user_prompt.strip() or f"Cinematic dark studio backdrop for {archetype}, no text",
            "frame_pct": 0.35,
        }

    async def unload(self) -> None:
        self.unloaded = True
