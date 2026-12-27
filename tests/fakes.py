"""Deterministic fake providers for CPU-only CI and unit tests."""

from __future__ import annotations

import io
import math
import struct
import wave
from collections.abc import Callable
from typing import Any

from app.core.languages import SUPPORTED_LANGUAGE_CODES, normalize_language_code
from app.ingest.runner import FFmpegCapabilities, MediaRunResult
from app.llm.ollama import (
    DirectorChapter,
    DirectorOverlaySuggestion,
    DirectorPlan,
    DirectorShortHook,
    LocalizedDirectorCopy,
    WorkoutSegmentGuess,
)
from app.stt.provider import SilenceInterval, STTResult, TranscribedWord
from app.vision.analyzer import (
    ActiveSetWindow,
    CodeROIBox,
    CropKeyframe,
    VisionAnalysisResult,
    classify_workout_segment_heuristic,
    smooth_crop_track,
)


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
            language="pt-BR" if language_hint in ("auto", "pt-BR") else normalize_language_code(language_hint),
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

    async def identify_workout_segments(
        self,
        *,
        segments: list[dict[str, Any]],
        language: str = "en",
    ) -> list[WorkoutSegmentGuess]:
        if not segments:
            return []
        energies = [float(s.get("peak_energy", 0.0) or 0.0) for s in segments]
        max_e = max(energies) if energies else 0.0
        sorted_e = sorted(energies)
        med_e = sorted_e[len(sorted_e) // 2] if sorted_e else 0.0
        out: list[WorkoutSegmentGuess] = []
        for i, seg in enumerate(segments):
            h = classify_workout_segment_heuristic(
                index=i,
                total_segments=len(segments),
                duration_ms=int(seg.get("duration_ms", 0) or 0),
                peak_energy=float(seg.get("peak_energy", 0.0) or 0.0),
                max_session_energy=max_e,
                median_session_energy=med_e,
                source_stem=str(seg.get("source_stem", "")),
                language=language,
            )
            out.append(
                WorkoutSegmentGuess(
                    index=i,
                    phase=h["phase"],
                    exercise=str(h["exercise"]),
                    confidence=float(h["confidence"]),
                    ai_source="heuristic",
                )
            )
        return out

    async def unload(self) -> None:
        self.unloaded = True


class FakeVisionAnalyzer:
    def __init__(self) -> None:
        self.unloaded = False

    async def analyze(
        self,
        media_path: str,
        *,
        archetype: str,
        workout_preset: str = "standard",
    ) -> VisionAnalysisResult:
        _ = workout_preset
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

    async def identify_workout_segments(
        self,
        *,
        segments: list[dict[str, Any]],
        language: str = "en",
    ) -> list[WorkoutSegmentGuess]:
        if not segments:
            return []
        energies = [float(s.get("peak_energy", 0.0) or 0.0) for s in segments]
        max_e = max(energies) if energies else 0.0
        sorted_e = sorted(energies)
        med_e = sorted_e[len(sorted_e) // 2] if sorted_e else 0.0
        out: list[WorkoutSegmentGuess] = []
        for i, seg in enumerate(segments):
            h = classify_workout_segment_heuristic(
                index=i,
                total_segments=len(segments),
                duration_ms=int(seg.get("duration_ms", 0) or 0),
                peak_energy=float(seg.get("peak_energy", 0.0) or 0.0),
                max_session_energy=max_e,
                median_session_energy=med_e,
                source_stem=str(seg.get("source_stem", "")),
                language=language,
            )
            out.append(
                WorkoutSegmentGuess(
                    index=i,
                    phase=h["phase"],
                    exercise=str(h["exercise"]),
                    confidence=float(h["confidence"]),
                    ai_source="heuristic",
                )
            )
        return out

    async def unload(self) -> None:
        self.unloaded = True


class FakeLLMProvider:
    def __init__(self) -> None:
        self.unloaded = False
        self.translated_calls = 0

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
            source_language=normalize_language_code(language),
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

    async def translate_cues_and_metadata(
        self,
        *,
        source_language: str,
        target_languages: list[str],
        cues: list[tuple[int, str]],
        base_copy: LocalizedDirectorCopy,
    ) -> tuple[dict[str, LocalizedDirectorCopy], dict[str, dict[int, str]]]:
        self.translated_calls += 1
        out_meta: dict[str, LocalizedDirectorCopy] = {}
        out_cues: dict[str, dict[int, str]] = {}
        for tgt in target_languages:
            norm = normalize_language_code(tgt)
            if norm == normalize_language_code(source_language):
                continue
            out_meta[norm] = LocalizedDirectorCopy(
                summary=f"[{norm}] {base_copy.summary}",
                seo_titles=[f"[{norm}] {t}" for t in base_copy.seo_titles],
                chapters=list(base_copy.chapters),
                shorts=list(base_copy.shorts),
                overlays=list(base_copy.overlays),
            )
            out_cues[norm] = {idx: f"[{norm}] {txt}" for idx, txt in cues}
        return out_meta, out_cues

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

    async def identify_workout_segments(
        self,
        *,
        segments: list[dict[str, Any]],
        language: str = "en",
    ) -> list[WorkoutSegmentGuess]:
        if not segments:
            return []
        energies = [float(s.get("peak_energy", 0.0) or 0.0) for s in segments]
        max_e = max(energies) if energies else 0.0
        sorted_e = sorted(energies)
        med_e = sorted_e[len(sorted_e) // 2] if sorted_e else 0.0
        out: list[WorkoutSegmentGuess] = []
        for i, seg in enumerate(segments):
            h = classify_workout_segment_heuristic(
                index=i,
                total_segments=len(segments),
                duration_ms=int(seg.get("duration_ms", 0) or 0),
                peak_energy=float(seg.get("peak_energy", 0.0) or 0.0),
                max_session_energy=max_e,
                median_session_energy=med_e,
                source_stem=str(seg.get("source_stem", "")),
                language=language,
            )
            out.append(
                WorkoutSegmentGuess(
                    index=i,
                    phase=h["phase"],
                    exercise=str(h["exercise"]),
                    confidence=float(h["confidence"]),
                    ai_source="heuristic",
                )
            )
        return out

    async def unload(self) -> None:
        self.unloaded = True


class FakeTTSRouter:
    """Deterministic local TTS router producing valid 24 kHz mono PCM16 WAV sine bursts."""

    def __init__(self, *, ready_map: dict[str, str] | None = None, duration_sec: float = 0.6) -> None:
        self._ready_map = ready_map or {
            code: ("piper" if code == "de" else "kokoro") for code in SUPPORTED_LANGUAGE_CODES
        }
        self._duration_sec = duration_sec
        self.calls: list[tuple[str, str]] = []
        self.unloaded = False

    def readiness(self) -> dict[str, str]:
        return dict(self._ready_map)

    def resolve_engine(self, language: str) -> str:
        norm = normalize_language_code(language)
        status = self._ready_map.get(norm, "missing")
        if status == "missing":
            raise RuntimeError(
                f"Local TTS backend for '{norm}' is not installed. Run `uv run videon models --download --lang {norm}`."
            )
        return status

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        _ = (voice, speed)
        self.resolve_engine(language)
        self.calls.append((normalize_language_code(language), text))
        sr = 24000
        n = max(240, int(sr * self._duration_sec))
        samples = [int(8000.0 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(n)]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n}h", *samples))
        return buf.getvalue()

    async def unload(self) -> None:
        self.unloaded = True
