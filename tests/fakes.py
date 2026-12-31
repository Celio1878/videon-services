"""Deterministic functional fake providers for CPU-only CI and unit tests."""

from __future__ import annotations

import io
import math
import struct
import wave
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from app.core.languages import SUPPORTED_LANGUAGE_CODES, normalize_language_code
from app.ingest.runner import FFmpegCapabilities, MediaRunnerHandle, MediaRunResult
from app.llm.ollama import (
    DirectorChapter,
    DirectorOverlaySuggestion,
    DirectorPlan,
    DirectorShortHook,
    LLMProviderHandle,
    LocalizedDirectorCopy,
    WorkoutSegmentGuess,
)
from app.stt.provider import SilenceInterval, STTProviderHandle, STTResult, TranscribedWord
from app.tts.providers import TTSRouterHandle, create_kokoro_dub_provider, create_piper_dub_provider
from app.vision.analyzer import (
    ActiveSetWindow,
    CodeROIBox,
    CropKeyframe,
    VisionAnalysisResult,
    VisionAnalyzerHandle,
    classify_workout_segment_heuristic,
    smooth_crop_track,
)


def create_fake_media_runner(
    *,
    nvenc: bool = True,
    ffmpeg_available: bool = True,
    probe_fn: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
    run_ffmpeg_fn: Callable[..., Awaitable[MediaRunResult]] | None = None,
    caps_override: FFmpegCapabilities | None = None,
) -> MediaRunnerHandle:
    """Create a fake FFmpeg/FFprobe runner recording commands and returning deterministic metadata."""
    commands: list[list[str]] = []

    def capabilities() -> FFmpegCapabilities:
        if caps_override is not None:
            return caps_override
        return FFmpegCapabilities(
            ffmpeg_available=ffmpeg_available,
            ffprobe_available=ffmpeg_available,
            h264_nvenc=nvenc,
            hevc_nvenc=nvenc,
            dnxhr=ffmpeg_available,
        )

    async def probe(path: str) -> dict[str, Any]:
        if probe_fn is not None:
            return await probe_fn(path)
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
        args: list[str],
        timeout_sec: float = 1800.0,
        on_process_start: Callable[[Any], None] | None = None,
        on_process_end: Callable[[Any], None] | None = None,
    ) -> MediaRunResult:
        _ = (timeout_sec, on_process_start, on_process_end)
        commands.append(args)
        if run_ffmpeg_fn is not None:
            return await run_ffmpeg_fn(args)
        if args and args[-1].endswith(".mp4"):
            out_path = Path(args[-1])
            if out_path.parent.exists():
                out_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
        return MediaRunResult(returncode=0, stdout="", stderr="ok")

    return MediaRunnerHandle(
        probe=probe,
        run_ffmpeg=run_ffmpeg,
        capabilities=capabilities,
        commands=commands,
    )


def create_fake_stt_provider(
    *,
    transcribe_fn: Callable[..., Awaitable[STTResult]] | None = None,
) -> STTProviderHandle:
    """Create a deterministic fake STT provider."""

    async def transcribe(
        media_path: str,
        *,
        language_hint: str = "auto",
        tech_glossary: list[str] | None = None,
        model_override: str | None = None,
    ) -> STTResult:
        if transcribe_fn is not None:
            return await transcribe_fn(
                media_path,
                language_hint=language_hint,
                tech_glossary=tech_glossary,
                model_override=model_override,
            )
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
                TranscribedWord("in", 4200, 4450, "en", 0.95),
                TranscribedWord("1440p60", 4500, 5200, "en", 0.96),
            ],
            silences=[SilenceInterval(1050, 1700)],
        )

    async def unload() -> None:
        handle.unloaded = True

    handle = STTProviderHandle(transcribe=transcribe, unload=unload)
    return handle


def create_fake_vision_analyzer(
    *,
    analyze_fn: Callable[..., Awaitable[VisionAnalysisResult]] | None = None,
) -> VisionAnalyzerHandle:
    """Create a deterministic fake vision analyzer."""

    async def analyze(
        media_path: str,
        *,
        archetype: str,
        workout_preset: str = "standard",
    ) -> VisionAnalysisResult:
        if analyze_fn is not None:
            return await analyze_fn(media_path, archetype=archetype, workout_preset=workout_preset)
        return VisionAnalysisResult(
            shot_boundaries_ms=[0, 15000],
            motion_peaks_ms=[4000, 18000],
            face_track=smooth_crop_track(
                [
                    CropKeyframe(0, 0.5, 0.35, 1.0),
                    CropKeyframe(5000, 0.48, 0.36, 1.06),
                    CropKeyframe(15000, 0.52, 0.34, 1.0),
                ]
            ),
            code_rois=[CodeROIBox(3000, 12000, 0.35, 0.45, 1.35, "bottom-right")] if archetype == "code-screen" else [],
            active_sets=(
                [
                    ActiveSetWindow(2000, 10000, 18.5, 0.48, 0.44),
                    ActiveSetWindow(16000, 25000, 21.0, 0.52, 0.46),
                ]
                if archetype == "gym-workout"
                else []
            ),
        )

    async def unload() -> None:
        handle.unloaded = True

    handle = VisionAnalyzerHandle(analyze=analyze, unload=unload)
    return handle


def create_fake_llm_provider() -> LLMProviderHandle:
    """Create a deterministic fake Ollama Director provider."""

    async def list_models() -> list[str]:
        return ["qwen3.5-fast:9b", "qwen3.5:9b", "llama3.1:latest"]

    async def plan_edit(
        *,
        archetype: str,
        transcript_text: str,
        duration_ms: int,
        language: str,
        keyframe_paths: list[Any] | None = None,
    ) -> DirectorPlan:
        _ = (transcript_text, duration_ms, keyframe_paths)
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
        *,
        source_language: str,
        target_languages: list[str],
        cues: list[tuple[int, str]],
        base_copy: LocalizedDirectorCopy,
    ) -> tuple[dict[str, LocalizedDirectorCopy], dict[str, dict[int, str]]]:
        handle.translated_calls += 1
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
        _ = (transcript_text, frame_image_path)
        lang_code = normalize_language_code(language) if language and language != "auto" else "en"
        if lang_code != "en":
            from app.llm.thumbnail_copy import build_localized_ideas_fallback

            fb = build_localized_ideas_fallback(archetype, project_name, platform, style, lang_code)[0]
            return {
                "headline": fb["headline"],
                "subheadline": fb["subheadline"],
                "badge": fb["badge"],
                "visual_prompt": user_prompt.strip() or fb["visual_prompt"],
                "frame_pct": 0.35,
            }
        return {
            "headline": f"{project_name} // AI Hook",
            "subheadline": f"{archetype} · {platform} ({style})",
            "badge": f"VIDEON // {archetype.upper()}"[:24],
            "visual_prompt": user_prompt.strip() or f"Cinematic dark studio backdrop for {archetype}, no text",
            "frame_pct": 0.35,
        }

    async def plan_thumbnail_ideas(
        *,
        archetype: str,
        project_name: str,
        transcript_text: str,
        user_prompt: str,
        language: str,
        platform: str = "youtube",
        style: str = "auto",
        context_hints: str = "",
        frame_image_path: Any | None = None,
        count: int = 4,
    ) -> list[dict[str, Any]]:
        _ = (transcript_text, user_prompt, frame_image_path)
        from app.llm.thumbnail_copy import build_localized_ideas_fallback

        return build_localized_ideas_fallback(archetype, project_name, platform, style, language, context_hints)[:count]

    async def translate_thumbnail_copy(
        *,
        source_language: str,
        target_languages: list[str],
        headline: str,
        subheadline: str,
        badge: str,
    ) -> dict[str, dict[str, str]]:
        src = normalize_language_code(source_language)
        out: dict[str, dict[str, str]] = {}
        for tgt in target_languages:
            norm = normalize_language_code(tgt)
            if norm == src:
                continue
            out[norm] = {
                "headline": f"[{norm}] {headline}"[:64],
                "subheadline": f"[{norm}] {subheadline}"[:96],
                "badge": f"[{norm}] {badge}"[:26],
            }
        return out

    async def identify_workout_segments(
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

    async def unload() -> None:
        handle.unloaded = True

    async def aclose() -> None:
        return None

    handle = LLMProviderHandle(
        list_models=list_models,
        plan_edit=plan_edit,
        translate_cues_and_metadata=translate_cues_and_metadata,
        plan_thumbnail=plan_thumbnail,
        identify_workout_segments=identify_workout_segments,
        unload=unload,
        aclose=aclose,
        plan_thumbnail_ideas=plan_thumbnail_ideas,
        translate_thumbnail_copy=translate_thumbnail_copy,
    )
    return handle


def create_fake_tts_router(
    *,
    ready_map: dict[str, str] | None = None,
    duration_sec: float = 0.6,
) -> TTSRouterHandle:
    """Create a deterministic fake local TTS router producing valid 24 kHz mono PCM16 WAV sine bursts."""
    from app.core.config import Settings

    eff_map = ready_map or {code: ("piper" if code == "de" else "kokoro") for code in SUPPORTED_LANGUAGE_CODES}
    calls: list[tuple[str, str]] = []
    dummy_cfg = Settings(_env_file=None)

    def readiness() -> dict[str, str]:
        return dict(eff_map)

    def resolve_engine(language: str) -> str:
        norm = normalize_language_code(language)
        status = eff_map.get(norm, "missing")
        if status == "missing":
            raise RuntimeError(
                f"Local TTS backend for '{norm}' is not installed. Run `uv run videon models --download --lang {norm}`."
            )
        return status

    async def synthesize(
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        _ = (voice, speed)
        resolve_engine(language)
        calls.append((normalize_language_code(language), text))
        sr = 24000
        n = max(240, int(sr * duration_sec))
        samples = [int(8000.0 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(n)]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n}h", *samples))
        return buf.getvalue()

    async def unload() -> None:
        return None

    return TTSRouterHandle(
        kokoro=create_kokoro_dub_provider(dummy_cfg),
        piper=create_piper_dub_provider(dummy_cfg),
        readiness=readiness,
        resolve_engine=resolve_engine,
        synthesize=synthesize,
        unload=unload,
        calls=calls,
    )
