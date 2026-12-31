"""FastAPI application factory for VideOn Local-First Desktop Orchestrator."""

from __future__ import annotations

import os
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, get_args

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.router import router as api_router
from app.color.grading import LUT_PRESETS
from app.core.config import Settings, get_settings
from app.core.db import check_db_integrity, create_db_engine, ensure_secure_dirs, init_db
from app.core.languages import SUPPORTED_LANGUAGE_CODES
from app.core.logging import configure_logging
from app.core.middleware import (
    create_lan_device_auth_middleware,
    create_pna_middleware,
    create_request_id_middleware,
    create_strict_origin_middleware,
)
from app.core.resilience import ProviderError
from app.ingest.proxy import create_scratch_cache
from app.ingest.runner import MediaRunner, create_subprocess_ffmpeg_runner
from app.jobs.queue import create_durable_job_queue, create_job_event_bus
from app.jobs.vram import create_vram_stage_manager
from app.llm.ollama import LLMProvider, create_ollama_director_provider
from app.models.dto import ArchetypeLiteral, HealthResponse, ReadyResponse
from app.stt.provider import STTProvider, create_faster_whisper_stt_provider
from app.tts.providers import create_tts_router
from app.vision.analyzer import VisionAnalyzer, create_opencv_vision_analyzer


def _probe_gpu() -> dict[str, Any]:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "available": True,
                "name": name.decode() if isinstance(name, bytes) else str(name),
                "used_gb": round(float(mem.used) / (1024**3), 3),
                "total_gb": round(float(mem.total) / (1024**3), 3),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "detail": str(exc)}


def _has_module(mod: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(mod) is not None


def create_app(
    settings: Settings | None = None,
    *,
    media_runner: MediaRunner | None = None,
    stt_provider: STTProvider | None = None,
    vision_analyzer: VisionAnalyzer | None = None,
    llm_provider: LLMProvider | None = None,
    tts_router: Any | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create and configure the VideOn Local-First FastAPI application."""
    cfg = settings or get_settings()
    configure_logging()
    ensure_secure_dirs(cfg)
    resolved_hf = cfg.hf_home.resolve()
    os.environ["HF_HOME"] = str(resolved_hf)

    engine = create_db_engine(cfg)
    init_db(engine)

    active_runner: Any = media_runner or create_subprocess_ffmpeg_runner(
        ffmpeg_bin=cfg.ffmpeg_bin, ffprobe_bin=cfg.ffprobe_bin
    )
    active_stt: STTProvider = stt_provider or create_faster_whisper_stt_provider(
        model_size=cfg.whisper_model,
        fallback_model_size=cfg.whisper_fallback_model,
        media_runner=active_runner,
    )
    active_vision: VisionAnalyzer = vision_analyzer or create_opencv_vision_analyzer(
        media_runner=active_runner,
        models_dir=cfg.models_dir,
    )
    active_llm: LLMProvider = llm_provider or create_ollama_director_provider(cfg, client=http_client)
    active_tts: Any = tts_router or create_tts_router(cfg)

    vram_manager = create_vram_stage_manager(max_vram_gb=cfg.max_vram_gb)
    job_bus = create_job_event_bus()
    job_queue = create_durable_job_queue(engine, job_bus)
    job_queue.recover_interrupted_jobs()
    scratch_cache = create_scratch_cache(cfg.scratch_dir, max_gb=cfg.scratch_max_gb)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if hasattr(active_llm, "aclose"):
                await active_llm.aclose()
            engine.dispose()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.version,
        description="Local-first FastAPI + SQLite WAL + FFmpeg NVENC AI Video Editing Studio (127.0.0.1:8030).",
        lifespan=lifespan,
    )

    limiter = Limiter(key_func=get_remote_address, default_limits=["120/minute"])
    application.state.limiter = limiter
    application.state.settings = cfg
    application.state.engine = engine
    application.state.media_runner = active_runner
    application.state.stt_provider = active_stt
    application.state.vision_analyzer = active_vision
    application.state.llm_provider = active_llm
    application.state.tts_router = active_tts
    application.state.vram_manager = vram_manager
    application.state.job_bus = job_bus
    application.state.job_queue = job_queue
    application.state.scratch_cache = scratch_cache

    @application.exception_handler(RateLimitExceeded)
    async def _rate_limit_handler(_request: Request, exc: RateLimitExceeded) -> JSONResponse:
        return JSONResponse(status_code=429, content={"detail": str(exc), "error_code": "rate_limited"})

    @application.exception_handler(ProviderError)
    @application.exception_handler(httpx.HTTPError)
    @application.exception_handler(TimeoutError)
    async def _provider_unavailable_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc), "error_code": "provider_unavailable"})

    # Middleware order (outermost added last):
    # RequestID -> StrictOrigin -> PrivateNetworkAccess -> CORS -> LanDeviceAuth -> routes
    application.middleware("http")(
        create_lan_device_auth_middleware(
            lan_mode=cfg.lan_mode,
            get_secret=lambda: cfg.lan_hmac_secret,
        )
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_origin_regex=cfg.cors_origin_regex or None,
        allow_credentials=False,
        allow_private_network=True,
        allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID", "X-VideOn-Device", "Range"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "X-Request-ID"],
    )
    application.middleware("http")(
        create_pna_middleware(
            allowed_origins=cfg.cors_origins,
            allowed_origin_regex=cfg.cors_origin_regex or None,
        )
    )
    application.middleware("http")(
        create_strict_origin_middleware(
            allowed_origins=cfg.cors_origins,
            allowed_origin_regex=cfg.cors_origin_regex or None,
        )
    )
    application.middleware("http")(create_request_id_middleware())

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", service="videon-services", version=cfg.version)

    @application.get("/health/ready", response_model=ReadyResponse, tags=["system"])
    async def health_ready(request: Request) -> JSONResponse:
        db_ok, db_detail = check_db_integrity(request.app.state.engine)
        caps = request.app.state.media_runner.capabilities()
        try:
            models = await request.app.state.llm_provider.list_models()
            ollama_status: dict[str, Any] = {"available": len(models) > 0, "models": models}
        except Exception as exc:  # noqa: BLE001
            ollama_status = {"available": False, "models": [], "detail": str(exc)}

        disk_free_gb = round(shutil.disk_usage(cfg.scratch_dir).free / (1024**3), 2)
        payload = ReadyResponse(
            status="ready" if (db_ok and caps.ffmpeg_available) else ("degraded" if db_ok else "error"),
            sqlite={"ok": db_ok, "detail": db_detail},
            ffmpeg={
                "available": caps.ffmpeg_available,
                "ffprobe": caps.ffprobe_available,
                "h264_nvenc": caps.h264_nvenc,
                "hevc_nvenc": caps.hevc_nvenc,
                "dnxhr": caps.dnxhr,
                "has_hdr_tonemap": caps.has_hdr_tonemap,
                "has_vidstab": caps.has_vidstab,
                "nvenc_detail": caps.nvenc_detail,
            },
            ollama=ollama_status,
            gpu=_probe_gpu(),
            capabilities={
                "faster_whisper": _has_module("faster_whisper"),
                "deepfilternet": _has_module("df"),
                "ffmpeg_denoise": caps.ffmpeg_available,
                "vidstab": caps.has_vidstab,
                "opencv": _has_module("cv2"),
                "yunet": (cfg.models_dir / "face_detection_yunet_2023mar.onnx").is_file(),
                "ollama_vision": cfg.ollama_vision_enabled and ollama_status["available"],
                "mediapipe": _has_module("mediapipe"),
                "rapidocr": _has_module("rapidocr_onnxruntime"),
                "kokoro": _has_module("kokoro"),
                "diffusers": _has_module("diffusers"),
                "real_esrgan": _has_module("torch") and _has_module("basicsr"),
                "rife": _has_module("torch") and _has_module("rife"),
                "webcam_matting": _has_module("mediapipe"),
            },
            scratch={"dir": str(cfg.scratch_dir), "max_gb": cfg.scratch_max_gb, "disk_free_gb": disk_free_gb},
            lan_mode=cfg.lan_mode,
            supported_archetypes=list(get_args(ArchetypeLiteral)),
            supported_luts=list(LUT_PRESETS.keys()),
            supported_languages=list(SUPPORTED_LANGUAGE_CODES),
            tts_languages=request.app.state.tts_router.readiness(),
            default_resolution="1080p60",
        )
        return JSONResponse(status_code=200 if db_ok else 503, content=payload.model_dump())

    application.include_router(api_router)
    return application
