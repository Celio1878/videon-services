# VideOn Services — Architecture Specification

> **100% Free · Apache-2.0 Open-Source · Login-Free · Zero-Cloud · Local-First AI Video Editing & Post-Production Orchestrator**
> Bound to `http://127.0.0.1:8030` (optional QR-paired `--lan`). Consumed by the React Router 7 Web Studio (`aldeon.app/videon/studio`).

---

## 1. End-to-End Pipeline

```mermaid
flowchart LR
  A["Computer Explorer / Native Picker"] --> B["Read-Only Scan & SavedFolder DB"]
  B --> C["720p Proxies, RMS Waveform & FFT Sync"]
  C --> D["Sequential RTX 3070 Stages (< 6.8 GB)"]
  D --> E["Recipe Rough Cut & Surgical EDL"]
  E --> F["1080p60 / 1440p60 Master + 9:16 Shorts"]
  E --> G["Open NLE (.otio / .fcpxml / .mlt)"]
  E --> H["7-Platform Thumbnails & 7-Lang Dubs"]
```

---

## 2. Functional Architecture (Functions Over Classes)

VideOn Services follows a strict **Functions-Over-Classes** standard enforced automatically by an AST audit in `scripts/validate_structure.py`:

- **Stateless Logic & Command Builders:** Implemented as plain top-level module functions (e.g., `build_master_command`, `build_clip_segment_command`, `build_concat_finalize_command`, `build_vidstab_detect_command`, `build_resolve_linux_dnxhr_command` in `app/render/compiler.py`).
- **Stateful Services, Providers & Managers:** Implemented as `create_*` closure factory functions that encapsulate private mutable state (locks, caches, HTTP clients, model handles) and return **zero-method `@dataclass` handle structs** whose callable fields are typed via `Protocol` `__call__` interfaces:
  - `create_circuit_breaker()` → `CircuitBreakerHandle`
  - `create_scratch_cache()` → `ScratchCacheHandle`
  - `create_subprocess_ffmpeg_runner()` → `MediaRunnerHandle`
  - `create_vram_stage_manager()` → `VRAMStageHandle`
  - `create_job_event_bus()` → `JobEventBusHandle`
  - `create_durable_job_queue()` → `DurableJobQueueHandle`
  - `create_ollama_director_provider()` → `LLMProviderHandle`
  - `create_faster_whisper_stt_provider()` → `STTProviderHandle`
  - `create_opencv_vision_analyzer()` → `VisionAnalyzerHandle`
  - `create_kokoro_dub_provider()` / `create_piper_dub_provider()` / `create_tts_router()` → `KokoroDubHandle` / `PiperDubHandle` / `TTSRouterHandle`
- **HTTP Middleware:** Implemented as pure functional ASGI middleware factories in `app/core/middleware.py` (`create_pna_middleware`, `create_strict_origin_middleware`, `create_lan_device_auth_middleware`, `create_request_id_middleware`) registered via `application.add_middleware(...)` (zero `BaseHTTPMiddleware` buffering) in exact execution order:
  `RequestID -> StrictOrigin -> PrivateNetworkAccess -> CORS -> LanDeviceAuth -> routes`.
- **Functional Test Doubles:** `tests/fakes.py` provides `create_fake_media_runner`, `create_fake_stt_provider`, `create_fake_vision_analyzer`, `create_fake_llm_provider`, and `create_fake_tts_router` with optional callable overrides (`probe_fn`, `transcribe_fn`, `analyze_fn`, `run_ffmpeg_fn`).
- **Allowed `class` Carve-Outs ONLY:** ORM models (`SQLModel`), API/config validation schemas (`BaseModel`, `BaseSettings`), Python `Exception` subclasses, and zero-method data/type contracts (`@dataclass`, `TypedDict`, `NamedTuple`, `Protocol`).

---

## 3. Module Map (`app/`)

| Package | Responsibility |
| :--- | :--- |
| `app/main.py` | Functional `create_app()` FastAPI factory, dependency wiring, middleware stack, `/health`, `/health/ready`. |
| `app/api/` | Modular routers (`router.py`, `asset_order_routes.py`, `media_stream_routes.py`, `range_stream.py`, `thumbnail_backdrop_routes.py`, `thumbnail_candidate_routes.py`, `thumbnail_copy_routes.py`, `thumbnail_preview_route.py`, `thumbnail_regen_route.py`) exposing all **60 REST paths (67 operations) + 1 WebSocket (`/ws/jobs`)** across projects, asset reordering, read-only bounded 4 MB Range proxy streaming (`Cache-Control: private, no-cache`, `Last-Modified`, `X-Content-Type-Options: nosniff`), stable asset-keyed thumbnails, media explorer, ingest, AI director, timeline EDL, workout set deck, Shorts, post-prod, 7-language Thumbnails Studio, exports, and jobs. |
| `app/core/` | `config.py` (`Settings`), `db.py` (SQLite WAL + additive migrations), `ordering.py` (natural filename sort `1, 2, 10`, `recorded_at_ms`, deterministic sorters), `languages.py` (7-language registry & workout phase titles), `logging.py`, `middleware.py`, `resilience.py`, `security.py`. |
| `app/models/` | `schema.py` (16 `SQLModel` tables) and `dto.py` (Pydantic v2 request/response contracts). |
| `app/ingest/` | `explorer.py` (Quick Places, bounded deep search, `shell=False` native OS picker, cached `320px` browse thumbnails), `scanner.py` (read-only ffprobe + `.MOV` HDR/VFR/Display Matrix), `sync.py` (NumPy FFT audio sync), `proxy.py` (720p proxies, waveforms, LRU scratch cache), `runner.py` (sanitized FFmpeg/FFprobe runner). |
| `app/stt/` | `provider.py` (`faster-whisper` INT8 + Silero VAD + FFmpeg `silencedetect` fallback across 7 languages). |
| `app/vision/` | `analyzer.py` (OpenCV YuNet/Haar + HSV scene cuts + `WorkoutVisionTuning` heuristics with word-token matching + EMA crop smoother). |
| `app/llm/` | `ollama.py` (Host Ollama Director, CLIP vision workout classification, batched 25-cue translation, thumbnail copywriting), plus `thumbnail_anchors.py`, `thumbnail_copy.py`, and `thumbnail_templates.py` (language-anchored copy ideas with English-leak auto-repair). |
| `app/recipes/` | `registry.py` (canonical 8-recipe `RECIPE_REGISTRY`) and `director.py` (archetype rough-cut assembly, workout phases, captions, Shorts ranking). |
| `app/timeline/` | `edl.py` (immutable `TimelineRevision` undo/redo, surgical cut carve/restore, clip-linked overlay sync, batch workout phase updates, merge/split/duplicate/insert/renumber), `cut_range.py` (atomic `cut_range` middle removal / flush edge trim with overlay cloning), and `ordering.py` (atomic `reorder_clips`, `sort_clips`, revision-safe `clip_id_map`/`selected_clip_id`). |
| `app/graphics/` | `renderer.py` (phase-colored Athletic Workout HUD Cards, SVG/PNG cards, ASS subtitles) and `typography.py` (CJK-safe `NotoSansCJK` wrapping). |
| `app/color/` & `app/audio/` | 8 bundled `.cube` LUTs, HDR→SDR tonemapping, EBU R128 `-14 LUFS`, `afftdn`/`adeclick`, music `30 Hz` HPF (`zero afftdn`), chained `atempo`, universal BGM ducking. |
| `app/tts/` | Local ADR/dubbing router (`Kokoro-82M` + standalone MIT `Piper` binary for `de` & CPU fallback), model readiness/download CLI, cue-synced dub mixing (`replace_voice`, `voiceover_duck`, `multi_track`). |
| `app/extras/` | `enhancers.py` (optional SR/RIFE/Matting/ADR behind VRAM barrier) and modular `app/extras/thumbnail/` package (8 style renderers, pixel-fit typography, layout controls, 7-language localization, stateless WebP live preview, reusable AI backdrops with anti-text Diffusers sanitization, multi-clip keyframes, non-clobbering per-language filenames, `set-primary` export preservation). |
| `app/render/` | `compiler.py` (pure validated `shell=False` FFmpeg CLI builders for `1080p60`, `1440p60`, `9:16`, `libvidstab`, and Linux `DNxHR`). |
| `app/export/` | `nle.py` (OpenTimelineIO `.otio`, DaVinci Resolve `.fcpxml`, Kdenlive `.mlt`, SHA-256 delivery manifests). |
| `app/jobs/` | `vram.py` (serialized `< 6.8 GB` GPU stage manager + lazy `clear_torch_cache()`) and `queue.py` (SQLite durable job queue + WebSocket event bus). |
| `app/cli/` | Typer CLI (`videon serve`, `doctor`, `models`, `backup`, `restore`, `prune-cache`). |

---

## 4. Database Schema & Migrations (SQLite WAL)

16 `SQLModel` tables managed by Alembic (`render_as_batch=True`):

- `0001_initial_schema` — `Project`, `MediaAsset`, `AudioStream`, `TimelineRevision`, `TimelineClip`, `CutDecision`, `TranscriptWord`, `CaptionCue`, `OverlayElement`, `ShortCandidate`, `ColorGradePreset`, `RenderJob`, `PipelineStageCheckpoint`, `ScratchCacheEntry`, `PairedDevice`.
- `0002_media_asset_mov_metadata` — `.MOV` codec, pixel format, color transfer, rotation, HDR, and VFR flags.
- `0003_clip_speed_and_transitions` — `TimelineClip.speed` and `transition_type`.
- `0004_cut_decision_media_asset` — Multi-clip `CutDecision.media_asset_id` isolation.
- `0005_multilingual_pipeline` — 7-language JSON columns (`target_languages_json`, `director_metadata_json`, `translations_json`).
- `0006_clip_linked_overlays_and_labels` — `TimelineClip.label` and `OverlayElement.{clip_id, clip_offset_ms, auto_number}`.
- `0007_saved_folders` — Persistent `SavedFolder` (`media` / `export` user-authorized roots).
- `0008_media_and_clip_ordering` — `MediaAsset.order_index`, `MediaAsset.recorded_at_ms`, and `TimelineClip.order_index` with additive `init_db` backfill for deterministic ordering across ingest, EDL, and exports.

---

## 5. RTX 3070 8 GB Sequential VRAM Stage Budget

`create_vram_stage_manager(max_vram_gb=6.8)` serializes every GPU stage behind an `asyncio.Lock` and executes explicit unload barriers (`keep_alive: 0` for Ollama, `clear_torch_cache()` without cold-importing `torch`) in `try/finally`:

1. **Proxies:** NVDEC/NVENC `720p` (~0.5–1.0 GB)
2. **STT:** `faster-whisper` INT8 (~1.0–1.5 GB, skippable via `skip_stt=True` for workouts)
3. **Vision:** OpenCV YuNet/Haar + HSV scene cuts (~0.5–1.2 GB)
4. **LLM / CLIP Director & Translation:** Host Ollama `qwen3.5:9b` / `qwen3.5-fast:9b` (~5.0–6.2 GB)
5. **Local TTS Dubbing:** `Kokoro-82M` (~0.6 GB) or MIT `Piper` CPU (0 GB)
6. **Optional Extras:** `Real-ESRGAN` / `RIFE` / `Sana Sprint` / `FLUX.1-schnell NF4` (~1.5–6.5 GB)
7. **Master Render:** FFmpeg NVENC or CPU `libx264` fallback (~1.0–1.8 GB)

---

## 6. Security & Privacy Model

- **Path Confinement:** Direct `/scan`, `/export`, and default `/api/exports/directories` reject paths outside `.env` roots + SQLite `SavedFolder` entries with `403`, blocking `..` traversal and symlink escapes.
- **Computer Explorer & System Denylist:** Localhost-only browsing/search blocks OS and credential trees (`/etc`, `/proc`, `/sys`, `/dev`, `/boot`, `/root`, `/usr`, `.ssh`, `.gnupg`, `.aws`, `.kube`, `.pki`).
- **`--lan` Mode Lockdown:** Enforces `X-VideOn-Device` HMAC tokens and strictly returns `403` for computer-wide search, native OS dialogs, and folder pinning/unpinning.
- **Subprocess Safety:** Zero `shell=True` anywhere in `app/` (enforced via AST check in `scripts/validate_structure.py`). All FFmpeg filtergraphs pass `sanitize_ffmpeg_command()`.
- **Origin & PNA Protection:** `create_strict_origin_middleware` and `create_pna_middleware` guard loopback APIs against CSRF and DNS rebinding.
- **License Hygiene:** Strictly Apache-2.0 / MIT / BSD dependencies (no GPL/NC bindings).
