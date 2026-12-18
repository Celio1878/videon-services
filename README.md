# VideOn Services (`videon-services`)

100% free, Apache-2.0 open-source, login-free local-first AI Video Editing & Post-Production Desktop Orchestrator (`127.0.0.1:8030`) for **VideOn** (`aldeon.app/videon`).

## Highlights
- **1080p Ingest -> 1440p 60fps Master:** Non-destructive read-only scanning of OBS multi-audio MKV/MP4 and paired screen/webcam/mic clips, NumPy FFT cross-correlation audio sync (`< 10 ms`), NVENC scrub proxies in an LRU scratch cache, and `2560x1440 @ 60fps` BT.709 (`16:9`) + `1080x1920 @ 60fps` (`9:16`) mastering.
- **4 Archetype Edit Recipes:** `gaming`, `code-screen` (OCR/diff auto-zoom + `Lanczos+CAS` text-safe scaling), `talking-head` (VAD/filler cuts + best-take selection), and `idea-pitch` (hook -> problem -> insight -> takeaway + Mermaid/SVG cards).
- **Bilingual (`pt-BR` & `en`):** Code-switching aware STT, cross-translated `.srt`/`.vtt`/`.ass` subtitles, SEO metadata, and optional `Kokoro-82M` / `Piper` ADR & dubbing.
- **Open NLE & DaVinci Resolve (Free) Handoff:** Pure-Python `.otio` (OpenTimelineIO), `.fcpxml` (DaVinci Resolve Free + optional Linux `DNxHR`/`PCM` mezzanine prep), and `.mlt` (Kdenlive) exports.
- **RTX 3070 8 GB VRAM Safe:** Sequential GPU stages (`< 6.8 GB` peak) with `torch.cuda.empty_cache()` and Ollama `keep_alive: 0` unload barriers.

## Quickstart ($0 Local Setup)
```bash
cp .env.example .env
uv sync --extra dev
uv run alembic upgrade head
uv run videon doctor
uv run videon serve
```

Optional local GPU/AI extras:
```bash
uv sync --extra dev --extra ai
```
