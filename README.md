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
uv run videon doctor --json
uv run videon serve
```

Optional local GPU/AI extras or Docker:
```bash
uv sync --extra dev --extra ai
# OR with Docker + NVIDIA GPU + FFmpeg included:
VIDEON_RECORDINGS_HOST_DIR=/path/to/recordings docker compose up --build
```

## How to Use
1. **Configure Allowlisted Media Roots:** Set `VIDEON_MEDIA_ROOTS` in `.env` to your OBS/recordings folders (read strictly read-only).
2. **Record `1080p` Multi-Track Footage:** In OBS Studio, record `1920x1080 @ 60fps` MKV with Track 1 = Mic, Track 2 = Game/Desktop, Track 3 = BGM.
3. **Open the Browser Studio:** Launch `https://aldeon.app/videon/studio` (or `http://localhost:5173/videon/studio` locally).
4. **Create Project & Run AI Director:** Pick `gaming`, `code-screen`, `talking-head`, or `idea-pitch`, scan your `1080p` clips, run FFT audio sync, and execute the AI Director rough cut.
5. **Refine & Export `1440p 60fps` + NLE:** Cut words in the interactive transcript, adjust `9:16` Shorts & audio/LUT/caption settings, and export `longform_1440p60.mp4`, `shorts_9x16_60fps/`, `project.otio`, `project.fcpxml` (enable Linux `DNxHR + PCM` mezzanine if finishing in DaVinci Resolve Free on Linux), and `project.mlt`.

## CLI Maintenance
```bash
uv run videon backup --dest ./backups
uv run videon restore ./backups/<file>.db
uv run videon prune-cache --max-gb 20
```

See the full walkthrough in [`aldeon/docs/videon/USER_GUIDE.md`](../../docs/videon/USER_GUIDE.md).
