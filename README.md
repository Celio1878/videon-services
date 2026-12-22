# VideOn Services (`videon-services`)

100% free, Apache-2.0 open-source, login-free local-first AI Video Editing & Post-Production Desktop Orchestrator (`127.0.0.1:8030`) for **VideOn** (`aldeon.app/videon`).

## Highlights
- **1080p60 Fast Default -> Optional 1440p60 Master:** Non-destructive read-only scanning of OBS multi-audio MKV/MP4 and QuickTime `.MOV` (HDR→SDR tonemapping, VFR→CFR, OpenCV Display Matrix auto-rotation), recursive `/api/media/browse`, NumPy FFT cross-correlation audio sync (`< 10 ms`), NVENC scrub proxies in an LRU scratch cache, fast **`1920x1080 @ 60fps` (`1080p60`) default** output (with optional `2560x1440 @ 60fps` `1440p60` upscaling) BT.709 (`16:9`) + `1080x1920 @ 60fps` (`9:16`) mastering, and H.264/HEVC selector.
- **8 Declarative Edit Recipes (`RECIPE_REGISTRY`, `GET /api/recipes`):** `gaming` (`gaming_punch`), `code-screen` (`crisp_screen`, `spline`+`CAS` text-safe), `talking-head` (`warm_talking_head`), `idea-pitch` (`neutral_clean`), `gym-workout` (`gym_grit`, active-set detection + `-12 dB` SFX/BGM), `react` (`react_pop`, dual-cam PiP + sidechain ducking), `music` (`stage_warm`, `30 Hz` HPF, zero `afftdn`, `alimiter`, mid-song rests preserved), and `maintenance` (`bench_crisp`, hybrid `1x` speech + `2x–4x` chained-`atempo` bench timelapses).
- **Real Browser NLE EDL Engine & 0-VRAM Finishing:** Alembic `0001`–`0004` (`CutDecision.media_asset_id` multi-clip isolation, `TimelineClip.speed` & `transition_type`: `cut`/`crossfade`/`fadeblack`), split/trim/reorder/delete/overlays/Shorts CRUD, multimodal `qwen3.5:9b` CLIP vision (`qwen3.5-fast:9b`, `llama3.1:latest`), `faster-whisper large-v3-turbo` (`small` fallback), `afftdn`/`adeclick`, `afade`/`xfade`/`acrossfade`, 2-pass `libvidstab`, and safe `DELETE` endpoints with `409` active-job lock.
- **Dynamic Social Thumbnail Studio (7 Platforms × 8 Styles):** Smart Keyframe Picker (sharpness + exposure scoring), auto photo grading, recipe-synced themes, PNG/JPG `< 2 MB`/WebP, and one-click Social Pack batch export.
- **Bilingual (`pt-BR` & `en`), Open NLE & RTX 3070 Safe:** Code-switching aware STT, speed-synced `.srt`/`.vtt`/`.ass` subtitles, pure-Python `.otio`, `.fcpxml` (DaVinci Resolve Free + optional Linux `DNxHR`/`PCM` mezzanine), and `.mlt` (Kdenlive) exports — all behind sequential GPU stages (`< 6.8 GB` peak) with `torch.cuda.empty_cache()` and Ollama `keep_alive: 0` unload barriers (`64/64` pytest cases).

## Quickstart ($0 Local Setup)
```bash
cp .env.example .env
uv sync --extra dev
uv run alembic upgrade head
uv run videon doctor --json
uv run videon serve
```

Optional lightweight AI (`faster-whisper` + `opencv-python-headless`), full GPU/AI extras, or Docker:
```bash
uv sync --extra dev --extra core-ai   # lightweight real Whisper STT + OpenCV vision
# OR full optional stack:
uv sync --extra dev --extra ai
# OR with Docker + NVIDIA GPU + FFmpeg included:
VIDEON_RECORDINGS_HOST_DIR=/path/to/recordings docker compose up --build
```

## How to Use
1. **Configure Allowlisted Media Roots:** Set `VIDEON_MEDIA_ROOTS` in `.env` to your OBS/recordings folders (read strictly read-only).
2. **Record `1080p` Multi-Track Footage:** In OBS Studio, record `1920x1080 @ 60fps` MKV with Track 1 = Mic, Track 2 = Game/Desktop, Track 3 = BGM.
3. **Open the Browser Studio:** Launch `https://aldeon.app/videon/studio` (or `http://localhost:3000/videon/studio` locally).
4. **Create Project & Run AI Director:** Pick any of the 8 recipes (`gaming`, `code-screen`, `talking-head`, `idea-pitch`, `gym-workout`, `react`, `music`, `maintenance`), scan your `.mp4`/`.mkv`/`.mov` clips and assign roles (`main`, `screen`, `webcam`, `mic`, `bgm`), run FFT audio sync, and execute the multimodal AI Director rough cut.
5. **Refine, Generate Social Thumbnails & Export:** Use the NLE Clip Inspector (split `S`, trim, reorder, `0.5x–4x` speed, transitions, overlays) and transcript cuts, generate 7-platform thumbnails with the Smart Keyframe Picker, and export `longform_1080p60.mp4` (default, or `longform_1440p60.mp4`), `shorts_9x16_60fps/`, `project.otio`, `project.fcpxml` (optional Linux `DNxHR + PCM` mezzanine), and `project.mlt`. See the interactive guide at `/videon/guide`.

## CLI Maintenance
```bash
uv run videon backup --dest ./backups
uv run videon restore ./backups/<file>.db
uv run videon prune-cache --max-gb 20
```

See the full walkthrough in [`aldeon/docs/videon/USER_GUIDE.md`](../../docs/videon/USER_GUIDE.md).
