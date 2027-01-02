# VideOn Services (`videon-services`)

100% free, Apache-2.0 open-source, login-free local-first AI Video Editing & Post-Production Desktop Orchestrator (`127.0.0.1:8030`) for **VideOn** (`aldeon.app/videon`).

## Highlights
- **1080p60 Fast Default -> Optional 1440p60 Master:** Non-destructive read-only scanning of OBS multi-audio MKV/MP4 and QuickTime `.MOV` (HDR→SDR tonemapping, VFR→CFR, OpenCV Display Matrix auto-rotation), **Computer Media Explorer & Deep Search** (Quick Places, bounded `This Folder` / `Saved Library` / `My Computer` search, native OS `Pick Files` / `Add Folder` dialogs on localhost, SQLite `SavedFolder` persistence, lazy cached pre-scan thumbnails), NumPy FFT cross-correlation audio sync (`< 10 ms`), NVENC scrub proxies in an LRU scratch cache, fast **`1920x1080 @ 60fps` (`1080p60`) default** output (with optional `2560x1440 @ 60fps` `1440p60` upscaling) BT.709 (`16:9`) + `1080x1920 @ 60fps` (`9:16`) mastering, and H.264/HEVC selector.
- **8 Declarative Edit Recipes (`RECIPE_REGISTRY`, `GET /api/recipes`):** `gaming` (`gaming_punch`), `code-screen` (`crisp_screen`, `spline`+`CAS` text-safe), `talking-head` (`warm_talking_head`), `idea-pitch` (`neutral_clean`), `gym-workout` (`gym_grit`, active-set detection + `-12 dB` SFX/BGM), `react` (`react_pop`, dual-cam PiP + sidechain ducking), `music` (`stage_warm`, `30 Hz` HPF, zero `afftdn`, `alimiter`, mid-song rests preserved), and `maintenance` (`bench_crisp`, hybrid `1x` speech + `2x–4x` chained-`atempo` bench timelapses).
- **Real Browser NLE EDL Engine & 0-VRAM Finishing:** Alembic `0001`–`0008` (`CutDecision.media_asset_id` multi-clip isolation, `TimelineClip.label`/`speed`/`transition_type`, clip-linked `OverlayElement.{clip_id, clip_offset_ms, auto_number}` with phase-colored Athletic Workout HUD cards, additive multilingual JSON columns, `SavedFolder` roots, and deterministic `MediaAsset.{order_index, recorded_at_ms}` / `TimelineClip.order_index` ordering via `PATCH /api/projects/{id}/assets/reorder` + atomic `reorder_clips`/`sort_clips`), inline per-set bounded video review & 3-way Cut toolkit (`Trim` / `Split Here` / `Skip` / `Remove`), hybrid `qwen3.5:9b` CLIP workout phase identification (Stretching, Warm-Up, Working Set, PR, Cooldown, auto-skipped Setup/Rest), `faster-whisper large-v3-turbo` (`small` fallback, optional 0-Whisper mode for workouts), `afftdn`/`adeclick`, `afade`/`xfade`/`acrossfade`, 2-pass `libvidstab`, and manifest-guided safe `DELETE` endpoints with `409` active-job lock (`60` OpenAPI paths / `67` ops + 1 WS, `105` pytest cases).
- **7-Language Thumbnails Studio Bay (7 Platforms × 8 Styles):** Modular `app/extras/thumbnail/` renderers and `app/llm/thumbnail_*.py` powering the dedicated 7th Studio bay (`Thumbnails / Capas`) with 250ms debounced WebP live preview, language-anchored AI copy ideas with English-leak auto-repair, multi-clip frame picker, reusable AI backdrops with anti-text Diffusers sanitization, non-clobbering per-language filenames, Set Primary preservation across `POST /export`, PNG/JPG `< 2 MB`/WebP, and one-click Social Pack batch export.
- **7-Language Video Generation & Local Dubbing (`en`, `pt-BR`, `es`, `de`, `zh`, `fr`, `it` + `auto`):** Central `app/core/languages.py` registry + `app/graphics/typography.py` (`NotoSansCJK` TTC SC face discovery & CJK-safe line wrapping/karaoke), batched Ollama translation (`POST /api/projects/{id}/translate` + `PATCH /api/projects/{id}/cues/{cue_id}`), isolated local TTS (`Kokoro-82M` + MIT `Piper` binary for `de` & CPU fallback under `videon/services/data/`), 3 FFmpeg dub mix modes (`replace_voice`, `voiceover_duck`, `multi_track` with ISO-639-2 tagged AAC streams), batch localized exports (`localized/<lang>/`), open NLE (`.otio`, `.fcpxml`, `.mlt`) exports — all behind sequential GPU stages (`< 6.8 GB` peak) with `torch.cuda.empty_cache()` and Ollama `keep_alive: 0` unload barriers.

## Quickstart ($0 Local Setup)
```bash
cp .env.example .env
uv sync --extra dev
uv run alembic upgrade head
uv run videon doctor --json
uv run videon serve
```

Optional wheel-safe AI extras (`[core-ai]`, `[tts]`, `[thumbnails]`, or `[ai]` = all three; zero Rust/CMake builds required):
```bash
uv sync --extra dev --extra core-ai     # faster-whisper + opencv-python-headless
uv sync --extra dev --extra tts         # torch CUDA + kokoro + misaki[zh] + soundfile
uv sync --extra dev --extra thumbnails  # torch CUDA + diffusers + accelerate
uv sync --extra dev --extra ai          # all wheel-safe AI extras combined
# OR with Docker + NVIDIA GPU + FFmpeg included:
VIDEON_RECORDINGS_HOST_DIR=/path/to/recordings docker compose up --build
```

## How to Use
1. **Configure Allowlisted Media Roots:** Set `VIDEON_MEDIA_ROOTS` in `.env` to your OBS/recordings folders (read strictly read-only).
2. **Record `1080p` Multi-Track Footage:** In OBS Studio, record `1920x1080 @ 60fps` MKV with Track 1 = Mic, Track 2 = Game/Desktop, Track 3 = BGM.
3. **Open the 7-Bay Browser Studio:** Launch `https://aldeon.app/videon/studio` (or `http://localhost:3000/videon/studio` locally).
4. **Create Project & Run AI Director:** Pick any of the 8 recipes (`gaming`, `code-screen`, `talking-head`, `idea-pitch`, `gym-workout`, `react`, `music`, `maintenance`), scan your `.mp4`/`.mkv`/`.mov` clips (natural filename order `1, 2, 10` persisted via `PATCH /api/projects/{id}/assets/reorder`), assign roles (`main`, `screen`, `webcam`, `mic`, `bgm`), run FFT audio sync, and execute the multimodal AI Director rough cut.
5. **Refine, Design Multilingual Thumbnails & Export:** Use the Dual-Mode Monitor (`Edited Sequence` / `Source Clip Trim`), `ClipOrderToolbar` (Match Asset Order / Filename / Recorded sort), inline Workout Set Video Reviewer (watch bounded `[In..Out]` set clips, rename exercises directly, switch Stretching/Warm-Up/Working/PR phases, Trim/Split/Skip/Remove, `0.5x PR Replay`, batch `2x`/Skip toggles), open the dedicated **Thumbnails Studio** bay for 7-language covers (WebP live preview, English-leak auto-repair, Set Primary preservation), and export deterministically ordered `longform_1080p60.mp4` (default, or `longform_1440p60.mp4`), `shorts_9x16_60fps/`, `project.otio`, `project.fcpxml`, and `project.mlt`. See the 11-chapter interactive guide at `/videon/guide`.

## CLI Maintenance
```bash
uv run videon models --check
uv run videon models --download --lang de,en,pt-BR,es,zh
uv run videon backup --dest ./backups
uv run videon restore ./backups/<file>.db
uv run videon prune-cache --max-gb 20
```

See the standalone backend specification in [`ARCHITECTURE.md`](ARCHITECTURE.md) (functional functions-over-classes architecture enforced by AST audit in `scripts/validate_structure.py`) and the full walkthrough in [`aldeon/docs/videon/USER_GUIDE.md`](../../docs/videon/USER_GUIDE.md).
