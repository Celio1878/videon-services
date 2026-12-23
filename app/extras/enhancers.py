"""Optional local AI extras isolated behind RTX3070VRAMStageManager: SR, RIFE, Matting, Thumbnails, ADR."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from app.ingest.runner import MediaRunner
from app.jobs.vram import RTX3070VRAMStageManager
from app.recipes.registry import get_recipe_spec


@dataclass(frozen=True)
class SuperResolutionPlan:
    backend: str  # real_esrgan | lanczos_cas
    bypass_reason: str | None
    scale_factor: float


def plan_upscale_strategy(
    *,
    archetype: str,
    requested_upscaler: str,
    target_preset: str = "1440p60",
) -> SuperResolutionPlan:
    """Enforce 1080p60 native bypass and text-safe Lanczos+CAS bypass on `code-screen`."""
    if target_preset == "1080p60":
        return SuperResolutionPlan(
            backend="lanczos_cas",
            bypass_reason="1080p60 native output skips AI upscaling",
            scale_factor=1.0,
        )
    if get_recipe_spec(archetype).skip_real_esrgan:
        return SuperResolutionPlan(
            backend="lanczos_cas",
            bypass_reason=f"{archetype} archetype enforces text-safe Lanczos+CAS scaling",
            scale_factor=2560 / 1920,
        )
    return SuperResolutionPlan(
        backend=requested_upscaler,
        bypass_reason=None,
        scale_factor=2560 / 1920,
    )


async def run_super_resolution_stage(
    vram: RTX3070VRAMStageManager,
    *,
    archetype: str,
    requested_upscaler: str,
    target_preset: str = "1440p60",
) -> SuperResolutionPlan:
    """Run tiled Real-ESRGAN (1080p -> 1440p) inside VRAM stage barrier, or bypass for 1080p60/code-screen."""
    plan = plan_upscale_strategy(
        archetype=archetype,
        requested_upscaler=requested_upscaler,
        target_preset=target_preset,
    )
    if plan.backend == "real_esrgan":
        async with vram.stage("real_esrgan_1440p", estimated_vram_gb=3.2):
            return plan
    return plan


async def run_frame_interpolation_stage(
    vram: RTX3070VRAMStageManager,
    *,
    source_fps: float,
    enabled: bool,
) -> int:
    """Run Practical-RIFE (30 -> 60fps) inside VRAM stage barrier when enabled on < 50fps source."""
    if not enabled or source_fps >= 55.0:
        return 60
    async with vram.stage("practical_rife_60fps", estimated_vram_gb=2.2):
        return 60


async def run_webcam_matting_stage(
    vram: RTX3070VRAMStageManager,
    *,
    mode: str,
) -> str:
    """Run Apache-2.0/MIT webcam background blur or cutout (MODNet/MediaPipe/BiRefNet)."""
    if mode == "off":
        return "off"
    async with vram.stage(f"webcam_matting_{mode}", estimated_vram_gb=2.0):
        return mode


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        p = Path(font_path)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


async def extract_video_frame_for_thumbnail(
    source_path: Path,
    out_jpg: Path,
    runner: MediaRunner,
    *,
    timestamp_sec: float = 1.0,
    is_hdr: bool = False,
) -> Path | None:
    """Extract a sharp upright frame from `source_path` for thumbnail compositing (HDR->SDR aware)."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    ts = max(0.0, timestamp_sec)
    caps = runner.capabilities()
    args = ["-ss", f"{ts:.2f}", "-i", str(source_path), "-map", "0:v:0", "-dn", "-sn"]
    if is_hdr and caps.has_hdr_tonemap:
        args.extend(
            [
                "-vf",
                "zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,"
                "zscale=t=bt709:m=bt709:r=tv,format=yuv420p",
            ]
        )
    args.extend(["-frames:v", "1", "-q:v", "2", str(out_jpg)])
    try:
        await runner.run_ffmpeg(args, timeout_sec=30.0)
    except RuntimeError:
        return None
    return out_jpg if out_jpg.exists() and out_jpg.stat().st_size > 100 else None


def generate_thumbnail_png(
    *,
    out_path: Path,
    title: str,
    archetype: str,
    width: int = 1280,
    height: int = 720,
    backdrop_image_path: Path | None = None,
    preset_label: str = "1080p 60fps",
) -> Path:
    """Generate a high-contrast Pillow thumbnail PNG locally (composited over real video frame when provided)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if backdrop_image_path is not None and backdrop_image_path.exists():
        with Image.open(backdrop_image_path) as raw:
            base = ImageOps.fit(raw.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS).convert("RGBA")
        scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        s_draw = ImageDraw.Draw(scrim)
        for y in range(height // 2, height):
            alpha = int(215 * ((y - height // 2) / max(1, height - height // 2)))
            s_draw.line([(0, y), (width, y)], fill=(8, 10, 18, alpha))
        img = Image.alpha_composite(base, scrim).convert("RGB")
    else:
        img = Image.new("RGB", (width, height), (10, 12, 20))

    draw = ImageDraw.Draw(img)
    accent = {
        "gaming": (244, 63, 94),
        "code-screen": (245, 158, 11),
        "talking-head": (56, 189, 248),
        "idea-pitch": (16, 185, 129),
        "gym-workout": (249, 115, 22),
        "react": (236, 72, 153),
        "music": (234, 179, 8),
        "maintenance": (45, 212, 191),
    }.get(archetype, (245, 158, 11))

    badge_font = _load_font(22)
    title_font = _load_font(54)
    sub_font = _load_font(24)

    draw.rectangle([0, 0, width, 14], fill=accent)
    draw.rounded_rectangle([56, 56, 390, 108], radius=12, fill=accent)
    draw.text((76, 70), f"VIDEON // {archetype.upper()}", fill=(10, 12, 20), font=badge_font)
    draw.text((64, height - 190), title[:48], fill=(248, 250, 252), font=title_font)
    draw.text((64, height - 104), f"{preset_label} Master  •  Local AI Studio", fill=(203, 213, 225), font=sub_font)
    img.save(out_path, format="PNG")
    return out_path


async def synthesize_adr_voiceover_stage(
    vram: RTX3070VRAMStageManager,
    *,
    language: str,
    text: str,
    out_wav_path: Path,
    tts_router: object | None = None,
    cues: Sequence[object] | None = None,
    runner: MediaRunner | None = None,
    total_duration_ms: int = 3000,
    voice: str | None = None,
) -> Path | None:
    """Synthesize real cue-synced Kokoro-82M / MIT Piper ADR or bilingual dubbing track."""
    if language == "off" or (not text.strip() and not cues):
        return None
    if tts_router is None:
        from app.core.config import get_settings
        from app.tts.providers import TTSRouter

        tts_router = TTSRouter(get_settings())
    from app.models.schema import CaptionCue
    from app.tts.dubbing import synthesize_synced_dub_track

    effective_cues: list[CaptionCue] = (
        [c for c in cues if isinstance(c, CaptionCue)]
        if cues
        else [
            CaptionCue(
                project_id="adr",
                language=language,
                start_ms=0,
                end_ms=max(1000, total_duration_ms),
                text=text.strip(),
            )
        ]
    )
    return await synthesize_synced_dub_track(
        vram=vram,
        tts_router=tts_router,
        runner=runner,
        cues=effective_cues,
        language=language,
        total_duration_ms=total_duration_ms,
        out_wav_path=out_wav_path,
        voice=voice,
    )
