"""Hybrid Local AI Thumbnail Studio (Ollama concept + FFmpeg frame / Apache-2.0 Diffusers)."""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont, ImageOps

from app.core.config import Settings
from app.jobs.vram import RTX3070VRAMStageManager
from app.llm.ollama import LLMProvider

ThumbnailBackendId = Literal["auto", "video_frame", "sana_sprint", "flux_schnell_nf4"]
ThumbnailThemeId = Literal["cinema_amber", "neon_gaming", "code_terminal", "warm_studio", "gym_grit"]


@dataclass(frozen=True, slots=True)
class ThumbnailTheme:
    id: ThumbnailThemeId
    label: str
    bg_start: tuple[int, int, int]
    bg_end: tuple[int, int, int]
    accent: tuple[int, int, int]
    text: tuple[int, int, int]
    muted: tuple[int, int, int]


THUMBNAIL_THEMES: dict[ThumbnailThemeId, ThumbnailTheme] = {
    "cinema_amber": ThumbnailTheme(
        "cinema_amber", "Cinema Amber", (14, 16, 26), (58, 36, 12), (245, 158, 11), (248, 250, 252), (252, 211, 77)
    ),
    "neon_gaming": ThumbnailTheme(
        "neon_gaming", "Neon Gaming", (18, 10, 24), (88, 16, 48), (244, 63, 94), (255, 241, 242), (253, 164, 175)
    ),
    "code_terminal": ThumbnailTheme(
        "code_terminal", "Code Terminal", (9, 14, 24), (17, 36, 62), (34, 211, 238), (240, 249, 255), (125, 211, 252)
    ),
    "warm_studio": ThumbnailTheme(
        "warm_studio", "Warm Studio", (20, 14, 14), (62, 39, 24), (56, 189, 248), (248, 250, 252), (186, 230, 253)
    ),
    "gym_grit": ThumbnailTheme(
        "gym_grit", "Gym Grit", (12, 12, 16), (68, 24, 10), (249, 115, 22), (255, 247, 237), (253, 186, 116)
    ),
}

DEFAULT_THEME_BY_ARCHETYPE: dict[str, ThumbnailThemeId] = {
    "gaming": "neon_gaming",
    "code-screen": "code_terminal",
    "talking-head": "warm_studio",
    "idea-pitch": "cinema_amber",
    "gym-workout": "gym_grit",
}

DIFFUSERS_THUMBNAIL_MODELS: dict[str, dict[str, str]] = {
    "sana_sprint": {
        "repo_id": "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        "license": "Apache-2.0",
        "label": "Sana Sprint 0.6B (Fast 2-Step, ~3.5 GB VRAM)",
        "vram_gb": "3.5",
    },
    "flux_schnell_nf4": {
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "license": "Apache-2.0",
        "label": "FLUX.1-schnell 4-bit NF4 (High Quality 4-Step, ~6.2 GB VRAM)",
        "vram_gb": "6.2",
    },
}


@dataclass(frozen=True)
class ThumbnailGenerationResult:
    path: Path
    backend_requested: str
    backend_used: str
    fallback_reason: str | None
    headline: str
    badge: str
    prompt_used: str
    frame_pct: float
    width: int
    height: int


def _load_font(size: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_headline(text: str, max_chars: int = 24, max_lines: int = 2) -> list[str]:
    words = (text or "").strip().split()
    if not words:
        return ["VideOn Studio"]
    lines: list[str] = []
    current = ""
    for word in words:
        cand = f"{current} {word}".strip()
        if len(cand) <= max_chars:
            current = cand
        else:
            if current:
                lines.append(current)
            current = word if len(word) <= max_chars else f"{word[: max_chars - 1]}..."
            if len(lines) >= max_lines:
                break
    if current and len(lines) < max_lines:
        lines.append(current)
    return lines[:max_lines]


def _render_gradient_backdrop(width: int, height: int, theme: ThumbnailTheme) -> Image.Image:
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    r1, g1, b1 = theme.bg_start
    r2, g2, b2 = theme.bg_end
    for y in range(height):
        t = y / max(1, height - 1)
        draw.line(
            [(0, y), (width, y)], fill=(int(r1 + (r2 - r1) * t), int(g1 + (g2 - g1) * t), int(b1 + (b2 - b1) * t))
        )
    return img


def detect_thumbnail_backends() -> dict[str, dict[str, Any]]:
    """Inspect installed optional AI packages and CUDA readiness without importing torch eagerly."""
    diffusers_installed = importlib.util.find_spec("diffusers") is not None
    torch_installed = importlib.util.find_spec("torch") is not None
    bnb_installed = importlib.util.find_spec("bitsandbytes") is not None
    cuda_available = False
    if torch_installed:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            cuda_available = False

    return {
        "video_frame": {
            "id": "video_frame",
            "available": True,
            "cuda_ready": True,
            "license": "Apache-2.0",
            "label": "Video Frame + AI Hook Overlay (0 GB VRAM)",
            "vram_gb": 0.0,
        },
        "sana_sprint": {
            "id": "sana_sprint",
            "available": diffusers_installed and torch_installed,
            "cuda_ready": cuda_available,
            "license": DIFFUSERS_THUMBNAIL_MODELS["sana_sprint"]["license"],
            "label": DIFFUSERS_THUMBNAIL_MODELS["sana_sprint"]["label"],
            "vram_gb": 3.5,
        },
        "flux_schnell_nf4": {
            "id": "flux_schnell_nf4",
            "available": diffusers_installed and torch_installed and bnb_installed,
            "cuda_ready": cuda_available,
            "license": DIFFUSERS_THUMBNAIL_MODELS["flux_schnell_nf4"]["license"],
            "label": DIFFUSERS_THUMBNAIL_MODELS["flux_schnell_nf4"]["label"],
            "vram_gb": 6.2,
        },
    }


def _run_diffusers_thumbnail_sync(
    *,
    backend: Literal["sana_sprint", "flux_schnell_nf4"],
    prompt: str,
    hf_home: Path,
    width: int = 1024,
    height: int = 576,
) -> Image.Image:
    resolved_home = hf_home.resolve()
    hub_cache = resolved_home / "hub"
    os.environ["HF_HOME"] = str(resolved_home)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    hub_cache.mkdir(parents=True, exist_ok=True)

    import torch

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    pipe: Any = None
    try:
        if backend == "sana_sprint":
            from diffusers import SanaSprintPipeline

            pipe = SanaSprintPipeline.from_pretrained(
                DIFFUSERS_THUMBNAIL_MODELS["sana_sprint"]["repo_id"],
                torch_dtype=dtype,
                cache_dir=str(hub_cache),
            )
            if torch.cuda.is_available():
                pipe.enable_model_cpu_offload()
            result = pipe(prompt=prompt, height=height, width=width, num_inference_steps=2, guidance_scale=4.5)
            sana_img: Image.Image = result.images[0]
            return sana_img

        from diffusers import BitsAndBytesConfig, FluxPipeline, FluxTransformer2DModel

        quant_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        transformer = FluxTransformer2DModel.from_pretrained(
            DIFFUSERS_THUMBNAIL_MODELS["flux_schnell_nf4"]["repo_id"],
            subfolder="transformer",
            quantization_config=quant_cfg,
            torch_dtype=dtype,
            cache_dir=str(hub_cache),
        )
        pipe = FluxPipeline.from_pretrained(
            DIFFUSERS_THUMBNAIL_MODELS["flux_schnell_nf4"]["repo_id"],
            transformer=transformer,
            torch_dtype=dtype,
            cache_dir=str(hub_cache),
        )
        if torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        result = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=4,
            guidance_scale=0.0,
            max_sequence_length=256,
        )
        flux_img: Image.Image = result.images[0]
        return flux_img
    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def composite_thumbnail_image(
    base_img: Image.Image | None,
    *,
    headline: str,
    badge: str,
    subtitle: str,
    theme_id: ThumbnailThemeId = "cinema_amber",
    overlay_text: bool = True,
    width: int = 1280,
    height: int = 720,
) -> Image.Image:
    """Composite a 1280x720 YouTube-ready thumbnail over a video frame or AI diffusion backdrop."""
    theme = THUMBNAIL_THEMES.get(theme_id, THUMBNAIL_THEMES["cinema_amber"])
    if base_img is not None:
        rgba = ImageOps.fit(base_img.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS).convert("RGBA")
    else:
        rgba = _render_gradient_backdrop(width, height, theme).convert("RGBA")

    if overlay_text:
        scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        s_draw = ImageDraw.Draw(scrim)
        start_y = int(height * 0.38)
        for y in range(start_y, height):
            alpha = int(225 * ((y - start_y) / max(1, height - start_y)))
            s_draw.line([(0, y), (width, y)], fill=(6, 8, 14, alpha))
        rgba = Image.alpha_composite(rgba, scrim)

        draw = ImageDraw.Draw(rgba)
        draw.rectangle([0, 0, width, 12], fill=(*theme.accent, 255))

        badge_text = (badge or "VIDEON AI").strip().upper()[:28]
        badge_font = _load_font(22, bold=True)
        pill_w = min(width - 112, max(200, len(badge_text) * 16 + 44))
        draw.rounded_rectangle([56, 48, 56 + pill_w, 100], radius=14, fill=(*theme.accent, 255))
        draw.text((76, 61), badge_text, fill=(10, 12, 20, 255), font=badge_font)

        title_font = _load_font(60, bold=True)
        lines = _wrap_headline(headline, max_chars=24, max_lines=2)
        y_pos = height - 245 if len(lines) == 2 else height - 185
        for line in lines:
            draw.text((66, y_pos + 3), line, fill=(0, 0, 0, 210), font=title_font)
            draw.text((64, y_pos), line, fill=(*theme.text, 255), font=title_font)
            y_pos += 72

        sub_font = _load_font(24, bold=False)
        draw.text((64, height - 66), subtitle[:64], fill=(*theme.muted, 255), font=sub_font)

    return rgba.convert("RGB")


async def regenerate_project_thumbnail(
    *,
    vram: RTX3070VRAMStageManager,
    llm_provider: LLMProvider,
    settings: Settings,
    archetype: str,
    project_name: str,
    preset_label: str,
    transcript_text: str,
    out_path: Path,
    backend: ThumbnailBackendId = "auto",
    user_prompt: str = "",
    user_headline: str = "",
    user_badge: str = "",
    theme_id: ThumbnailThemeId | None = None,
    frame_pct: float = 0.25,
    overlay_text: bool = True,
    use_ai_prompt: bool = True,
    backdrop_image_path: Path | None = None,
) -> ThumbnailGenerationResult:
    """Regenerate a 1280x720 project thumbnail using Ollama concepts + Video Frame or Diffusers."""
    resolved_theme: ThumbnailThemeId = theme_id or DEFAULT_THEME_BY_ARCHETYPE.get(archetype, "cinema_amber")
    ai_headline = project_name[:48] or f"VideOn {archetype}"
    ai_badge = f"VIDEON // {archetype.upper()}"
    ai_prompt = (
        user_prompt.strip() or f"Cinematic YouTube thumbnail background for {archetype} video, dramatic lighting"
    )
    effective_frame_pct = frame_pct

    if use_ai_prompt:
        async with vram.stage("ollama_thumb_concept", estimated_vram_gb=5.8, unload_cb=llm_provider.unload):
            concept = await llm_provider.plan_thumbnail(
                archetype=archetype,
                project_name=project_name,
                transcript_text=transcript_text,
                user_prompt=user_prompt,
                language="auto",
            )
            ai_headline = str(concept.get("headline") or ai_headline)[:64]
            ai_badge = str(concept.get("badge") or ai_badge)[:28]
            if not user_prompt.strip() and concept.get("visual_prompt"):
                ai_prompt = str(concept["visual_prompt"])[:360]
            if isinstance(concept.get("frame_pct"), (int, float)):
                effective_frame_pct = max(0.05, min(0.9, float(concept["frame_pct"])))

    final_headline = user_headline.strip()[:64] if user_headline.strip() else ai_headline
    final_badge = user_badge.strip()[:28] if user_badge.strip() else ai_badge

    backends = detect_thumbnail_backends()
    resolved_backend: Literal["video_frame", "sana_sprint", "flux_schnell_nf4"]
    if backend == "auto":
        if backends["sana_sprint"]["available"] and backends["sana_sprint"]["cuda_ready"]:
            resolved_backend = "sana_sprint"
        else:
            resolved_backend = "video_frame"
    else:
        resolved_backend = backend

    fallback_reason: str | None = None
    backend_used: str = resolved_backend
    base_img: Image.Image | None = None

    if resolved_backend in ("sana_sprint", "flux_schnell_nf4"):
        if backends[resolved_backend]["available"]:
            est_vram = 3.5 if resolved_backend == "sana_sprint" else 6.2
            async with vram.stage(f"diffusers_{resolved_backend}", estimated_vram_gb=est_vram):
                base_img = await asyncio.to_thread(
                    _run_diffusers_thumbnail_sync,
                    backend=resolved_backend,
                    prompt=ai_prompt,
                    hf_home=settings.hf_home,
                )
        else:
            backend_used = "video_frame_fallback"
            fallback_reason = (
                f"Optional [ai] packages (torch/diffusers) not installed for {resolved_backend}; "
                "using video frame + AI hook overlay fallback."
            )

    if base_img is None and backdrop_image_path is not None and backdrop_image_path.exists():
        with Image.open(backdrop_image_path) as raw:
            base_img = raw.convert("RGB")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = composite_thumbnail_image(
        base_img,
        headline=final_headline,
        badge=final_badge,
        subtitle=f"{preset_label} Master · Local AI Studio",
        theme_id=resolved_theme,
        overlay_text=overlay_text,
    )
    rendered.save(out_path, format="PNG")
    return ThumbnailGenerationResult(
        path=out_path,
        backend_requested=backend,
        backend_used=backend_used,
        fallback_reason=fallback_reason,
        headline=final_headline,
        badge=final_badge,
        prompt_used=ai_prompt,
        frame_pct=effective_frame_pct,
        width=rendered.width,
        height=rendered.height,
    )
