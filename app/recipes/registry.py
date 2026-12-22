"""Declarative Recipe Registry — single source of truth for all 8 VideOn Edit Recipes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

AudioProfile = Literal["voice", "music_instrument", "react_dual", "workbench_hybrid", "gym_sfx"]


@dataclass(frozen=True)
class RecipeSpec:
    """Declarative configuration driving audio, color, vision, AI Director, render & UI defaults."""

    id: str
    label_en: str
    label_pt: str
    audio_profile: AudioProfile
    default_lut: str
    default_exposure: float = 0.0
    default_contrast: float = 1.0
    default_saturation: float = 1.0
    default_denoise_enabled: bool = True
    default_lufs_target: float = -14.0
    default_game_ducking_db: float = -10.0
    default_bgm_volume_db: float = -4.0
    default_thumbnail_theme: str = "cinema_amber"
    default_thumbnail_style: str = "youtube_bold_impact"
    scaler: str = "lanczos"
    cas_strength: str = "0.25"
    skip_real_esrgan: bool = False
    shorts_layout: Literal["split-screen", "single-face"] = "single-face"
    multi_clip_assembly: bool = False
    supports_dual_cam_pip: bool = False
    cut_fillers: bool = False
    silence_cut_min_ms: int | None = 500
    default_glossary: tuple[str, ...] = ("FastAPI", "SQLite", "NVENC", "DaVinci Resolve")
    llm_guidance: str = ""


RECIPE_REGISTRY: dict[str, RecipeSpec] = {
    "gaming": RecipeSpec(
        id="gaming",
        label_en="Gaming",
        label_pt="Gameplay",
        audio_profile="voice",
        default_lut="gaming_punch",
        default_contrast=1.05,
        default_saturation=1.08,
        default_denoise_enabled=True,
        default_game_ducking_db=-10.0,
        default_bgm_volume_db=-10.0,
        default_thumbnail_theme="neon_gaming",
        default_thumbnail_style="twitch_neon_hud",
        shorts_layout="split-screen",
        supports_dual_cam_pip=True,
        silence_cut_min_ms=500,
        default_glossary=("FPS", "clutch", "boss", "combo", "headshot", "OBS", "NVENC"),
        llm_guidance=(
            "This is a gaming highlight video. Focus on high-energy moments, combat peaks, "
            "hype titles, punchy 9:16 split-screen Shorts hooks, and gaming tags."
        ),
    ),
    "code-screen": RecipeSpec(
        id="code-screen",
        label_en="Coding",
        label_pt="Código",
        audio_profile="voice",
        default_lut="crisp_screen",
        default_contrast=1.03,
        default_saturation=1.0,
        default_denoise_enabled=True,
        default_game_ducking_db=-10.0,
        default_bgm_volume_db=-12.0,
        default_thumbnail_theme="code_terminal",
        default_thumbnail_style="dark_duotone_tech",
        scaler="spline",
        cas_strength="0.35",
        skip_real_esrgan=True,
        shorts_layout="split-screen",
        supports_dual_cam_pip=True,
        silence_cut_min_ms=500,
        default_glossary=("FastAPI", "SQLite", "TypeScript", "React", "Python", "NVENC", "Docker", "API"),
        llm_guidance=(
            "This is a coding/screen-share devlog or tutorial. Prioritize clear technical chapters, "
            "concise code-card overlays, sharp developer titles, and informative Shorts hooks."
        ),
    ),
    "talking-head": RecipeSpec(
        id="talking-head",
        label_en="Talking",
        label_pt="Conversa",
        audio_profile="voice",
        default_lut="warm_talking_head",
        default_contrast=1.03,
        default_saturation=1.03,
        default_denoise_enabled=True,
        default_game_ducking_db=-12.0,
        default_bgm_volume_db=-14.0,
        default_thumbnail_theme="warm_studio",
        default_thumbnail_style="linkedin_editorial",
        shorts_layout="single-face",
        cut_fillers=True,
        silence_cut_min_ms=500,
        default_glossary=("podcast", "story", "lesson", "takeaway", "workflow"),
        llm_guidance=(
            "This is a talking-head commentary or personal story. Emphasize clarity, narrative flow, "
            "memorable quotes for 9:16 Shorts hooks, and clean editorial chapters."
        ),
    ),
    "idea-pitch": RecipeSpec(
        id="idea-pitch",
        label_en="Idea",
        label_pt="Ideia",
        audio_profile="voice",
        default_lut="neutral_clean",
        default_contrast=1.02,
        default_saturation=1.02,
        default_denoise_enabled=True,
        default_game_ducking_db=-12.0,
        default_bgm_volume_db=-14.0,
        default_thumbnail_theme="cinema_amber",
        default_thumbnail_style="magazine_cover",
        shorts_layout="single-face",
        cut_fillers=True,
        silence_cut_min_ms=500,
        default_glossary=("hook", "problem", "insight", "takeaway", "architecture", "strategy"),
        llm_guidance=(
            "This is an idea pitch or explainer. Structure chapters as Hook -> Problem -> Insight -> Takeaway, "
            "and suggest crisp concept lower-thirds and compelling Shorts hooks."
        ),
    ),
    "gym-workout": RecipeSpec(
        id="gym-workout",
        label_en="Workout",
        label_pt="Treino",
        audio_profile="gym_sfx",
        default_lut="gym_grit",
        default_contrast=1.08,
        default_saturation=1.06,
        default_denoise_enabled=True,
        default_game_ducking_db=-12.0,
        default_bgm_volume_db=-4.0,
        default_thumbnail_theme="gym_grit",
        default_thumbnail_style="youtube_bold_impact",
        shorts_layout="single-face",
        multi_clip_assembly=True,
        silence_cut_min_ms=None,
        default_glossary=("set", "rep", "PR", "warmup", "squat", "bench", "deadlift"),
        llm_guidance=(
            "This is a gym/workout lifting montage (often without spoken narration). "
            "Focus on energetic workout titles, lifting set chapters (SET 01, Working Sets), "
            "fitness tags, and punchy 9:16 Shorts hooks."
        ),
    ),
    "react": RecipeSpec(
        id="react",
        label_en="React",
        label_pt="React",
        audio_profile="react_dual",
        default_lut="react_pop",
        default_contrast=1.04,
        default_saturation=1.06,
        default_denoise_enabled=True,
        default_game_ducking_db=-12.0,
        default_bgm_volume_db=-12.0,
        default_thumbnail_theme="react_pop",
        default_thumbnail_style="split_screen_collage",
        shorts_layout="split-screen",
        supports_dual_cam_pip=True,
        cut_fillers=True,
        silence_cut_min_ms=600,
        default_glossary=("reaction", "breakdown", "timestamp", "commentary", "clip"),
        llm_guidance=(
            "This is a reaction video (single OBS capture or dual-cam reacted video + reactor webcam PiP). "
            "Highlight commentary peaks, key timestamps, funny or surprising reactions, and high-CTR "
            "9:16 split-screen Shorts hooks."
        ),
    ),
    "music": RecipeSpec(
        id="music",
        label_en="Music",
        label_pt="Música",
        audio_profile="music_instrument",
        default_lut="stage_warm",
        default_contrast=1.04,
        default_saturation=1.04,
        default_denoise_enabled=False,
        default_game_ducking_db=-6.0,
        default_bgm_volume_db=-3.0,
        default_thumbnail_theme="stage_warm",
        default_thumbnail_style="magazine_cover",
        shorts_layout="single-face",
        multi_clip_assembly=True,
        cut_fillers=False,
        silence_cut_min_ms=None,
        default_glossary=(
            "guitar",
            "riff",
            "chord",
            "BPM",
            "drop D",
            "solo",
            "chorus",
            "drums",
            "snare",
            "vocal",
            "overdrive",
            "acoustic",
        ),
        llm_guidance=(
            "This is a musical performance (guitar, singing, drums, bass, piano, or other instruments). "
            "Do NOT suggest cutting mid-song pauses or adding intrusive overlays during solos. "
            "Focus on song sections (Intro, Verse, Chorus, Solo), performance tags, and 9:16 Shorts hooks."
        ),
    ),
    "maintenance": RecipeSpec(
        id="maintenance",
        label_en="Maintenance",
        label_pt="Manutenção",
        audio_profile="workbench_hybrid",
        default_lut="bench_crisp",
        default_contrast=1.05,
        default_saturation=1.02,
        default_denoise_enabled=True,
        default_game_ducking_db=-12.0,
        default_bgm_volume_db=-8.0,
        default_thumbnail_theme="bench_crisp",
        default_thumbnail_style="dark_duotone_tech",
        scaler="spline",
        cas_strength="0.35",
        shorts_layout="single-face",
        multi_clip_assembly=True,
        supports_dual_cam_pip=True,
        silence_cut_min_ms=800,
        default_glossary=(
            "multimeter",
            "soldering iron",
            "flux",
            "capacitor",
            "MOSFET",
            "PCB",
            "truss rod",
            "intonation",
            "fretboard",
            "humbucker",
            "thermal paste",
            "VRM",
            "NVMe",
            "PSU",
            "DDR5",
        ),
        llm_guidance=(
            "This is a technical maintenance/repair tutorial (electronics, soldering, guitar setup/luthier, "
            "desktop PC hardware, or general repair). Structure clear STEP 01 / STEP 02 chapters, name visible "
            "tools and components accurately, and propose before/after or key-step 9:16 Shorts."
        ),
    ),
}


def get_recipe_spec(archetype: str) -> RecipeSpec:
    """Look up a RecipeSpec by archetype ID, falling back safely to `code-screen`."""
    return RECIPE_REGISTRY.get(archetype, RECIPE_REGISTRY["code-screen"])


def build_default_postprod_dict(archetype: str) -> dict[str, Any]:
    """Return canonical PostProdUpdateRequest defaults tailored to the given recipe."""
    spec = get_recipe_spec(archetype)
    return {
        "denoise_enabled": spec.default_denoise_enabled,
        "lufs_target": spec.default_lufs_target,
        "game_ducking_db": spec.default_game_ducking_db,
        "bgm_volume_db": spec.default_bgm_volume_db,
        "lut_name": spec.default_lut,
        "exposure": spec.default_exposure,
        "contrast": spec.default_contrast,
        "saturation": spec.default_saturation,
    }


def list_recipe_summaries() -> list[dict[str, Any]]:
    """Serialize all registered recipes for `GET /api/recipes`."""
    return [
        {
            "id": spec.id,
            "label_en": spec.label_en,
            "label_pt": spec.label_pt,
            "audio_profile": spec.audio_profile,
            "default_lut": spec.default_lut,
            "default_thumbnail_theme": spec.default_thumbnail_theme,
            "default_thumbnail_style": spec.default_thumbnail_style,
            "shorts_layout": spec.shorts_layout,
            "multi_clip_assembly": spec.multi_clip_assembly,
            "supports_dual_cam_pip": spec.supports_dual_cam_pip,
            "default_denoise_enabled": spec.default_denoise_enabled,
            "skip_real_esrgan": spec.skip_real_esrgan,
            "default_glossary": list(spec.default_glossary),
        }
        for spec in RECIPE_REGISTRY.values()
    ]
