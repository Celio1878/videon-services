"""Typed Pydantic v2 request and response DTOs for VideOn API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.languages import (
    AdrDubLanguageLiteral,
    AdrDubModeLiteral,
    LanguageCodeLiteral,
    LanguageHintLiteral,
    WorkoutPhaseLiteral,
)

ArchetypeLiteral = Literal[
    "gaming",
    "code-screen",
    "talking-head",
    "idea-pitch",
    "gym-workout",
    "react",
    "music",
    "maintenance",
]


class RecipeSummaryResponse(BaseModel):
    id: str
    label_en: str
    label_pt: str
    audio_profile: str
    default_lut: str
    default_thumbnail_theme: str
    default_thumbnail_style: str
    shorts_layout: str
    multi_clip_assembly: bool
    supports_dual_cam_pip: bool
    default_denoise_enabled: bool
    skip_real_esrgan: bool
    default_glossary: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class LanguageSpecResponse(BaseModel):
    code: str
    iso639_2: str
    whisper_code: str
    label_en: str
    label_native: str
    is_cjk: bool
    ass_font_name: str
    kokoro_supported: bool
    piper_supported: bool
    tts_ready_engine: str


class ProjectLanguagesUpdateRequest(BaseModel):
    primary_language: LanguageHintLiteral | None = None
    target_languages: list[LanguageCodeLiteral] = Field(default_factory=list)


class TranslateRequest(BaseModel):
    target_languages: list[LanguageCodeLiteral] = Field(min_length=1, max_length=8)
    overwrite: bool = False


class CaptionCueUpdateRequest(BaseModel):
    language: LanguageCodeLiteral
    text: str = Field(min_length=1, max_length=400)


class ReadyResponse(BaseModel):
    status: str
    sqlite: dict[str, Any]
    ffmpeg: dict[str, Any]
    ollama: dict[str, Any]
    gpu: dict[str, Any]
    capabilities: dict[str, bool]
    scratch: dict[str, Any]
    lan_mode: bool
    supported_archetypes: list[str] = Field(default_factory=list)
    supported_luts: list[str] = Field(default_factory=list)
    supported_languages: list[str] = Field(default_factory=list)
    tts_languages: dict[str, str] = Field(default_factory=dict)
    default_resolution: str = "1080p60"


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=140)
    archetype: ArchetypeLiteral = "code-screen"
    primary_language: LanguageHintLiteral = "auto"
    target_languages: list[LanguageCodeLiteral] = Field(default_factory=list)
    target_resolution: Literal["1080p60", "1440p60"] = "1080p60"


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=140)
    archetype: ArchetypeLiteral | None = None
    primary_language: LanguageHintLiteral | None = None
    target_languages: list[LanguageCodeLiteral] | None = None
    target_resolution: Literal["1080p60", "1440p60"] | None = None


class MediaAssetUpdateRequest(BaseModel):
    role: Literal["main", "screen", "webcam", "mic", "bgm"] | None = None
    sync_offset_ms: float | None = None


class AssetReorderRequest(BaseModel):
    asset_ids: list[str] | None = None
    sort_by: Literal["name", "oldest", "newest"] | None = None


class WorkoutOverlayMeta(BaseModel):
    phase: WorkoutPhaseLiteral = "working_set"
    exercise: str = Field(default="", max_length=100)
    weight: str = Field(default="", max_length=32)
    reps: str = Field(default="", max_length=32)
    rpe: str = Field(default="", max_length=16)
    is_pr: bool = False
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    ai_source: str = "heuristic"


class ProjectResponse(BaseModel):
    id: str
    name: str
    archetype: str
    primary_language: str
    target_languages: list[str] = Field(default_factory=list)
    export_dirs: list[str] = Field(default_factory=list)
    target_resolution: str
    active_revision_id: str | None
    postprod_config: dict[str, Any]
    director_metadata: dict[str, Any] = Field(default_factory=dict)


class MediaScanRequest(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=32)
    roles: dict[str, Literal["main", "screen", "webcam", "mic", "bgm"]] = Field(default_factory=dict)


class MediaAssetResponse(BaseModel):
    id: str
    project_id: str
    role: str
    source_path: str
    sha256_head: str
    container_format: str
    video_codec: str = "h264"
    pix_fmt: str = "yuv420p"
    color_transfer: str = "bt709"
    rotation_deg: int = 0
    is_hdr: bool = False
    is_vfr: bool = False
    width: int
    height: int
    fps: float
    duration_ms: int
    sync_offset_ms: float
    order_index: int = 0
    recorded_at_ms: int = 0
    proxy_path: str | None
    waveform_path: str | None = None
    audio_tracks: int = 0


class MediaBrowseFile(BaseModel):
    name: str
    path: str
    relpath: str = ""
    size_bytes: int
    ext: str
    root: str
    mtime_ms: int = 0
    media_type: str = "video"


class SavedFolderResponse(BaseModel):
    id: str
    path: str
    kind: Literal["media", "export"] = "media"
    label: str
    created_at: str


class SavedFolderCreateRequest(BaseModel):
    path: str = Field(min_length=1, max_length=1024)
    label: str | None = Field(default=None, max_length=120)


class QuickPlaceItem(BaseModel):
    id: str
    label: str
    path: str
    kind: Literal["configured", "saved", "quick", "drive"]
    folder_id: str | None = None


class MediaPlacesResponse(BaseModel):
    places: list[QuickPlaceItem]
    native_picker_available: bool
    native_picker_backend: str | None = None
    lan_mode: bool = False


class ExplorerDirItem(BaseModel):
    name: str
    path: str
    media_count: int = 0


class ExplorerFileItem(BaseModel):
    name: str
    path: str
    parent_dir: str
    size_bytes: int
    mtime_ms: int
    ext: str
    media_type: Literal["video", "audio"]
    is_authorized: bool = False


class MediaExploreResponse(BaseModel):
    current_dir: str
    parent_dir: str | None = None
    is_authorized: bool = False
    breadcrumbs: list[ExplorerDirItem] = Field(default_factory=list)
    subdirectories: list[ExplorerDirItem] = Field(default_factory=list)
    files: list[ExplorerFileItem] = Field(default_factory=list)


class MediaSearchResponse(BaseModel):
    scope: Literal["folder", "library", "computer"]
    query: str
    searched_roots: list[str] = Field(default_factory=list)
    files: list[ExplorerFileItem] = Field(default_factory=list)
    total_scanned_dirs: int = 0
    truncated: bool = False
    elapsed_ms: int = 0


class NativePickRequest(BaseModel):
    mode: Literal["files", "folder"] = "files"
    initial_dir: str | None = None
    auto_authorize: bool = True


class NativePickResponse(BaseModel):
    available: bool
    cancelled: bool
    backend: str | None = None
    files: list[ExplorerFileItem] = Field(default_factory=list)
    folder_path: str | None = None
    authorized_roots: list[str] = Field(default_factory=list)
    detail: str | None = None


class MediaBrowseResponse(BaseModel):
    roots: list[str]
    files: list[MediaBrowseFile]


class ExportArtifactItem(BaseModel):
    relpath: str
    size_bytes: int
    kind: str
    url: str


class ExportArtifactListResponse(BaseModel):
    project_id: str
    delivery_dir: str
    artifacts: list[ExportArtifactItem]


class ExportDirectoryItem(BaseModel):
    name: str
    path: str


class ExportDirectoryBrowseResponse(BaseModel):
    default_export_dir: str
    allowed_roots: list[str]
    current_dir: str | None = None
    parent_dir: str | None = None
    subdirectories: list[ExportDirectoryItem] = Field(default_factory=list)
    quick_places: list[QuickPlaceItem] = Field(default_factory=list)
    saved_roots: list[SavedFolderResponse] = Field(default_factory=list)
    native_picker_available: bool = False
    is_authorized: bool = True


class SyncRequest(BaseModel):
    reference_asset_id: str
    target_asset_ids: list[str] = Field(default_factory=list)
    manual_offsets_ms: dict[str, float] = Field(default_factory=dict)


class SyncResultItem(BaseModel):
    asset_id: str
    offset_ms: float
    confidence: float


class DirectRequest(BaseModel):
    archetype: ArchetypeLiteral | None = None
    language_hint: LanguageHintLiteral = "auto"
    target_languages: list[LanguageCodeLiteral] | None = None
    whisper_model: Literal["auto", "small", "medium", "large-v3-turbo"] = "auto"
    tech_glossary: list[str] | None = None
    workout_preset: Literal["standard", "explosive_1rm", "isometric_slow"] = "standard"
    workout_lead_in_ms: int = Field(default=1500, ge=0, le=5000)
    workout_rack_out_ms: int = Field(default=1000, ge=0, le=5000)
    skip_stt: bool | None = None


class TimelineEditRequest(BaseModel):
    action: Literal[
        "delete_words",
        "restore_words",
        "toggle_cut",
        "set_zoom",
        "split_clip",
        "cut_range",
        "trim_clip",
        "reorder_clip",
        "reorder_clips",
        "sort_clips",
        "toggle_clip",
        "delete_clip",
        "set_speed",
        "set_transition",
        "insert_clip",
        "duplicate_clip",
        "merge_clips",
        "renumber_overlays",
        "set_clip_label",
        "batch_workout_phase",
        "add_overlay",
        "update_overlay",
        "delete_overlay",
    ]
    word_ids: list[str] = Field(default_factory=list)
    cut_id: str | None = None
    accepted: bool | None = None
    clip_id: str | None = None
    media_asset_id: str | None = None
    after_clip_id: str | None = None
    target_clip_id: str | None = None
    clip_label: str | None = Field(default=None, max_length=100)
    clip_offset_ms: int | None = Field(default=None, ge=0)
    zoom_scale: float | None = Field(default=None, ge=1.0, le=3.0)
    zoom_center_x: float | None = Field(default=None, ge=0.0, le=1.0)
    zoom_center_y: float | None = Field(default=None, ge=0.0, le=1.0)
    split_at_ms: int | None = Field(default=None, ge=0)
    cut_start_ms: int | None = Field(default=None, ge=0)
    cut_end_ms: int | None = Field(default=None, ge=0)
    source_in_ms: int | None = Field(default=None, ge=0)
    source_out_ms: int | None = Field(default=None, ge=0)
    direction: Literal["left", "right"] | None = None
    clip_ids: list[str] = Field(default_factory=list)
    sort_by: Literal["asset_order", "source_name", "recorded_at"] | None = None
    enabled: bool | None = None
    speed: float | None = Field(default=None, ge=0.5, le=4.0)
    transition_type: Literal["cut", "crossfade", "fadeblack"] | None = None
    crossfade_ms: int | None = Field(default=None, ge=0, le=1000)
    overlay_id: str | None = None
    overlay_kind: Literal["lower-third", "chapter"] | None = None
    overlay_title: str | None = Field(default=None, max_length=100)
    overlay_body: str | None = Field(default=None, max_length=240)
    overlay_start_ms: int | None = Field(default=None, ge=0)
    overlay_end_ms: int | None = Field(default=None, ge=0)
    overlay_language: LanguageHintLiteral | None = None
    workout_meta: WorkoutOverlayMeta | None = None
    target_phases: list[WorkoutPhaseLiteral] | None = None


class PostProdUpdateRequest(BaseModel):
    denoise_enabled: bool = True
    lufs_target: float = Field(default=-14.0, ge=-24.0, le=-9.0)
    game_ducking_db: float = Field(default=-10.0, ge=-24.0, le=0.0)
    bgm_volume_db: float = Field(default=-4.0, ge=-24.0, le=0.0)
    intro_outro_fade_sec: float = Field(default=0.0, ge=0.0, le=2.0)
    stabilize_video: Literal["off", "mild", "strong"] = "off"
    lut_name: Literal[
        "neutral_clean",
        "warm_talking_head",
        "gaming_punch",
        "crisp_screen",
        "gym_grit",
        "react_pop",
        "stage_warm",
        "bench_crisp",
    ] = "neutral_clean"
    exposure: float = Field(default=0.0, ge=-1.0, le=1.0)
    contrast: float = Field(default=1.0, ge=0.5, le=2.0)
    saturation: float = Field(default=1.0, ge=0.0, le=2.0)
    caption_theme: Literal["bold-amber", "clean-mono", "minimal-white"] = "bold-amber"
    upscaler: Literal["lanczos_cas", "real_esrgan"] = "lanczos_cas"
    interpolate_60fps: bool = False
    webcam_matting: Literal["off", "blur", "cutout"] = "off"
    adr_dub_language: AdrDubLanguageLiteral = "off"
    adr_dub_mode: AdrDubModeLiteral = "replace_voice"
    adr_voice: str | None = None


class ShortCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=140)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    layout_mode: Literal["single-face", "split-screen"] = "single-face"
    media_asset_id: str | None = None


class ShortUpdateRequest(BaseModel):
    approved: bool | None = None
    layout_mode: Literal["single-face", "split-screen"] | None = None
    title: str | None = Field(default=None, min_length=1, max_length=140)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    media_asset_id: str | None = None


class ExportRequest(BaseModel):
    output_dir: str | None = None
    preset: Literal["1080p60", "1440p60"] = "1080p60"
    video_codec: Literal["h264", "hevc"] = "h264"
    include_shorts: bool = True
    export_otio: bool = True
    export_fcpxml: bool = True
    export_mlt: bool = True
    prepare_resolve_linux_dnxhr: bool = False
    burn_captions: bool = True
    caption_language: LanguageHintLiteral = "auto"
    export_languages: list[LanguageCodeLiteral] | None = None
    dub_languages: list[LanguageCodeLiteral] | None = None


class JobResponse(BaseModel):
    id: str
    project_id: str
    job_type: str
    status: str
    current_stage: str
    progress_pct: float
    peak_vram_gb: float
    result: dict[str, Any]
    error_message: str | None = None


class PairingStartResponse(BaseModel):
    pairing_code: str
    qr_svg: str
    pairing_uri: str


class PairingCompleteRequest(BaseModel):
    pairing_code: str
    device_name: str = Field(min_length=1, max_length=64)


class PairingCompleteResponse(BaseModel):
    device_id: str
    device_token: str


class ThumbnailBackendInfo(BaseModel):
    id: str
    available: bool
    cuda_ready: bool
    cached: bool = False
    license: str
    label: str
    vram_gb: float = 0.0


class ThumbnailBackendsResponse(BaseModel):
    backends: list[ThumbnailBackendInfo]


ThumbnailPlatformLiteral = Literal[
    "youtube",
    "shorts_reels",
    "linkedin_feed",
    "social_square",
    "instagram_portrait",
    "twitch_vod",
    "x_twitter",
]

ThumbnailStyleLiteral = Literal[
    "auto",
    "youtube_bold_impact",
    "linkedin_editorial",
    "twitch_neon_hud",
    "x_minimal_punch",
    "split_screen_collage",
    "magazine_cover",
    "dark_duotone_tech",
    "clean_photo_first",
]

ThumbnailFormatLiteral = Literal["png", "jpg", "webp"]


class ThumbnailPlatformInfo(BaseModel):
    id: str
    label: str
    aspect: str
    width: int
    height: int
    default_style: str
    safe_zone_note: str


class ThumbnailStyleInfo(BaseModel):
    id: str
    label: str
    description: str
    font_family: str


class ThumbnailThemeInfo(BaseModel):
    id: str
    label: str


class ThumbnailPresetsResponse(BaseModel):
    platforms: list[ThumbnailPlatformInfo]
    styles: list[ThumbnailStyleInfo]
    themes: list[ThumbnailThemeInfo]
    formats: list[str]
    backends: list[ThumbnailBackendInfo]


from app.models.thumbnail_dto import ThumbnailCopyPayload  # noqa: E402


class ThumbnailCandidateItem(BaseModel):
    id: str
    filename: str
    frame_pct: float
    timestamp_sec: float
    sharpness_score: float
    exposure_score: float
    combined_score: float
    label: str
    preview_url: str
    asset_id: str = ""
    asset_label: str = ""


class ThumbnailCandidatesResponse(BaseModel):
    project_id: str
    candidates: list[ThumbnailCandidateItem]


class ThumbnailVariantItem(BaseModel):
    platform: str
    style_used: str
    format: str
    relpath: str
    url: str
    width: int
    height: int
    size_bytes: int
    headline: str
    subheadline: str
    badge: str
    language: str = "en"


class ThumbnailRegenerateRequest(BaseModel):
    platform: ThumbnailPlatformLiteral = "youtube"
    platforms: list[ThumbnailPlatformLiteral] | None = None
    style: ThumbnailStyleLiteral = "auto"
    format: ThumbnailFormatLiteral = "png"
    backend: Literal["auto", "video_frame", "sana_sprint", "flux_schnell_nf4"] = "auto"
    prompt: str = Field(default="", max_length=400)
    headline: str = Field(default="", max_length=90)
    subheadline: str = Field(default="", max_length=120)
    badge: str = Field(default="", max_length=36)
    brand_handle: str = Field(default="", max_length=40)
    theme: (
        Literal[
            "cinema_amber",
            "neon_gaming",
            "code_terminal",
            "warm_studio",
            "gym_grit",
            "react_pop",
            "stage_warm",
            "bench_crisp",
        ]
        | None
    ) = None
    frame_pct: float = Field(default=0.25, ge=0.0, le=0.95)
    secondary_frame_pct: float | None = Field(default=None, ge=0.0, le=0.95)
    enhance_frame: bool = True
    overlay_text: bool = True
    use_ai_prompt: bool = True
    language: LanguageHintLiteral = "auto"
    ui_language: LanguageHintLiteral | None = None
    languages: list[LanguageCodeLiteral] | None = None
    localized_copy: dict[str, ThumbnailCopyPayload] | None = None
    asset_id: str | None = None
    secondary_asset_id: str | None = None
    backdrop_id: str | None = None
    text_position: Literal["auto", "bottom", "top", "center"] = "auto"
    text_align: Literal["auto", "left", "center", "right"] = "auto"
    scrim_strength: float = Field(default=1.0, ge=0.0, le=1.6)
    output_dir: str | None = None


class ThumbnailRegenerateResponse(BaseModel):
    project_id: str
    relpath: str
    url: str
    delivery_dir: str
    platform: str = "youtube"
    style_used: str = "youtube_bold_impact"
    format: str = "png"
    size_bytes: int = 0
    backend_requested: str
    backend_used: str
    fallback_reason: str | None = None
    headline: str
    subheadline: str = ""
    badge: str
    prompt_used: str
    width: int
    height: int
    resolved_language: str = "en"
    items: list[ThumbnailVariantItem] = Field(default_factory=list)


class ProjectDeleteResponse(BaseModel):
    project_id: str
    deleted_assets: int
    deleted_revisions: int
    deleted_jobs: int
    deleted_scratch_files: int
    deleted_exports_dir: bool
    deleted_export_paths: list[str] = Field(default_factory=list)


class AssetDeleteResponse(BaseModel):
    project_id: str
    asset_id: str
    deleted_scratch_files: int


class ThumbnailDeleteResponse(BaseModel):
    project_id: str
    filename: str
    removed: bool
