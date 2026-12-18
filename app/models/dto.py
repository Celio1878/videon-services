"""Typed Pydantic v2 request and response DTOs for VideOn API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ArchetypeLiteral = Literal["gaming", "code-screen", "talking-head", "idea-pitch", "gym-workout"]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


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
    default_resolution: str = "1080p60"


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=140)
    archetype: ArchetypeLiteral = "code-screen"
    primary_language: Literal["auto", "pt-BR", "en"] = "auto"
    target_resolution: Literal["1080p60", "1440p60"] = "1080p60"


class ProjectResponse(BaseModel):
    id: str
    name: str
    archetype: str
    primary_language: str
    target_resolution: str
    active_revision_id: str | None
    postprod_config: dict[str, Any]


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
    width: int
    height: int
    fps: float
    duration_ms: int
    sync_offset_ms: float
    proxy_path: str | None
    waveform_path: str | None = None
    audio_tracks: int = 0


class MediaBrowseFile(BaseModel):
    name: str
    path: str
    size_bytes: int
    ext: str
    root: str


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
    language_hint: Literal["auto", "pt-BR", "en"] = "auto"
    tech_glossary: list[str] = Field(default_factory=lambda: ["FastAPI", "SQLite", "NVENC", "DaVinci Resolve"])


class TimelineEditRequest(BaseModel):
    action: Literal["delete_words", "restore_words", "toggle_cut", "set_zoom"]
    word_ids: list[str] = Field(default_factory=list)
    cut_id: str | None = None
    accepted: bool | None = None
    clip_id: str | None = None
    zoom_scale: float | None = Field(default=None, ge=1.0, le=3.0)
    zoom_center_x: float | None = Field(default=None, ge=0.0, le=1.0)
    zoom_center_y: float | None = Field(default=None, ge=0.0, le=1.0)


class PostProdUpdateRequest(BaseModel):
    denoise_enabled: bool = True
    lufs_target: float = Field(default=-14.0, ge=-24.0, le=-9.0)
    game_ducking_db: float = Field(default=-10.0, ge=-24.0, le=0.0)
    lut_name: Literal["neutral_clean", "warm_talking_head", "gaming_punch", "crisp_screen", "gym_grit"] = "neutral_clean"
    exposure: float = Field(default=0.0, ge=-1.0, le=1.0)
    contrast: float = Field(default=1.0, ge=0.5, le=2.0)
    saturation: float = Field(default=1.0, ge=0.0, le=2.0)
    caption_theme: Literal["bold-amber", "clean-mono", "minimal-white"] = "bold-amber"
    upscaler: Literal["lanczos_cas", "real_esrgan"] = "lanczos_cas"
    interpolate_60fps: bool = False
    webcam_matting: Literal["off", "blur", "cutout"] = "off"
    adr_dub_language: Literal["off", "pt-BR", "en"] = "off"


class ShortUpdateRequest(BaseModel):
    approved: bool | None = None
    layout_mode: Literal["single-face", "split-screen"] | None = None


class ExportRequest(BaseModel):
    output_dir: str | None = None
    preset: Literal["1080p60", "1440p60"] = "1080p60"
    include_shorts: bool = True
    export_otio: bool = True
    export_fcpxml: bool = True
    export_mlt: bool = True
    prepare_resolve_linux_dnxhr: bool = False
    burn_captions: bool = True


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
    license: str
    label: str
    vram_gb: float = 0.0


class ThumbnailBackendsResponse(BaseModel):
    backends: list[ThumbnailBackendInfo]


class ThumbnailRegenerateRequest(BaseModel):
    backend: Literal["auto", "video_frame", "sana_sprint", "flux_schnell_nf4"] = "auto"
    prompt: str = Field(default="", max_length=400)
    headline: str = Field(default="", max_length=90)
    badge: str = Field(default="", max_length=36)
    theme: Literal["cinema_amber", "neon_gaming", "code_terminal", "warm_studio", "gym_grit"] | None = None
    frame_pct: float = Field(default=0.25, ge=0.0, le=0.95)
    overlay_text: bool = True
    use_ai_prompt: bool = True
    output_dir: str | None = None


class ThumbnailRegenerateResponse(BaseModel):
    project_id: str
    relpath: str
    url: str
    delivery_dir: str
    backend_requested: str
    backend_used: str
    fallback_reason: str | None = None
    headline: str
    badge: str
    prompt_used: str
    width: int
    height: int
