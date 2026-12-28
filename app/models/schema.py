"""SQLModel schema for VideOn (15 tables persisted in SQLite WAL)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from sqlmodel import Field, SQLModel

ArchetypeType = Literal[
    "gaming",
    "code-screen",
    "talking-head",
    "idea-pitch",
    "gym-workout",
    "react",
    "music",
    "maintenance",
]


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _uuid() -> str:
    return str(uuid4())


class Project(SQLModel, table=True):
    """Top-level VideOn editing project."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    name: str
    archetype: str = Field(default="code-screen", index=True)
    primary_language: str = Field(default="auto")
    target_languages_json: str = Field(default="[]")
    director_metadata_json: str = Field(default="{}")
    target_resolution: str = Field(default="1080p60")
    active_revision_id: str | None = None
    redo_stack_json: str = Field(default="[]")
    postprod_config_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class MediaAsset(SQLModel, table=True):
    """Read-only indexed recording asset (never duplicated or mutated)."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    project_id: str = Field(foreign_key="project.id", index=True)
    role: str = Field(default="main")  # main | screen | webcam | mic | bgm
    source_path: str
    sha256_head: str
    container_format: str = "mkv"
    video_codec: str = "h264"
    pix_fmt: str = "yuv420p"
    color_transfer: str = "bt709"
    rotation_deg: int = 0
    is_hdr: bool = False
    is_vfr: bool = False
    width: int = 1920
    height: int = 1080
    fps: float = 60.0
    duration_ms: int = 0
    sync_offset_ms: float = 0.0
    order_index: int = Field(default=0, index=True)
    recorded_at_ms: int = Field(default=0)
    proxy_path: str | None = None
    waveform_path: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)


class AudioStream(SQLModel, table=True):
    """Individual audio stream inside a multi-track OBS MKV/MP4 container or clip."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    media_asset_id: str = Field(foreign_key="mediaasset.id", index=True)
    stream_index: int = 0
    role: str = Field(default="mic")  # mic | game | desktop | bgm
    codec: str = "aac"
    sample_rate: int = 48000
    channels: int = 2
    gain_db: float = 0.0
    ducking_enabled: bool = True


class TimelineRevision(SQLModel, table=True):
    """Immutable versioned snapshot of an editable timeline for undo/redo."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    project_id: str = Field(foreign_key="project.id", index=True)
    parent_revision_id: str | None = None
    summary: str = "Initial AI Director rough cut"
    recipe_used: str = "code-screen"
    target_fps: int = 60
    created_at: datetime = Field(default_factory=_utcnow)


class TimelineClip(SQLModel, table=True):
    """Non-destructive EDL clip range inside a TimelineRevision."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    revision_id: str = Field(foreign_key="timelinerevision.id", index=True)
    media_asset_id: str = Field(foreign_key="mediaasset.id")
    track_name: str = "V1"  # V1 | V2_PIP | A1_MIC | A2_GAME
    source_in_ms: int = 0
    source_out_ms: int = 0
    timeline_start_ms: int = 0
    order_index: int = Field(default=0, index=True)
    zoom_scale: float = 1.0
    zoom_center_x: float = 0.5
    zoom_center_y: float = 0.5
    pip_corner: str = "bottom-right"
    speed: float = 1.0
    transition_type: str = "cut"  # cut | crossfade | fadeblack
    crossfade_ms: int = 20
    label: str = Field(default="")
    enabled: bool = True


class CutDecision(SQLModel, table=True):
    """AI Director or manual cut rationale linked to a timeline revision."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    revision_id: str = Field(foreign_key="timelinerevision.id", index=True)
    media_asset_id: str | None = Field(default=None, foreign_key="mediaasset.id", index=True)
    reason: str = "silence"  # silence | filler | bad_take | pacing | highlight | rest_gap | lead_trim
    start_ms: int
    end_ms: int
    accepted: bool = True
    confidence: float = 0.9


class TranscriptWord(SQLModel, table=True):
    """Word-level bilingual transcript token driving text-based video editing."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    project_id: str = Field(foreign_key="project.id", index=True)
    media_asset_id: str = Field(foreign_key="mediaasset.id")
    word_index: int = 0
    text: str
    language: str = "pt-BR"
    start_ms: int
    end_ms: int
    confidence: float = 0.95
    is_filler: bool = False
    deleted: bool = False


class CaptionCue(SQLModel, table=True):
    """Synced bilingual subtitle / animated caption cue."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    project_id: str = Field(foreign_key="project.id", index=True)
    language: str = "pt-BR"  # pt-BR | en
    start_ms: int
    end_ms: int
    text: str
    translated_text: str | None = None
    translations_json: str = Field(default="{}")
    words_json: str = "[]"


class OverlayElement(SQLModel, table=True):
    """Native 1440p60 programmatic overlay (lower-third, chapter card, code card, Mermaid diagram)."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    revision_id: str = Field(foreign_key="timelinerevision.id", index=True)
    kind: str = "lower-third"  # lower-third | chapter | code-card | mermaid
    start_ms: int
    end_ms: int
    title: str
    payload_json: str = "{}"
    translations_json: str = Field(default="{}")
    clip_id: str | None = Field(default=None, index=True)
    clip_offset_ms: int | None = None
    auto_number: bool = Field(default=False)
    rendered_png_path: str | None = None


class ShortCandidate(SQLModel, table=True):
    """AI-ranked 9:16 (1080x1920 60fps) vertical Short/Reel highlight candidate."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    project_id: str = Field(foreign_key="project.id", index=True)
    title: str
    hook_score: float = 0.85
    start_ms: int
    end_ms: int
    layout_mode: str = "split-screen"  # single-face | split-screen
    crop_keyframes_json: str = "[]"
    approved: bool = True


class ColorGradePreset(SQLModel, table=True):
    """Bundled or user-tuned .cube LUT + parametric color settings."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    name: str = Field(unique=True)
    lut_name: str = "neutral_clean"
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    temperature: float = 0.0


class RenderJob(SQLModel, table=True):
    """Durable async job queue item (ingest, direct, render, export)."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    project_id: str = Field(foreign_key="project.id", index=True)
    job_type: str = "direct"  # ingest | direct | render | export
    status: str = Field(default="queued", index=True)  # queued | running | completed | failed | cancelled
    current_stage: str = "pending"
    progress_pct: float = 0.0
    peak_vram_gb: float = 0.0
    result_json: str = "{}"
    error_message: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class PipelineStageCheckpoint(SQLModel, table=True):
    """Resumable checkpoint per VRAM stage inside a RenderJob."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    job_id: str = Field(foreign_key="renderjob.id", index=True)
    stage_name: str
    status: str = "completed"
    output_json: str = "{}"
    vram_used_gb: float = 0.0
    created_at: datetime = Field(default_factory=_utcnow)


class ScratchCacheEntry(SQLModel, table=True):
    """LRU-tracked proxy/waveform/filmstrip cache file inside scratch_dir."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    media_asset_id: str = Field(foreign_key="mediaasset.id", index=True)
    artifact_kind: str = "proxy_720p"
    file_path: str = Field(unique=True)
    size_bytes: int = 0
    last_accessed_at: datetime = Field(default_factory=_utcnow)


class PairedDevice(SQLModel, table=True):
    """QR-paired LAN device authorized for X-VideOn-Device HMAC authentication."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    device_name: str
    token_hash: str
    pairing_code_used: str = ""
    created_at: datetime = Field(default_factory=_utcnow)
    revoked: bool = False


class SavedFolder(SQLModel, table=True):
    """User-authorized media or export folder persisted in SQLite (no .env edits required)."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    path: str = Field(index=True)
    kind: str = Field(default="media", index=True)  # media | export
    label: str = Field(default="")
    created_at: datetime = Field(default_factory=_utcnow)
