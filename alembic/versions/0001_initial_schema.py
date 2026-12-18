"""Initial VideOn SQLite WAL schema."""

from __future__ import annotations

import sqlalchemy as sa
import sqlmodel

from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "project",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("archetype", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("primary_language", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("target_resolution", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("active_revision_id", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column("redo_stack_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("postprod_config_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_project_archetype", "project", ["archetype"], unique=False)

    op.create_table(
        "colorgradepreset",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("lut_name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("exposure", sa.Float(), nullable=False),
        sa.Column("contrast", sa.Float(), nullable=False),
        sa.Column("saturation", sa.Float(), nullable=False),
        sa.Column("temperature", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )

    op.create_table(
        "paireddevice",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("device_name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("token_hash", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("pairing_code_used", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("revoked", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "mediaasset",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("project_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("role", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("source_path", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("sha256_head", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("container_format", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("fps", sa.Float(), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("sync_offset_ms", sa.Float(), nullable=False),
        sa.Column("proxy_path", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column("waveform_path", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["project.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_mediaasset_project_id", "mediaasset", ["project_id"], unique=False)

    op.create_table(
        "audiostream",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("media_asset_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("stream_index", sa.Integer(), nullable=False),
        sa.Column("role", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("codec", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("sample_rate", sa.Integer(), nullable=False),
        sa.Column("channels", sa.Integer(), nullable=False),
        sa.Column("gain_db", sa.Float(), nullable=False),
        sa.Column("ducking_enabled", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["media_asset_id"], ["mediaasset.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audiostream_media_asset_id", "audiostream", ["media_asset_id"], unique=False)

    op.create_table(
        "timelinerevision",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("project_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("parent_revision_id", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column("summary", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("recipe_used", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("target_fps", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["project.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_timelinerevision_project_id", "timelinerevision", ["project_id"], unique=False)

    op.create_table(
        "timelineclip",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("revision_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("media_asset_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("track_name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("source_in_ms", sa.Integer(), nullable=False),
        sa.Column("source_out_ms", sa.Integer(), nullable=False),
        sa.Column("timeline_start_ms", sa.Integer(), nullable=False),
        sa.Column("zoom_scale", sa.Float(), nullable=False),
        sa.Column("zoom_center_x", sa.Float(), nullable=False),
        sa.Column("zoom_center_y", sa.Float(), nullable=False),
        sa.Column("pip_corner", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("crossfade_ms", sa.Integer(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["media_asset_id"], ["mediaasset.id"]),
        sa.ForeignKeyConstraint(["revision_id"], ["timelinerevision.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_timelineclip_revision_id", "timelineclip", ["revision_id"], unique=False)

    op.create_table(
        "cutdecision",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("revision_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("reason", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("accepted", sa.Boolean(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["revision_id"], ["timelinerevision.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_cutdecision_revision_id", "cutdecision", ["revision_id"], unique=False)

    op.create_table(
        "transcriptword",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("project_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("media_asset_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("word_index", sa.Integer(), nullable=False),
        sa.Column("text", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("language", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("is_filler", sa.Boolean(), nullable=False),
        sa.Column("deleted", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["media_asset_id"], ["mediaasset.id"]),
        sa.ForeignKeyConstraint(["project_id"], ["project.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_transcriptword_project_id", "transcriptword", ["project_id"], unique=False)

    op.create_table(
        "captioncue",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("project_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("language", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("text", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("translated_text", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column("words_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["project.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_captioncue_project_id", "captioncue", ["project_id"], unique=False)

    op.create_table(
        "overlayelement",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("revision_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("kind", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("title", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("payload_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("rendered_png_path", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.ForeignKeyConstraint(["revision_id"], ["timelinerevision.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_overlayelement_revision_id", "overlayelement", ["revision_id"], unique=False)

    op.create_table(
        "shortcandidate",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("project_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("title", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("hook_score", sa.Float(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("layout_mode", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("crop_keyframes_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("approved", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["project.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_shortcandidate_project_id", "shortcandidate", ["project_id"], unique=False)

    op.create_table(
        "renderjob",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("project_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("job_type", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("status", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("current_stage", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("progress_pct", sa.Float(), nullable=False),
        sa.Column("peak_vram_gb", sa.Float(), nullable=False),
        sa.Column("result_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("error_message", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["project.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_renderjob_project_id", "renderjob", ["project_id"], unique=False)
    op.create_index("ix_renderjob_status", "renderjob", ["status"], unique=False)

    op.create_table(
        "pipelinestagecheckpoint",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("job_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("stage_name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("status", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("output_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("vram_used_gb", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["renderjob.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_pipelinestagecheckpoint_job_id", "pipelinestagecheckpoint", ["job_id"], unique=False)

    op.create_table(
        "scratchcacheentry",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("media_asset_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("artifact_kind", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("file_path", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("last_accessed_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["media_asset_id"], ["mediaasset.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("file_path"),
    )
    op.create_index("ix_scratchcacheentry_media_asset_id", "scratchcacheentry", ["media_asset_id"], unique=False)


def downgrade() -> None:
    for tbl in (
        "scratchcacheentry",
        "pipelinestagecheckpoint",
        "renderjob",
        "shortcandidate",
        "overlayelement",
        "captioncue",
        "transcriptword",
        "cutdecision",
        "timelineclip",
        "timelinerevision",
        "audiostream",
        "mediaasset",
        "paireddevice",
        "colorgradepreset",
        "project",
    ):
        op.drop_table(tbl)
