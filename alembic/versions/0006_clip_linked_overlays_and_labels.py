"""Add label to TimelineClip and clip-linked overlay columns to OverlayElement."""

from __future__ import annotations

import sqlalchemy as sa
import sqlmodel

from alembic import op

revision = "0006_clip_linked_overlays_and_labels"
down_revision = "0005_multilingual_pipeline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("timelineclip") as batch_op:
        batch_op.add_column(
            sa.Column(
                "label",
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default="",
            )
        )
    with op.batch_alter_table("overlayelement") as batch_op:
        batch_op.add_column(
            sa.Column(
                "clip_id",
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=True,
            )
        )
        batch_op.add_column(
            sa.Column(
                "clip_offset_ms",
                sa.Integer(),
                nullable=True,
            )
        )
        batch_op.add_column(
            sa.Column(
                "auto_number",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("overlayelement") as batch_op:
        batch_op.drop_column("auto_number")
        batch_op.drop_column("clip_offset_ms")
        batch_op.drop_column("clip_id")
    with op.batch_alter_table("timelineclip") as batch_op:
        batch_op.drop_column("label")
