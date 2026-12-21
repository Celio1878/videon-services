"""Add speed and transition_type columns to timelineclip."""

from __future__ import annotations

import sqlalchemy as sa
import sqlmodel

from alembic import op

revision = "0003_clip_speed_and_transitions"
down_revision = "0002_media_asset_mov_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("timelineclip") as batch_op:
        batch_op.add_column(sa.Column("speed", sa.Float(), nullable=False, server_default="1.0"))
        batch_op.add_column(
            sa.Column("transition_type", sqlmodel.sql.sqltypes.AutoString(), nullable=False, server_default="cut")
        )


def downgrade() -> None:
    with op.batch_alter_table("timelineclip") as batch_op:
        batch_op.drop_column("transition_type")
        batch_op.drop_column("speed")
