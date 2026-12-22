"""Add nullable media_asset_id column to cutdecision for multi-clip isolation."""

from __future__ import annotations

import sqlalchemy as sa
import sqlmodel

from alembic import op

revision = "0004_cut_decision_media_asset"
down_revision = "0003_clip_speed_and_transitions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("cutdecision") as batch_op:
        batch_op.add_column(sa.Column("media_asset_id", sqlmodel.sql.sqltypes.AutoString(), nullable=True))
        batch_op.create_index("ix_cutdecision_media_asset_id", ["media_asset_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("cutdecision") as batch_op:
        batch_op.drop_index("ix_cutdecision_media_asset_id")
        batch_op.drop_column("media_asset_id")
