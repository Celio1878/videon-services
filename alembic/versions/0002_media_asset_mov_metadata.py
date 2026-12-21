"""Add QuickTime/MOV metadata columns to mediaasset."""

from __future__ import annotations

import sqlalchemy as sa
import sqlmodel

from alembic import op

revision = "0002_media_asset_mov_metadata"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("mediaasset") as batch_op:
        batch_op.add_column(
            sa.Column("video_codec", sqlmodel.sql.sqltypes.AutoString(), nullable=False, server_default="h264")
        )
        batch_op.add_column(
            sa.Column("pix_fmt", sqlmodel.sql.sqltypes.AutoString(), nullable=False, server_default="yuv420p")
        )
        batch_op.add_column(
            sa.Column("color_transfer", sqlmodel.sql.sqltypes.AutoString(), nullable=False, server_default="bt709")
        )
        batch_op.add_column(sa.Column("rotation_deg", sa.Integer(), nullable=False, server_default="0"))
        batch_op.add_column(sa.Column("is_hdr", sa.Boolean(), nullable=False, server_default="0"))
        batch_op.add_column(sa.Column("is_vfr", sa.Boolean(), nullable=False, server_default="0"))


def downgrade() -> None:
    with op.batch_alter_table("mediaasset") as batch_op:
        batch_op.drop_column("is_vfr")
        batch_op.drop_column("is_hdr")
        batch_op.drop_column("rotation_deg")
        batch_op.drop_column("color_transfer")
        batch_op.drop_column("pix_fmt")
        batch_op.drop_column("video_codec")
