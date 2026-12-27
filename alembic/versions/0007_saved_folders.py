"""Create SavedFolder table for persistent media and export library roots."""

from __future__ import annotations

import sqlalchemy as sa
import sqlmodel

from alembic import op

revision = "0007_saved_folders"
down_revision = "0006_clip_linked_overlays_and_labels"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "savedfolder",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("path", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("kind", sqlmodel.sql.sqltypes.AutoString(), nullable=False, server_default="media"),
        sa.Column("label", sqlmodel.sql.sqltypes.AutoString(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_savedfolder_path", "savedfolder", ["path"], unique=False)
    op.create_index("ix_savedfolder_kind", "savedfolder", ["kind"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_savedfolder_kind", table_name="savedfolder")
    op.drop_index("ix_savedfolder_path", table_name="savedfolder")
    op.drop_table("savedfolder")
