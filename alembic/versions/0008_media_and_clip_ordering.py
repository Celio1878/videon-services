"""Add persistent order_index and recorded_at_ms columns with non-destructive backfill."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0008_media_and_clip_ordering"
down_revision = "0007_saved_folders"
branch_labels = None
depends_on = None

_BACKFILL_MEDIAASSET_SQL = """
WITH ranked AS (
    SELECT rowid AS rid,
           ROW_NUMBER() OVER (PARTITION BY project_id ORDER BY created_at, rowid) - 1 AS rn
    FROM mediaasset
)
UPDATE mediaasset
SET order_index = (SELECT rn FROM ranked WHERE ranked.rid = mediaasset.rowid)
"""

_BACKFILL_TIMELINECLIP_SQL = """
WITH ranked AS (
    SELECT rowid AS rid,
           ROW_NUMBER() OVER (PARTITION BY revision_id ORDER BY timeline_start_ms, source_in_ms, rowid) - 1 AS rn
    FROM timelineclip
)
UPDATE timelineclip
SET order_index = (SELECT rn FROM ranked WHERE ranked.rid = timelineclip.rowid)
"""


def upgrade() -> None:
    op.add_column("mediaasset", sa.Column("order_index", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("mediaasset", sa.Column("recorded_at_ms", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("timelineclip", sa.Column("order_index", sa.Integer(), nullable=False, server_default="0"))
    op.create_index("ix_mediaasset_order_index", "mediaasset", ["order_index"], unique=False)
    op.create_index("ix_timelineclip_order_index", "timelineclip", ["order_index"], unique=False)
    op.execute(sa.text(_BACKFILL_MEDIAASSET_SQL))
    op.execute(sa.text(_BACKFILL_TIMELINECLIP_SQL))


def downgrade() -> None:
    op.drop_index("ix_timelineclip_order_index", table_name="timelineclip")
    op.drop_index("ix_mediaasset_order_index", table_name="mediaasset")
    with op.batch_alter_table("timelineclip") as batch_op:
        batch_op.drop_column("order_index")
    with op.batch_alter_table("mediaasset") as batch_op:
        batch_op.drop_column("recorded_at_ms")
        batch_op.drop_column("order_index")
