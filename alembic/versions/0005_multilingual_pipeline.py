"""Add multilingual columns to project, captioncue, and overlayelement tables."""

from __future__ import annotations

import sqlalchemy as sa
import sqlmodel

from alembic import op

revision = "0005_multilingual_pipeline"
down_revision = "0004_cut_decision_media_asset"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("project") as batch_op:
        batch_op.add_column(
            sa.Column(
                "target_languages_json",
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default="[]",
            )
        )
        batch_op.add_column(
            sa.Column(
                "director_metadata_json",
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default="{}",
            )
        )
    with op.batch_alter_table("captioncue") as batch_op:
        batch_op.add_column(
            sa.Column(
                "translations_json",
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default="{}",
            )
        )
    with op.batch_alter_table("overlayelement") as batch_op:
        batch_op.add_column(
            sa.Column(
                "translations_json",
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default="{}",
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("overlayelement") as batch_op:
        batch_op.drop_column("translations_json")
    with op.batch_alter_table("captioncue") as batch_op:
        batch_op.drop_column("translations_json")
    with op.batch_alter_table("project") as batch_op:
        batch_op.drop_column("director_metadata_json")
        batch_op.drop_column("target_languages_json")
