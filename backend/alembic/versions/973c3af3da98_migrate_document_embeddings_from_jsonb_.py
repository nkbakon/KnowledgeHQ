"""Migrate document embeddings from JSONB to vector

Revision ID: 973c3af3da98
Revises: a2432d22666c
Create Date: 2026-12-30 20:15:18.702620

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from sqlalchemy.dialects.postgresql import JSONB
from pgvector.sqlalchemy import Vector


# revision identifiers, used by Alembic.
revision: str = '973c3af3da98'
down_revision: Union[str, Sequence[str], None] = 'a2432d22666c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:

    op.execute(
        "CREATE EXTENSION IF NOT EXISTS vector"
    )

    connection = op.get_bind()

    invalid_count = connection.execute(
        sa.text("""
            SELECT COUNT(*)
            FROM document_chunks
            WHERE embedding IS NULL
               OR embedding_dimensions <> 768
               OR CASE
                    WHEN jsonb_typeof(embedding) = 'array'
                    THEN jsonb_array_length(embedding) <> 768
                    ELSE TRUE
                  END
        """)
    ).scalar_one()

    if invalid_count > 0:

        raise RuntimeError(
            f"Found {invalid_count} invalid embeddings. "
            "Correct them before migration."
        )

    op.alter_column(
        "document_chunks",
        "embedding",
        existing_type=JSONB(),
        type_=Vector(768),
        existing_nullable=False,
        postgresql_using="embedding::text::vector(768)"
    )


def downgrade() -> None:

    op.alter_column(
        "document_chunks",
        "embedding",
        existing_type=Vector(768),
        type_=JSONB(),
        existing_nullable=False,
        postgresql_using="embedding::text::jsonb"
    )
