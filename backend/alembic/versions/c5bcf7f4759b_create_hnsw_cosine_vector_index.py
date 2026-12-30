"""Create HNSW cosine vector index

Revision ID: c5bcf7f4759b
Revises: 973c3af3da98
Create Date: 2026-12-30 21:42:07.953505

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c5bcf7f4759b'
down_revision: Union[str, Sequence[str], None] = '973c3af3da98'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:

    op.create_index(
        "ix_document_chunks_embedding_hnsw",
        "document_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={
            "embedding": "vector_cosine_ops"
        },
        postgresql_with={
            "m": 16,
            "ef_construction": 64
        }
    )


def downgrade() -> None:

    op.drop_index(
        "ix_document_chunks_embedding_hnsw",
        table_name="document_chunks"
    )
