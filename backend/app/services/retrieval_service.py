import logging

from time import perf_counter

from sqlalchemy import select, func, text
from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.document import Document
from app.models.document_chunk import DocumentChunk

from app.schemas.search import (
    SemanticSearchRequest,
    SemanticSearchResponse,
    SearchResult,
    SearchStatsResponse
)

from app.services.embedding_service import (
    EmbeddingService,
    EmbeddingServiceError
)


logger = logging.getLogger(__name__)


class RetrievalServiceError(Exception):
    pass


class RetrievalService:

    def search(
        self,
        db: Session,
        request: SemanticSearchRequest
    ) -> SemanticSearchResponse:

        started_at = perf_counter()

        # Phase 1: generate the query embedding.

        embedding_started_at = perf_counter()

        embedding_service = EmbeddingService()

        try:

            query_embedding = (
                embedding_service.embed_query(
                    request.query
                )
            )

        finally:

            embedding_service.close()

        embedding_time_ms = (
            perf_counter() - embedding_started_at
        ) * 1000

        # Phase 2: retrieve relevant chunks.

        retrieval_started_at = perf_counter()

        results = self.retrieve_chunks(
            db=db,
            query_embedding=query_embedding,
            top_k=request.top_k,
            min_similarity=request.min_similarity,
            document_ids=request.document_ids,
            exact_search=request.exact_search
        )

        retrieval_time_ms = (
            perf_counter() - retrieval_started_at
        ) * 1000

        total_time_ms = (
            perf_counter() - started_at
        ) * 1000

        return SemanticSearchResponse(
            query=request.query,
            embedding_model=(
                settings.gemini_embedding_model
            ),
            embedding_dimensions=(
                settings.gemini_embedding_dimensions
            ),
            top_k=request.top_k,
            min_similarity=request.min_similarity,
            exact_search=request.exact_search,
            total_results=len(results),
            embedding_time_ms=round(
                embedding_time_ms, 2
            ),
            retrieval_time_ms=round(
                retrieval_time_ms, 2
            ),
            total_time_ms=round(
                total_time_ms, 2
            ),
            results=results
        )

    def retrieve_chunks(
        self,
        db: Session,
        query_embedding: list[float],
        top_k: int,
        min_similarity: float = 0.0,
        document_ids: list[int] | None = None,
        exact_search: bool = False
    ) -> list[SearchResult]:

        if len(query_embedding) != (
            settings.gemini_embedding_dimensions
        ):

            raise RetrievalServiceError(
                "Query embedding dimensions do not match"
            )

        if not 1 <= top_k <= settings.search_max_top_k:

            raise RetrievalServiceError(
                "Invalid Top-K value"
            )

        if not -1.0 <= min_similarity <= 1.0:

            raise RetrievalServiceError(
                "Invalid similarity threshold"
            )

        # An explicitly empty document scope must
        # never become an unrestricted search.

        if document_ids is not None and not document_ids:
            return []

        try:

            # Use a transaction-local HNSW setting.

            db.execute(
                text("""
                    SELECT set_config(
                        'hnsw.ef_search',
                        :ef_search,
                        true
                    )
                """),
                {
                    "ef_search": str(
                        settings.hnsw_ef_search
                    )
                }
            )

            # Exact search is useful for evaluating
            # approximate nearest-neighbor retrieval.

            if exact_search:

                db.execute(
                    text(
                        "SET LOCAL enable_indexscan = off"
                    )
                )

                db.execute(
                    text(
                        "SET LOCAL enable_bitmapscan = off"
                    )
                )

                db.execute(
                    text(
                        "SET LOCAL enable_indexonlyscan = off"
                    )
                )

            distance = (
                DocumentChunk.embedding.cosine_distance(
                    query_embedding
                )
            )

            max_distance = 1.0 - min_similarity

            statement = (
                select(
                    DocumentChunk.id.label(
                        "chunk_id"
                    ),
                    DocumentChunk.document_id,
                    Document.title.label(
                        "document_title"
                    ),
                    DocumentChunk.document_page_id,
                    DocumentChunk.page_number,
                    DocumentChunk.section_number,
                    DocumentChunk.chunk_index,
                    DocumentChunk.content,
                    DocumentChunk.character_count,
                    distance.label(
                        "cosine_distance"
                    )
                )
                .join(
                    Document,
                    Document.id
                    == DocumentChunk.document_id
                )
                .where(
                    Document.status == "completed",
                    Document.indexing_status == "indexed",
                    DocumentChunk.embedding_model
                    == settings.gemini_embedding_model,
                    DocumentChunk.embedding_dimensions
                    == settings.gemini_embedding_dimensions,
                    distance <= max_distance
                )
            )

            if document_ids is not None:

                statement = statement.where(
                    DocumentChunk.document_id.in_(
                        document_ids
                    )
                )

            statement = (
                statement
                .order_by(distance.asc())
                .limit(top_k)
            )

            rows = db.execute(
                statement
            ).mappings().all()

            results = []

            for rank, row in enumerate(
                rows,
                start=1
            ):

                cosine_distance = float(
                    row["cosine_distance"]
                )

                similarity = 1.0 - cosine_distance

                # Protect against tiny floating-point
                # deviations outside the expected range.

                similarity = max(
                    -1.0,
                    min(1.0, similarity)
                )

                results.append(
                    SearchResult(
                        rank=rank,
                        chunk_id=row["chunk_id"],
                        document_id=row["document_id"],
                        document_title=row[
                            "document_title"
                        ],
                        document_page_id=row[
                            "document_page_id"
                        ],
                        page_number=row["page_number"],
                        section_number=row[
                            "section_number"
                        ],
                        chunk_index=row["chunk_index"],
                        content=row["content"],
                        character_count=row[
                            "character_count"
                        ],
                        similarity=round(
                            similarity, 6
                        ),
                        cosine_distance=round(
                            cosine_distance, 6
                        )
                    )
                )

            return results

        except Exception as exc:

            db.rollback()

            logger.error(
                "Vector retrieval failed: %s",
                type(exc).__name__
            )

            raise RetrievalServiceError(
                "Unable to retrieve document chunks"
            ) from exc

    def get_stats(
        self,
        db: Session
    ) -> SearchStatsResponse:

        total_documents = db.scalar(
            select(func.count(Document.id))
        ) or 0

        indexed_documents = db.scalar(
            select(func.count(Document.id))
            .where(
                Document.status == "completed",
                Document.indexing_status == "indexed"
            )
        ) or 0

        total_chunks = db.scalar(
            select(
                func.count(DocumentChunk.id)
            )
        ) or 0

        searchable_chunks = db.scalar(
            select(
                func.count(DocumentChunk.id)
            )
            .join(
                Document,
                Document.id
                == DocumentChunk.document_id
            )
            .where(
                Document.status == "completed",
                Document.indexing_status == "indexed",
                DocumentChunk.embedding_model
                == settings.gemini_embedding_model,
                DocumentChunk.embedding_dimensions
                == settings.gemini_embedding_dimensions
            )
        ) or 0

        extension_version = db.scalar(
            text("""
                SELECT extversion
                FROM pg_extension
                WHERE extname = 'vector'
            """)
        )

        index_exists = db.scalar(
            text("""
                SELECT EXISTS (
                    SELECT 1
                    FROM pg_index
                    WHERE indexrelid = to_regclass(
                        'ix_document_chunks_embedding_hnsw'
                    )
                    AND indisvalid = true
                )
            """)
        )

        index_size = db.scalar(
            text("""
                SELECT pg_relation_size(
                    to_regclass(
                        'ix_document_chunks_embedding_hnsw'
                    )
                )
            """)
        )

        return SearchStatsResponse(
            total_documents=total_documents,
            indexed_documents=indexed_documents,
            total_chunks=total_chunks,
            searchable_chunks=searchable_chunks,
            embedding_model=(
                settings.gemini_embedding_model
            ),
            embedding_dimensions=(
                settings.gemini_embedding_dimensions
            ),
            vector_extension_version=extension_version,
            hnsw_index_exists=bool(index_exists),
            hnsw_index_size_bytes=index_size
        )
