import logging

from time import perf_counter

from sqlalchemy.orm import Session

from app.core.config import settings

from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ChatMetrics,
    ChatUsage
)

from app.schemas.search import (
    SemanticSearchRequest
)

from app.services.retrieval_service import (
    RetrievalService
)

from app.services.gemini_service import (
    GeminiService
)

from app.services.context_service import (
    ContextService
)

from app.services.citation_service import (
    CitationService
)


logger = logging.getLogger(__name__)


INSUFFICIENT_ANSWER = (
    "I couldn't find enough supporting information "
    "in the available company documents to answer "
    "your question."
)

PARTIAL_ANSWER_NOTICE = (
    "The available company documents only support "
    "part of the requested answer."
)


class RAGService:

    def __init__(self):

        self.retrieval_service = RetrievalService()

        self.context_service = ContextService()

        self.citation_service = CitationService()

    def answer_question(
        self,
        db: Session,
        request: ChatRequest
    ) -> ChatResponse:

        started_at = perf_counter()

        metrics = ChatMetrics()

        usage = ChatUsage()

        # Phase 1: semantic retrieval.

        retrieval_started_at = perf_counter()

        search_request = SemanticSearchRequest(
            query=request.question,
            top_k=settings.rag_top_k,
            min_similarity=(
                settings.rag_min_similarity
            ),
            document_ids=request.document_ids,
            exact_search=(
                request.document_ids is not None
            )
        )

        search_response = (
            self.retrieval_service.search(
                db=db,
                request=search_request
            )
        )

        metrics.retrieval_time_ms = round(
            (
                perf_counter()
                - retrieval_started_at
            ) * 1000,
            2
        )

        metrics.retrieved_chunks = len(
            search_response.results
        )

        # Retrieval is read-only. End the database
        # transaction before further network calls.

        db.rollback()

        if not search_response.results:

            return self.insufficient_response(
                question=request.question,
                metrics=metrics,
                usage=usage,
                started_at=started_at
            )

        gemini_service = GeminiService()

        try:

            # Phase 2: context construction.

            context_started_at = perf_counter()

            context = (
                self.context_service.build_context(
                    question=request.question,
                    results=search_response.results,
                    gemini_service=gemini_service
                )
            )

            metrics.context_time_ms = round(
                (
                    perf_counter()
                    - context_started_at
                ) * 1000,
                2
            )

            metrics.context_chunks = len(
                context.sources
            )

            metrics.counted_input_tokens = (
                context.counted_input_tokens
            )

            if not context.sources:

                return self.insufficient_response(
                    question=request.question,
                    metrics=metrics,
                    usage=usage,
                    started_at=started_at
                )

            # Phase 3: grounded generation.

            generation_started_at = perf_counter()

            generated_answer, usage = (
                gemini_service.generate_rag_answer(
                    context.prompt
                )
            )

            metrics.generation_time_ms = round(
                (
                    perf_counter()
                    - generation_started_at
                ) * 1000,
                2
            )

            if (
                generated_answer.status
                == "insufficient_information"
            ):

                return self.insufficient_response(
                    question=request.question,
                    metrics=metrics,
                    usage=usage,
                    started_at=started_at
                )

            # Phase 4: citation validation.

            validated = (
                self.citation_service.validate(
                    generated_answer=generated_answer,
                    sources=context.sources
                )
            )

            if (
                validated.rejected_claims
                or validated.rejected_citations
            ):

                logger.warning(
                    "RAG validation rejected "
                    "%s claims and %s citations",
                    validated.rejected_claims,
                    validated.rejected_citations
                )

            if not validated.claims:

                return self.insufficient_response(
                    question=request.question,
                    metrics=metrics,
                    usage=usage,
                    started_at=started_at
                )

            # Phase 5: construct final answer.

            status = generated_answer.status

            if (
                validated.rejected_claims > 0
                or validated.rejected_citations > 0
            ):

                status = "partial"

            answer_parts = []

            for claim in validated.claims:

                markers = " ".join(
                    f"[{source_id}]"
                    for source_id in claim.source_ids
                )

                answer_parts.append(
                    f"{claim.text} {markers}"
                )

            if status == "partial":

                answer_parts.append(
                    PARTIAL_ANSWER_NOTICE
                )

            answer = "\n\n".join(
                answer_parts
            )

            metrics.total_time_ms = round(
                (
                    perf_counter()
                    - started_at
                ) * 1000,
                2
            )

            return ChatResponse(
                question=request.question,
                answer=answer,
                status=status,
                claims=validated.claims,
                citations=validated.citations,
                model=settings.gemini_model,
                usage=usage,
                metrics=metrics
            )

        finally:

            gemini_service.close()

    @staticmethod
    def insufficient_response(
        question: str,
        metrics: ChatMetrics,
        usage: ChatUsage,
        started_at: float
    ) -> ChatResponse:

        metrics.total_time_ms = round(
            (
                perf_counter()
                - started_at
            ) * 1000,
            2
        )

        return ChatResponse(
            question=question,
            answer=INSUFFICIENT_ANSWER,
            status="insufficient_information",
            claims=[],
            citations=[],
            model=settings.gemini_model,
            usage=usage,
            metrics=metrics
        )
