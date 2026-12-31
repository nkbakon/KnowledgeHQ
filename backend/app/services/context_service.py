import hashlib

from dataclasses import dataclass

from app.core.config import settings

from app.schemas.search import SearchResult

from app.prompts.rag import build_rag_prompt

from app.services.gemini_service import GeminiService


@dataclass
class ContextSource:

    source_id: str

    result: SearchResult

    def to_prompt_data(self) -> dict:

        return {
            "source_id": self.source_id,
            "content": self.result.content
        }


@dataclass
class ContextResult:

    prompt: str

    sources: list[ContextSource]

    counted_input_tokens: int


class ContextServiceError(Exception):
    pass


class ContextService:

    def build_context(
        self,
        question: str,
        results: list[SearchResult],
        gemini_service: GeminiService
    ) -> ContextResult:

        max_tokens = (
            settings.rag_max_input_tokens
            - settings.rag_token_safety_margin
        )

        selected_sources: list[ContextSource] = []

        seen_content: set[str] = set()

        current_prompt = build_rag_prompt(
            question=question,
            sources=[]
        )

        current_tokens = (
            gemini_service.count_rag_tokens(
                current_prompt
            )
        )

        if current_tokens > max_tokens:

            raise ContextServiceError(
                "Question and instructions exceed "
                "the available input token budget"
            )

        sorted_results = sorted(
            results,
            key=lambda item: item.similarity,
            reverse=True
        )

        for result in sorted_results:

            if (
                len(selected_sources)
                >= settings.rag_max_context_chunks
            ):

                break

            if (
                result.similarity
                < settings.rag_min_similarity
            ):

                continue

            if not result.content.strip():

                continue

            normalized_content = " ".join(
                result.content.split()
            )

            content_hash = hashlib.sha256(
                normalized_content.encode("utf-8")
            ).hexdigest()

            if content_hash in seen_content:

                continue

            source = ContextSource(
                source_id=(
                    f"S{len(selected_sources) + 1}"
                ),
                result=result
            )

            candidate_sources = (
                selected_sources + [source]
            )

            candidate_prompt = build_rag_prompt(
                question=question,
                sources=[
                    item.to_prompt_data()
                    for item in candidate_sources
                ]
            )

            candidate_tokens = (
                gemini_service.count_rag_tokens(
                    candidate_prompt
                )
            )

            if candidate_tokens > max_tokens:

                # A smaller subsequent chunk
                # may still fit the budget.

                continue

            selected_sources.append(source)

            seen_content.add(content_hash)

            current_prompt = candidate_prompt

            current_tokens = candidate_tokens

        return ContextResult(
            prompt=current_prompt,
            sources=selected_sources,
            counted_input_tokens=current_tokens
        )
