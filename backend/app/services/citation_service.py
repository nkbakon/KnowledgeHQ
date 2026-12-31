import re

from dataclasses import dataclass

from app.schemas.chat import (
    GeneratedAnswer,
    AnswerClaim,
    SourceCitation
)

from app.services.context_service import (
    ContextSource
)


@dataclass
class CitationValidationResult:

    claims: list[AnswerClaim]

    citations: list[SourceCitation]

    rejected_claims: int

    rejected_citations: int


class CitationService:

    @staticmethod
    def normalize_text(value: str) -> str:

        return " ".join(
            value.split()
        )

    @staticmethod
    def find_original_quote(
        quote: str,
        content: str
    ) -> str | None:

        words = quote.split()

        if not words:

            return None

        # Permit whitespace differences while
        # preserving the original source text.

        pattern = r"\s+".join(
            re.escape(word)
            for word in words
        )

        match = re.search(
            pattern,
            content
        )

        if match is None:

            return None

        return match.group(0)

    def validate(
        self,
        generated_answer: GeneratedAnswer,
        sources: list[ContextSource]
    ) -> CitationValidationResult:

        source_map = {
            source.source_id: source
            for source in sources
        }

        validated_claims: list[AnswerClaim] = []

        validated_citations: list[SourceCitation] = []

        seen_citations: set[tuple[str, str]] = set()

        rejected_claims = 0

        rejected_citations = 0

        for claim in generated_answer.claims:

            claim_text = claim.text.strip()

            if not claim_text:

                rejected_claims += 1

                continue

            valid_source_ids: list[str] = []

            for citation in claim.citations:

                source = source_map.get(
                    citation.source_id
                )

                if source is None:

                    rejected_citations += 1

                    continue

                quote = citation.quote.strip()

                if not quote or len(quote) > 1500:

                    rejected_citations += 1

                    continue

                original_quote = (
                    self.find_original_quote(
                        quote=quote,
                        content=source.result.content
                    )
                )

                if original_quote is None:

                    rejected_citations += 1

                    continue

                result = source.result

                if (
                    source.source_id
                    not in valid_source_ids
                ):

                    valid_source_ids.append(
                        source.source_id
                    )

                citation_key = (
                    source.source_id,
                    self.normalize_text(
                        original_quote
                    )
                )

                if citation_key in seen_citations:

                    continue

                validated_citations.append(
                    SourceCitation(
                        source_id=source.source_id,
                        document_id=result.document_id,
                        document_title=(
                            result.document_title
                        ),
                        chunk_id=result.chunk_id,
                        page_number=result.page_number,
                        section_number=(
                            result.section_number
                        ),
                        chunk_index=result.chunk_index,
                        similarity=result.similarity,
                        quote=original_quote
                    )
                )

                seen_citations.add(
                    citation_key
                )

            if not valid_source_ids:

                rejected_claims += 1

                continue

            validated_claims.append(
                AnswerClaim(
                    text=claim_text,
                    source_ids=valid_source_ids
                )
            )

        return CitationValidationResult(
            claims=validated_claims,
            citations=validated_citations,
            rejected_claims=rejected_claims,
            rejected_citations=rejected_citations
        )
