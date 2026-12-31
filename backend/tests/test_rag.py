from unittest.mock import MagicMock

import pytest

from pydantic import ValidationError

from app.schemas.chat import (
    ChatRequest,
    GeneratedAnswer,
    GeneratedClaim,
    GeneratedCitation
)

from app.schemas.search import SearchResult

from app.services.context_service import (
    ContextSource,
    ContextService
)

from app.services.citation_service import (
    CitationService
)


def make_result(
    chunk_id=1,
    content=(
        "Employees receive 14 days of annual "
        "leave per calendar year."
    ),
    similarity=0.90
):

    return SearchResult(
        rank=1,
        chunk_id=chunk_id,
        document_id=1,
        document_title="Employee Handbook",
        document_page_id=1,
        page_number=2,
        section_number=2,
        chunk_index=0,
        content=content,
        character_count=len(content),
        similarity=similarity,
        cosine_distance=1 - similarity
    )


def make_answer(
    source_id="S1",
    quote="Employees receive 14 days of annual leave"
):

    return GeneratedAnswer(
        status="answered",
        claims=[
            GeneratedClaim(
                text="Employees receive 14 days of annual leave.",
                citations=[
                    GeneratedCitation(
                        source_id=source_id,
                        quote=quote
                    )
                ]
            )
        ]
    )


def test_empty_question_rejected():

    with pytest.raises(ValidationError):

        ChatRequest(question="   ")


def test_valid_citation():

    source = ContextSource(
        source_id="S1",
        result=make_result()
    )

    result = CitationService().validate(
        generated_answer=make_answer(),
        sources=[source]
    )

    assert len(result.claims) == 1

    assert len(result.citations) == 1

    assert result.rejected_claims == 0

    assert result.citations[0].document_id == 1

    assert result.citations[0].page_number == 2


def test_invented_source_is_rejected():

    source = ContextSource(
        source_id="S1",
        result=make_result()
    )

    result = CitationService().validate(
        generated_answer=make_answer(
            source_id="S99"
        ),
        sources=[source]
    )

    assert result.claims == []

    assert result.citations == []

    assert result.rejected_claims == 1


def test_fabricated_quote_is_rejected():

    source = ContextSource(
        source_id="S1",
        result=make_result()
    )

    result = CitationService().validate(
        generated_answer=make_answer(
            quote="Employees receive 30 days of leave"
        ),
        sources=[source]
    )

    assert result.claims == []

    assert result.rejected_citations == 1


def test_whitespace_in_quote():

    source = ContextSource(
        source_id="S1",
        result=make_result(
            content="Employees receive\n14 days of annual leave."
        )
    )

    result = CitationService().validate(
        generated_answer=make_answer(),
        sources=[source]
    )

    assert len(result.claims) == 1


def test_claim_without_citations_is_rejected():

    generated = GeneratedAnswer(
        status="answered",
        claims=[
            GeneratedClaim(
                text="An unsupported company policy.",
                citations=[]
            )
        ]
    )

    result = CitationService().validate(
        generated_answer=generated,
        sources=[]
    )

    assert result.claims == []

    assert result.rejected_claims == 1


def test_duplicate_context_is_removed():

    gemini = MagicMock()

    gemini.count_rag_tokens.return_value = 500

    results = [
        make_result(chunk_id=1),
        make_result(chunk_id=2)
    ]

    context = ContextService().build_context(
        question="Annual leave?",
        results=results,
        gemini_service=gemini
    )

    assert len(context.sources) == 1


def test_low_similarity_context_is_excluded():

    gemini = MagicMock()

    gemini.count_rag_tokens.return_value = 500

    context = ContextService().build_context(
        question="Annual leave?",
        results=[
            make_result(similarity=-0.5)
        ],
        gemini_service=gemini
    )

    assert context.sources == []


def test_context_token_budget():

    gemini = MagicMock()

    gemini.count_rag_tokens.side_effect = [
        500,
        100000
    ]

    context = ContextService().build_context(
        question="Annual leave?",
        results=[make_result()],
        gemini_service=gemini
    )

    assert context.sources == []

    assert context.counted_input_tokens == 500
