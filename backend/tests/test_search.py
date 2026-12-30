from unittest.mock import MagicMock

import pytest

from pydantic import ValidationError

from app.core.config import settings

from app.schemas.search import (
    SemanticSearchRequest
)

from app.services.retrieval_service import (
    RetrievalService,
    RetrievalServiceError
)


def test_valid_search_request():

    request = SemanticSearchRequest(
        query="Annual leave policy",
        top_k=5
    )

    assert request.query == "Annual leave policy"
    assert request.top_k == 5


def test_query_whitespace_is_removed():

    request = SemanticSearchRequest(
        query="  Annual leave policy  "
    )

    assert request.query == "Annual leave policy"


def test_empty_query_is_rejected():

    with pytest.raises(ValidationError):

        SemanticSearchRequest(
            query="   "
        )


def test_invalid_top_k_is_rejected():

    with pytest.raises(ValidationError):

        SemanticSearchRequest(
            query="Annual leave",
            top_k=settings.search_max_top_k + 1
        )


def test_invalid_similarity_is_rejected():

    with pytest.raises(ValidationError):

        SemanticSearchRequest(
            query="Annual leave",
            min_similarity=1.5
        )


def test_invalid_document_ids_are_rejected():

    with pytest.raises(ValidationError):

        SemanticSearchRequest(
            query="Annual leave",
            document_ids=[-1, 0]
        )


def test_duplicate_document_ids_are_removed():

    request = SemanticSearchRequest(
        query="Annual leave",
        document_ids=[1, 1, 2, 2, 3]
    )

    assert request.document_ids == [1, 2, 3]


def test_invalid_vector_dimensions():

    service = RetrievalService()

    with pytest.raises(RetrievalServiceError):

        service.retrieve_chunks(
            db=MagicMock(),
            query_embedding=[0.1, 0.2],
            top_k=5
        )


def test_empty_document_scope_returns_no_results():

    service = RetrievalService()

    db = MagicMock()

    results = service.retrieve_chunks(
        db=db,
        query_embedding=[
            0.1
        ] * settings.gemini_embedding_dimensions,
        top_k=5,
        document_ids=[]
    )

    assert results == []

    db.execute.assert_not_called()
