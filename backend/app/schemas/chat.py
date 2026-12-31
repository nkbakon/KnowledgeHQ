
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator
)


class ChatRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    document_ids: list[int] | None = Field(
        default=None,
        min_length=1,
        max_length=100
    )

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(
        cls,
        value: list[int] | None
    ) -> list[int] | None:

        if value is None:
            return None

        if any(item <= 0 for item in value):

            raise ValueError(
                "Document IDs must be positive"
            )

        return list(dict.fromkeys(value))


# Internal Gemini output schemas

class GeneratedCitation(BaseModel):

    source_id: str

    quote: str


class GeneratedClaim(BaseModel):

    text: str

    citations: list[GeneratedCitation]


class GeneratedAnswer(BaseModel):

    status: Literal[
        "answered",
        "partial",
        "insufficient_information"
    ]

    claims: list[GeneratedClaim]


# Public API response schemas

class SourceCitation(BaseModel):

    source_id: str

    document_id: int

    document_title: str

    chunk_id: int

    page_number: int | None

    section_number: int

    chunk_index: int

    similarity: float

    quote: str


class AnswerClaim(BaseModel):

    text: str

    source_ids: list[str]


class ChatUsage(BaseModel):

    prompt_tokens: int = 0

    output_tokens: int = 0

    thinking_tokens: int = 0

    total_tokens: int = 0


class ChatMetrics(BaseModel):

    retrieved_chunks: int = 0

    context_chunks: int = 0

    counted_input_tokens: int = 0

    retrieval_time_ms: float = 0

    context_time_ms: float = 0

    generation_time_ms: float = 0

    total_time_ms: float = 0


class ChatResponse(BaseModel):

    question: str

    answer: str

    status: Literal[
        "answered",
        "partial",
        "insufficient_information"
    ]

    claims: list[AnswerClaim]

    citations: list[SourceCitation]

    model: str

    usage: ChatUsage

    metrics: ChatMetrics
