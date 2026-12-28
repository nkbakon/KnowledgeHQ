from pydantic import BaseModel, ConfigDict, Field


class GenerateRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    prompt: str = Field(
        min_length=1,
        max_length=5000
    )


class AskRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    document_ids: list[int] = Field(
        min_length=1,
        max_length=10
    )


class TokenUsage(BaseModel):

    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0


class GenerateResponse(BaseModel):

    answer: str
    model: str
    usage: TokenUsage


class GroundedAnswer(BaseModel):

    answer: str = Field(
        description="Answer supported by the supplied sources"
    )

    answer_found: bool = Field(
        description="Whether the sources support an answer"
    )

    source_ids: list[int] = Field(
        description="IDs of sources supporting the answer"
    )


class SourceResponse(BaseModel):

    source_id: int
    document_id: int
    title: str
    file_name: str
    page_number: int | None
    section_number: int


class AskResponse(BaseModel):

    question: str
    answer: str
    answer_found: bool
    sources: list[SourceResponse]
    model: str
    usage: TokenUsage
