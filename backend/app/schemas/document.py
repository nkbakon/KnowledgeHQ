from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class DocumentCreate(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    title: str = Field(min_length=1, max_length=255)

    description: str | None = Field(
        default=None,
        max_length=5000
    )

class DocumentResponse(BaseModel):
    id: int
    title: str
    description: str | None
    file_name: str
    file_type: str
    file_size: int

    status: Literal[
        "pending",
        "processing",
        "completed",
        "failed"
    ]

    page_count: int | None
    error_message: str | None
    processed_at: datetime | None

    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )

class DocumentPageResponse(BaseModel):
    id: int
    document_id: int
    section_number: int
    page_number: int | None
    content: str

    model_config = ConfigDict(
        from_attributes=True
    )