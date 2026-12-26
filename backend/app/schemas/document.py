from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentCreate(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    title: str = Field(min_length=1, max_length=255)

    description: str | None = None

    file_name: str = Field(
        min_length=1,
        max_length=255
    )

    file_type: Literal["pdf", "docx", "txt"]

    file_size: int = Field(gt=0)


class DocumentResponse(BaseModel):
    id: int
    title: str
    description: str | None
    file_name: str
    file_type: str
    file_size: int
    status: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )
