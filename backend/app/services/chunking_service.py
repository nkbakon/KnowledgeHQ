from dataclasses import dataclass

from langchain_core.documents import (
    Document as LangChainDocument
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from app.core.config import settings


@dataclass
class ChunkData:

    document_id: int
    document_page_id: int
    page_number: int | None
    section_number: int
    chunk_index: int
    content: str
    character_count: int


class ChunkingService:

    def __init__(self):

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",
                "\n",
                " ",
                ""
            ],
            strip_whitespace=True
        )

    def split_page(
        self,
        document_id: int,
        document_page_id: int,
        page_number: int | None,
        section_number: int,
        content: str
    ) -> list[ChunkData]:

        if not content.strip():
            return []

        document = LangChainDocument(
            page_content=content,
            metadata={
                "document_id": document_id,
                "document_page_id": document_page_id,
                "page_number": page_number,
                "section_number": section_number
            }
        )

        split_documents = (
            self.splitter.split_documents(
                [document]
            )
        )

        chunks = []

        for index, item in enumerate(split_documents):

            text = item.page_content.strip()

            if not text:
                continue

            chunks.append(
                ChunkData(
                    document_id=item.metadata[
                        "document_id"
                    ],
                    document_page_id=item.metadata[
                        "document_page_id"
                    ],
                    page_number=item.metadata[
                        "page_number"
                    ],
                    section_number=item.metadata[
                        "section_number"
                    ],
                    chunk_index=index,
                    content=text,
                    character_count=len(text)
                )
            )

        return chunks
