
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from docx import Document as WordDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.config import settings


class ExtractionError(Exception):
    pass


@dataclass(frozen=True)
class ExtractedSection:
    section_number: int
    page_number: int | None
    content: str


@dataclass
class ExtractionResult:
    sections: list[ExtractedSection]
    page_count: int | None


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    lines = [
        line.rstrip()
        for line in text.split("\n")
    ]

    return "\n".join(lines).strip()


def extract_pdf(path: Path) -> ExtractionResult:

    sections = []
    total_characters = 0

    with pymupdf.open(path) as pdf:

        if pdf.needs_pass:
            raise ExtractionError(
                "Password-protected PDFs are not supported"
            )

        page_count = len(pdf)

        if page_count > settings.max_pdf_pages:
            raise ExtractionError(
                "PDF exceeds the maximum page count"
            )

        for page_number, page in enumerate(pdf, start=1):

            text = clean_text(
                page.get_text("text", sort=True)
            )

            total_characters += len(text)

            if (
                total_characters
                > settings.max_extracted_characters
            ):
                raise ExtractionError(
                    "Extracted text exceeds the allowed limit"
                )

            sections.append(
                ExtractedSection(
                    section_number=page_number,
                    page_number=page_number,
                    content=text
                )
            )

    return ExtractionResult(
        sections=sections,
        page_count=page_count
    )


def extract_docx(path: Path) -> ExtractionResult:

    document = WordDocument(path)

    sections = []
    total_characters = 0

    for item in document.iter_inner_content():

        if isinstance(item, Paragraph):
            text = item.text

        elif isinstance(item, Table):
            rows = []

            for row in item.rows:
                cells = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                rows.append(" | ".join(cells))

            text = "\n".join(rows)

        else:
            continue

        text = clean_text(text)

        if not text:
            continue

        total_characters += len(text)

        if (
            total_characters
            > settings.max_extracted_characters
        ):
            raise ExtractionError(
                "Extracted text exceeds the allowed limit"
            )

        sections.append(
            ExtractedSection(
                section_number=len(sections) + 1,
                page_number=None,
                content=text
            )
        )

    return ExtractionResult(
        sections=sections,
        page_count=None
    )


def extract_txt(path: Path) -> ExtractionResult:

    text = clean_text(
        path.read_text(encoding="utf-8-sig")
    )

    if len(text) > settings.max_extracted_characters:
        raise ExtractionError(
            "Extracted text exceeds the allowed limit"
        )

    return ExtractionResult(
        sections=[
            ExtractedSection(
                section_number=1,
                page_number=None,
                content=text
            )
        ],
        page_count=None
    )


def extract_document(
    path: Path,
    file_type: str
) -> ExtractionResult:

    try:
        if file_type == "pdf":
            result = extract_pdf(path)

        elif file_type == "docx":
            result = extract_docx(path)

        elif file_type == "txt":
            result = extract_txt(path)

        else:
            raise ExtractionError(
                "Unsupported document type"
            )

    except ExtractionError:
        raise

    except Exception as exc:
        raise ExtractionError(
            "Unable to read the document"
        ) from exc

    if not any(
        section.content.strip()
        for section in result.sections
    ):
        raise ExtractionError(
            "No readable text found in the document"
        )

    return result
