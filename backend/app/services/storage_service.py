from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, BadZipFile

from fastapi import UploadFile

from app.core.config import settings


ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
CHUNK_SIZE = 1024 * 1024
MAX_DOCX_UNCOMPRESSED_SIZE = 100 * 1024 * 1024


class StorageError(Exception):
    pass


class FileTooLargeError(StorageError):
    pass


@dataclass(frozen=True)
class StoredFile:
    original_name: str
    storage_path: str
    file_type: str
    file_size: int


def resolve_storage_path(storage_path: str) -> Path:
    root = settings.upload_path
    path = (root / storage_path).resolve()

    if path == root or not path.is_relative_to(root):
        raise StorageError("Invalid storage path")

    return path


def validate_file_content(
    path: Path,
    extension: str
) -> None:

    if extension == ".pdf":
        with path.open("rb") as file:
            header = file.read(1024)

        if b"%PDF-" not in header:
            raise StorageError("Invalid PDF file")

    elif extension == ".docx":
        try:
            with ZipFile(path) as archive:
                entries = archive.infolist()
                names = archive.namelist()

                if len(entries) > 10000:
                    raise StorageError(
                        "DOCX contains too many archive entries"
                    )

                total_size = sum(
                    entry.file_size for entry in entries
                )

                if total_size > MAX_DOCX_UNCOMPRESSED_SIZE:
                    raise StorageError(
                        "DOCX uncompressed size is too large"
                    )

                if (
                    "[Content_Types].xml" not in names
                    or "word/document.xml" not in names
                ):
                    raise StorageError("Invalid DOCX file")

        except BadZipFile as exc:
            raise StorageError("Invalid DOCX file") from exc

    elif extension == ".txt":
        try:
            text = path.read_text(encoding="utf-8-sig")

            if "\x00" in text:
                raise StorageError("Invalid text file")

        except UnicodeDecodeError as exc:
            raise StorageError(
                "TXT files must use UTF-8 encoding"
            ) from exc


def save_uploaded_file(file: UploadFile) -> StoredFile:

    original_name = Path(
        (file.filename or "").replace("\\", "/")
    ).name

    if not original_name or len(original_name) > 255:
        raise StorageError("Invalid file name")

    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise StorageError("Unsupported file type")

    settings.upload_path.mkdir(
        parents=True,
        exist_ok=True
    )

    unique_name = f"{uuid4().hex}{extension}"
    destination = resolve_storage_path(unique_name)

    total_size = 0

    try:
        file.file.seek(0)

        with destination.open("xb") as output:

            while chunk := file.file.read(CHUNK_SIZE):
                total_size += len(chunk)

                if total_size > settings.max_upload_size_bytes:
                    raise FileTooLargeError(
                        "File exceeds the maximum upload size"
                    )

                output.write(chunk)

        if total_size == 0:
            raise StorageError("Empty files are not allowed")

        validate_file_content(destination, extension)

    except Exception:
        destination.unlink(missing_ok=True)
        raise

    return StoredFile(
        original_name=original_name,
        storage_path=unique_name,
        file_type=extension.lstrip("."),
        file_size=total_size
    )


def delete_stored_file(storage_path: str) -> None:
    path = resolve_storage_path(storage_path)
    path.unlink(missing_ok=True)
