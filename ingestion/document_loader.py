
from dataclasses import dataclass
from pathlib import Path
import hashlib

import pymupdf


@dataclass
class ExtractedPage:
    """
    Represents text extracted from one document page.
    """

    document_id: str
    document_title: str
    page_number: int
    content: str


class DocumentLoader:
    """
    Loads PDF and TXT documents.

    PDF files are extracted page by page.
    TXT files are treated as a single-page document.
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

    def load_document(self, file_path: str | Path) -> list[ExtractedPage]:
        """
        Load a document and return its extracted pages.
        """

        path = Path(file_path)

        # 1. Check whether the file exists.
        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Path is not a file: {path}"
            )

        # 2. Check the file extension.
        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported types: {self.SUPPORTED_EXTENSIONS}"
            )

        # 3. Generate a stable document ID using SHA-256.
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        document_id = f"DOC-{file_hash[:12].upper()}"

        # 4. Extract text based on the file type.
        if extension == ".pdf":
            return self._load_pdf(path, document_id)

        return self._load_text(path, document_id)

    def _load_text(
        self,
        path: Path,
        document_id: str
    ) -> list[ExtractedPage]:
        """
        Extract text from a TXT document.
        """

        try:
            content = path.read_text(encoding="utf-8-sig")

        except UnicodeDecodeError as error:
            raise ValueError(
                f"Unable to decode text file: {path.name}. "
                "Expected UTF-8 text."
            ) from error

        if not content.strip():
            raise ValueError(
                f"Document is empty: {path.name}"
            )

        return [
            ExtractedPage(
                document_id=document_id,
                document_title=path.name,
                page_number=1,
                content=content,
            )
        ]

    def _load_pdf(
        self,
        path: Path,
        document_id: str
    ) -> list[ExtractedPage]:
        """
        Extract text from each PDF page.
        """

        extracted_pages = []

        try:
            with pymupdf.open(path) as pdf_document:

                if pdf_document.page_count == 0:
                    raise ValueError(
                        f"PDF contains no pages: {path.name}"
                    )

                for page_index, page in enumerate(pdf_document):

                    content = page.get_text("text")

                    # Preserve the original PDF page number.
                    if not content.strip():
                        continue

                    extracted_pages.append(
                        ExtractedPage(
                            document_id=document_id,
                            document_title=path.name,
                            page_number=page_index + 1,
                            content=content,
                        )
                    )

        except (pymupdf.FileDataError, RuntimeError) as error:
            raise ValueError(
                f"Unable to read PDF document: {path.name}"
            ) from error

        if not extracted_pages:
            raise ValueError(
                f"No extractable text found in PDF: {path.name}. "
                "The document may be scanned or image-based."
            )

        return extracted_pages
