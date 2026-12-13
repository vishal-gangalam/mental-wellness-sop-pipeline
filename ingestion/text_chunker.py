
from dataclasses import dataclass
import hashlib

from ingestion.document_loader import ExtractedPage


@dataclass
class TextChunk:
    chunk_id: str
    document_id: str
    document_title: str
    page_number: int
    content: str


class TextChunker:
    def __init__(self, chunk_size: int = 1000, overlap: int = 150):
        if chunk_size < 1:
            raise ValueError("Chunk size must be at least 1.")

        if overlap < 0:
            raise ValueError("Overlap cannot be negative.")

        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size.")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, pages: list[ExtractedPage]) -> list[TextChunk]:
        if not pages:
            raise ValueError("Document pages cannot be empty.")

        chunks = []

        for page in pages:
            if not page.content.strip():
                continue

            content = page.content.strip()
            start = 0
            chunk_number = 1

            while start < len(content):
                end = min(start + self.chunk_size, len(content))

                # Prefer ending at a word boundary when possible.
                if end < len(content):
                    boundary = content.rfind(" ", start, end)

                    if boundary > start:
                        end = boundary

                chunk_content = content[start:end].strip()

                if chunk_content:
                    identity = (
                        f"{page.document_id}|"
                        f"{page.page_number}|"
                        f"{chunk_number}|"
                        f"{chunk_content}"
                    )

                    chunk_hash = hashlib.sha256(
                        identity.encode("utf-8")
                    ).hexdigest()[:12].upper()

                    chunks.append(
                        TextChunk(
                            chunk_id=f"CHUNK-{chunk_hash}",
                            document_id=page.document_id,
                            document_title=page.document_title,
                            page_number=page.page_number,
                            content=chunk_content,
                        )
                    )

                if end >= len(content):
                    break

                start = end - self.overlap
                chunk_number += 1

        return chunks
