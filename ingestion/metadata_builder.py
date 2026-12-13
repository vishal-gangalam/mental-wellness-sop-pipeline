
from datetime import date
from pathlib import Path

from models.enums import DocumentCategory
from models.schemas import EvidenceChunk
from ingestion.text_chunker import TextChunk


class MetadataBuilder:
    CATEGORY_FOLDERS = {
        "legal": DocumentCategory.LEGAL,
        "public_health": DocumentCategory.PUBLIC_HEALTH,
        "institutional": DocumentCategory.INSTITUTIONAL,
        "templates": DocumentCategory.TEMPLATE,
    }

    def infer_category(
        self,
        file_path: str | Path,
        knowledge_base_dir: str | Path,
    ) -> DocumentCategory:
        file_path = Path(file_path).resolve()
        knowledge_base_dir = Path(knowledge_base_dir).resolve()

        try:
            relative_path = file_path.relative_to(knowledge_base_dir)
        except ValueError:
            raise ValueError(
                "Document must be inside the knowledge base directory."
            )

        if not relative_path.parts:
            raise ValueError("Document must be inside a category folder.")

        category_folder = relative_path.parts[0].lower()

        if category_folder not in self.CATEGORY_FOLDERS:
            raise ValueError(
                f"Unsupported knowledge-base category: {category_folder}"
            )

        return self.CATEGORY_FOLDERS[category_folder]

    def build_evidence_chunks(
        self,
        chunks: list[TextChunk],
        category: DocumentCategory,
        source_url: str | None = None,
        version: str | None = None,
        publication_date: date | None = None,
    ) -> list[EvidenceChunk]:

        evidence_chunks = []

        for chunk in chunks:
            evidence_chunks.append(
                EvidenceChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_title=chunk.document_title,
                    content=chunk.content,
                    source_url=source_url,
                    page_number=chunk.page_number,
                    category=category,
                    version=version,
                    publication_date=publication_date,
                )
            )

        return evidence_chunks
