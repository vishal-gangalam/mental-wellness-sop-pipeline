
from datetime import date
from pathlib import Path

from ingestion.document_loader import DocumentLoader
from ingestion.text_cleaner import TextCleaner
from ingestion.text_chunker import TextChunker
from ingestion.metadata_builder import MetadataBuilder

from models.schemas import EvidenceChunk


class DocumentIngestionPipeline:
    """
    Coordinates document loading, cleaning, chunking,
    categorization, and evidence metadata creation.
    """

    def __init__(
        self,
        knowledge_base_dir: str | Path,
        chunk_size: int = 1000,
        overlap: int = 150,
    ):
        self.knowledge_base_dir = Path(knowledge_base_dir)

        self.loader = DocumentLoader()
        self.cleaner = TextCleaner()
        self.chunker = TextChunker(
            chunk_size=chunk_size,
            overlap=overlap,
        )
        self.metadata_builder = MetadataBuilder()

    def ingest_file(
        self,
        file_path: str | Path,
        source_url: str | None = None,
        version: str | None = None,
        publication_date: date | None = None,
    ) -> list[EvidenceChunk]:

        file_path = Path(file_path)

        # Step 1: Determine category from folder location.
        category = self.metadata_builder.infer_category(
            file_path,
            self.knowledge_base_dir,
        )

        # Step 2: Extract document text.
        pages = self.loader.load_document(file_path)

        # Step 3: Clean each extracted page.
        for page in pages:
            page.content = self.cleaner.clean(page.content)

        # Step 4: Divide pages into overlapping chunks.
        chunks = self.chunker.chunk_document(pages)

        if not chunks:
            raise ValueError(
                f"No usable text chunks found in {file_path.name}."
            )

        # Step 5: Build structured evidence metadata.
        evidence_chunks = self.metadata_builder.build_evidence_chunks(
            chunks=chunks,
            category=category,
            source_url=source_url,
            version=version,
            publication_date=publication_date,
        )

        return evidence_chunks
