
from dataclasses import dataclass
from pathlib import Path

from config.settings import KNOWLEDGE_BASE_DIR
from ingestion.ingestion_pipeline import DocumentIngestionPipeline
from rag.vector_store import ChromaVectorStore


@dataclass
class IndexingResult:
    files_processed: int
    chunks_indexed: int
    database_total: int


class KnowledgeBaseIndexer:
    """Ingest knowledge-base documents and store their evidence in ChromaDB."""

    SUPPORTED_EXTENSIONS = {".txt", ".pdf"}

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        knowledge_base_dir: str | Path = KNOWLEDGE_BASE_DIR,
    ):
        if vector_store is None:
            raise ValueError("A vector store is required.")

        self.knowledge_base_dir = Path(knowledge_base_dir).resolve()

        if not self.knowledge_base_dir.is_dir():
            raise FileNotFoundError(
                f"Knowledge-base directory not found: "
                f"{self.knowledge_base_dir}"
            )

        self.vector_store = vector_store

        self.ingestion_pipeline = DocumentIngestionPipeline(
            knowledge_base_dir=self.knowledge_base_dir,
        )

    def discover_documents(self) -> list[Path]:
        """Find supported documents recursively in the knowledge base."""

        documents = [
            path
            for path in self.knowledge_base_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]

        return sorted(documents)

    def index_all(self) -> IndexingResult:
        """Ingest every discovered document and upsert its chunks."""

        documents = self.discover_documents()

        if not documents:
            raise ValueError(
                "No supported PDF or TXT documents found in the "
                "knowledge base."
            )

        files_processed = 0
        chunks_indexed = 0

        for file_path in documents:
            evidence_chunks = self.ingestion_pipeline.ingest_file(
                file_path=file_path,
            )

            if not evidence_chunks:
                raise ValueError(
                    f"No evidence chunks produced for {file_path.name}."
                )

            stored_count = self.vector_store.add_evidence(
                evidence_chunks
            )

            files_processed += 1
            chunks_indexed += stored_count

        return IndexingResult(
            files_processed=files_processed,
            chunks_indexed=chunks_indexed,
            database_total=self.vector_store.count(),
        )
