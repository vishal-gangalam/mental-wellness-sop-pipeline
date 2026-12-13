
from pathlib import Path

import chromadb

from models.schemas import EvidenceChunk
from rag.embedding_model import EmbeddingModel


class ChromaVectorStore:
    """
    Stores evidence chunks and their embeddings in a persistent
    ChromaDB collection.
    """

    def __init__(
        self,
        persist_directory: str | Path = "chroma_db",
        collection_name: str = "mental_wellness_evidence",
        embedding_model=None,
    ):
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.embedding_model = embedding_model or EmbeddingModel()

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Mental wellness SOP evidence"},
        )

    def add_evidence(
        self,
        evidence_chunks: list[EvidenceChunk],
    ) -> int:
        if not evidence_chunks:
            return 0

        ids = [chunk.chunk_id for chunk in evidence_chunks]
        documents = [chunk.content for chunk in evidence_chunks]

        embeddings = self.embedding_model.embed_texts(documents)

        metadatas = []

        for chunk in evidence_chunks:
            metadata = {
                "document_id": chunk.document_id,
                "document_title": chunk.document_title,
                "page_number": chunk.page_number,
                "category": chunk.category.value,
            }

            if chunk.source_url is not None:
                metadata["source_url"] = chunk.source_url

            if chunk.version is not None:
                metadata["version"] = chunk.version

            if chunk.publication_date is not None:
                metadata["publication_date"] = (
                    chunk.publication_date.isoformat()
                )

            metadatas.append(metadata)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return len(evidence_chunks)

    def count(self) -> int:
        return self.collection.count()
