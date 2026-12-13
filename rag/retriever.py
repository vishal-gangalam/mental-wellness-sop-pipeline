
from dataclasses import dataclass
from datetime import date

from models.enums import DocumentCategory
from models.schemas import EvidenceChunk
from rag.vector_store import ChromaVectorStore


@dataclass
class RetrievedEvidence:
    evidence: EvidenceChunk
    distance: float


class EvidenceRetriever:
    def __init__(self, vector_store: ChromaVectorStore):
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        top_k: int = 5,
        category: DocumentCategory | None = None,
    ) -> list[RetrievedEvidence]:

        if not isinstance(query, str):
            raise TypeError("Search query must be a string.")

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        collection = self.vector_store.collection
        total_records = collection.count()

        if total_records == 0:
            return []

        query_embedding = self.vector_store.embedding_model.embed_query(
            query
        )

        search_arguments = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, total_records),
            "include": ["documents", "metadatas", "distances"],
        }

        if category is not None:
            search_arguments["where"] = {
                "category": category.value
            }

        results = collection.query(**search_arguments)

        retrieved_items = []

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        ids = results["ids"][0]

        for chunk_id, content, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            publication_date = metadata.get("publication_date")

            evidence = EvidenceChunk(
                chunk_id=chunk_id,
                document_id=metadata["document_id"],
                document_title=metadata["document_title"],
                content=content,
                source_url=metadata.get("source_url"),
                page_number=metadata.get("page_number"),
                category=DocumentCategory(metadata["category"]),
                version=metadata.get("version"),
                publication_date=(
                    date.fromisoformat(publication_date)
                    if publication_date
                    else None
                ),
            )

            retrieved_items.append(
                RetrievedEvidence(
                    evidence=evidence,
                    distance=float(distance),
                )
            )

        return retrieved_items
