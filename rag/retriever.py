
import re
from dataclasses import dataclass
from datetime import date

from rank_bm25 import BM25Okapi

from models.enums import DocumentCategory
from models.schemas import EvidenceChunk
from rag.vector_store import ChromaVectorStore


@dataclass
class RetrievedEvidence:
    evidence: EvidenceChunk
    distance: float
    rrf_score: float = 0.0


class EvidenceRetriever:
    """
    Hybrid evidence retrieval using:
    1. ChromaDB semantic search
    2. BM25 keyword search
    3. Reciprocal Rank Fusion (RRF)
    """

    RRF_CONSTANT = 60
    SEMANTIC_CANDIDATE_MULTIPLIER = 3

    def __init__(self, vector_store: ChromaVectorStore):
        if vector_store is None:
            raise ValueError("A vector store is required.")

        self.vector_store = vector_store

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Normalize text into lowercase alphanumeric tokens."""
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    @staticmethod
    def _build_evidence(
        chunk_id: str,
        content: str,
        metadata: dict,
    ) -> EvidenceChunk:
        """Reconstruct validated evidence from stored metadata."""

        publication_date = metadata.get("publication_date")

        return EvidenceChunk(
            chunk_id=chunk_id,
            document_id=metadata["document_id"],
            document_title=metadata["document_title"],
            content=content,
            source_url=metadata.get("source_url"),
            page_number=metadata.get("page_number"),
            section_heading=metadata.get("section_heading"),
            category=DocumentCategory(metadata["category"]),
            version=metadata.get("version"),
            publication_date=(
                date.fromisoformat(publication_date)
                if publication_date
                else None
            ),
        )

    def _get_filtered_corpus(
        self,
        category: DocumentCategory | None,
    ) -> dict:
        """Retrieve all documents eligible for the search."""

        arguments = {
            "include": ["documents", "metadatas"],
        }

        if category is not None:
            arguments["where"] = {"category": category.value}

        return self.vector_store.collection.get(**arguments)

    def _semantic_search(
        self,
        query: str,
        candidate_count: int,
        category: DocumentCategory | None,
    ) -> list[dict]:
        """Retrieve semantically relevant evidence from ChromaDB."""

        if candidate_count < 1:
            return []

        query_embedding = (
            self.vector_store.embedding_model.embed_query(query)
        )

        arguments = {
            "query_embeddings": [query_embedding],
            "n_results": candidate_count,
            "include": ["documents", "metadatas", "distances"],
        }

        if category is not None:
            arguments["where"] = {"category": category.value}

        results = self.vector_store.collection.query(**arguments)

        if not results["ids"] or not results["ids"][0]:
            return []

        return [
            {
                "id": chunk_id,
                "content": content,
                "metadata": metadata,
                "distance": float(distance),
            }
            for chunk_id, content, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def _keyword_search(
        self,
        query: str,
        category: DocumentCategory | None,
        corpus_data: dict | None = None,
    ) -> list[dict]:
        """Rank matching evidence using BM25."""

        results = corpus_data or self._get_filtered_corpus(category)

        ids = results.get("ids") or []
        documents = results.get("documents") or []
        metadatas = results.get("metadatas") or []

        if not ids:
            return []

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        # Exclude empty documents to avoid invalid BM25 calculations.
        valid_records = []

        for chunk_id, document, metadata in zip(
            ids, documents, metadatas
        ):
            tokens = self._tokenize(document or "")

            if tokens:
                valid_records.append(
                    (chunk_id, document, metadata, tokens)
                )

        if not valid_records:
            return []

        corpus = [
            record[3]
            for record in valid_records
        ]

        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), index),
        )

        query_token_set = set(query_tokens)

        return [
            {
                "id": valid_records[index][0],
                "content": valid_records[index][1],
                "metadata": valid_records[index][2],
                "bm25_score": float(scores[index]),
            }
            for index in ranked_indices
            if query_token_set.intersection(corpus[index])
        ]

    def _reciprocal_rank_fusion(
        self,
        semantic_results: list[dict],
        keyword_results: list[dict],
    ) -> list[RetrievedEvidence]:
        """Combine semantic and keyword rankings using RRF."""

        fused = {}

        rankings = [
            semantic_results,
            keyword_results,
        ]

        for ranking in rankings:
            for rank, item in enumerate(ranking, start=1):
                chunk_id = item["id"]

                if chunk_id not in fused:
                    fused[chunk_id] = {
                        "item": item,
                        "score": 0.0,
                        "distance": 1.0,
                    }

                fused[chunk_id]["score"] += (
                    1.0 / (self.RRF_CONSTANT + rank)
                )

                if "distance" in item:
                    fused[chunk_id]["distance"] = item["distance"]

        ranked_items = sorted(
            fused.values(),
            key=lambda item: (
                -item["score"],
                item["item"]["id"],
            ),
        )

        return [
            RetrievedEvidence(
                evidence=self._build_evidence(
                    chunk_id=item["item"]["id"],
                    content=item["item"]["content"],
                    metadata=item["item"]["metadata"],
                ),
                distance=float(item["distance"]),
                rrf_score=float(item["score"]),
            )
            for item in ranked_items
        ]

    def search(
        self,
        query: str,
        top_k: int = 5,
        category: DocumentCategory | None = None,
    ) -> list[RetrievedEvidence]:
        """Perform hybrid evidence retrieval."""

        if not isinstance(query, str):
            raise TypeError("Search query must be a string.")

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if category is not None and not isinstance(
            category, DocumentCategory
        ):
            raise TypeError("category must be a DocumentCategory.")

        # Retrieve the complete category-filtered corpus.
        corpus_data = self._get_filtered_corpus(category)

        ids = corpus_data.get("ids") or []
        corpus_size = len(ids)

        if corpus_size == 0:
            return []

        # Keyword retrieval.
        keyword_results = self._keyword_search(
            query=query,
            category=category,
            corpus_data=corpus_data,
        )

        # Semantic retrieval runs independently of keyword matches.
        candidate_count = min(
            corpus_size,
            max(
                top_k,
                top_k * self.SEMANTIC_CANDIDATE_MULTIPLIER,
            ),
        )

        semantic_results = self._semantic_search(
            query=query,
            candidate_count=candidate_count,
            category=category,
        )

        # Combine both rankings.
        fused_results = self._reciprocal_rank_fusion(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
        )

        return fused_results[:top_k]
