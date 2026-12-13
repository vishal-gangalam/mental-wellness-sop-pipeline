
from datetime import date

import pytest

from models.enums import DocumentCategory
from rag.retriever import EvidenceRetriever


class FakeCollection:
    def __init__(self, records):
        self.records = records

    def count(self):
        return len(self.records)

    def get(self, include, where=None):
        """Simulate ChromaDB collection.get() for BM25 retrieval."""

        records = self.records

        if where:
            records = [
                record
                for record in records
                if record["metadata"]["category"] == where["category"]
            ]

        return {
            "ids": [record["id"] for record in records],
            "documents": [
                record["content"] for record in records
            ],
            "metadatas": [
                record["metadata"] for record in records
            ],
        }

    def query(
        self,
        query_embeddings,
        n_results,
        include,
        where=None,
    ):
        """Simulate ChromaDB semantic vector search."""

        records = self.records

        if where:
            records = [
                record
                for record in records
                if record["metadata"]["category"] == where["category"]
            ]

        records = records[:n_results]

        return {
            "ids": [[record["id"] for record in records]],
            "documents": [[record["content"] for record in records]],
            "metadatas": [[record["metadata"] for record in records]],
            "distances": [[record["distance"] for record in records]],
        }


class FakeEmbeddingModel:
    def embed_query(self, query):
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    def __init__(self, records):
        self.collection = FakeCollection(records)
        self.embedding_model = FakeEmbeddingModel()


def create_record(
    chunk_id,
    content,
    category="public_health",
    distance=0.2,
):
    return {
        "id": chunk_id,
        "content": content,
        "distance": distance,
        "metadata": {
            "document_id": f"doc-{chunk_id}",
            "document_title": f"Document {chunk_id}",
            "category": category,
            "publication_date": date(2025, 1, 1).isoformat(),
        },
    }


@pytest.fixture
def records():
    return [
        create_record(
            "chunk-1",
            "Emergency response and crisis escalation procedures",
        ),
        create_record(
            "chunk-2",
            "Student confidentiality and privacy requirements",
        ),
        create_record(
            "chunk-3",
            "Mental wellness awareness and support resources",
        ),
        create_record(
            "chunk-4",
            "Legal requirements for institutional documentation",
            category="legal",
        ),
    ]


@pytest.fixture
def retriever(records):
    return EvidenceRetriever(FakeVectorStore(records))


# --------------------------------------------------
# BASIC RETRIEVAL TESTS
# --------------------------------------------------

def test_semantic_retrieval_returns_evidence(retriever):
    results = retriever.search(
        query="emergency crisis response",
        top_k=3,
    )

    assert results
    assert all(item.evidence.chunk_id for item in results)


def test_keyword_retrieval_finds_exact_terms(retriever):
    results = retriever.search(
        query="confidentiality privacy",
        top_k=5,
    )

    retrieved_ids = {
        item.evidence.chunk_id for item in results
    }

    assert "chunk-2" in retrieved_ids


def test_hybrid_retrieval_returns_unique_chunks(retriever):
    results = retriever.search(
        query="student crisis emergency response",
        top_k=5,
    )

    retrieved_ids = [
        item.evidence.chunk_id for item in results
    ]

    assert len(retrieved_ids) == len(set(retrieved_ids))


# --------------------------------------------------
# CATEGORY FILTERING
# --------------------------------------------------

def test_category_filter_returns_only_requested_category(retriever):
    results = retriever.search(
        query="institutional documentation",
        top_k=5,
        category=DocumentCategory.LEGAL,
    )

    assert results

    assert all(
        item.evidence.category == DocumentCategory.LEGAL
        for item in results
    )


def test_category_filter_excludes_other_categories(retriever):
    results = retriever.search(
        query="emergency response documentation",
        top_k=5,
        category=DocumentCategory.LEGAL,
    )

    assert all(
        item.evidence.category != DocumentCategory.PUBLIC_HEALTH
        for item in results
    )


# --------------------------------------------------
# RRF RANKING TESTS
# --------------------------------------------------

def test_rrf_score_is_positive(retriever):
    results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    assert results

    assert all(
        item.rrf_score > 0
        for item in results
    )


def test_rrf_combines_semantic_and_keyword_results(retriever):
    results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    retrieved_ids = {
        item.evidence.chunk_id for item in results
    }

    assert "chunk-1" in retrieved_ids


def test_rrf_ranking_is_deterministic(retriever):
    first_results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    second_results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    first_ids = [
        item.evidence.chunk_id for item in first_results
    ]

    second_ids = [
        item.evidence.chunk_id for item in second_results
    ]

    assert first_ids == second_ids


def test_rrf_results_are_sorted_by_score(retriever):
    results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    scores = [
        item.rrf_score for item in results
    ]

    assert scores == sorted(scores, reverse=True)


# --------------------------------------------------
# EMPTY DATABASE AND INPUT VALIDATION
# --------------------------------------------------

def test_empty_database_returns_empty_results():
    retriever = EvidenceRetriever(FakeVectorStore([]))

    results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    assert results == []


def test_invalid_query_type_is_rejected(retriever):
    with pytest.raises(TypeError):
        retriever.search(query=None)


def test_empty_query_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search(query="   ")


def test_invalid_top_k_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search(
            query="emergency response",
            top_k=0,
        )


def test_non_integer_top_k_is_rejected(retriever):
    with pytest.raises(TypeError):
        retriever.search(
            query="emergency response",
            top_k=2.5,
        )


def test_invalid_category_is_rejected(retriever):
    with pytest.raises(TypeError):
        retriever.search(
            query="emergency response",
            category="legal",
        )


# --------------------------------------------------
# METADATA AND RESULT VALIDATION
# --------------------------------------------------

def test_retrieved_evidence_preserves_metadata(retriever):
    results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    evidence = results[0].evidence

    assert evidence.document_id
    assert evidence.document_title
    assert evidence.content
    assert evidence.publication_date == date(2025, 1, 1)


def test_retrieval_distance_is_numeric(retriever):
    results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    assert all(
        isinstance(item.distance, float)
        for item in results
    )


def test_retrieval_returns_requested_top_k(retriever):
    results = retriever.search(
        query="emergency response",
        top_k=2,
    )

    assert len(results) <= 2


def test_rrf_score_is_numeric(retriever):
    results = retriever.search(
        query="emergency response",
        top_k=5,
    )

    assert all(
        isinstance(item.rrf_score, float)
        for item in results
    )
def test_semantic_results_returned_when_keyword_search_has_no_matches(
    retriever,
    monkeypatch,
):
    monkeypatch.setattr(
        retriever,
        "_keyword_search",
        lambda **kwargs: [],
    )

    results = retriever.search(
        query="a concept with no exact keyword match",
        top_k=3,
    )

    assert results
    assert all(result.rrf_score > 0 for result in results)