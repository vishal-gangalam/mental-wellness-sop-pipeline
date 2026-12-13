
import math
import shutil

import pytest

from config.settings import KNOWLEDGE_BASE_DIR, BASE_DIR
from models.enums import DocumentCategory
from rag.embedding_model import EmbeddingModel
from rag.vector_store import ChromaVectorStore
from rag.retriever import EvidenceRetriever
from rag.knowledge_base_indexer import KnowledgeBaseIndexer


TEST_DB = BASE_DIR / "tests" / ".real_embedding_test_db"


@pytest.fixture(scope="module")
def real_rag_setup():
    # Remove the previous test database before starting.
    if TEST_DB.exists():
        shutil.rmtree(TEST_DB)

    # Load the actual Sentence Transformers model.
    embedding_model = EmbeddingModel()

    # Verify that the real model generates embeddings.
    sample_texts = [
        "Student support and institutional referrals.",
        "Privacy and confidentiality in student records.",
    ]

    embeddings = embedding_model.embed_texts(sample_texts)

    # Create a persistent ChromaDB test collection.
    vector_store = ChromaVectorStore(
        persist_directory=TEST_DB,
        collection_name="real_embedding_test",
        embedding_model=embedding_model,
    )

    # Index the four synthetic knowledge-base documents.
    indexer = KnowledgeBaseIndexer(
        vector_store=vector_store,
        knowledge_base_dir=KNOWLEDGE_BASE_DIR,
    )

    indexing_result = indexer.index_all()

    retriever = EvidenceRetriever(vector_store)

    yield {
        "embedding_model": embedding_model,
        "embeddings": embeddings,
        "vector_store": vector_store,
        "indexing_result": indexing_result,
        "retriever": retriever,
    }

    # ChromaDB may retain file handles on Windows.
    # Cleanup is intentionally left for the next test run.


def test_real_model_generates_embeddings(real_rag_setup):
    embeddings = real_rag_setup["embeddings"]

    assert len(embeddings) == 2
    assert all(len(vector) == 384 for vector in embeddings)


def test_embeddings_are_normalized(real_rag_setup):
    embeddings = real_rag_setup["embeddings"]

    for vector in embeddings:
        magnitude = math.sqrt(sum(value ** 2 for value in vector))
        assert magnitude == pytest.approx(1.0, abs=0.01)


def test_real_embeddings_are_stored_in_chromadb(real_rag_setup):
    result = real_rag_setup["indexing_result"]
    vector_store = real_rag_setup["vector_store"]

    assert result.files_processed == 4
    assert result.chunks_indexed > 0
    assert vector_store.count() == result.database_total
    assert vector_store.count() > 0


def test_semantic_retrieval_returns_evidence(real_rag_setup):
    retriever = real_rag_setup["retriever"]

    results = retriever.search(
        query="How should college staff coordinate student support referrals?",
        top_k=5,
        category=DocumentCategory.INSTITUTIONAL,
    )

    assert len(results) > 0

    for item in results:
        assert item.evidence.content.strip()
        assert item.evidence.document_id
        assert item.evidence.category == DocumentCategory.INSTITUTIONAL
        assert isinstance(item.distance, float)


def test_retrieval_returns_relevant_institutional_document(real_rag_setup):
    retriever = real_rag_setup["retriever"]

    results = retriever.search(
        query="Student Support Coordinator responsibilities and referral process",
        top_k=5,
        category=DocumentCategory.INSTITUTIONAL,
    )

    assert results

    retrieved_titles = [
        item.evidence.document_title.lower()
        for item in results
    ]

    assert any(
        "college" in title or "institutional" in title
        for title in retrieved_titles
    )
