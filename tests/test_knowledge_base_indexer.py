
import shutil
from pathlib import Path

import pytest

from config.settings import KNOWLEDGE_BASE_DIR, BASE_DIR
from rag.knowledge_base_indexer import KnowledgeBaseIndexer
from rag.vector_store import ChromaVectorStore
from rag.retriever import EvidenceRetriever
from models.enums import DocumentCategory


TEST_DB = BASE_DIR / "tests" / ".knowledge_base_indexer_db"


class FakeEmbeddingModel:
    """Deterministic embeddings for database integration tests."""

    def embed_texts(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def indexed_setup():
    if TEST_DB.exists():
        shutil.rmtree(TEST_DB)

    vector_store = ChromaVectorStore(
        persist_directory=TEST_DB,
        collection_name="knowledge_base_indexer_test",
        embedding_model=FakeEmbeddingModel(),
    )

    indexer = KnowledgeBaseIndexer(
        vector_store=vector_store,
        knowledge_base_dir=KNOWLEDGE_BASE_DIR,
    )

    result = indexer.index_all()

    yield indexer, vector_store, result

    # ChromaDB may retain file handles on Windows.
    # Cleanup is intentionally left for the next test run.


def test_discovers_four_documents(indexed_setup):
    indexer, _, _ = indexed_setup

    documents = indexer.discover_documents()

    assert len(documents) == 4
    assert {path.suffix.lower() for path in documents} == {".txt"}


def test_indexes_four_files(indexed_setup):
    _, _, result = indexed_setup

    assert result.files_processed == 4


def test_indexes_nonzero_chunks(indexed_setup):
    _, _, result = indexed_setup

    assert result.chunks_indexed > 0


def test_database_contains_indexed_chunks(indexed_setup):
    _, vector_store, result = indexed_setup

    assert vector_store.count() == result.database_total
    assert result.database_total > 0


def test_indexed_metadata_contains_all_categories(indexed_setup):
    _, vector_store, _ = indexed_setup

    stored = vector_store.collection.get(
        include=["metadatas"]
    )

    categories = {
        metadata["category"]
        for metadata in stored["metadatas"]
    }

    assert categories == {
        "legal",
        "public_health",
        "institutional",
        "template",
    }


def test_indexed_records_have_document_metadata(indexed_setup):
    _, vector_store, _ = indexed_setup

    stored = vector_store.collection.get(
        include=["metadatas"]
    )

    for metadata in stored["metadatas"]:
        assert metadata["document_id"]
        assert metadata["document_title"]
        assert metadata["page_number"] >= 1
        assert metadata["category"]


def test_category_filter_retrieves_only_legal(indexed_setup):
    _, vector_store, _ = indexed_setup

    retriever = EvidenceRetriever(vector_store)

    results = retriever.search(
        query="privacy and confidentiality",
        top_k=10,
        category=DocumentCategory.LEGAL,
    )

    assert results
    assert all(
        item.evidence.category == DocumentCategory.LEGAL
        for item in results
    )


def test_repeated_indexing_does_not_duplicate_records(indexed_setup):
    indexer, vector_store, _ = indexed_setup

    initial_count = vector_store.count()

    second_result = indexer.index_all()

    assert second_result.files_processed == 4
    assert vector_store.count() == initial_count


def test_indexer_rejects_missing_vector_store():
    with pytest.raises(ValueError, match="vector store"):
        KnowledgeBaseIndexer(
            vector_store=None,
            knowledge_base_dir=KNOWLEDGE_BASE_DIR,
        )


def test_indexer_rejects_missing_directory(tmp_path):
    missing_directory = tmp_path / "does_not_exist"

    with pytest.raises(FileNotFoundError):
        KnowledgeBaseIndexer(
            vector_store=object(),
            knowledge_base_dir=missing_directory,
        )
