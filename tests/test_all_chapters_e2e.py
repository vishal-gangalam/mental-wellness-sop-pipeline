
import shutil

import pytest

from config.settings import BASE_DIR, KNOWLEDGE_BASE_DIR
from models.enums import StageStatus
from pipeline.chapter_catalog import get_chapter_catalog
from pipeline.sop_pipeline import SOPPipeline
from providers.mock_provider import MockProvider
from rag.embedding_model import EmbeddingModel
from rag.knowledge_base_indexer import KnowledgeBaseIndexer
from rag.retriever import EvidenceRetriever
from rag.vector_store import ChromaVectorStore


TEST_DB = BASE_DIR / "tests" / ".all_chapters_e2e_db"


@pytest.fixture(scope="module")
def all_chapters_execution():
    if TEST_DB.exists():
        shutil.rmtree(TEST_DB)

    embedding_model = EmbeddingModel()

    vector_store = ChromaVectorStore(
        persist_directory=TEST_DB,
        collection_name="all_chapters_e2e_test",
        embedding_model=embedding_model,
    )

    indexer = KnowledgeBaseIndexer(
        vector_store=vector_store,
        knowledge_base_dir=KNOWLEDGE_BASE_DIR,
    )

    indexing_result = indexer.index_all()

    assert indexing_result.files_processed == 4
    assert indexing_result.chunks_indexed > 0

    retriever = EvidenceRetriever(vector_store)

    pipeline = SOPPipeline(
        provider=MockProvider(),
        retriever=retriever,
        top_k=5,
    )

    executions = pipeline.run_all()

    yield {
        "pipeline": pipeline,
        "executions": executions,
        "vector_store": vector_store,
    }

    # ChromaDB may retain file handles on Windows.
    # Cleanup is intentionally left for the next test run.


def test_all_ten_chapters_are_processed(all_chapters_execution):
    executions = all_chapters_execution["executions"]

    assert len(executions) == 10


def test_chapter_ids_are_in_correct_order(all_chapters_execution):
    executions = all_chapters_execution["executions"]

    actual_ids = [
        item.chapter.chapter_id
        for item in executions
    ]

    expected_ids = [
        f"CH-{number:02d}"
        for number in range(1, 11)
    ]

    assert actual_ids == expected_ids


def test_every_chapter_has_retrieved_evidence(all_chapters_execution):
    executions = all_chapters_execution["executions"]

    for item in executions:
        assert item.research_result.evidence_count > 0


def test_every_chapter_has_generated_content(all_chapters_execution):
    executions = all_chapters_execution["executions"]

    for item in executions:
        assert item.chapter.content.strip()
        assert item.chapter.status == StageStatus.COMPLETED


def test_every_chapter_has_valid_citations(all_chapters_execution):
    executions = all_chapters_execution["executions"]

    for item in executions:
        retrieved_ids = {
            evidence.evidence.chunk_id
            for evidence in item.research_result.evidence
        }

        assert item.chapter.citation_ids
        assert set(item.chapter.citation_ids).issubset(retrieved_ids)


def test_every_chapter_has_an_audit_report(all_chapters_execution):
    executions = all_chapters_execution["executions"]

    for item in executions:
        assert item.audit_report.chapter_id == item.chapter.chapter_id
        assert 0 <= item.audit_report.total_score <= 100
        assert len(item.audit_report.criteria) == 7


def test_every_chapter_requires_human_review(all_chapters_execution):
    executions = all_chapters_execution["executions"]

    for item in executions:
        assert item.review_result.human_review_required is True


def test_no_chapter_is_automatically_approved(all_chapters_execution):
    executions = all_chapters_execution["executions"]

    for item in executions:
        assert item.approval.approval_status == "PENDING"
        assert item.approval.export_authorized is False


def test_pipeline_summary_contains_all_chapters(all_chapters_execution):
    pipeline = all_chapters_execution["pipeline"]

    summary = pipeline.summary()

    assert summary["chapters_processed"] == 10
    assert len(summary["chapters"]) == 10
    assert summary["human_approval_required"] is True


def test_catalog_sequence_is_preserved(all_chapters_execution):
    executions = all_chapters_execution["executions"]
    catalog = get_chapter_catalog()

    for execution, catalog_plan in zip(executions, catalog):
        assert execution.chapter.chapter_id == catalog_plan.chapter_id
        assert execution.chapter.sequence == catalog_plan.sequence
