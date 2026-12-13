
import shutil

import pytest

from config.settings import BASE_DIR, KNOWLEDGE_BASE_DIR
from agents.approval_agent import ApprovalResult
from models.enums import StageStatus
from pipeline.chapter_catalog import get_chapter_catalog
from pipeline.sop_pipeline import SOPPipeline
from providers.mock_provider import MockProvider
from rag.embedding_model import EmbeddingModel
from rag.knowledge_base_indexer import KnowledgeBaseIndexer
from rag.retriever import EvidenceRetriever
from rag.vector_store import ChromaVectorStore


TEST_DB = BASE_DIR / "tests" / ".sop_pipeline_e2e_db"


@pytest.fixture(scope="module")
def e2e_execution():
    # Remove the previous test database if it exists.
    if TEST_DB.exists():
        shutil.rmtree(TEST_DB)

    # 1. Load the actual embedding model.
    embedding_model = EmbeddingModel()

    # 2. Create a dedicated persistent ChromaDB collection.
    vector_store = ChromaVectorStore(
        persist_directory=TEST_DB,
        collection_name="sop_pipeline_e2e_test",
        embedding_model=embedding_model,
    )

    # 3. Index the four synthetic knowledge-base documents.
    indexer = KnowledgeBaseIndexer(
        vector_store=vector_store,
        knowledge_base_dir=KNOWLEDGE_BASE_DIR,
    )

    indexing_result = indexer.index_all()

    assert indexing_result.files_processed == 4
    assert indexing_result.chunks_indexed > 0

    # 4. Connect the retriever to the indexed evidence.
    retriever = EvidenceRetriever(vector_store)

    # 5. Initialize the complete pipeline with MockProvider.
    pipeline = SOPPipeline(
        provider=MockProvider(),
        retriever=retriever,
        top_k=5,
    )

    # 6. Execute only the first chapter.
    first_chapter = get_chapter_catalog()[0]
    execution = pipeline.run_chapter(first_chapter)

    yield {
        "pipeline": pipeline,
        "execution": execution,
        "vector_store": vector_store,
        "indexing_result": indexing_result,
    }

    # ChromaDB may retain file handles on Windows.
    # Cleanup is intentionally left for the next test run.


def test_chapter_research_retrieves_evidence(e2e_execution):
    execution = e2e_execution["execution"]

    assert execution.research_result.evidence_count > 0


def test_chapter_plan_matches_catalog(e2e_execution):
    execution = e2e_execution["execution"]

    assert execution.plan.chapter_id == "CH-01"
    assert execution.plan.title == "Introduction and Scope"


def test_chapter_generation_completes(e2e_execution):
    execution = e2e_execution["execution"]

    assert execution.chapter.chapter_id == "CH-01"
    assert execution.chapter.content.strip()
    assert execution.chapter.status == StageStatus.COMPLETED


def test_chapter_citations_reference_retrieved_evidence(e2e_execution):
    execution = e2e_execution["execution"]

    retrieved_ids = {
        item.evidence.chunk_id
        for item in execution.research_result.evidence
    }

    assert execution.chapter.citation_ids
    assert set(execution.chapter.citation_ids).issubset(retrieved_ids)


def test_chapter_review_requires_human_review(e2e_execution):
    execution = e2e_execution["execution"]

    assert execution.review_result.human_review_required is True


def test_chapter_has_a_valid_audit_report(e2e_execution):
    execution = e2e_execution["execution"]

    assert execution.audit_report.chapter_id == "CH-01"
    assert 0 <= execution.audit_report.total_score <= 100
    assert len(execution.audit_report.criteria) == 7


def test_chapter_is_pending_human_approval(e2e_execution):
    execution = e2e_execution["execution"]

    assert isinstance(execution.approval, ApprovalResult)
    assert execution.approval.approval_status == "PENDING"
    assert execution.approval.export_authorized is False


def test_pipeline_summary_records_one_chapter(e2e_execution):
    pipeline = e2e_execution["pipeline"]

    summary = pipeline.summary()

    assert summary["chapters_processed"] == 1
    assert summary["chapters"][0]["chapter_id"] == "CH-01"
    assert summary["human_approval_required"] is True
    assert summary["chapters"][0]["export_authorized"] is False
