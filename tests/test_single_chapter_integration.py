
from datetime import date

from agents.research_agent import ResearchResult
from models.enums import DocumentCategory
from models.schemas import EvidenceChunk
from pipeline.chapter_catalog import get_chapter_catalog
from pipeline.sop_pipeline import SOPPipeline
from providers.mock_provider import MockProvider
from rag.retriever import RetrievedEvidence


class SyntheticRetriever:
    """Returns deterministic fictional evidence for testing."""

    def search(self, query, top_k=5, category=None):
        evidence = EvidenceChunk(
            chunk_id="SYNTHETIC-001",
            document_id="SYNTHETIC-DOC-001",
            document_title="Synthetic Institutional Reference",
            content=(
                "This is fictional evidence for software testing only. "
                "Institutional procedures must be verified by authorized "
                "personnel before operational use."
            ),
            source_url=None,
            page_number=1,
            category=DocumentCategory.INSTITUTIONAL,
            version="1.0",
            publication_date=date(2026, 1, 1),
        )

        return [
            RetrievedEvidence(
                evidence=evidence,
                distance=0.1,
            )
        ]


def test_single_chapter_pipeline_execution():
    provider = MockProvider()
    retriever = SyntheticRetriever()

    pipeline = SOPPipeline(
        provider=provider,
        retriever=retriever,
        top_k=5,
    )

    first_chapter = get_chapter_catalog()[0]

    execution = pipeline.run_chapter(first_chapter)

    assert execution.chapter.chapter_id == "CH-01"
    assert execution.chapter.title == first_chapter.title

    assert execution.research_result.evidence_count == 1

    assert execution.chapter.status.value == "COMPLETED"

    assert execution.approval.approval_status == "PENDING"
    assert execution.approval.export_authorized is False

    assert pipeline.summary()["chapters_processed"] == 1
    assert pipeline.summary()["human_approval_required"] is True
