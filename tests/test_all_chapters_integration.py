
from datetime import date

from models.enums import DocumentCategory
from models.schemas import EvidenceChunk
from pipeline.chapter_catalog import get_chapter_catalog
from pipeline.sop_pipeline import SOPPipeline
from providers.mock_provider import MockProvider
from rag.retriever import RetrievedEvidence


class SyntheticRetriever:
    def search(self, query, top_k=5, category=None):
        evidence = EvidenceChunk(
            chunk_id="SYNTHETIC-ALL-001",
            document_id="SYNTHETIC-ALL-DOC",
            document_title="Synthetic Institutional Reference",
            content=(
                "Fictional institutional reference for software "
                "testing. All real procedures require verification "
                "and qualified human review."
            ),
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


def test_all_ten_chapters_execute_successfully():
    pipeline = SOPPipeline(
        provider=MockProvider(),
        retriever=SyntheticRetriever(),
        top_k=5,
    )

    results = pipeline.run_all()

    assert len(results) == 10

    assert len(pipeline.executions) == 10

    assert [
        result.chapter.chapter_id for result in results
    ] == [
        f"CH-{number:02d}" for number in range(1, 11)
    ]

    for result in results:
        assert result.research_result.evidence_count == 1
        assert result.chapter.status.value == "COMPLETED"
        assert result.approval.approval_status == "PENDING"
        assert result.approval.export_authorized is False

    summary = pipeline.summary()

    assert summary["chapters_processed"] == 10
    assert summary["human_approval_required"] is True
