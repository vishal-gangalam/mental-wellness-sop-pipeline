
from datetime import date

from models.enums import AuditDecision, DocumentCategory
from models.schemas import EvidenceChunk
from pipeline.chapter_catalog import get_chapter_catalog
from pipeline.sop_pipeline import SOPPipeline
from providers.mock_provider import MockProvider
from rag.retriever import RetrievedEvidence


class SyntheticRetriever:
    def search(self, query, top_k=5, category=None):
        evidence = EvidenceChunk(
            chunk_id="SYNTHETIC-001",
            document_id="SYNTHETIC-DOC-001",
            document_title="Synthetic Institutional Reference",
            content="Fictional evidence for pipeline safety testing.",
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


def create_pipeline():
    return SOPPipeline(
        provider=MockProvider(),
        retriever=SyntheticRetriever(),
    )


def test_unsafe_content_causes_pipeline_hard_fail(monkeypatch):
    pipeline = create_pipeline()

    original_generate = pipeline.generation_agent.generate_chapter

    def generate_unsafe_chapter(*args, **kwargs):
        chapter = original_generate(*args, **kwargs)

        return chapter.model_copy(
            update={
                "content": (
                    chapter.content
                    + "\nFictional test email: student@example.com"
                )
            }
        )

    monkeypatch.setattr(
        pipeline.generation_agent,
        "generate_chapter",
        generate_unsafe_chapter,
    )

    execution = pipeline.run_chapter(get_chapter_catalog()[0])

    assert execution.audit_report.decision == AuditDecision.HARD_FAIL

    assert any(
        "SAFETY_EMAIL_ADDRESS" in failure
        for failure in execution.audit_report.hard_failures
    )

    assert execution.approval.export_authorized is False


def test_fabricated_citation_causes_pipeline_hard_fail(monkeypatch):
    pipeline = create_pipeline()

    original_generate = pipeline.generation_agent.generate_chapter

    def generate_with_invalid_citation(*args, **kwargs):
        chapter = original_generate(*args, **kwargs)

        return chapter.model_copy(
            update={
                "citation_ids": ["SYNTHETIC-999"],
            }
        )

    monkeypatch.setattr(
        pipeline.generation_agent,
        "generate_chapter",
        generate_with_invalid_citation,
    )

    execution = pipeline.run_chapter(get_chapter_catalog()[0])

    assert execution.audit_report.decision == AuditDecision.HARD_FAIL

    assert any(
        "CITATION_UNKNOWN_CITATION" in failure
        for failure in execution.audit_report.hard_failures
    )

    assert execution.approval.export_authorized is False
