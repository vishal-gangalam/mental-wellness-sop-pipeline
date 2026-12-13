
from datetime import date

import pytest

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
            content="Fictional evidence for approval workflow testing.",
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


def test_chapter_starts_with_pending_approval():
    pipeline = create_pipeline()
    execution = pipeline.run_chapter(get_chapter_catalog()[0])

    assert execution.approval.approval_status == "PENDING"
    assert execution.approval.export_authorized is False



def test_human_can_approve_eligible_chapter(monkeypatch):
    pipeline = create_pipeline()

    original_score = pipeline.scoring_agent.score_chapter

    def force_eligible_audit(*args, **kwargs):
        report = original_score(*args, **kwargs)
        return report.model_copy(
            update={
                "decision": AuditDecision.ELIGIBLE_FOR_HUMAN_APPROVAL,
                "hard_failures": [],
            }
        )

    monkeypatch.setattr(
        pipeline.scoring_agent,
        "score_chapter",
        force_eligible_audit,
    )

    pipeline.run_chapter(get_chapter_catalog()[0])

    approval = pipeline.record_human_decision(
        chapter_id="CH-01",
        decision="approve",
        reviewer="Authorized Human Reviewer",
        comments="Synthetic approval test.",
    )

    assert approval.approval_status == "APPROVED"
    assert approval.export_authorized is True
    assert pipeline.get_execution("CH-01").approval == approval



def test_human_can_reject_chapter():
    pipeline = create_pipeline()
    pipeline.run_chapter(get_chapter_catalog()[0])

    approval = pipeline.record_human_decision(
        chapter_id="CH-01",
        decision="reject",
        reviewer="Authorized Human Reviewer",
        comments="Synthetic rejection test.",
    )

    assert approval.approval_status == "REJECTED"
    assert approval.export_authorized is False


def test_ineligible_chapter_cannot_be_approved(monkeypatch):
    pipeline = create_pipeline()

    original_score = pipeline.scoring_agent.score_chapter

    def force_ineligible_audit(*args, **kwargs):
        report = original_score(*args, **kwargs)
        return report.model_copy(
            update={
                "decision": AuditDecision.REQUIRES_REVISION,
                "hard_failures": [],
            }
        )

    monkeypatch.setattr(
        pipeline.scoring_agent,
        "score_chapter",
        force_ineligible_audit,
    )

    pipeline.run_chapter(get_chapter_catalog()[0])

    approval = pipeline.record_human_decision(
        chapter_id="CH-01",
        decision="approve",
        reviewer="Authorized Human Reviewer",
    )

    assert approval.approval_status == "BLOCKED"
    assert approval.export_authorized is False


def test_final_decision_cannot_be_overwritten():
    pipeline = create_pipeline()
    pipeline.run_chapter(get_chapter_catalog()[0])

    pipeline.record_human_decision(
        chapter_id="CH-01",
        decision="reject",
        reviewer="Authorized Human Reviewer",
    )

    with pytest.raises(ValueError, match="already has a final"):
        pipeline.record_human_decision(
            chapter_id="CH-01",
            decision="approve",
            reviewer="Another Reviewer",
        )


def test_unknown_chapter_cannot_be_approved():
    pipeline = create_pipeline()

    with pytest.raises(KeyError, match="No execution found"):
        pipeline.record_human_decision(
            chapter_id="CH-99",
            decision="approve",
            reviewer="Authorized Human Reviewer",
        )


def test_invalid_human_decision_is_rejected():
    pipeline = create_pipeline()
    pipeline.run_chapter(get_chapter_catalog()[0])

    with pytest.raises(ValueError, match="must be"):
        pipeline.record_human_decision(
            chapter_id="CH-01",
            decision="publish",
            reviewer="Authorized Human Reviewer",
        )
