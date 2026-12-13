
import json
from datetime import date

import pytest

from exporters.sop_exporter import SOPExporter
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
            content="Fictional evidence for pipeline export testing.",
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


def force_eligible_audit(pipeline, monkeypatch):
    original_score = pipeline.scoring_agent.score_chapter

    def eligible_score(*args, **kwargs):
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
        eligible_score,
    )


def test_pipeline_human_approval_and_export(tmp_path, monkeypatch):
    pipeline = create_pipeline()
    exporter = SOPExporter()

    force_eligible_audit(pipeline, monkeypatch)

    execution = pipeline.run_chapter(get_chapter_catalog()[0])

    assert execution.approval.approval_status == "PENDING"

    approval = pipeline.record_human_decision(
        chapter_id="CH-01",
        decision="approve",
        reviewer="Authorized Human Reviewer",
        comments="Synthetic integration approval.",
    )

    result = exporter.export(
        chapters=[execution.chapter],
        approvals=[approval],
        output_dir=tmp_path,
    )

    assert result.chapter_count == 1

    markdown_file = tmp_path / "mental_wellness_sop.md"
    json_file = tmp_path / "mental_wellness_sop.json"

    assert markdown_file.exists()
    assert json_file.exists()

    exported = json.loads(json_file.read_text(encoding="utf-8"))

    assert exported["document_status"] == "HUMAN_APPROVED"
    assert exported["chapter_count"] == 1
    assert exported["approvals"][0]["approval_status"] == "APPROVED"
    assert exported["approvals"][0]["reviewer"] == (
        "Authorized Human Reviewer"
    )


def test_pipeline_pending_chapter_cannot_be_exported(
    tmp_path,
    monkeypatch,
):
    pipeline = create_pipeline()
    exporter = SOPExporter()

    force_eligible_audit(pipeline, monkeypatch)

    execution = pipeline.run_chapter(get_chapter_catalog()[0])

    with pytest.raises(PermissionError):
        exporter.export(
            chapters=[execution.chapter],
            approvals=[execution.approval],
            output_dir=tmp_path,
        )

    assert not (tmp_path / "mental_wellness_sop.md").exists()
    assert not (tmp_path / "mental_wellness_sop.json").exists()
